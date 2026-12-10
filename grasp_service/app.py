"""The HTTP routes of the service: `GET /health` and `POST /v1/grasps`.

The app holds no state of a request after its answer. The model, the
gripper profiles and the settings do not change after the start.

No answer holds a value of the points, a part of the body or the text of
an exception.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from grasp_service.backend import GraspBackend
from grasp_service.conversion import ranked_grasps
from grasp_service.gate import InferenceGate
from grasp_service.points import MIN_POINTS, PointsError, decode_object_points
from grasp_service.profiles import GripperProfile
from grasp_service.schemas import (
    MAX_TOP_K,
    ErrorResponse,
    FieldProblem,
    Grasp,
    GraspRequest,
    GraspResponse,
    HealthResponse,
    Limits,
    Timing,
)
from grasp_service.settings import Settings

# The most field problems that one 422 answer lists.
MAX_FIELD_PROBLEMS = 10
REQUEST_FIELDS = frozenset(GraspRequest.model_fields)
# The status that the log gives to a request whose client left before the
# end of its body. The client never reads it.
CLIENT_LEFT = 499


def error_response(
    status: int,
    error: str,
    message: str,
    headers: Mapping[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    body = ErrorResponse(error=error, message=message, **extra)
    return JSONResponse(
        body.model_dump(exclude_none=True), status_code=status, headers=headers
    )


class Refusal(Exception):
    """A request that gets an error answer. The answer holds no input."""

    def __init__(
        self,
        status: int,
        error: str,
        message: str,
        headers: Mapping[str, str] | None = None,
        **extra: Any,
    ):
        super().__init__(error)
        self.response = error_response(status, error, message, headers, **extra)


def check_token(request: Request, token: bytes | None) -> None:
    """Raises a 401 `Refusal` unless `token` is None or the request holds
    `Authorization: Bearer <token>`. The comparison is on bytes and takes
    the same time for each wrong token of the same length."""
    if token is None:
        return
    scheme, _, given = request.headers.get("authorization", "").partition(" ")
    # Starlette decodes a header as latin-1, so this gives back its bytes.
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        given.encode("latin-1"), token
    ):
        raise Refusal(
            401,
            "unauthorized",
            "a valid bearer token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )


def field_problems(errors: Sequence[Mapping[str, Any]]) -> list[FieldProblem]:
    """The problems of the first `MAX_FIELD_PROBLEMS` pydantic errors.

    A problem names a field of the request only. An unknown field shows as
    "unknown field", without its name, and a problem of the whole body as
    "body". The text is the `msg` of pydantic, which holds no input.
    """
    problems = []
    for error in errors[:MAX_FIELD_PROBLEMS]:
        loc = [part for part in error.get("loc", ()) if part != "body"]
        if error["type"] == "extra_forbidden":
            field = "unknown field"
        elif loc and loc[0] in REQUEST_FIELDS:
            field = str(loc[0])
        else:
            field = "body"
        problems.append(FieldProblem(field=field, problem=error["msg"]))
    return problems


def invalid_request(problems: list[FieldProblem]) -> Refusal:
    return Refusal(422, "invalid_request", "the request is not valid", fields=problems)


async def read_body(request: Request, max_bytes: int) -> bytes:
    """The body of `request`. Raises a 413 `Refusal` as soon as it is larger
    than `max_bytes`, before the rest of it is read."""
    too_large = Refusal(
        413, "body_too_large", f"the body is larger than {max_bytes} bytes"
    )
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_bytes:
        raise too_large
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > max_bytes:
            raise too_large
    return bytes(body)


def create_app(
    backend: GraspBackend,
    profiles: Mapping[str, GripperProfile],
    settings: Settings,
) -> FastAPI:
    """The app that serves `backend`. A gripper is served when the backend
    has it and it has a profile."""
    grippers = [name for name in backend.openings if name in profiles]
    token = None if settings.api_token is None else settings.api_token.encode("ascii")
    gate = InferenceGate(settings.max_queue, settings.queue_timeout_s)
    health = HealthResponse(
        status="ready",
        model=backend.model_name,
        planner=backend.planner,
        grippers=grippers,
        limits=Limits(
            min_points=MIN_POINTS,
            max_points=settings.max_points,
            max_top_k=MAX_TOP_K,
            max_queue=settings.max_queue,
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        gate.close()

    app = FastAPI(title="GraspGenX grasp service", version="1", lifespan=lifespan)
    app.state.gate = gate

    @app.exception_handler(RequestValidationError)
    async def refuse_invalid(request: Request, error: RequestValidationError):
        return invalid_request(field_problems(error.errors())).response

    @app.get("/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        return health

    async def answer_grasps(request: Request) -> JSONResponse:
        check_token(request, token)
        body = await read_body(request, settings.max_body_bytes)
        try:
            grasp_request = GraspRequest.model_validate_json(body)
        except ValidationError as error:
            raise invalid_request(field_problems(error.errors())) from None
        gripper = grasp_request.gripper
        if gripper not in grippers:
            raise Refusal(
                422,
                "unknown_gripper",
                "the gripper is not served",
                known_grippers=grippers,
            )
        try:
            points = decode_object_points(
                grasp_request.object_points, max_points=settings.max_points
            )
        except PointsError as error:
            problem = FieldProblem(field="object_points", problem=str(error))
            raise invalid_request([problem]) from None
        result = await gate.run(lambda: backend.infer(gripper, points))
        grasps = ranked_grasps(
            result.value.poses,
            result.value.scores,
            base_to_grasp=profiles[gripper].base_to_grasp,
            width_m=backend.openings[gripper],
            top_k=grasp_request.top_k,
        )
        answer = GraspResponse(
            model=backend.model_name,
            gripper=gripper,
            grasps=[
                Grasp(
                    position=list(g.position),
                    orientation=list(g.orientation),
                    width_m=g.width_m,
                    score=g.score,
                )
                for g in grasps
            ],
            timing_ms=Timing(
                queued=round(result.queued_s * 1000, 1),
                inference=round(result.call_s * 1000, 1),
            ),
        )
        return JSONResponse(answer.model_dump())

    @app.post(
        "/v1/grasps",
        response_model=GraspResponse,
        responses={status: {"model": ErrorResponse} for status in (401, 413, 422)},
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": GraspRequest.model_json_schema()}
                },
            }
        },
    )
    async def post_grasps(request: Request) -> Response:
        try:
            return await answer_grasps(request)
        except Refusal as refusal:
            return refusal.response
        except ClientDisconnect:
            return Response(status_code=CLIENT_LEFT)

    return app
