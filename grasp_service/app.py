"""The HTTP routes of the service: `GET /health` and `POST /v1/grasps`.

The app holds no state of a request after its answer. The model, the
gripper profiles and the settings do not change after the start.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from grasp_service.backend import GraspBackend
from grasp_service.conversion import ranked_grasps
from grasp_service.gate import InferenceGate
from grasp_service.points import MIN_POINTS, decode_object_points
from grasp_service.profiles import GripperProfile
from grasp_service.schemas import (
    MAX_TOP_K,
    Grasp,
    GraspRequest,
    GraspResponse,
    HealthResponse,
    Limits,
    Timing,
)
from grasp_service.settings import Settings


def create_app(
    backend: GraspBackend,
    profiles: Mapping[str, GripperProfile],
    settings: Settings,
) -> FastAPI:
    """The app that serves `backend`. A gripper is served when the backend
    has it and it has a profile."""
    grippers = [name for name in backend.openings if name in profiles]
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

    @app.get("/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        return health

    async def answer_grasps(request: Request) -> JSONResponse:
        body = await request.body()
        grasp_request = GraspRequest.model_validate_json(body)
        gripper = grasp_request.gripper
        points = decode_object_points(
            grasp_request.object_points, max_points=settings.max_points
        )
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
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": GraspRequest.model_json_schema()}
                },
            }
        },
    )
    async def post_grasps(request: Request) -> JSONResponse:
        return await answer_grasps(request)

    return app
