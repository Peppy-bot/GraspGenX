"""The wire format of the service: the request, the answers and the errors.

`README.md` in this folder gives the contract with examples.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_TOP_K = 50
MAX_TOP_K = 200
# Seconds, in the `Retry-After` header of each 429 and 503.
RETRY_AFTER_S = 1


class GraspRequest(BaseModel):
    """The body of `POST /v1/grasps`. A field that is not here is refused."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    object_points: str = Field(
        description="base64 of float32 little-endian values, N x 3, in metres: "
        "the points of one object, in a frame whose +Z axis points up"
    )
    gripper: str = Field(description="one of the grippers that /health lists")
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


class Grasp(BaseModel):
    position: list[float] = Field(
        description="the grasp point (tcp) in metres, in the frame of the points"
    )
    orientation: list[float] = Field(
        description="unit quaternion [x, y, z, w] of the grasp frame: +Z along "
        "the approach, +Y the axis that the jaws close on"
    )
    width_m: float = Field(description="the full opening of the gripper")
    score: float


class Timing(BaseModel):
    queued: float = Field(description="milliseconds of wait for the model")
    inference: float = Field(description="milliseconds of the model pass")


class GraspResponse(BaseModel):
    model: str
    gripper: str
    grasps: list[Grasp] = Field(description="best score first, at most top_k")
    timing_ms: Timing


class Limits(BaseModel):
    min_points: int
    max_points: int
    max_top_k: int
    max_queue: int


class HealthResponse(BaseModel):
    status: Literal["ready"]
    model: str
    planner: str
    grippers: list[str]
    limits: Limits


class FieldProblem(BaseModel):
    field: str
    problem: str


class ErrorResponse(BaseModel):
    error: str
    message: str
    fields: list[FieldProblem] | None = None
    known_grippers: list[str] | None = None
