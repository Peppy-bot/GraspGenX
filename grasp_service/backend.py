"""What the service needs from a grasp model, with no import of the model.

`graspgenx_backend.py` gives the GraspGenX backend. The tests give a fake
one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from grasp_service.schemas import SceneCounts


class BackendOutOfMemory(Exception):
    """The GPU had no memory for the pass. The next request can pass."""


@dataclass(frozen=True)
class RawGrasps:
    """The poses of one request."""

    poses: np.ndarray
    """(K, 4, 4) poses of the gripper base frame of the model."""
    scores: np.ndarray
    """(K,) scores from 0 to 1."""
    scene: SceneCounts | None = None
    """Set when the request has scene points."""


class GraspBackend(Protocol):
    model_name: str
    planner: str

    @property
    def openings(self) -> Mapping[str, float]:
        """The full opening in metres of each gripper that the backend
        serves."""

    @property
    def warm_inference_s(self) -> float:
        """The longest time of one warm request, measured at start."""

    def infer(
        self, gripper: str, points: np.ndarray, scene_points: np.ndarray | None = None
    ) -> RawGrasps:
        """The grasps of one object from its (N, 3) float32 `points`. With
        `scene_points`, the points around it, only those whose hand is free
        of the scene.

        Runs in the thread of the inference gate only. Raises
        `BackendOutOfMemory` when the GPU has no memory for the pass.
        """
