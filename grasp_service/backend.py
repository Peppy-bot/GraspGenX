"""What the service needs from a grasp model, with no import of the model.

`graspgenx_backend.py` gives the GraspGenX backend. The tests give a fake
one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class BackendOutOfMemory(Exception):
    """The GPU had no memory for the pass. The next request can pass."""


@dataclass(frozen=True)
class RawGrasps:
    """The output of one pass of the model."""

    poses: np.ndarray
    """(K, 4, 4) poses of the gripper base frame of the model."""
    scores: np.ndarray
    """(K,) scores from 0 to 1."""


class GraspBackend(Protocol):
    model_name: str
    planner: str

    @property
    def openings(self) -> Mapping[str, float]:
        """The full opening in metres of each gripper that the backend
        serves."""

    @property
    def warm_inference_s(self) -> float:
        """The longest time of one warm pass, measured at start."""

    def infer(self, gripper: str, points: np.ndarray) -> RawGrasps:
        """One pass of the model on the (N, 3) float32 `points` of one object.

        Runs in the thread of the inference gate only. Raises
        `BackendOutOfMemory` when the GPU has no memory for the pass.
        """
