"""A backend with no model: its answer is built from its own input.

For N points with centroid c, it gives N // 20 poses: each has no rotation
and stands at c, raised by 1 mm for each place in the list, and their scores
are not in order. So each answer shows which input it came from.
"""

from __future__ import annotations

import base64
import threading

import numpy as np

from grasp_service.backend import RawGrasps

OPENINGS = {"openarm_v2": 0.132, "second": 0.08}


def encoded(points) -> str:
    """`points` as a request carries them."""
    return base64.b64encode(np.asarray(points, dtype="<f4").tobytes()).decode("ascii")


def cloud(count: int, centre=(0.3, 0.1, 0.4), seed: int = 0) -> np.ndarray:
    """`count` points around `centre`, centred on it exactly."""
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-0.02, 0.02, size=(count, 3))
    offsets -= offsets.mean(axis=0)
    return (np.asarray(centre) + offsets).astype(np.float32)


def raw_grasps_of(points: np.ndarray) -> RawGrasps:
    """The answer of the fake to `points`."""
    count = len(points) // 20
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, :3, 3] = points.astype(np.float64).mean(axis=0)
    poses[:, 2, 3] += 0.001 * np.arange(count)
    # Scores from 0.05 to 0.95, not in order.
    scores = 0.05 + 0.9 * ((np.arange(count) * 7) % max(count, 1)) / max(count, 1)
    return RawGrasps(poses=poses, scores=scores)


class FakeBackend:
    model_name = "graspgenx"
    planner = "diffusion"

    def __init__(self, openings=None, warm_inference_s: float = 0.25):
        self.openings = dict(OPENINGS if openings is None else openings)
        self.warm_inference_s = warm_inference_s
        self.answer = raw_grasps_of
        """The answer to the points of a call; a test can replace it."""
        self.error: BaseException | None = None
        """When set, each call raises it."""
        self.hold: threading.Event | None = None
        """When set, each call waits inside until the event is set."""
        self.entered = threading.Semaphore(0)
        """Released once by each call when it is inside."""
        self.calls = 0
        self.inside = 0
        self.most_inside = 0
        self._lock = threading.Lock()

    def infer(self, gripper: str, points: np.ndarray) -> RawGrasps:
        with self._lock:
            self.calls += 1
            self.inside += 1
            self.most_inside = max(self.most_inside, self.inside)
        try:
            self.entered.release()
            if self.hold is not None:
                self.hold.wait()
            if self.error is not None:
                raise self.error
            return self.answer(points)
        finally:
            with self._lock:
                self.inside -= 1

    def release(self) -> None:
        """Frees each call that waits inside."""
        if self.hold is not None:
            self.hold.set()
