"""GraspGenX grasp poses to ranked grasps in Peppy's grasp frame.

GraspGenX gives the pose of the gripper base: +Z along the approach and +X
along the axis that the jaws close on. Peppy's grasp frame has its origin at
the grasp point (the tcp), +Z along the approach and +Y along the closing
axis. A fixed transform of the gripper profile, `base_to_grasp`, takes the
first to the second: `grasp = pose @ base_to_grasp`.

Each refusal message holds shapes or counts only, never a value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ModelOutputError(ValueError):
    """The output of the model cannot be converted. The message holds shapes
    and counts only."""


@dataclass(frozen=True)
class RankedGrasp:
    """One grasp of an answer, in the frame of the input points."""

    position: tuple[float, float, float]
    """The grasp point in metres."""
    orientation: tuple[float, float, float, float]
    """Unit quaternion `[x, y, z, w]` of the grasp frame."""
    width_m: float
    score: float


def check_model_output(poses: np.ndarray, scores: np.ndarray) -> None:
    """Raises `ModelOutputError` unless `poses` is (K, 4, 4), `scores` is
    (K,) with the same K, and every value is finite."""
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ModelOutputError(
            f"the model gave poses of shape {poses.shape}, not (K, 4, 4)"
        )
    if scores.shape != (poses.shape[0],):
        raise ModelOutputError(
            f"the model gave scores of shape {scores.shape} for "
            f"{poses.shape[0]} poses"
        )
    bad = int((~np.isfinite(poses)).any(axis=(1, 2)).sum())
    bad += int((~np.isfinite(scores)).sum())
    if bad:
        raise ModelOutputError(
            f"the model gave a NaN or an infinite value in {bad} places"
        )


def quaternion_of(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """The unit quaternion `[x, y, z, w]` of a 3x3 rotation.

    It is computed from the trace when the trace is above 0, else from the
    largest diagonal entry, then divided by its norm, so a rotation that is
    not exactly orthonormal still gives a unit quaternion.
    """
    m = np.asarray(rotation, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        root = np.sqrt(trace + 1.0)
        s = 0.5 / root
        q = np.array(
            [
                (m[2, 1] - m[1, 2]) * s,
                (m[0, 2] - m[2, 0]) * s,
                (m[1, 0] - m[0, 1]) * s,
                root * 0.5,
            ]
        )
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        root = np.sqrt(m[i, i] - m[j, j] - m[k, k] + 1.0)
        s = 0.5 / root
        q = np.zeros(4)
        q[i] = root * 0.5
        q[j] = (m[j, i] + m[i, j]) * s
        q[k] = (m[k, i] + m[i, k]) * s
        q[3] = (m[k, j] - m[j, k]) * s
    q /= np.linalg.norm(q)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def ranked_grasps(
    poses: np.ndarray,
    scores: np.ndarray,
    *,
    base_to_grasp: np.ndarray,
    width_m: float,
    top_k: int,
) -> list[RankedGrasp]:
    """The `top_k` grasps of best score, best first, in Peppy's grasp frame.

    Grasps of equal score keep the order of the model. Fewer than `top_k`
    poses give fewer grasps; no pose gives an empty list. Raises
    `ModelOutputError` for an output of a wrong shape or with a value that
    is not finite.
    """
    poses = np.asarray(poses, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    check_model_output(poses, scores)
    best = np.argsort(-scores, kind="stable")[:top_k]
    grasps = poses[best] @ base_to_grasp
    return [
        RankedGrasp(
            position=(float(g[0, 3]), float(g[1, 3]), float(g[2, 3])),
            orientation=quaternion_of(g[:3, :3]),
            width_m=float(width_m),
            score=float(score),
        )
        for g, score in zip(grasps, scores[best])
    ]
