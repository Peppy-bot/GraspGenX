"""The object points of a request: base64 text to an (N, 3) float32 array.

The text is the base64 of N x 3 float32 values, little-endian, in metres.
A refusal says what is wrong with counts only. It never holds a value of
the points or a part of the text, so it can go into an answer or a log.
"""

from __future__ import annotations

import base64
import binascii

import numpy as np

# Three float32 values for each point.
BYTES_PER_POINT = 12
# The model takes no smaller cloud: `MIN_OBJECT_POINT_COUNT` of
# `graspgenx/_constants.py`. This module does not import `graspgenx`.
MIN_POINTS = 100


class PointsError(ValueError):
    """The object points of a request cannot be used. The message holds
    counts only."""


def decode_object_points(text: str, *, max_points: int) -> np.ndarray:
    """The points that `text` holds, as an (N, 3) float32 array in C order
    that owns its memory.

    Raises `PointsError` for text that is not base64, a byte count that is
    not a multiple of 12, fewer than `MIN_POINTS` points, more than
    `max_points` points, or a value that is NaN or infinite.
    """
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise PointsError("object_points is not valid base64") from None
    if len(raw) % BYTES_PER_POINT != 0:
        raise PointsError(
            f"object_points holds {len(raw)} bytes, which is not a multiple of "
            f"{BYTES_PER_POINT} (3 float32 values for each point)"
        )
    count = len(raw) // BYTES_PER_POINT
    if count < MIN_POINTS:
        raise PointsError(
            f"object_points holds {count} points, fewer than the minimum of "
            f"{MIN_POINTS}"
        )
    if count > max_points:
        raise PointsError(
            f"object_points holds {count} points, more than the maximum of "
            f"{max_points}"
        )
    # `frombuffer` gives a read-only view of `raw`. `astype` makes the copy
    # that the array owns, in the byte order of the host.
    points = np.frombuffer(raw, dtype="<f4").reshape(count, 3).astype(np.float32)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        raise PointsError(
            f"object_points holds a NaN or an infinite value in "
            f"{count - int(finite.sum())} of its {count} points"
        )
    return points
