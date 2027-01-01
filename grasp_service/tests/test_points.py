"""The decoder of the object points: what it takes, what it gives back, and
each refusal with its message."""

import base64

import numpy as np
import pytest

from grasp_service.points import MIN_POINTS, PointsError, decode_points

MAX_POINTS = 500
# A value that float32 holds exactly, so its text would show in a message
# that repeats the points.
MARK = 7.125


def encoded(points) -> str:
    """`points` as a request carries them."""
    return base64.b64encode(np.asarray(points, dtype="<f4").tobytes()).decode("ascii")


def cloud(count: int) -> np.ndarray:
    """`count` different points, each value exact in float32."""
    return np.arange(count * 3, dtype=np.float32).reshape(count, 3) / 1024


def marked_cloud(count: int) -> np.ndarray:
    return np.full((count, 3), MARK, dtype=np.float32)


def test_points_decode_to_an_n_by_3_float32_array():
    sent = cloud(150)
    points = decode_points("object_points", encoded(sent), max_points=MAX_POINTS)
    assert points.dtype == np.float32 and points.shape == (150, 3)
    np.testing.assert_array_equal(points, sent)


def test_the_decoded_array_owns_its_memory_and_is_writable():
    points = decode_points("object_points", encoded(cloud(150)), max_points=MAX_POINTS)
    assert points.flags.owndata and points.flags.writeable
    assert points.flags.c_contiguous and points.dtype.isnative


def test_exactly_the_minimum_and_exactly_the_maximum_of_points_pass():
    fewest = decode_points(
        "object_points", encoded(cloud(MIN_POINTS)), max_points=MAX_POINTS
    )
    most = decode_points(
        "object_points", encoded(cloud(MAX_POINTS)), max_points=MAX_POINTS
    )
    assert len(fewest) == MIN_POINTS and len(most) == MAX_POINTS


@pytest.mark.parametrize(
    "text",
    [
        "not base64!!",
        "abc",  # the padding is missing
        "café",  # not ASCII
        encoded(cloud(150))[:40] + "\n" + encoded(cloud(150))[40:],
    ],
)
def test_bad_base64_is_refused(text):
    with pytest.raises(PointsError, match="^object_points is not valid base64$"):
        decode_points("object_points", text, max_points=MAX_POINTS)


def test_a_byte_count_that_is_not_a_multiple_of_12_is_refused():
    text = base64.b64encode(bytes(150 * 12 + 4)).decode("ascii")
    with pytest.raises(PointsError, match="1804 bytes, which is not a multiple of 12"):
        decode_points("object_points", text, max_points=MAX_POINTS)


@pytest.mark.parametrize("count", [0, 1, MIN_POINTS - 1])
def test_fewer_points_than_the_minimum_are_refused(count):
    words = f"holds {count} points, fewer than the minimum of {MIN_POINTS}$"
    with pytest.raises(PointsError, match=words):
        decode_points("object_points", encoded(cloud(count)), max_points=MAX_POINTS)


def test_more_points_than_the_maximum_are_refused():
    words = f"holds {MAX_POINTS + 1} points, more than the maximum of {MAX_POINTS}$"
    with pytest.raises(PointsError, match=words):
        decode_points(
            "object_points", encoded(cloud(MAX_POINTS + 1)), max_points=MAX_POINTS
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_nan_or_an_infinite_value_is_refused(value):
    points = cloud(150)
    points[3, 1] = value
    points[70, 2] = value
    words = "a NaN or an infinite value in 2 of its 150 points$"
    with pytest.raises(PointsError, match=words):
        decode_points("object_points", encoded(points), max_points=MAX_POINTS)


def not_finite() -> np.ndarray:
    points = marked_cloud(150)
    points[0, 0] = np.nan
    return points


@pytest.mark.parametrize(
    "text",
    [
        "MARK7.125!!",
        encoded(marked_cloud(150))[:-1],  # one character short
        base64.b64encode(marked_cloud(150).tobytes() + b"\x00").decode("ascii"),
        encoded(marked_cloud(MIN_POINTS - 1)),
        encoded(marked_cloud(MAX_POINTS + 1)),
        encoded(not_finite()),
    ],
)
def test_a_refusal_message_holds_counts_and_no_values(text):
    with pytest.raises(PointsError) as refusal:
        decode_points("object_points", text, max_points=MAX_POINTS)
    message = str(refusal.value)
    assert str(MARK) not in message and "MARK" not in message
    assert text[:16] not in message
