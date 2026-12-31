"""The heights of the box candidates. No GPU, no torch."""

import numpy as np
import pytest

from grasp_service.graspgenx_backend import box_candidate_heights_cm


def item(height_m: float, lowest_m: float = 0.0, count: int = 2000) -> np.ndarray:
    """`count` points of an item `height_m` high that stands at `lowest_m`."""
    rng = np.random.default_rng(1)
    points = rng.uniform((0.4, -0.03, 0.0), (0.46, 0.03, 1.0), size=(count, 3))
    points[:, 2] = lowest_m + height_m * np.linspace(0.0, 1.0, count)
    return points.astype(np.float32)


def test_a_tall_item_gets_all_the_heights_under_its_top():
    assert box_candidate_heights_cm(item(0.20)) == (
        -8.0,
        -6.0,
        -4.0,
        -3.0,
        -2.0,
        -1.5,
        -1.0,
        -0.5,
    )


def test_no_height_is_more_than_1_mm_under_the_lowest_point_of_a_flat_item():
    heights = box_candidate_heights_cm(item(0.012))
    assert heights[0] == pytest.approx(-1.28, abs=0.03)
    assert heights[1:] == (-1.0, -0.5)


def test_the_heights_do_not_change_with_the_height_of_what_the_item_stands_on():
    assert box_candidate_heights_cm(item(0.03, lowest_m=0.33)) == pytest.approx(
        box_candidate_heights_cm(item(0.03, lowest_m=-0.2)), abs=0.011
    )


def test_a_few_high_points_do_not_move_the_top():
    points = item(0.03)
    points[:10, 2] = 0.50
    assert box_candidate_heights_cm(points) == box_candidate_heights_cm(item(0.03))


def test_an_item_with_no_height_gets_one_height_near_its_top():
    assert box_candidate_heights_cm(item(0.0)) == (-0.1,)
