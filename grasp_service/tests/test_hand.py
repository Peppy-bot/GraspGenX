"""The hand that `load_hand` builds from the files of a gripper asset. No GPU,
no torch."""

import numpy as np
import pytest

from grasp_service.hand import OPENINGS, HandError, load_hand
from grasp_service.tests.made_gripper import (
    FINGER_M,
    OPEN_WIDTH_M,
    PALM_M,
    TIPS_M,
    URDF,
    write_gripper,
)


def test_the_jaw_widths_go_from_closed_to_open(tmp_path):
    hand = load_hand(write_gripper(tmp_path))
    np.testing.assert_allclose(
        hand.jaw_widths, np.linspace(0.0, OPEN_WIDTH_M, OPENINGS), atol=1e-6
    )
    assert hand.tips_m == pytest.approx(TIPS_M)
    assert hand.pad_half_width_m == pytest.approx(FINGER_M[1] / 2)


def test_each_opening_adds_the_two_fingers_at_that_opening(tmp_path):
    hand = load_hand(write_gripper(tmp_path))
    for opening, width in enumerate(hand.jaw_widths):
        added = hand.points[hand.first_opening == opening]
        fingers = added[added[:, 2] > PALM_M[2] + 1e-6]
        reach = np.abs(fingers[:, 0])
        assert reach.min() == pytest.approx(width / 2, abs=1e-6)
        assert reach.max() == pytest.approx(width / 2 + FINGER_M[0], abs=1e-6)
        assert (fingers[:, 0] > 0).any() and (fingers[:, 0] < 0).any()


def test_the_points_cover_the_palm_and_are_the_same_at_each_load(tmp_path):
    hand = load_hand(write_gripper(tmp_path))
    palm = hand.points[hand.points[:, 2] < PALM_M[2] - 1e-6]
    np.testing.assert_allclose(palm.min(axis=0), (-0.05, -0.03, 0.0), atol=1e-6)
    np.testing.assert_allclose(palm.max(axis=0), (0.05, 0.03, 0.1), atol=0.006)
    assert set(hand.first_opening[hand.points[:, 2] < PALM_M[2] - 1e-6]) == {0}
    np.testing.assert_array_equal(hand.points, load_hand(tmp_path).points)


def test_base_rotation_turns_the_hand_into_the_base_of_the_model(tmp_path):
    upside_down = np.diag([1.0, -1.0, -1.0, 1.0]).tolist()
    hand = load_hand(write_gripper(tmp_path, base_rotation=upside_down))
    assert hand.points[:, 2].min() == pytest.approx(-TIPS_M, abs=1e-6)


@pytest.mark.parametrize(
    "urdf, config, problem",
    [
        (
            URDF.replace('<mesh filename="palm.stl"/>', '<box size="1 1 1"/>'),
            {},
            "mesh",
        ),
        (URDF.replace('type="prismatic"', 'type="planar"'), {}, "kind planar"),
        (URDF.replace('type="prismatic"', 'type="fixed"'), {}, "no mesh on a jaw"),
        (URDF.replace('mimic joint="right_jaw"', 'mimic joint="x"'), {}, "left_jaw"),
    ],
)
def test_a_gripper_that_gives_no_hand_is_refused(tmp_path, urdf, config, problem):
    with pytest.raises(HandError, match=problem):
        load_hand(write_gripper(tmp_path, urdf, **config))
