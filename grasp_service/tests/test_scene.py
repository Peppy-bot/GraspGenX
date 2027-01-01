"""The scene test on made scenes, on the CPU. It needs torch, not graspgenx."""

import dataclasses

import numpy as np
import pytest
from scipy.spatial import cKDTree

torch = pytest.importorskip("torch")

from grasp_service.hand import PAD_LENGTH_M, Hand, load_hand  # noqa: E402
from grasp_service.scene import (  # noqa: E402
    BACK_STEP_M,
    BACK_STEPS,
    HAND_GAP_M,
    JAW_MARGIN_M,
    LEAST_ITEM_POINTS,
    TIP_GAP_M,
    WAY_IN_M,
    CheckedPoses,
    SceneTest,
)
from grasp_service.tests.made_gripper import TIPS_M, write_gripper  # noqa: E402

CPU = torch.device("cpu")
ITEM_SIZE = (0.03, 0.03, 0.06)


@pytest.fixture(scope="module")
def hand(tmp_path_factory) -> Hand:
    return load_hand(write_gripper(tmp_path_factory.mktemp("made")))


def box(size, centre, spacing=0.005) -> np.ndarray:
    """Points on a grid through a box."""
    sides = [
        np.linspace(c - s / 2, c + s / 2, max(int(round(s / spacing)) + 1, 2))
        for s, c in zip(size, centre)
    ]
    return np.stack(np.meshgrid(*sides), axis=-1).reshape(-1, 3)


def table(half_size=0.2) -> np.ndarray:
    return box((2 * half_size, 2 * half_size, 0.0), (0.0, 0.0, 0.0))


ITEM = box(ITEM_SIZE, (0.0, 0.0, ITEM_SIZE[2] / 2 + 0.002))


def from_above(tips_z: float, x: float = 0.0) -> np.ndarray:
    """The (1, 4, 4) pose of a hand that comes straight down and closes along
    x, its tips at the height `tips_z`."""
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = (x, 0.0, tips_z + TIPS_M)
    return pose[None]


def checked(hand, scene, poses) -> CheckedPoses:
    return SceneTest(ITEM, scene, hand, CPU).check(poses)


def test_the_item_is_taken_out_of_the_scene(hand):
    assert SceneTest(ITEM, ITEM, hand, CPU).item_points == len(ITEM)
    found = checked(hand, ITEM, from_above(0.02))
    assert found.free.all() and not found.moved_back.any()


def test_scene_points_within_1_cm_of_the_item_are_the_item(hand):
    top = np.array([[0.0, 0.0, ITEM[:, 2].max()]])
    near, far = top + (0.0, 0.0, 0.009), top + (0.0, 0.0, 0.011)
    assert SceneTest(ITEM, near, hand, CPU).item_points == 1
    assert SceneTest(ITEM, far, hand, CPU).item_points == 0


def test_a_hand_over_the_table_stays_where_it_is(hand):
    pose = from_above(0.02)
    found = checked(hand, table(), pose)
    assert found.free.all() and not found.moved_back.any()
    np.testing.assert_array_equal(found.poses, pose)


def test_a_hand_through_the_table_moves_back_to_the_first_free_step(hand):
    found = checked(hand, table(), from_above(-0.0105))
    assert found.free.all() and found.moved_back.all()
    np.testing.assert_allclose(found.poses, from_above(0.0045), atol=1e-12)


def test_a_hand_too_deep_under_the_table_is_dropped(hand):
    found = checked(hand, table(), from_above(-0.0305))
    assert not found.free.any() and not found.moved_back.any()


def test_a_pose_moves_back_only_while_it_holds_the_item(hand):
    flat = ITEM[ITEM[:, 2] < 0.004]
    low = SceneTest(flat, table(), hand, CPU).check(from_above(-0.0105))
    assert not low.free.any()


@pytest.mark.parametrize(
    "gap_m, free", [(TIP_GAP_M + 0.0005, True), (TIP_GAP_M - 0.0005, False)]
)
def test_the_finger_ends_may_come_to_4_mm_of_what_lies_ahead(hand, gap_m, free):
    found = checked(hand, table(), from_above(gap_m))
    assert (found.free & ~found.moved_back).all() == free


@pytest.mark.parametrize(
    "gap_m, free", [(HAND_GAP_M + 0.0005, True), (HAND_GAP_M - 0.0005, False)]
)
def test_the_side_of_the_hand_stays_1_cm_from_a_neighbour(hand, gap_m, free):
    side = hand.points[:, 1].max()
    wall = box((0.2, 0.0, 0.3), (0.0, -side - gap_m, 0.15))
    assert checked(hand, wall, from_above(0.02)).free.all() == free


def test_a_tall_neighbour_drops_the_pose_and_the_same_pose_stays_without_it(hand):
    neighbour = box((0.02, 0.1, 0.2), (0.06, 0.0, 0.1))
    beside = np.concatenate([table(), neighbour])
    away = np.concatenate([table(), neighbour + (0.15, 0.0, 0.0)])
    assert not checked(hand, beside, from_above(0.02)).free.any()
    assert checked(hand, away, from_above(0.02)).free.all()


def test_the_jaws_open_no_wider_than_the_item_asks_for(hand):
    """A wall that the open hand hits and the hand at the width of the item
    does not."""
    wall = box((0.0, 0.1, 0.05), (0.0675, 0.0, 0.025))
    wide = box((0.08, *ITEM_SIZE[1:]), (0.0, 0.0, ITEM_SIZE[2] / 2 + 0.002))
    pose = from_above(0.02)
    assert SceneTest(ITEM, wall, hand, CPU).check(pose).free.all()
    assert not SceneTest(wide, wall, hand, CPU).check(pose).free.any()


@pytest.mark.parametrize("over_m, free", [(0.035, False), (0.12, True)])
def test_the_way_in_of_the_hand_is_tested(hand, over_m, free):
    """A board over the hand, free of the hand at the pose."""
    board = box((0.1, 0.1, 0.0), (0.0, 0.0, 0.02 + TIPS_M + over_m))
    assert checked(hand, board, from_above(0.02)).free.all() == free


def test_jaw_widths_that_do_not_rise_give_the_first_opening_that_is_wide_enough(hand):
    widths = np.array([0.0, 0.06, 0.03, 0.10, 0.11, 0.09])
    test = SceneTest(ITEM, table(), dataclasses.replace(hand, jaw_widths=widths), CPU)
    wanted = torch.tensor([0.0, 0.02, 0.07, 0.105, 0.20], dtype=torch.float64)
    assert test._opening(wanted).tolist() == [0, 1, 3, 4, 4]


def test_a_far_scene_point_changes_nothing(hand):
    far = np.concatenate([table(), [[1e6, -1e6, 1e6]]])
    for tips_z in (0.02, -0.0105, -0.0305):
        near, with_far = (
            checked(hand, scene, from_above(tips_z)) for scene in (table(), far)
        )
        np.testing.assert_array_equal(near.free, with_far.free)
        np.testing.assert_array_equal(near.poses, with_far.poses)


def test_no_pose_gives_no_pose(hand):
    found = checked(hand, table(), np.zeros((0, 4, 4)))
    assert found.poses.shape == (0, 4, 4) and len(found.free) == 0


class SlowSceneTest:
    """The rules of the scene test one pose at a time, each distance from a
    KD-tree in float64."""

    def __init__(self, item, scene, hand):
        distance, _ = cKDTree(item).query(scene)
        self.item, self.hand = item, hand
        self.obstacles = cKDTree(scene[distance >= 0.01])
        self.points = hand.points.astype(np.float64)
        shorter = hand.tips_m - (HAND_GAP_M - TIP_GAP_M)
        self.points[:, 2] = np.minimum(self.points[:, 2], shorter)

    def is_free(self, pose, least_item_points) -> bool:
        closing, across, depth = ((self.item - pose[:3, 3]) @ pose[:3, :3]).T
        between = (
            (np.abs(across) <= self.hand.pad_half_width_m)
            & (depth >= self.hand.tips_m - PAD_LENGTH_M)
            & (depth <= self.hand.tips_m)
        )
        if between.sum() < least_item_points:
            return False
        width = 2 * np.abs(closing[between]).max(initial=0.0) + 2 * JAW_MARGIN_M
        enough = np.flatnonzero(self.hand.jaw_widths >= width)
        opening = enough[0] if len(enough) else np.argmax(self.hand.jaw_widths)
        shape = self.points[self.hand.first_opening <= opening]
        for back_m in (0.0, *WAY_IN_M):
            place = pose[:3, 3] - back_m * pose[:3, 2]
            distance, _ = self.obstacles.query(
                shape @ pose[:3, :3].T + place, distance_upper_bound=HAND_GAP_M
            )
            if np.isfinite(distance).any():
                return False
        return True

    def steps_back(self, pose) -> int | None:
        """How many steps back the pose is free; None when it is dropped."""
        for step in range(BACK_STEPS + 1):
            place = pose.copy()
            place[:3, 3] -= step * BACK_STEP_M * pose[:3, 2]
            if self.is_free(place, LEAST_ITEM_POINTS if step else 0):
                return step
        return None


def poses_around_the_item(count: int) -> np.ndarray:
    """Poses whose tips are near the item, most of them from above."""
    rng = np.random.default_rng(3)
    poses = np.tile(np.eye(4), (count, 1, 1))
    approach = rng.normal((0.0, 0.0, -1.5), 0.6, size=(count, 3))
    approach /= np.linalg.norm(approach, axis=1, keepdims=True)
    closing = np.cross(approach, rng.normal(size=(count, 3)))
    closing /= np.linalg.norm(closing, axis=1, keepdims=True)
    poses[:, :3, 0], poses[:, :3, 2] = closing, approach
    poses[:, :3, 1] = np.cross(approach, closing)
    tips = rng.uniform((-0.02, -0.02, -0.02), (0.02, 0.02, 0.06), size=(count, 3))
    poses[:, :3, 3] = tips - TIPS_M * approach
    return poses


def test_the_fast_test_decides_as_the_slow_one(hand):
    scene = np.concatenate(
        [
            ITEM,
            table(),
            box((0.03, 0.03, 0.05), (0.09, 0.02, 0.025)),
            box((0.05, 0.05, 0.09), (-0.05, 0.11, 0.045)),
        ]
    )
    poses = poses_around_the_item(400)
    slow = SlowSceneTest(ITEM, scene, hand)
    steps = [slow.steps_back(pose) for pose in poses]
    found = checked(hand, scene, poses)
    assert found.free.tolist() == [step is not None for step in steps]
    assert found.moved_back.tolist() == [bool(step) for step in steps]
    back = BACK_STEP_M * np.array([step or 0 for step in steps])
    expected = poses[:, :3, 3] - back[:, None] * poses[:, :3, 2]
    np.testing.assert_allclose(found.poses[:, :3, 3], expected, atol=1e-12)
    # The scene is one where each of the three outcomes is common.
    assert min(steps.count(0), steps.count(None), found.moved_back.sum()) >= 20
