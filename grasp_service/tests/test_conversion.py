"""GraspGenX poses to ranked grasps in Peppy's grasp frame."""

import math

import numpy as np
import pytest

from grasp_service.conversion import (
    ModelOutputError,
    RankedGrasp,
    quaternion_of,
    ranked_grasps,
)

# `base_to_grasp` of the openarm_v2 profile.
BASE_TO_GRASP = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, -0.0014],
        [0.0, 0.0, 1.0, 0.16],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
WIDTH_M = 0.132


def rotation_about(axis: int, angle: float) -> np.ndarray:
    """A turn of `angle` about the x (0), y (1) or z (2) axis."""
    c, s = math.cos(angle), math.sin(angle)
    j, k = (axis + 1) % 3, (axis + 2) % 3
    r = np.eye(3)
    r[j, j], r[j, k], r[k, j], r[k, k] = c, -s, s, c
    return r


def rotation_of(q) -> np.ndarray:
    """The 3x3 rotation of a unit quaternion `[x, y, z, w]`."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose(rotation=None, position=(0.0, 0.0, 0.0)) -> np.ndarray:
    p = np.eye(4)
    if rotation is not None:
        p[:3, :3] = rotation
    p[:3, 3] = position
    return p


def random_rotations(count: int, seed: int = 4) -> np.ndarray:
    """`count` rotations from the QR decomposition of random matrices."""
    rng = np.random.default_rng(seed)
    rotations = []
    for _ in range(count):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        rotations.append(q)
    return np.array(rotations)


def rank(poses, scores, top_k=50) -> list[RankedGrasp]:
    return ranked_grasps(
        np.asarray(poses),
        np.asarray(scores),
        base_to_grasp=BASE_TO_GRASP,
        width_m=WIDTH_M,
        top_k=top_k,
    )


def test_the_grasp_frame_approaches_along_the_z_of_the_pose_and_closes_along_its_x():
    model_pose = pose(rotation_about(1, math.pi), (0.3, 0.1, 0.6))  # pointing down
    [grasp] = rank([model_pose], [0.9])
    turn = rotation_of(grasp.orientation)
    np.testing.assert_allclose(turn @ (0, 0, 1), model_pose[:3, 2], atol=1e-9)
    np.testing.assert_allclose(turn @ (0, 1, 0), model_pose[:3, 0], atol=1e-9)
    # The grasp point stands 16 cm along the approach from the gripper base.
    np.testing.assert_allclose(
        grasp.position, (0.3, 0.1 - 0.0014, 0.6 - 0.16), atol=1e-9
    )


def test_every_quaternion_has_norm_1():
    poses = [pose(r, (0.1 * i, 0.0, 0.2)) for i, r in enumerate(random_rotations(40))]
    for grasp in rank(poses, np.linspace(0.1, 0.9, 40)):
        assert math.isclose(np.linalg.norm(grasp.orientation), 1.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    "rotation",
    [
        np.eye(3),
        rotation_about(0, math.pi),
        rotation_about(1, math.pi),
        rotation_about(2, math.pi),
        rotation_about(0, 2.0),
        rotation_about(2, -2.5),
        *random_rotations(20),
    ],
)
def test_a_quaternion_gives_back_its_rotation(rotation):
    q = quaternion_of(rotation)
    np.testing.assert_allclose(rotation_of(q), rotation, atol=1e-12)


def test_a_rotation_that_is_not_exactly_orthonormal_still_gives_a_unit_quaternion():
    for rotation in [*random_rotations(10), rotation_about(1, math.pi)]:
        rough = rotation * 1.001 + 1e-4  # as float32 output of a model can be
        q = quaternion_of(rough)
        assert math.isclose(np.linalg.norm(q), 1.0, abs_tol=1e-12)
        np.testing.assert_allclose(rotation_of(q), rotation, atol=1e-3)


def test_grasps_are_ranked_by_score_best_first():
    scores = [0.2, 0.9, 0.5, 0.7]
    poses = [pose(position=(float(i), 0.0, 0.0)) for i in range(4)]
    grasps = rank(poses, scores)
    assert [g.score for g in grasps] == [0.9, 0.7, 0.5, 0.2]
    # Each grasp keeps the pose of its own score.
    assert [round(g.position[0]) for g in grasps] == [1, 3, 2, 0]


def test_equal_scores_keep_the_order_of_the_model():
    poses = [pose(position=(float(i), 0.0, 0.0)) for i in range(5)]
    grasps = rank(poses, [0.5, 0.8, 0.5, 0.8, 0.5])
    assert [round(g.position[0]) for g in grasps] == [1, 3, 0, 2, 4]


def test_top_k_is_respected_and_fewer_grasps_stay_fewer():
    poses = [pose(position=(float(i), 0.0, 0.0)) for i in range(10)]
    scores = np.linspace(0.0, 0.9, 10)
    assert len(rank(poses, scores, top_k=3)) == 3
    assert [g.score for g in rank(poses, scores, top_k=3)] == list(scores[::-1][:3])
    assert len(rank(poses, scores, top_k=10)) == 10
    assert len(rank(poses, scores, top_k=200)) == 10


def test_no_grasp_gives_an_empty_list():
    assert rank(np.zeros((0, 4, 4)), np.zeros((0,))) == []


def test_every_grasp_carries_the_opening_of_the_gripper_as_width():
    poses = [pose(r) for r in random_rotations(5)]
    assert {g.width_m for g in rank(poses, np.full(5, 0.5))} == {WIDTH_M}


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_model_output_that_is_not_finite_is_refused(value):
    poses = np.array([pose() for _ in range(3)])
    scores = np.array([0.1, 0.2, 0.3])
    bad_poses = poses.copy()
    bad_poses[1, 0, 3] = value
    with pytest.raises(ModelOutputError, match="NaN or an infinite value in 1 "):
        rank(bad_poses, scores)
    bad_scores = scores.copy()
    bad_scores[2] = value
    with pytest.raises(ModelOutputError, match="NaN or an infinite value in 1 "):
        rank(poses, bad_scores)


@pytest.mark.parametrize(
    "poses, scores, words",
    [
        (np.zeros((3, 3, 4)), np.zeros(3), r"poses of shape \(3, 3, 4\)"),
        (np.zeros((4, 4)), np.zeros(1), r"poses of shape \(4, 4\)"),
        (np.zeros((3, 4, 4)), np.zeros(2), r"scores of shape \(2,\) for 3 poses"),
        (np.zeros((3, 4, 4)), np.zeros((3, 1)), r"scores of shape \(3, 1\)"),
        (np.zeros((0,)), np.zeros((0,)), r"poses of shape \(0,\)"),
    ],
)
def test_model_output_of_a_wrong_shape_is_refused(poses, scores, words):
    with pytest.raises(ModelOutputError, match=words):
        rank(poses, scores)
