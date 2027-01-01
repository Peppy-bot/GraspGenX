"""POST /v1/grasps on the happy path."""

import math

import numpy as np
import pytest

from grasp_service.backend import RawGrasps
from grasp_service.tests.fake_backend import cloud, encoded

pytestmark = pytest.mark.anyio


def body(points, gripper="openarm_v2", **extra):
    return {"object_points": encoded(points), "gripper": gripper, **extra}


async def test_a_request_returns_ranked_grasps_with_unit_quaternions_widths_and_scores(
    serve,
):
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(cloud(400)))
    assert answer.status_code == 200
    grasps = answer.json()["grasps"]
    assert len(grasps) == 20
    scores = [g["score"] for g in grasps]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    for grasp in grasps:
        assert len(grasp["position"]) == 3 and len(grasp["orientation"]) == 4
        assert math.isclose(math.hypot(*grasp["orientation"]), 1.0, abs_tol=1e-12)
        assert grasp["width_m"] == 0.132


@pytest.mark.parametrize("centre", [(0.3, 0.1, 0.4), (1.0, -2.0, 0.5)])
async def test_positions_are_in_the_frame_of_the_input_points(serve, centre):
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(cloud(400, centre)))
    positions = np.array([g["position"] for g in answer.json()["grasps"]])
    # The fake puts each base at the centroid, raised by 1 mm for each place.
    # The tcp of openarm_v2 stands at (0, -0.0014, 0.16) in the base frame.
    np.testing.assert_allclose(positions[:, 0], centre[0], atol=1e-6)
    np.testing.assert_allclose(positions[:, 1], centre[1] - 0.0014, atol=1e-6)
    raised = np.sort(positions[:, 2]) - (centre[2] + 0.16)
    np.testing.assert_allclose(raised, 0.001 * np.arange(20), atol=1e-6)


async def test_top_k_defaults_to_50(serve):
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(cloud(2000)))
    assert len(answer.json()["grasps"]) == 50


async def test_top_k_cuts_the_list_and_a_larger_top_k_returns_what_the_model_gave(
    serve,
):
    async with serve() as client:
        every = await client.post("/v1/grasps", json=body(cloud(400), top_k=200))
        best = await client.post("/v1/grasps", json=body(cloud(400), top_k=5))
    assert len(every.json()["grasps"]) == 20
    assert best.json()["grasps"] == every.json()["grasps"][:5]


async def test_no_grasp_is_a_200_with_an_empty_list(serve, backend):
    backend.answer = lambda points: RawGrasps(np.zeros((0, 4, 4)), np.zeros(0))
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(cloud(400)))
    assert answer.status_code == 200
    assert answer.json()["grasps"] == []


async def test_the_answer_names_the_model_the_gripper_and_the_times(serve):
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(cloud(400), "second"))
    reply = answer.json()
    assert (reply["model"], reply["gripper"]) == ("graspgenx", "second")
    assert {g["width_m"] for g in reply["grasps"]} == {0.08}
    timing = reply["timing_ms"]
    assert set(timing) == {"queued", "inference"}
    assert timing["queued"] >= 0 and timing["inference"] >= 0


async def test_a_request_with_scene_points_gets_the_counts_of_the_scene_test(serve):
    scene = encoded(cloud(700, seed=2))
    async with serve() as client:
        answer = await client.post(
            "/v1/grasps", json=body(cloud(400), scene_points=scene)
        )
    assert answer.status_code == 200
    assert answer.json()["scene"] == {
        "scene_points": 700,
        "item_points": 0,
        "passes": 1,
        "poses_tested": 20,
        "poses_moved_back": 0,
        "poses_free": 20,
    }


@pytest.mark.parametrize("extra", [{}, {"scene_points": None}])
async def test_an_answer_with_no_scene_points_has_no_scene_counts(serve, extra):
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(cloud(400), **extra))
    assert set(answer.json()) == {"model", "gripper", "grasps", "timing_ms"}
