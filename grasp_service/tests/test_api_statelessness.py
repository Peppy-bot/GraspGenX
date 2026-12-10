"""Requests that are in flight together do not share state."""

import asyncio
import threading

import numpy as np
import pytest

from grasp_service.conversion import ranked_grasps
from grasp_service.tests.conftest import PROFILES, entered
from grasp_service.tests.fake_backend import OPENINGS, cloud, encoded, raw_grasps_of

pytestmark = pytest.mark.anyio


async def test_concurrent_requests_each_get_the_answer_of_their_own_input(
    serve, backend
):
    requests = [
        (cloud(400, (0.3, 0.1, 0.4), seed=1), "openarm_v2", 5),
        (cloud(600, (-0.5, 0.2, 0.9), seed=2), "second", 50),
        (cloud(200, (0.0, -1.0, 0.1), seed=3), "openarm_v2", 200),
        (cloud(1000, (2.0, 2.0, 2.0), seed=4), "second", 7),
        (cloud(800, (0.1, 0.1, 0.1), seed=5), "openarm_v2", 33),
    ]
    backend.hold = threading.Event()
    async with serve(max_queue=len(requests)) as client:
        sent = [
            asyncio.create_task(
                client.post(
                    "/v1/grasps",
                    json={
                        "object_points": encoded(points),
                        "gripper": gripper,
                        "top_k": top_k,
                    },
                )
            )
            for points, gripper, top_k in requests
        ]
        await entered(backend)  # all are in flight while the first one runs
        backend.hold.set()
        answers = await asyncio.gather(*sent)

    for (points, gripper, top_k), answer in zip(requests, answers):
        assert answer.status_code == 200
        raw = raw_grasps_of(points)
        expected = ranked_grasps(
            raw.poses,
            raw.scores,
            base_to_grasp=PROFILES[gripper].base_to_grasp,
            width_m=OPENINGS[gripper],
            top_k=top_k,
        )
        grasps = answer.json()["grasps"]
        assert answer.json()["gripper"] == gripper
        assert len(grasps) == len(expected) == min(top_k, len(points) // 20)
        for grasp, want in zip(grasps, expected):
            np.testing.assert_allclose(grasp["position"], want.position, atol=1e-9)
            np.testing.assert_allclose(
                grasp["orientation"], want.orientation, atol=1e-9
            )
            assert (grasp["width_m"], grasp["score"]) == (want.width_m, want.score)
    assert backend.calls == len(requests)
