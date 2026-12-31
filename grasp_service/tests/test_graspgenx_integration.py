"""The service on the real GraspGenX model. It needs a GPU and the
checkpoints, and runs only with GRASPGENX_RUN_SERVE_INTEGRATION=1:

    GRASPGENX_RUN_SERVE_INTEGRATION=1 uv run --extra http --extra dev \\
        pytest grasp_service/tests -m integration

The checkpoints come from `$GRASPGENX_CHECKPOINT_DIR` or `ext/`, as for the
library.
"""

import dataclasses
import math
import os
from pathlib import Path

import numpy as np
import pytest

from grasp_service.app import create_app
from grasp_service.backend import BackendOutOfMemory
from grasp_service.profiles import load_profiles
from grasp_service.tests.conftest import TEST_SETTINGS, client_of
from grasp_service.tests.fake_backend import encoded

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("GRASPGENX_RUN_SERVE_INTEGRATION") != "1",
        reason="needs a GPU: set GRASPGENX_RUN_SERVE_INTEGRATION=1",
    ),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
NUM_GRASPS = 200
WARM_UP_POINTS = 20000


def box_surface(count=3000, size=(0.06, 0.06, 0.10), centre=(0.5, 0.0, 0.05)):
    """`count` points on the faces of a box that stands on the table."""
    rng = np.random.default_rng(1)
    half = np.asarray(size) / 2
    points = rng.uniform(-half, half, size=(count, 3))
    axis = rng.integers(0, 3, size=count)
    side = rng.choice([-1.0, 1.0], size=count)
    points[np.arange(count), axis] = side * half[axis]
    return (points + centre).astype(np.float32)


@pytest.fixture(scope="module")
def backend():
    from grasp_service.graspgenx_backend import GraspGenXBackend
    from graspgenx._setup_dependencies import get_checkpoints_version_dir

    return GraspGenXBackend(
        Path(get_checkpoints_version_dir()),
        REPO_ROOT / "assets",
        ["openarm_v2"],
        num_grasps=NUM_GRASPS,
        warm_up_points=WARM_UP_POINTS,
    )


@pytest.fixture
def app(backend):
    settings = dataclasses.replace(
        TEST_SETTINGS,
        grippers=("openarm_v2",),
        num_grasps=NUM_GRASPS,
        max_points=WARM_UP_POINTS,
        max_body_bytes=1048576,
    )
    app = create_app(backend, load_profiles(["openarm_v2"]), settings)
    yield app
    app.state.gate.close()


@pytest.mark.anyio
async def test_the_service_returns_ranked_grasps_for_openarm_v2_from_the_real_model(
    app, backend
):
    request = {"object_points": encoded(box_surface()), "gripper": "openarm_v2"}
    async with client_of(app) as client:
        health = await client.get("/health")
        few = await client.post("/v1/grasps", json=request | {"top_k": 5})
        many = await client.post("/v1/grasps", json=request | {"top_k": 200})
    assert health.json()["status"] == "ready"
    assert health.json()["grippers"] == ["openarm_v2"]
    assert few.status_code == 200 and many.status_code == 200
    assert len(few.json()["grasps"]) == 5
    grasps = many.json()["grasps"]
    assert 5 < len(grasps) <= NUM_GRASPS
    scores = [g["score"] for g in grasps]
    assert scores == sorted(scores, reverse=True)
    for grasp in grasps:
        assert math.isclose(math.hypot(*grasp["orientation"]), 1.0, abs_tol=1e-9)
        assert grasp["width_m"] == pytest.approx(0.132)
    # The top_k of a request never reaches the model.
    assert backend.model.grasp_generator.num_grasps_per_object == NUM_GRASPS


def test_a_pass_joins_the_poses_of_the_model_and_the_box_candidates(backend):
    found = backend.infer("openarm_v2", box_surface())
    assert len(found.poses) == len(found.scores) > NUM_GRASPS
    assert found.poses.shape[1:] == (4, 4)
    assert np.all((found.scores >= 0.0) & (found.scores <= 1.0))


def test_the_backend_times_a_warm_inference_at_start(backend):
    [(first_s, timed_s)] = backend.warm_up_times.values()
    assert first_s > 0 and timed_s > 0
    assert backend.warm_inference_s == timed_s
    print(f"warm-up: first pass {first_s:.3f} s, timed pass {timed_s:.3f} s")


@pytest.mark.anyio
async def test_an_out_of_memory_error_of_torch_becomes_backend_out_of_memory(
    app, backend, monkeypatch
):
    import torch

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (raised by the test)")

    monkeypatch.setattr(
        backend._sampler_type, "run_inference", staticmethod(out_of_memory)
    )
    with pytest.raises(BackendOutOfMemory):
        backend.infer("openarm_v2", box_surface())
    request = {"object_points": encoded(box_surface()), "gripper": "openarm_v2"}
    async with client_of(app) as client:
        answer = await client.post("/v1/grasps", json=request)
    assert answer.status_code == 503
    assert answer.json()["error"] == "gpu_out_of_memory"
