"""GET /health."""

import pytest

pytestmark = pytest.mark.anyio


async def test_health_reports_ready_with_the_model_the_grippers_and_the_limits(serve):
    async with serve(max_points=2000, max_queue=3) as client:
        answer = await client.get("/health")
    assert answer.status_code == 200
    assert answer.json() == {
        "status": "ready",
        "model": "graspgenx",
        "planner": "diffusion",
        "grippers": ["openarm_v2", "second"],
        "limits": {
            "min_points": 100,
            "max_points": 2000,
            "max_top_k": 200,
            "max_queue": 3,
        },
    }
