"""POST /v1/grasps behind the inference gate: 429, 503 and 500, and the log
line of each request.

A blocked call stays blocked until the test frees it, so no result depends
on the speed of the host.
"""

import asyncio
import logging
import re
import threading
import time

import numpy as np
import pytest

import grasp_service.app
from grasp_service.backend import BackendOutOfMemory
from grasp_service.tests.conftest import HANG_S, client_of, entered
from grasp_service.tests.fake_backend import cloud, encoded

pytestmark = pytest.mark.anyio

MARK = "Zq9MarkOfTheInput"
MARK_VALUE = 7.125
LOG_LINE = re.compile(
    r"^POST /v1/grasps status=(\d+) latency_ms=\d+\.\d points=(\S+) "
    r"gripper=(\S+) top_k=(\S+)$"
)
INTERNAL_ERROR = {"error": "internal_error", "message": "an internal error occurred"}


def body(points=None, gripper="openarm_v2", **extra):
    points = cloud(400) if points is None else points
    return {"object_points": encoded(points), "gripper": gripper, **extra}


def marked_cloud(count=400):
    return np.full((count, 3), MARK_VALUE, dtype=np.float32)


def request_lines(caplog) -> list[tuple[str, ...]]:
    """The fields of each request log line: status, points, gripper, top_k."""
    lines = []
    for record in caplog.records:
        if record.name == "grasp_service.app" and record.levelno == logging.INFO:
            match = LOG_LINE.match(record.getMessage())
            assert match, record.getMessage()
            lines.append(match.groups())
    return lines


async def until(condition):
    deadline = time.monotonic() + HANG_S
    while not condition():
        assert time.monotonic() < deadline, "the condition never came true"
        await asyncio.sleep(0.001)


async def test_at_most_one_request_is_inside_the_backend_at_any_time(
    build_app, backend
):
    backend.hold = threading.Event()
    app = build_app(max_queue=2)
    async with client_of(app) as client:
        sent = [
            asyncio.create_task(client.post("/v1/grasps", json=body()))
            for _ in range(3)
        ]
        await entered(backend)
        await until(lambda: app.state.gate.waiting == 2)
        assert backend.inside == 1
        backend.hold.set()
        answers = await asyncio.gather(*sent)
    assert [a.status_code for a in answers] == [200, 200, 200]
    assert backend.most_inside == 1 and backend.calls == 3


async def test_the_request_after_a_full_line_gets_429_with_retry_after_1(
    build_app, backend
):
    backend.hold = threading.Event()
    app = build_app(max_queue=1)
    async with client_of(app) as client:
        first = asyncio.create_task(client.post("/v1/grasps", json=body()))
        await entered(backend)
        second = asyncio.create_task(client.post("/v1/grasps", json=body()))
        await until(lambda: app.state.gate.waiting == 1)
        refused = await client.post("/v1/grasps", json=body())
        backend.hold.set()
        served = [(await task).status_code for task in (first, second)]
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "1"
    assert refused.json() == {
        "error": "queue_full",
        "message": "the waiting line is full",
    }
    assert served == [200, 200] and backend.calls == 2


async def test_a_request_that_waits_past_the_timeout_gets_503_with_retry_after_1(
    build_app, backend
):
    backend.hold = threading.Event()
    app = build_app(queue_timeout_s=0.01)
    async with client_of(app) as client:
        first = asyncio.create_task(client.post("/v1/grasps", json=body()))
        await entered(backend)
        late = await client.post("/v1/grasps", json=body())
        backend.hold.set()
        assert (await first).status_code == 200
    assert late.status_code == 503
    assert late.headers["retry-after"] == "1"
    assert late.json() == {
        "error": "queue_timeout",
        "message": "the request waited longer than 0.01 s",
    }
    assert backend.calls == 1


async def test_a_gpu_out_of_memory_error_is_a_503_with_retry_after_1(serve, backend):
    backend.error = BackendOutOfMemory()
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body())
    assert answer.status_code == 503
    assert answer.headers["retry-after"] == "1"
    assert answer.json() == {
        "error": "gpu_out_of_memory",
        "message": "the GPU had no memory for the pass",
    }


async def test_the_request_after_an_out_of_memory_error_is_served(serve, backend):
    backend.error = BackendOutOfMemory()
    async with serve() as client:
        assert (await client.post("/v1/grasps", json=body())).status_code == 503
        backend.error = None
        answer = await client.post("/v1/grasps", json=body())
    assert answer.status_code == 200 and len(answer.json()["grasps"]) == 20


async def test_a_backend_error_is_a_500_with_no_point_data_in_the_answer_or_the_log(
    serve, backend, caplog
):
    caplog.set_level(logging.DEBUG)
    backend.error = RuntimeError(f"{MARK}: a bad point {MARK_VALUE}")
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(marked_cloud()))
        assert answer.status_code == 500
        assert answer.json() == INTERNAL_ERROR
        # The slot is free again.
        backend.error = None
        assert (await client.post("/v1/grasps", json=body())).status_code == 200
    for text in (answer.text, caplog.text):
        assert MARK not in text and str(MARK_VALUE) not in text
    [error] = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert error.getMessage().startswith("internal error RuntimeError\n")
    assert "fake_backend.py" in error.getMessage()  # the frames are there
    assert error.exc_info is None


async def test_an_unexpected_error_in_the_handler_is_a_500_with_no_exception_text_in_the_log(
    serve, caplog, monkeypatch
):
    caplog.set_level(logging.DEBUG)

    def fails(*args, **kwargs):
        raise ValueError(f"{MARK} {MARK_VALUE}")

    monkeypatch.setattr(grasp_service.app, "ranked_grasps", fails)
    async with serve() as client:
        answer = await client.post("/v1/grasps", json=body(marked_cloud()))
    assert answer.status_code == 500 and answer.json() == INTERNAL_ERROR
    assert MARK not in caplog.text and str(MARK_VALUE) not in caplog.text
    assert "internal error ValueError" in caplog.text
    assert request_lines(caplog) == [("500", "400", "openarm_v2", "50")]


async def test_the_log_of_a_request_holds_metadata_only(serve, caplog):
    caplog.set_level(logging.DEBUG)
    points = marked_cloud(600)
    async with serve() as client:
        await client.post("/v1/grasps", json=body(points, "second", top_k=7))
        await client.post("/v1/grasps", json=body(points, MARK))
        await client.post("/v1/grasps", json=body(points[:50]))
        await client.post("/v1/grasps", json={MARK: encoded(points)})
    assert request_lines(caplog) == [
        ("200", "600", "second", "7"),
        ("422", "-", "-", "-"),  # a gripper that is not served is not logged
        ("422", "-", "openarm_v2", "50"),
        ("422", "-", "-", "-"),
    ]
    for text in (MARK, str(MARK_VALUE), encoded(points)[:16]):
        assert text not in caplog.text
