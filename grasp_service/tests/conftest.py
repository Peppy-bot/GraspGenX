"""Fixtures of the grasp service tests. None of them needs a GPU, torch or
graspgenx."""

import asyncio
import dataclasses
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from grasp_service.app import create_app
from grasp_service.profiles import GripperProfile, load_profiles, rigid_transform
from grasp_service.settings import Settings
from grasp_service.tests.fake_backend import FakeBackend

# Only stops a test that hangs: no result depends on it.
HANG_S = 10.0

PROFILES = {
    **load_profiles(["openarm_v2"]),
    "second": GripperProfile(name="second", base_to_grasp=rigid_transform(np.eye(4))),
}

TEST_SETTINGS = Settings(
    config=Path("checkpoints"),
    assets_dir=Path("assets"),
    grippers=("openarm_v2", "second"),
    host="127.0.0.1",
    port=8600,
    api_token=None,
    num_grasps=200,
    max_queue=2,
    queue_timeout_s=HANG_S,
    max_points=2000,
    max_body_bytes=64_000,
)

# The ASGI scope of a POST /v1/grasps, for a test that drives the app with
# its own receive and send.
POST_GRASPS_SCOPE = {
    "type": "http",
    "asgi": {"version": "3.0"},
    "http_version": "1.1",
    "method": "POST",
    "scheme": "http",
    "path": "/v1/grasps",
    "raw_path": b"/v1/grasps",
    "query_string": b"",
    "root_path": "",
    "headers": [(b"content-type", b"application/json")],
    "client": ("127.0.0.1", 50000),
    "server": ("test", 80),
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def backend():
    return FakeBackend()


@pytest.fixture
def build_app(backend):
    """Builds an app on `backend` with the test settings and the given
    changes of them. At the end it frees each blocked call and stops the
    thread of each gate."""
    apps = []

    def build(**changes) -> FastAPI:
        settings = dataclasses.replace(TEST_SETTINGS, **changes)
        apps.append(create_app(backend, PROFILES, settings))
        return apps[-1]

    yield build
    backend.release()
    for app in apps:
        app.state.gate.close()


def client_of(app: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
def serve(build_app):
    """Gives a client of an app that `build_app` builds."""

    def make(**changes) -> httpx.AsyncClient:
        return client_of(build_app(**changes))

    return make


async def entered(backend: FakeBackend) -> None:
    """Waits until one more call is inside the backend."""
    assert await asyncio.to_thread(backend.entered.acquire, timeout=HANG_S)
