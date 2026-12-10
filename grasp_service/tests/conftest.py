"""Fixtures of the grasp service tests. None of them needs a GPU, torch or
graspgenx."""

import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"
