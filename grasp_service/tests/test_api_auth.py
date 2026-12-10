"""The bearer token of POST /v1/grasps."""

import pytest

from grasp_service.tests.conftest import POST_GRASPS_SCOPE
from grasp_service.tests.fake_backend import cloud, encoded

pytestmark = pytest.mark.anyio

TOKEN = "s3cret.Token-42"
BODY = {"object_points": encoded(cloud(400)), "gripper": "openarm_v2"}


async def post(serve, headers, **changes):
    async with serve(**changes) as client:
        return await client.post("/v1/grasps", json=BODY, headers=headers)


def assert_unauthorized(answer):
    assert answer.status_code == 401
    assert answer.headers["www-authenticate"] == "Bearer"
    assert answer.json() == {
        "error": "unauthorized",
        "message": "a valid bearer token is required",
    }
    assert TOKEN not in answer.text


async def test_with_no_token_configured_a_request_passes(serve):
    assert (await post(serve, {})).status_code == 200
    answer = await post(serve, {"authorization": "Bearer anything"})
    assert answer.status_code == 200


async def test_with_a_token_a_request_with_no_header_is_a_401(serve, backend):
    assert_unauthorized(await post(serve, {}, api_token=TOKEN))
    assert backend.calls == 0


@pytest.mark.parametrize(
    "header",
    [
        "Bearer wrong",
        f"Bearer {TOKEN}x",
        f"Bearer {TOKEN[:-1]}",
        "Bearer ",
        f"Bearer  {TOKEN}",
        "Bearer",
    ],
)
async def test_with_a_token_a_wrong_token_is_a_401(serve, header):
    assert_unauthorized(await post(serve, {"authorization": header}, api_token=TOKEN))


@pytest.mark.parametrize("scheme", ["Basic", "Token", "", "Bearer:"])
async def test_with_a_token_a_wrong_scheme_is_a_401(serve, scheme):
    header = f"{scheme} {TOKEN}"
    assert_unauthorized(await post(serve, {"authorization": header}, api_token=TOKEN))


@pytest.mark.parametrize("value", ["Bearer café", "Bearer ÿ" + TOKEN[1:]])
async def test_with_a_token_a_header_that_is_not_ascii_is_a_401(serve, value):
    for raw in (value.encode("utf-8"), value.encode("latin-1")):
        assert_unauthorized(await post(serve, {"authorization": raw}, api_token=TOKEN))


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
async def test_with_a_token_the_right_token_passes(serve, scheme):
    header = f"{scheme} {TOKEN}"
    answer = await post(serve, {"authorization": header}, api_token=TOKEN)
    assert answer.status_code == 200


async def test_health_needs_no_token_when_a_token_is_configured(serve):
    async with serve(api_token=TOKEN) as client:
        assert (await client.get("/health")).status_code == 200


async def test_a_401_comes_before_the_body_is_read(build_app):
    app = build_app(api_token=TOKEN)
    reads, sent = [], []

    async def receive():
        reads.append(1)
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(POST_GRASPS_SCOPE, receive, send)
    assert sent[0]["status"] == 401
    assert reads == []
