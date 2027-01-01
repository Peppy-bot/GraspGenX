"""POST /v1/grasps refuses a bad request with 413 or 422, and the answer
holds no part of the input."""

import json
import logging

import numpy as np
import pytest

from grasp_service.tests.conftest import POST_GRASPS_SCOPE
from grasp_service.tests.fake_backend import cloud, encoded

pytestmark = pytest.mark.anyio

# A text and a value that would show in an answer that repeats the input.
MARK = "Zq9MarkOfTheInput"
MARK_VALUE = 7.125


def body(points=None, gripper="openarm_v2", **extra):
    points = cloud(400) if points is None else points
    return {"object_points": encoded(points), "gripper": gripper, **extra}


def refused_fields(answer) -> dict:
    assert answer.status_code == 422
    reply = answer.json()
    assert reply["error"] == "invalid_request"
    return {p["field"]: p["problem"] for p in reply["fields"]}


async def post(serve, payload=None, **kwargs):
    async with serve() as client:
        if payload is not None:
            kwargs["json"] = payload
        return await client.post("/v1/grasps", **kwargs)


@pytest.mark.parametrize("missing", ["object_points", "gripper"])
async def test_a_missing_field_is_a_422(serve, missing):
    payload = body()
    del payload[missing]
    assert refused_fields(await post(serve, payload)) == {missing: "Field required"}


@pytest.mark.parametrize("content", [b"{not json", b"", b"\xff\xfe", b"[1, 2]"])
async def test_a_body_that_is_not_json_is_a_422(serve, content):
    answer = await post(
        serve, content=content, headers={"content-type": "application/json"}
    )
    assert set(refused_fields(answer)) == {"body"}


async def test_an_unknown_field_is_a_422_that_does_not_repeat_its_name(serve):
    answer = await post(serve, body(**{MARK: "scene"}))
    assert refused_fields(answer) == {"unknown field": "Extra inputs are not permitted"}
    assert MARK not in answer.text


async def test_a_422_lists_at_most_10_errors(serve):
    answer = await post(serve, {f"field_{i}": i for i in range(15)})
    assert answer.status_code == 422
    assert len(answer.json()["fields"]) == 10


async def test_bad_base64_is_a_422(serve):
    answer = await post(serve, {"object_points": "not base64!!", "gripper": "second"})
    assert refused_fields(answer) == {
        "object_points": "object_points is not valid base64"
    }


async def test_a_byte_count_that_is_not_a_multiple_of_12_is_a_422(serve):
    text = encoded(cloud(400))[:-8]  # 6 bytes short
    problem = refused_fields(await post(serve, body() | {"object_points": text}))
    assert "4794 bytes, which is not a multiple of 12" in problem["object_points"]


async def test_fewer_than_100_points_is_a_422(serve):
    problem = refused_fields(await post(serve, body(cloud(99))))
    assert "holds 99 points, fewer than the minimum of 100" in problem["object_points"]


async def test_more_points_than_max_points_is_a_422(serve):
    problem = refused_fields(await post(serve, body(cloud(2001))))
    assert "2001 points, more than the maximum of 2000" in problem["object_points"]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
async def test_a_nan_or_an_infinite_value_is_a_422(serve, value):
    points = cloud(400)
    points[10, 1] = value
    problem = refused_fields(await post(serve, body(points)))
    assert "NaN or an infinite value in 1 of its 400" in problem["object_points"]


@pytest.mark.parametrize(
    "scene_points, problem",
    [
        ("not base64!!", "scene_points is not valid base64"),
        (encoded(cloud(99)), "scene_points holds 99 points, fewer than"),
        (encoded(cloud(2001)), "scene_points holds 2001 points, more than"),
        (encoded(np.full((100, 3), np.nan)), "scene_points holds a NaN or an"),
        (42, "Input should be a valid string"),
    ],
)
async def test_bad_scene_points_are_a_422(serve, backend, scene_points, problem):
    refused = refused_fields(await post(serve, body(scene_points=scene_points)))
    assert set(refused) == {"scene_points"}
    assert refused["scene_points"].startswith(problem)
    assert backend.calls == 0


@pytest.mark.parametrize("top_k", [0, -3, 201, "5", 5.5, 5.0, True, None])
async def test_top_k_out_of_range_is_a_422(serve, top_k):
    assert set(refused_fields(await post(serve, body(top_k=top_k)))) == {"top_k"}


async def test_an_unknown_gripper_is_a_422_that_lists_the_known_grippers(serve):
    answer = await post(serve, body(gripper=MARK))
    assert answer.status_code == 422
    assert answer.json() == {
        "error": "unknown_gripper",
        "message": "the gripper is not served",
        "known_grippers": ["openarm_v2", "second"],
    }
    assert MARK not in answer.text


def marked_cloud(count=400):
    return np.full((count, 3), MARK_VALUE, dtype=np.float32)


def not_finite_marked():
    points = marked_cloud()
    points[0, 0] = np.nan
    return points


REJECTED = [
    {"object_points": MARK, "gripper": "openarm_v2"},
    {"object_points": encoded(marked_cloud())[:-4], "gripper": "second"},
    body(marked_cloud(99)),
    body(marked_cloud(2001)),
    body(not_finite_marked()),
    body(scene_points=MARK),
    body(scene_points=encoded(marked_cloud(99))),
    body(gripper=MARK),
    body(top_k=MARK),
    body(**{MARK: MARK}),
    {"object_points": 42, "gripper": MARK},
    {"object_points": [MARK_VALUE] * 300, "gripper": ["openarm_v2", MARK]},
    [MARK, MARK_VALUE],
    MARK,
]


@pytest.mark.parametrize("payload", REJECTED)
async def test_a_422_answer_does_not_contain_the_rejected_input(serve, payload):
    answer = await post(serve, payload)
    assert answer.status_code == 422
    assert MARK[:8] not in answer.text and str(MARK_VALUE) not in answer.text


async def test_a_422_for_a_body_that_is_not_json_holds_no_part_of_it(serve):
    answer = await post(serve, content=b'{"' + MARK.encode() + b'": tru', headers={})
    assert answer.status_code == 422
    assert MARK not in answer.text


async def test_a_body_larger_than_the_limit_is_a_413(serve, backend):
    async with serve(max_body_bytes=5000) as client:
        answer = await client.post("/v1/grasps", json=body(cloud(400)))
    assert answer.status_code == 413
    assert answer.json() == {
        "error": "body_too_large",
        "message": "the body is larger than 5000 bytes",
    }
    assert backend.calls == 0


async def test_a_chunked_body_larger_than_the_limit_is_a_413(serve):
    content = json.dumps(body(cloud(1000))).encode()  # about 16 kB
    sent = []

    async def chunks():
        for start in range(0, len(content), 1000):
            sent.append(start)
            yield content[start : start + 1000]

    async with serve(max_body_bytes=5000) as client:
        answer = await client.post("/v1/grasps", content=chunks())
    assert answer.status_code == 413
    assert answer.json()["error"] == "body_too_large"
    # The refusal comes as soon as the limit is passed, not at the end: the
    # sixth chunk passes 5000 bytes, the client may read one chunk ahead.
    assert len(content) > 16_000 and 6 <= len(sent) <= 7


async def test_a_client_that_leaves_in_the_body_gives_no_error_log(build_app, caplog):
    caplog.set_level(logging.DEBUG)
    app = build_app()
    messages = iter(
        [
            {"type": "http.request", "body": b'{"object_po', "more_body": True},
            {"type": "http.disconnect"},
        ]
    )
    sent = []

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    await app(POST_GRASPS_SCOPE, receive, send)
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert sent[0]["status"] == 499


async def test_a_refused_request_never_reaches_the_backend(serve, backend):
    for payload in REJECTED:
        assert (await post(serve, payload)).status_code == 422
    async with serve(max_body_bytes=100) as client:
        assert (await client.post("/v1/grasps", json=body())).status_code == 413
    assert backend.calls == 0
