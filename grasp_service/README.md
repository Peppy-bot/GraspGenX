# GraspGenX grasp service

A stateless HTTP service in front of the GraspGenX diffusion model. One GPU
machine serves many clients by URL: a client sends the points of one object
and the name of a gripper, and gets back ranked 6-DoF grasps in Peppy's
grasp frame.

## Start

From the root of the repository, on a machine with a GPU:

```bash
uv run --extra http python -m grasp_service \
    --config ext/graspgenx_checkpoints/release --assets-dir assets
```

The command loads the model, builds one sampler for each gripper and times a
warm pass, then opens the port. So when `GET /health` answers, the service
is ready:

```bash
curl localhost:8600/health
```

The first start on a new machine needs the network: the import of
`graspgenx` clones the checkpoints and the gripper descriptions into `ext/`
when they are not there. `GRASPGENX_CHECKPOINT_DIR` and
`GRASPGENX_GRIPPER_CFG_DIR` name copies that exist.

The service runs in one process with one worker: that process holds the
model. Python 3.11.3 or later.

## Contract, version 1

### `GET /health`

No token. It answers only when the model and the grippers are loaded.

```json
{
  "status": "ready",
  "model": "graspgenx",
  "planner": "diffusion",
  "grippers": ["openarm_v2"],
  "limits": {"min_points": 100, "max_points": 20000, "max_top_k": 200, "max_queue": 4}
}
```

### `POST /v1/grasps`

Request:

```json
{
  "object_points": "<base64 of float32 little-endian, N x 3, metres>",
  "gripper": "openarm_v2",
  "top_k": 50
}
```

- `object_points`: required. The points of one object, in any frame. N from
  100 to `max_points`.
- `gripper`: required. One of the names that `/health` lists.
- `top_k`: optional, an integer from 1 to 200, default 50.
- No other field: an unknown field is refused. No scene cloud, no default
  gripper.

Answer, 200:

```json
{
  "model": "graspgenx",
  "gripper": "openarm_v2",
  "grasps": [
    {"position": [0.31, 0.02, 0.11], "orientation": [0.0, 1.0, 0.0, 0.0], "width_m": 0.132, "score": 0.93}
  ],
  "timing_ms": {"queued": 3.1, "inference": 172.0}
}
```

- `grasps`: best score first. At most `top_k` grasps, fewer when the model
  gave fewer. No grasp is a 200 with an empty list.
- `position`: metres, in the frame of the input points. It is the grasp
  point (the tcp), not the gripper base.
- `orientation`: unit quaternion `[x, y, z, w]` of Peppy's grasp frame: +Z
  along the approach (out of the gripper), +Y the axis that the jaws close
  on.
- `width_m`: the full opening of the gripper, the X extent of the open
  sweep volume of the gripper asset (0.132 m for `openarm_v2`). The model
  does not predict it: do not use it as a jaw command.
- `score`: from 0 to 1.
- `timing_ms`: the wait for the model and the time of the model pass.

Errors have one body shape, `{"error": "<code>", "message": "<text>"}`,
with `fields` (a list of `{"field", "problem"}`, at most 10) for
`invalid_request` and `known_grippers` for `unknown_gripper`:

| Status | Code | When |
|---|---|---|
| 401 | `unauthorized` | A token is configured and the request has none, a wrong one, or a scheme that is not `Bearer`. Header `WWW-Authenticate: Bearer`. |
| 413 | `body_too_large` | The body is larger than `max_body_bytes`. |
| 422 | `invalid_request` | A body that is not JSON, a missing field, an unknown field, bad base64, a byte count that is not a multiple of 12, fewer than 100 points, more than `max_points`, a NaN or infinite value, `top_k` out of range or not an integer. |
| 422 | `unknown_gripper` | The gripper is not served. The answer lists the known ones. |
| 429 | `queue_full` | The waiting line is full. `Retry-After: 1`. |
| 503 | `queue_timeout` | The request waited longer than the queue timeout. `Retry-After: 1`. |
| 503 | `gpu_out_of_memory` | The GPU had no memory for the pass. `Retry-After: 1`. |
| 500 | `internal_error` | Each other error. A fixed message. |

No answer and no log line holds a point value, a part of the body or the
text of an exception. The log has one line for each request: the status,
the latency, the number of points, the gripper and `top_k`.

When `GRASP_SERVICE_API_TOKEN` is set, `POST /v1/grasps` needs
`Authorization: Bearer <token>`. When it is not set, no token is checked.
`/health`, `/docs` and `/openapi.json` need no token.

### Examples

`curl`, with the points of `points.npy` (an (N, 3) array in metres):

```bash
POINTS=$(python -c "import base64, numpy as np; print(base64.b64encode(np.load('points.npy').astype('<f4').tobytes()).decode())")
curl -s localhost:8600/v1/grasps \
    -H 'content-type: application/json' \
    -d "{\"object_points\": \"$POINTS\", \"gripper\": \"openarm_v2\", \"top_k\": 10}"
```

Python, with `httpx`:

```python
import base64

import httpx
import numpy as np

points = np.load("points.npy").astype("<f4")  # (N, 3), metres
answer = httpx.post(
    "http://localhost:8600/v1/grasps",
    json={
        "object_points": base64.b64encode(points.tobytes()).decode("ascii"),
        "gripper": "openarm_v2",
        "top_k": 10,
    },
    timeout=30.0,
)
if answer.status_code in (429, 503):
    ...  # wait Retry-After seconds, then send again
answer.raise_for_status()
best = answer.json()["grasps"][0]
print(best["position"], best["orientation"], best["score"])
```

## Settings

A flag wins over its variable. A bad value refuses the start.

| Setting | Flag | Variable | Default |
|---|---|---|---|
| Checkpoint root (`gen/`, `dis/`) | `--config` | `GRASP_SERVICE_CONFIG` | required |
| Assets folder | `--assets-dir` | `GRASP_SERVICE_ASSETS_DIR` | required |
| Grippers, separated by commas | `--grippers` | `GRASP_SERVICE_GRIPPERS` | `openarm_v2` |
| Host | `--host` | `GRASP_SERVICE_HOST` | `0.0.0.0` |
| Port | `--port` | `GRASP_SERVICE_PORT` | `8600` |
| API token | none | `GRASP_SERVICE_API_TOKEN` | not set |
| Grasps that each pass samples and keeps | `--num-grasps` | `GRASP_SERVICE_NUM_GRASPS` | `200` |
| Requests that wait while one runs | `--max-queue` | `GRASP_SERVICE_MAX_QUEUE` | `4` |
| Queue timeout (seconds) | `--queue-timeout-s` | `GRASP_SERVICE_QUEUE_TIMEOUT_S` | `10` |
| Most points of one request | `--max-points` | `GRASP_SERVICE_MAX_POINTS` | `20000` |
| Largest body (bytes) | `--max-body-bytes` | `GRASP_SERVICE_MAX_BODY_BYTES` | `1048576` |

The API token has no flag, because a flag shows in the process list. A
token that is set but empty, or that holds a character that is not visible
ASCII, refuses the start.

Each gripper needs a profile, `gripper_profiles/<name>.toml`: the rigid
transform from the gripper base frame of GraspGenX to Peppy's grasp frame.
`openarm_v2.toml` says where each of its numbers comes from.

## The waiting line and the queue timeout

The GPU runs one model pass at a time. One request is one pass. While a pass
runs, up to `max_queue` requests wait; one more gets 429 at once. A request
that waits longer than the queue timeout gets 503. Both carry
`Retry-After: 1`.

The last request of a full line waits for the pass that runs and for the
`max_queue - 1` requests before it: up to `max_queue x` the time of one
pass. At start the service times one warm pass for each gripper, with a
cloud of `max_points` points, and logs both numbers. When a full line
cannot fit the queue timeout, the start log has a warning that gives the
largest `max_queue` that fits.

Measured on an NVIDIA A10 (24 GB), with `num_grasps` 200 and 20000 points:
one warm pass takes 169 ms, so the default line of 4 waits up to 0.68 s,
well within the queue timeout of 10 s. Requests with the 1000 to 1700
points of one object took 144 to 165 ms of inference. The first pass after
the model loads took 2 to 13 s; the start runs it before the port opens.

## Limits of this version

- Diffusion grasps only. No GraspMoE and no OBB grasps.
- No collision filtering against a scene: the request holds one object.
- The model does not predict the jaw width: `width_m` is the full opening.
- `num_grasps` is fixed at start. `top_k` only cuts the ranked list.
- One process and one GPU. No TLS: put the service behind a proxy that
  gives it.

## Tests

The tests need no GPU, no torch and no import of `graspgenx`; a fake
backend stands in for the model:

```bash
uv run --extra http --extra dev pytest grasp_service/tests
```

The tests of the real model need a GPU and the checkpoints:

```bash
GRASPGENX_RUN_SERVE_INTEGRATION=1 uv run --extra http --extra dev \
    pytest grasp_service/tests -m integration
```
