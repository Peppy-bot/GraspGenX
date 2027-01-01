# GraspGenX grasp service

A stateless HTTP service in front of the GraspGenX model and its GraspMoE
planner. One GPU machine serves many clients by URL: a client sends the
points of one object and the name of a gripper, and gets back ranked 6-DoF
grasps in Peppy's grasp frame. When it also sends the points around the
object, it gets back only grasps whose hand is free of them.

## Start

From the root of the repository, on a machine with a GPU:

```bash
uv run --extra http python -m grasp_service \
    --config ext/graspgenx_checkpoints/release --assets-dir assets
```

The command loads the model, builds one sampler for each gripper and times a
warm request, then opens the port. So when `GET /health` answers, the service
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

## Container image

`grasp_service/Dockerfile` builds an image that holds the service, the
model checkpoints and the gripper descriptions. It starts with no network.
It writes nothing to the model, code or package folders, which are read-only
for the user of the service; torch only needs a writable `/tmp`. The image
has:

- The CUDA 13.0 base image of Ubuntu 24.04
  (`nvidia/cuda:13.0.3-base-ubuntu24.04`) and its Python 3.12.
- The `graspgenx` package with the `http` extra only, at the versions of
  `grasp_service/requirements-image.txt` (torch 2.14.1 for CUDA 13.0, which
  the NVIDIA driver 580 runs). `TORCH_DISABLE_NATIVE_JIT` is a variable of
  a private torch module (`torch/_native`), checked for torch 2.14.1; check
  it again when torch moves.
- The checkpoints of `huggingface.co/adithyamurali/GraspGenXModel` and the
  gripper descriptions of
  `huggingface.co/datasets/adithyamurali/gripper_descriptions`, each at a
  fixed commit (the `ARG`s of the Dockerfile), in `/models`.
- The gripper assets of this repository, `assets/proc_grippers/`.

The service runs as the user `grasp` (uid 10001), in one process with one
worker, and logs to stdout and stderr.

### Build

From a clone of this repository. The build fails when a file of
`assets/proc_grippers/` is still a Git LFS pointer, so pull the LFS files
first:

```bash
git lfs pull
docker build -f grasp_service/Dockerfile -t graspgenx-grasp-service .
```

The build reads only the files that `.dockerignore` lets in. The order of
the layers keeps the model files and the Python packages in the build cache
when only the code of the service changes.

The default base image is the CUDA `base` image, which holds only the CUDA
runtime library: torch brings its own CUDA libraries. To build on the CUDA
`runtime` image instead (1.5 GB more, compressed), give its digest:

```bash
docker build -f grasp_service/Dockerfile -t graspgenx-grasp-service:runtime \
    --build-arg CUDA_IMAGE=nvidia/cuda:13.0.3-runtime-ubuntu24.04@sha256:76f46f3e649824ebd3685d3d86c42b0ea62af04f59242f419f56cd5804a72efb .
```

### Run

On a machine with an NVIDIA GPU, a driver 580 or later and the NVIDIA
Container Toolkit:

```bash
docker run --rm --gpus all -p 127.0.0.1:8600:8600 \
    -e GRASP_SERVICE_API_TOKEN \
    graspgenx-grasp-service
```

`-e GRASP_SERVICE_API_TOKEN` gives the container the value of the variable
in the shell, so the token is not on the command line. The port opens when
the model is loaded: `GET /health` then answers `ready`. `docker stop` sends
SIGTERM, and the service stops cleanly.

### Variables

The image sets these variables. Do not change them:

| Variable | Value |
|---|---|
| `GRASPGENX_CHECKPOINT_DIR` | `/models/graspgenx_checkpoints` |
| `GRASPGENX_GRIPPER_CFG_DIR` | `/models/gripper_descriptions` |
| `TORCH_DISABLE_NATIVE_JIT` | `1`: torch runs no Triton kernel that it must compile at run time, which needs a C compiler that the image does not have |

The start command gives `--config /models/graspgenx_checkpoints/release` and
`--assets-dir assets`. Each `GRASP_SERVICE_*` variable of
[Settings](#settings) applies at run time. Set `GRASP_SERVICE_API_TOKEN` in
each deployment: when it is not set, the service checks no token. Do not put
the token in the image.

### Measured

On an NVIDIA A10 (driver 580), with the default image and the 1738 points
of one object in each request:

| | |
|---|---|
| Image size | 4.82 GB compressed, 13.5 GB on disk |
| Largest layers | Python packages 6.07 GB, `/models` 2.01 GB (checkpoints 1.6 GB, gripper descriptions 304 MB), `assets/proc_grippers` 166 MB |
| From `docker run` to the first 200 of `/health` | 7.8 to 10.1 s; the model load and the warm-up take about 7 s of it |
| `POST /v1/grasps` | first call after ready 0.18 s; warm calls, median 153 to 167 ms |
| Memory | peak 2.6 GiB while the model loads (cgroup `memory.peak`); GPU memory 1136 MiB |

With `--cpus 4 --memory 16g` the numbers are the same.

### Change the Python packages

`grasp_service/requirements-image.txt` holds each package of the image, with
its hashes. After a change of the dependencies or of the `http` extra in
`pyproject.toml`, make it again from the repository root, on any machine:

```bash
uv pip compile pyproject.toml --extra http --python-version 3.12 \
    --python-platform x86_64-manylinux_2_39 --torch-backend cu130 \
    --generate-hashes --emit-index-url -o grasp_service/requirements-image.txt
```

The file is for Linux x86_64 and Python 3.12, whatever the machine that
makes it. Keep `--torch-backend cu130` and the `cu130` of the Dockerfile
together: the CUDA version of torch must be one that the driver of the
target machine runs.

## Contract, version 1

### `GET /health`

No token. It answers only when the model and the grippers are loaded.

```json
{
  "status": "ready",
  "model": "graspgenx",
  "planner": "graspmoe",
  "grippers": ["openarm_v2"],
  "limits": {"min_points": 100, "max_points": 20000, "max_top_k": 200, "max_queue": 4}
}
```

### `POST /v1/grasps`

Request:

```json
{
  "object_points": "<base64 of float32 little-endian, N x 3, metres>",
  "scene_points": "<the same encoding, optional>",
  "gripper": "openarm_v2",
  "top_k": 50
}
```

- `object_points`: required. The points of one object, in a frame whose +Z
  axis points up, such as the base frame of the robot. N from 100 to
  `max_points`.
- `scene_points`: optional. The points around the object, in the encoding,
  the frame and the limits of `object_points`: all that the hand must not
  touch, such as the table and the neighbours. The points of the object may
  be among them. With this field the answer holds only the grasps that pass
  [the scene test](#the-scene-test).
- `gripper`: required. One of the names that `/health` lists.
- `top_k`: optional, an integer from 1 to 200, default 50.
- No other field: an unknown field is refused. No default gripper.

Answer, 200:

```json
{
  "model": "graspgenx",
  "gripper": "openarm_v2",
  "grasps": [
    {"position": [0.31, 0.02, 0.11], "orientation": [0.0, 1.0, 0.0, 0.0], "width_m": 0.132, "score": 0.93}
  ],
  "timing_ms": {"queued": 3.1, "inference": 172.0},
  "scene": {
    "scene_points": 8192, "item_points": 1480, "passes": 1,
    "poses_tested": 680, "poses_moved_back": 41, "poses_free": 212
  }
}
```

- `grasps`: best score first. At most `top_k` grasps, fewer when the model
  gave fewer or fewer pass the scene test. No grasp is a 200 with an empty
  list.
- `position`: metres, in the frame of the input points. It is the grasp
  point (the tcp), not the gripper base.
- `orientation`: unit quaternion `[x, y, z, w]` of Peppy's grasp frame: +Z
  along the approach (out of the gripper), +Y the axis that the jaws close
  on.
- `width_m`: the full opening of the gripper, the X extent of the open
  sweep volume of the gripper asset (0.132 m for `openarm_v2`). The model
  does not predict it: do not use it as a jaw command.
- `score`: from 0 to 1.
- `timing_ms`: the wait for the model and the time of the model passes and
  the scene test.
- `scene`: what the scene test did. It is there only when the request has
  `scene_points`. `item_points` of the scene points count as the object.
  `passes` of the model gave `poses_tested` poses. `poses_free` of them stay,
  before `top_k` cuts the list, and `poses_moved_back` of these stand farther
  back than the model put them.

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

## The planner

Each request runs one pass of GraspMoE on the points of the object:

- The diffusion model samples `num_grasps` poses.
- Box candidates come down on the object from above, along its oriented
  bounding box: 12 turns about the vertical axis, a place every 2 cm along
  the long side, and up to 8 heights. The finger tips stand 5 mm to 8 cm
  under the top of the object, and never more than 1 mm under its lowest
  point.
- The discriminator of the model scores both kinds, and the answer ranks
  them in one list.

The box candidates need the up direction, so the points are in a frame
whose +Z axis points up. They read how deep the hand is from `fingertip`
in the `config.json` of the gripper asset: the distance from the gripper
base to the tips of the closed fingers, along the approach.

## The scene test

With `scene_points`, a grasp stays only when the hand is free of the scene:

- The scene points within 1 cm of a point of the object are the object. Each
  other scene point is an obstacle. The test knows no table and no height, so
  a shelf or the top of a box works the same.
- No point of the hand is nearer than 1 cm to an obstacle. The finger tips
  may come to 4 mm of what lies ahead of them along the approach.
- The same holds 3 cm and 6 cm back along the approach, on the way in.
- The jaws are open 2 cm wider on each side than the object between the pads,
  or as wide as they go. The test covers the fingers from that opening to
  shut.

A pose that is not free moves back along its approach, in steps of 5 mm and
3 cm at most, to the first place where it is free and at least 20 points of
the object are between the pads. **So an answer can hold a grasp that the
model did not give**: its score is the score of the pose before the move. A
pose with no such place is dropped.

When fewer than 100 poses stay, the diffusion model samples again, 3 passes
at most. A client that measures the jaw opening from the object has to open
as wide as the test does, or less.

The shape of the hand comes from the gripper asset at start: the links and
the collision meshes of `gripper.urdf`, at 6 openings between `close` and
`open` of `config.json`. A URDF with a collision shape that is not a mesh
refuses the start.

`python -m grasp_service.replay <url> <request>.npz ...` sends saved requests
(`object_points` and `scene_points` in each file) to a service and prints the
counts and the seconds of each.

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
| Poses that the diffusion model samples in each pass | `--num-grasps` | `GRASP_SERVICE_NUM_GRASPS` | `200` |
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

The GPU runs one request at a time. A request is one pass of the model, and
up to 3 with `scene_points`. While a request runs, up to `max_queue` requests
wait; one more gets 429 at once. A request that waits longer than the queue
timeout gets 503. Both carry `Retry-After: 1`.

The last request of a full line waits for the request that runs and for the
`max_queue - 1` requests before it: up to `max_queue x` the time of one
request. At start the service times the longest warm request for each
gripper, 3 passes with `max_points` object points and as many scene points,
and logs both numbers. When a full line cannot fit the queue timeout, the
start log has a warning that gives the largest `max_queue` that fits.

Measured on an NVIDIA A10 (24 GB), with `num_grasps` 200: the longest warm
request, 3 passes with 20000 object points and 20000 scene points, takes
1.5 s, so the default line of 4 waits up to 6 s, within the queue timeout of
10 s. The first such request after the model loads took 3.1 to 3.3 s; the
start runs it before the port opens. 18 requests of real tabletop scenes,
with 8192 scene points each, took 0.39 s on average and 0.76 s at most. The
same requests with no scene points took 0.18 s on average.

## Limits of this version

- The scene test sees only the scene points: what the camera does not see is
  free. It tests the hand, not the arm.
- The model does not predict the jaw width: `width_m` is the full opening.
- `num_grasps` and the numbers of the box candidates are fixed at start.
  `top_k` only cuts the ranked list.
- One process and one GPU. No TLS: put the service behind a proxy that
  gives it.

## Tests

The tests need no GPU and no import of `graspgenx`; a fake backend stands in
for the model. The tests of the scene test run on the CPU and are skipped
when torch is not there:

```bash
uv run --extra http --extra dev pytest grasp_service/tests
```

The tests of the real model need a GPU and the checkpoints:

```bash
GRASPGENX_RUN_SERVE_INTEGRATION=1 uv run --extra http --extra dev \
    pytest grasp_service/tests -m integration
```
