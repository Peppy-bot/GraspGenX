"""Sends saved requests to a service that runs, and prints what the scene test
did with each and the seconds of each:

    python -m grasp_service.replay http://localhost:8600 requests/*.npz

Each `.npz` file holds `object_points` and, for the scene test,
`scene_points`: (N, 3) arrays in metres, in one frame. The token of the
service comes from `GRASP_SERVICE_API_TOKEN`.
"""

from __future__ import annotations

import argparse
import base64
import os
import time
from pathlib import Path

import httpx
import numpy as np

POINT_FIELDS = ("object_points", "scene_points")
TIMEOUT_S = 60.0


def request_of(path: Path, gripper: str, top_k: int) -> dict:
    saved = np.load(path)
    points = {
        field: base64.b64encode(saved[field].astype("<f4").tobytes()).decode("ascii")
        for field in POINT_FIELDS
        if field in saved
    }
    return {**points, "gripper": gripper, "top_k": top_k}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m grasp_service.replay")
    parser.add_argument("url", help="the service, such as http://localhost:8600")
    parser.add_argument("requests", nargs="+", type=Path, help=".npz files")
    parser.add_argument("--gripper", default="openarm_v2")
    parser.add_argument("--top-k", type=int, default=100)
    options = parser.parse_args()
    token = os.environ.get("GRASP_SERVICE_API_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    seconds = []
    with httpx.Client(
        base_url=options.url, headers=headers, timeout=TIMEOUT_S
    ) as client:
        for path in options.requests:
            request = request_of(path, options.gripper, options.top_k)
            began = time.perf_counter()
            answer = client.post("/v1/grasps", json=request)
            seconds.append(time.perf_counter() - began)
            answer.raise_for_status()
            reply = answer.json()
            counts = " ".join(f"{k}={v}" for k, v in reply.get("scene", {}).items())
            print(f"{path.stem}: {seconds[-1]:.3f} s, {len(reply['grasps'])} grasps")
            print(f"  {counts or 'no scene points'}")
    print(
        f"{len(seconds)} requests: mean {np.mean(seconds):.3f} s, "
        f"longest {max(seconds):.3f} s"
    )


if __name__ == "__main__":
    main()
