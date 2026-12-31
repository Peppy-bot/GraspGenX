"""The GraspGenX backend: one model on the GPU, one sampler for each served
gripper, and the GraspMoE planner on them.

GraspMoE joins two kinds of poses and scores both with the discriminator of
the model: the poses that the diffusion model samples, and box candidates,
which come down on the item from above along its oriented bounding box. A
box candidate needs to know which way is up, so the points of a request are
in a frame whose +Z axis points up.

This is the only module of the service that imports `torch` and
`graspgenx`, and only inside the constructor of `GraspGenXBackend`, so the
rest of the service and its tests run with no GPU.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np

from grasp_service.backend import BackendOutOfMemory, RawGrasps

logger = logging.getLogger(__name__)

BOX_CANDIDATE_YAWS = 12
BOX_CANDIDATE_SPACING_M = 0.02
TIPS_UNDER_TOP_M = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08)
LOWEST_TIPS_UNDER_ITEM_M = 0.001
TOP_PERCENTILE = 98.0


def warm_up_cloud(count: int, seed: int = 0) -> np.ndarray:
    """`count` points on a sphere of 4 cm radius, 0.5 m in front of the
    origin: an object that the model can grasp."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return (np.array([0.5, 0.0, 0.0]) + 0.04 * directions).astype(np.float32)


def box_candidate_heights_cm(points: np.ndarray) -> tuple[float, ...]:
    """Where the finger tips of the box candidates stand on the item of
    `points` (N, 3), as the `z_offsets_cm` of GraspMoE: centimetres from the
    top of the item, negative under it, lowest first.

    The tips stand 5 mm to 8 cm under the top, and never more than 1 mm
    under the lowest point of the item, so a flat item gets heights near its
    top and no candidate reaches under what the item stands on. The top is
    the 98th percentile of the heights, so a few high points do not move it.
    """
    heights = points[:, 2]
    room_m = (
        float(np.percentile(heights, TOP_PERCENTILE) - heights.min())
        + LOWEST_TIPS_UNDER_ITEM_M
    )
    return tuple(
        sorted({-round(100.0 * min(under, room_m), 2) for under in TIPS_UNDER_TOP_M})
    )


class GraspGenXBackend:
    model_name = "graspgenx"
    planner = "graspmoe"

    def __init__(
        self,
        config: Path,
        assets_dir: Path,
        grippers: Sequence[str],
        *,
        num_grasps: int,
        warm_up_points: int,
    ):
        """Loads the model from the checkpoint root `config` (with `gen/` and
        `dis/`), builds a sampler for each gripper, then runs two passes for
        each gripper on a cloud of `warm_up_points` points: the first warms
        CUDA, the second is timed.

        `num_grasps` is the number of poses that the diffusion model samples
        in each pass. It is the same for each request, so a pass never leaves
        a value of a request on the shared model. The box candidates come on
        top of it, and their number follows the size of the item.
        """
        import torch

        from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
        from graspgenx.samplers.graspmoe import run_graspmoe
        from graspgenx.utils.checkpoint_io import load_model_cfg

        # The import of graspgenx sets the root logger to INFO, and each pass
        # logs lines. The service logs one line for each request.
        logging.getLogger("graspgenx").setLevel(logging.WARNING)

        self._torch = torch
        self._sampler_type = GraspGenXSampler
        self._run_graspmoe = run_graspmoe
        self._num_grasps = num_grasps
        cfg = load_model_cfg(str(config / "gen"), str(config / "dis"))
        self.model = load_grasp_gen_model(cfg)
        """The model that each sampler shares."""
        self._samplers = MappingProxyType(
            {
                name: GraspGenXSampler(
                    cfg, name, assets_dir=str(assets_dir), model=self.model
                )
                for name in grippers
            }
        )
        # The full opening of the jaws: the X extent of the open sweep volume.
        self._openings = MappingProxyType(
            {
                name: float(sampler.gripper.sweep_volume[0])
                for name, sampler in self._samplers.items()
            }
        )
        self.warm_up_times = MappingProxyType(self._time_warm_passes(warm_up_points))
        """For each gripper: the time of the first pass and of the timed
        pass, in seconds."""

    @property
    def openings(self) -> Mapping[str, float]:
        return self._openings

    @property
    def warm_inference_s(self) -> float:
        return max(timed for _, timed in self.warm_up_times.values())

    def _time_warm_passes(self, count: int) -> dict[str, tuple[float, float]]:
        cloud = warm_up_cloud(count)
        times = {}
        for name in self._samplers:
            passes = []
            for _ in range(2):
                start = time.perf_counter()
                self.infer(name, cloud)
                passes.append(time.perf_counter() - start)
            times[name] = (passes[0], passes[1])
        return times

    def infer(self, gripper: str, points: np.ndarray) -> RawGrasps:
        """One pass of GraspMoE on the (N, 3) float32 `points`: the poses of
        the diffusion model and the box candidates, each with the score of
        the discriminator.

        Raises `BackendOutOfMemory` when the GPU has no memory for the pass,
        after it frees the cached memory of torch.
        """
        torch = self._torch
        try:
            with torch.inference_mode():
                found = self._run_graspmoe(
                    points,
                    self._samplers[gripper],
                    grasp_threshold=-1.0,
                    num_grasps=self._num_grasps,
                    topk_num_grasps=-1,
                    num_yaws=BOX_CANDIDATE_YAWS,
                    z_offsets_cm=box_candidate_heights_cm(points),
                    obb_mode="advanced",
                    obb_density="dense",
                    obb_position_spacing_m=BOX_CANDIDATE_SPACING_M,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise BackendOutOfMemory from None
        return RawGrasps(
            poses=np.concatenate([found["grasps_diff"], found["grasps_obb"]]).astype(
                np.float64
            ),
            scores=np.concatenate([found["scores_diff"], found["scores_obb"]]).astype(
                np.float64
            ),
        )
