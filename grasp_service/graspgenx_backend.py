"""The GraspGenX backend: one diffusion model on the GPU, one sampler for
each served gripper.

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


def warm_up_cloud(count: int, seed: int = 0) -> np.ndarray:
    """`count` points on a sphere of 4 cm radius, 0.5 m in front of the
    origin: an object that the model can grasp."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return (np.array([0.5, 0.0, 0.0]) + 0.04 * directions).astype(np.float32)


class GraspGenXBackend:
    model_name = "graspgenx"
    planner = "diffusion"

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

        `num_grasps` is the number of grasps that each pass samples and
        keeps. It is the same for each request, so a pass never leaves a
        value of a request on the shared model.
        """
        import torch

        from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
        from graspgenx.utils.checkpoint_io import load_model_cfg

        # The import of graspgenx sets the root logger to INFO, and each pass
        # logs lines. The service logs one line for each request.
        logging.getLogger("graspgenx").setLevel(logging.WARNING)

        self._torch = torch
        self._sampler_type = GraspGenXSampler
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
        """One pass of the model on the (N, 3) float32 `points`.

        Raises `BackendOutOfMemory` when the GPU has no memory for the pass,
        after it frees the cached memory of torch.
        """
        torch = self._torch
        try:
            with torch.inference_mode():
                grasps, scores = self._sampler_type.run_inference(
                    points,
                    self._samplers[gripper],
                    grasp_threshold=-1.0,
                    num_grasps=self._num_grasps,
                    topk_num_grasps=self._num_grasps,
                    max_tries=1,
                )
                if len(grasps) == 0:
                    return RawGrasps(poses=np.zeros((0, 4, 4)), scores=np.zeros(0))
                return RawGrasps(
                    poses=grasps.detach().cpu().numpy().astype(np.float64),
                    scores=scores.detach().cpu().numpy().astype(np.float64),
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise BackendOutOfMemory from None
