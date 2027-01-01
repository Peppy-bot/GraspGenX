"""The GraspGenX backend: one model on the GPU, one sampler for each served
gripper, and the GraspMoE planner on them.

GraspMoE joins two kinds of poses and scores both with the discriminator of
the model: the poses that the diffusion model samples, and box candidates,
which come down on the item from above along its oriented bounding box. A
box candidate needs to know which way is up, so the points of a request are
in a frame whose +Z axis points up.

A request with scene points gets only the poses that pass the scene test of
`scene.py`, and the model samples again when few pass.

`torch`, `graspgenx` and the scene test, which needs torch, are imported only
inside the constructor of `GraspGenXBackend`, so the rest of the service and
its tests run with no GPU.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np

from grasp_service.backend import BackendOutOfMemory, RawGrasps
from grasp_service.schemas import SceneCounts

logger = logging.getLogger(__name__)

BOX_CANDIDATE_YAWS = 12
BOX_CANDIDATE_SPACING_M = 0.02
TIPS_UNDER_TOP_M = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08)
LOWEST_TIPS_UNDER_ITEM_M = 0.001
TOP_PERCENTILE = 98.0

# With scene points, the diffusion model samples again until this many poses
# are free, this many passes at most.
ENOUGH_FREE_POSES = 100
MAX_PASSES = 3

WARM_UP_BALL_M = 0.04
WARM_UP_SHELL_M = 0.06


def warm_up_cloud(count: int, radius_m: float, seed: int = 0) -> np.ndarray:
    """`count` points on a sphere 0.5 m in front of the origin."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return (np.array([0.5, 0.0, 0.0]) + radius_m * directions).astype(np.float32)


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
        `dis/`), builds a sampler and the hand of the scene test for each
        gripper, then runs two requests for each gripper with
        `warm_up_points` object points and as many scene points: the first
        warms CUDA, the second is timed.

        `num_grasps` is the number of poses that the diffusion model samples
        in each pass. It is the same for each request, so a pass never leaves
        a value of a request on the shared model. The box candidates come on
        top of it, and their number follows the size of the item.
        """
        import torch

        from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
        from graspgenx.samplers.graspmoe import run_graspmoe
        from graspgenx.utils.checkpoint_io import load_model_cfg
        from graspgenx.x_grippers import resolve_gripper_asset_dir

        from grasp_service.hand import load_hand
        from grasp_service.scene import SceneTest

        # The import of graspgenx sets the root logger to INFO, and each pass
        # logs lines. The service logs one line for each request.
        logging.getLogger("graspgenx").setLevel(logging.WARNING)

        self._torch = torch
        self._sampler_type = GraspGenXSampler
        self._run_graspmoe = run_graspmoe
        self._scene_test_type = SceneTest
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
        self._hands = MappingProxyType(
            {
                name: load_hand(Path(resolve_gripper_asset_dir(name, str(assets_dir))))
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
        """For each gripper: the time of the first request and of the timed
        request, in seconds."""

    @property
    def openings(self) -> Mapping[str, float]:
        return self._openings

    @property
    def warm_inference_s(self) -> float:
        return max(timed for _, timed in self.warm_up_times.values())

    def _time_warm_passes(self, count: int) -> dict[str, tuple[float, float]]:
        # No hand reaches the ball through the shell, so no pose is free and
        # the request makes all its passes: the longest request.
        ball = warm_up_cloud(count, WARM_UP_BALL_M)
        shell = warm_up_cloud(count, WARM_UP_SHELL_M)
        times = {}
        for name in self._samplers:
            passes = []
            for _ in range(2):
                start = time.perf_counter()
                self.infer(name, ball, shell)
                passes.append(time.perf_counter() - start)
            times[name] = (passes[0], passes[1])
        return times

    def infer(
        self, gripper: str, points: np.ndarray, scene_points: np.ndarray | None = None
    ) -> RawGrasps:
        """One pass of GraspMoE on the (N, 3) float32 `points`: the poses of
        the diffusion model and the box candidates, each with the score of
        the discriminator. With `scene_points`, only the poses that pass the
        scene test, and more passes of the diffusion model when few pass.

        Raises `BackendOutOfMemory` when the GPU has no memory for the pass,
        after it frees the cached memory of torch.
        """
        torch = self._torch
        try:
            with torch.inference_mode():
                if scene_points is None:
                    return RawGrasps(*self._graspmoe_pass(gripper, points))
                return self._free_grasps(gripper, points, scene_points)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise BackendOutOfMemory from None

    def _free_grasps(
        self, gripper: str, points: np.ndarray, scene_points: np.ndarray
    ) -> RawGrasps:
        scene_test = self._scene_test_type(
            points,
            scene_points,
            self._hands[gripper],
            next(self.model.parameters()).device,
        )
        poses, scores = [], []
        passes = tested = moved_back = free = 0
        while passes < MAX_PASSES and free < ENOUGH_FREE_POSES:
            # The box candidates are the same in each pass.
            sample = self._graspmoe_pass if passes == 0 else self._diffusion_pass
            sampled, sampled_scores = sample(gripper, points)
            checked = scene_test.check(sampled)
            poses.append(checked.poses[checked.free])
            scores.append(sampled_scores[checked.free])
            passes += 1
            tested += len(sampled)
            moved_back += int(checked.moved_back.sum())
            free += int(checked.free.sum())
        return RawGrasps(
            poses=np.concatenate(poses),
            scores=np.concatenate(scores),
            scene=SceneCounts(
                scene_points=len(scene_points),
                item_points=scene_test.item_points,
                passes=passes,
                poses_tested=tested,
                poses_moved_back=moved_back,
                poses_free=free,
            ),
        )

    def _graspmoe_pass(
        self, gripper: str, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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
        return (
            np.concatenate([found["grasps_diff"], found["grasps_obb"]]).astype(
                np.float64
            ),
            np.concatenate([found["scores_diff"], found["scores_obb"]]).astype(
                np.float64
            ),
        )

    def _diffusion_pass(
        self, gripper: str, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        poses, scores = self._sampler_type.run_inference(
            points,
            self._samplers[gripper],
            grasp_threshold=-1.0,
            num_grasps=self._num_grasps,
            topk_num_grasps=self._num_grasps,
            max_tries=1,
        )
        # No pose at all comes as an empty tensor of one dimension.
        return (
            poses.cpu().numpy().astype(np.float64).reshape(-1, 4, 4),
            scores.cpu().numpy().astype(np.float64).reshape(-1),
        )
