"""The scene test: which poses leave the hand free of the points around the
item, and how far back a pose that does not is free.

The scene points near the item are the item itself. Every other scene point
is an obstacle, what the item stands on among them: the test knows no table
and no height. The hand of the test is `Hand` of `hand.py`, and the distances
come from `Clearance` of `clearance.py`.

Each pose is a (4, 4) transform of the gripper base of the model: +Z along
the approach and +X along the axis that the jaws close on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

from grasp_service.clearance import Clearance
from grasp_service.hand import PAD_LENGTH_M, Hand

ITEM_GAP_M = 0.01
HAND_GAP_M = 0.01
TIP_GAP_M = 0.004
JAW_MARGIN_M = 0.02
WAY_IN_M = (0.03, 0.06)
BACK_STEP_M = 0.005
BACK_STEPS = 6
LEAST_ITEM_POINTS = 20
POSES_A_BATCH = 384


@dataclass(frozen=True)
class CheckedPoses:
    """What the scene test makes of K poses."""

    poses: np.ndarray
    """(K, 4, 4). A pose that is free only farther back stands there."""
    free: np.ndarray
    """(K,) booleans: the pose stays."""
    moved_back: np.ndarray
    """(K,) booleans: the pose stays at a place farther back."""


def _back(poses: torch.Tensor, distance_m: torch.Tensor | float) -> torch.Tensor:
    """(..., 4, 4) `poses` moved back along their approach."""
    moved = poses.clone()
    moved[..., :3, 3] -= distance_m * moved[..., :3, 2]
    return moved


class SceneTest:
    """The scene test of one request."""

    def __init__(
        self,
        object_points: np.ndarray,
        scene_points: np.ndarray,
        hand: Hand,
        device: torch.device,
    ):
        """`object_points` and `scene_points` are (N, 3) arrays in one frame.

        A scene point that no hand around the item can reach is left out, so
        a far point does not make the grid large.
        """
        distance, _ = cKDTree(object_points).query(scene_points)
        is_item = distance < ITEM_GAP_M
        self.item_points = int(is_item.sum())
        hand_reach = 2.0 * float(np.linalg.norm(hand.points, axis=1).max())
        reach = hand_reach + BACK_STEPS * BACK_STEP_M + max(WAY_IN_M) + HAND_GAP_M
        obstacles = scene_points[~is_item & (distance < reach)]
        self._clearance = (
            Clearance(obstacles, HAND_GAP_M, device) if len(obstacles) else None
        )
        self._device = device
        self._item = self._tensor(object_points)
        self._jaw_widths = self._tensor(hand.jaw_widths)
        self._pad_half_width = hand.pad_half_width_m
        self._tips = hand.tips_m
        # The tips may come to TIP_GAP_M of what lies ahead of them, so the
        # test takes them that much shorter.
        points = hand.points.copy()
        points[:, 2] = points[:, 2].clip(max=hand.tips_m - (HAND_GAP_M - TIP_GAP_M))
        self._hand = torch.as_tensor(points, dtype=torch.float32, device=device)
        self._first_opening = torch.as_tensor(hand.first_opening, device=device)

    def _tensor(self, values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(values, dtype=torch.float64, device=self._device)

    def check(self, poses: np.ndarray) -> CheckedPoses:
        """Checks (K, 4, 4) `poses`. A pose that is not free moves back along
        its approach in steps of `BACK_STEP_M`, to the first place where it
        is free and `LEAST_ITEM_POINTS` points of the item are between the
        pads."""
        if self._clearance is None:
            stays = np.ones(len(poses), dtype=bool)
            return CheckedPoses(poses, stays, ~stays)
        checked = self._tensor(poses).clone()
        free = self._free(checked, least_item_points=0)
        blocked = torch.nonzero(~free)[:, 0]
        back_m = self._tensor(BACK_STEP_M * np.arange(1, BACK_STEPS + 1))
        places = _back(
            checked[blocked, None].expand(-1, BACK_STEPS, -1, -1), back_m[:, None]
        )
        fits = self._free(places.reshape(-1, 4, 4), LEAST_ITEM_POINTS)
        fits = fits.reshape(-1, BACK_STEPS)
        found, first = fits.any(dim=1), fits.int().argmax(dim=1)
        moved = torch.zeros_like(free)
        moved[blocked[found]] = True
        checked[moved] = places[found, first[found]]
        return CheckedPoses(
            checked.cpu().numpy(), (free | moved).cpu().numpy(), moved.cpu().numpy()
        )

    def _free(self, poses: torch.Tensor, least_item_points: int) -> torch.Tensor:
        """For each pose: enough points of the item are between the pads, and
        the hand is free there and on its way in."""
        free = [torch.zeros(0, dtype=torch.bool, device=self._device)]
        for batch in poses.split(POSES_A_BATCH):
            item_points, openings = self._between_pads(batch)
            stays = item_points >= least_item_points
            for back_m in (0.0, *WAY_IN_M):
                left = torch.nonzero(stays)[:, 0]
                stays[left] = self._hand_is_free(
                    _back(batch[left], back_m), openings[left]
                )
            free.append(stays)
        return torch.cat(free)

    def _between_pads(self, poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For each pose: how many points of the item lie between the pads,
        and the opening of the jaws."""
        local = torch.einsum(
            "kpi,kij->kpj", self._item - poses[:, None, :3, 3], poses[:, :3, :3]
        )
        closing, across, depth = local.unbind(dim=-1)
        between = (
            (across.abs() <= self._pad_half_width)
            & (depth >= self._tips - PAD_LENGTH_M)
            & (depth <= self._tips)
        )
        item_width = 2.0 * torch.where(between, closing.abs(), 0.0).amax(dim=1)
        return between.sum(dim=1), self._opening(item_width + 2.0 * JAW_MARGIN_M)

    def _opening(self, width_m: torch.Tensor) -> torch.Tensor:
        """For each width: the first opening from closed whose jaws are that
        wide, else the widest one. The widths of a gripper need not rise from
        one opening to the next."""
        wide_enough = self._jaw_widths >= width_m[:, None]
        return torch.where(
            wide_enough.any(dim=1),
            wide_enough.int().argmax(dim=1),
            self._jaw_widths.argmax(),
        )

    def _hand_is_free(
        self, poses: torch.Tensor, openings: torch.Tensor
    ) -> torch.Tensor:
        """For each pose: no point of the hand at its opening is nearer than
        `HAND_GAP_M` to an obstacle."""
        poses = poses.float()
        points = torch.einsum("kij,mj->kmi", poses[:, :3, :3], self._hand)
        points += poses[:, None, :3, 3]
        in_hand = self._first_opening <= openings[:, None]
        near, unsure = self._clearance.by_cell(points)
        hit = (near & in_hand).any(dim=1)
        unsure &= in_hand & ~hit[:, None]
        pose = torch.nonzero(unsure)[:, 0]
        hit[pose[self._clearance.exact(points[unsure])]] = True
        return ~hit
