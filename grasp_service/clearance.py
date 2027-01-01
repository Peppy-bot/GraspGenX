"""Whether a point is nearer than a set distance to an obstacle point, for
the millions of hand points of one request.

`Clearance` builds a grid of distances one time for a request, and each hand
point reads its cell. The cells decide almost every point, and a KD-tree
gives the exact distance of the rest, so the answer is the exact one.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import cKDTree

CELL_M = 0.0025
OBSTACLES_A_BATCH = 1024
# More than the rounding of a float32 coordinate in metres.
ROUNDING_M = 1e-6


class Clearance:
    """The obstacle points of a request and the distance `reach_m`.

    Each grid cell holds the distance from its centre to the nearest
    obstacle. A point is at most half a cell diagonal (`slack`) from the
    centre of its cell, so the cell decides the point unless its distance is
    within `slack` of the reach.
    """

    def __init__(self, obstacles: np.ndarray, reach_m: float, device: torch.device):
        """`obstacles` is (N, 3), with N at least 1."""
        self._tree = cKDTree(obstacles)
        self._reach = reach_m
        self._slack = 0.5 * math.sqrt(3.0) * CELL_M + ROUNDING_M
        points = torch.as_tensor(obstacles, dtype=torch.float32, device=device)
        margin = reach_m + CELL_M
        self._origin = points.amin(dim=0) - margin
        size = points.amax(dim=0) + margin - self._origin
        self._shape = torch.ceil(size / CELL_M).long() + 1
        self._grid = torch.full((int(self._shape.prod()),), torch.inf, device=device)
        self._fill(points)

    def _fill(self, points: torch.Tensor) -> None:
        span = math.ceil((self._reach + self._slack) / CELL_M)
        steps = torch.arange(-span, span + 1, device=points.device)
        around = torch.cartesian_prod(steps, steps, steps)
        for batch in points.split(OBSTACLES_A_BATCH):
            cells = self._cells(batch)[:, None, :] + around
            centres = (cells + 0.5) * CELL_M + self._origin
            distance = torch.linalg.vector_norm(centres - batch[:, None, :], dim=-1)
            inside = self._inside(cells)
            self._grid.scatter_reduce_(
                0, self._index(cells[inside]), distance[inside], "amin"
            )

    def _cells(self, points: torch.Tensor) -> torch.Tensor:
        return torch.floor((points - self._origin) / CELL_M).long()

    def _inside(self, cells: torch.Tensor) -> torch.Tensor:
        return ((cells >= 0) & (cells < self._shape)).all(dim=-1)

    def _index(self, cells: torch.Tensor) -> torch.Tensor:
        x, y, z = cells.unbind(dim=-1)
        return (x * self._shape[1] + y) * self._shape[2] + z

    def by_cell(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For each (..., 3) point, from its cell alone: an obstacle is
        nearer than the reach, and the cell cannot tell."""
        cells = self._cells(points)
        index = self._index(cells).clamp(0, len(self._grid) - 1)
        distance = torch.where(self._inside(cells), self._grid[index], torch.inf)
        near = distance < self._reach - self._slack
        return near, (distance < self._reach + self._slack) & ~near

    def exact(self, points: torch.Tensor) -> torch.Tensor:
        """For each (N, 3) point: an obstacle is nearer than the reach."""
        distance, _ = self._tree.query(
            points.cpu().numpy(), distance_upper_bound=self._reach, workers=-1
        )
        return torch.as_tensor(np.isfinite(distance), device=points.device)
