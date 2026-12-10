"""Gripper profiles: the fixed transform from the gripper base frame of the
model to Peppy's grasp frame, one file for each gripper.

The files are `gripper_profiles/<gripper name>.toml`. Each holds one key,
`base_to_grasp`, a rigid 4x4 transform (see `conversion.py`).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROFILES_DIR = Path(__file__).parent / "gripper_profiles"
# The largest error of a rotation entry that still counts as rigid.
RIGID_TOLERANCE = 1e-6


class ProfileError(ValueError):
    """A gripper profile is missing or cannot be used."""


@dataclass(frozen=True)
class GripperProfile:
    name: str
    base_to_grasp: np.ndarray
    """A read-only rigid 4x4 transform."""


def known_profile_names(folder: Path = PROFILES_DIR) -> list[str]:
    return sorted(path.stem for path in folder.glob("*.toml"))


def rigid_transform(value: object) -> np.ndarray:
    """`value` as a read-only 4x4 float64 array. Raises `ProfileError` when it
    is not a rigid transform: a rotation with determinant +1 and a last row
    of `[0, 0, 0, 1]`."""
    try:
        matrix = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ProfileError("base_to_grasp is not a 4x4 table of numbers") from None
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ProfileError("base_to_grasp is not a 4x4 table of finite numbers")
    rotation = matrix[:3, :3]
    if not (
        np.allclose(rotation.T @ rotation, np.eye(3), atol=RIGID_TOLERANCE)
        and np.isclose(np.linalg.det(rotation), 1.0, atol=RIGID_TOLERANCE)
        and np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])
    ):
        raise ProfileError("base_to_grasp is not a rigid transform")
    matrix.flags.writeable = False
    return matrix


def load_profile(path: Path) -> GripperProfile:
    """The profile in `path`. Its name is the name of the file."""
    with path.open("rb") as file:
        table = tomllib.load(file)
    if set(table) != {"base_to_grasp"}:
        raise ProfileError(f"{path.name} must hold base_to_grasp and no other key")
    try:
        transform = rigid_transform(table["base_to_grasp"])
    except ProfileError as error:
        raise ProfileError(f"{path.name}: {error}") from None
    return GripperProfile(name=path.stem, base_to_grasp=transform)


def load_profiles(
    names: list[str], folder: Path = PROFILES_DIR
) -> dict[str, GripperProfile]:
    """The profile of each gripper in `names`. Raises `ProfileError`, with the
    names of the known profiles, for a gripper that has no profile."""
    known = known_profile_names(folder)
    missing = [name for name in names if name not in known]
    if missing:
        raise ProfileError(
            f"no gripper profile for {', '.join(missing)}; the known profiles "
            f"are {', '.join(known) or 'none'}"
        )
    return {name: load_profile(folder / f"{name}.toml") for name in names}
