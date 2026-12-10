"""The gripper profiles and their loader."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from grasp_service.profiles import (
    PROFILES_DIR,
    ProfileError,
    known_profile_names,
    load_profile,
    load_profiles,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def write_profile(folder: Path, name: str, rows) -> Path:
    text = "base_to_grasp = [\n"
    text += "".join(f"    {[float(v) for v in row]},\n" for row in rows)
    path = folder / f"{name}.toml"
    path.write_text(text + "]\n")
    return path


def test_the_openarm_v2_transform_is_the_base_rotation_times_the_urdf_tcp_joint():
    config = REPO_ROOT / "assets" / "proc_grippers" / "openarm_v2" / "config.json"
    base_rotation = np.array(json.loads(config.read_text())["base_rotation"])
    tcp_joint = np.eye(4)
    tcp_joint[:3, :3] = rotation_y(math.pi)
    tcp_joint[:3, 3] = (-0.0014, 0.0, -0.16)
    [profile] = load_profiles(["openarm_v2"]).values()
    np.testing.assert_allclose(
        base_rotation @ tcp_joint, profile.base_to_grasp, atol=1e-12
    )


def test_each_profile_file_loads_and_names_its_own_file():
    names = known_profile_names()
    assert "openarm_v2" in names
    for name in names:
        profile = load_profile(PROFILES_DIR / f"{name}.toml")
        assert profile.name == name
        assert profile.base_to_grasp.shape == (4, 4)
        assert not profile.base_to_grasp.flags.writeable


@pytest.mark.parametrize(
    "rows",
    [
        np.diag([2.0, 1.0, 1.0, 1.0]),  # a scale
        np.diag([-1.0, 1.0, 1.0, 1.0]),  # a mirror
        [[1.0, 0.1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],  # a shear
        [[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0.5, 1]],  # last row
        np.eye(3),  # not 4x4
    ],
)
def test_a_transform_that_is_not_rigid_is_refused(tmp_path, rows):
    path = write_profile(tmp_path, "bent", rows)
    with pytest.raises(ProfileError, match="^bent.toml: base_to_grasp is not a"):
        load_profile(path)
    with pytest.raises(ProfileError, match="^bent.toml"):
        load_profiles(["bent"], folder=tmp_path)


def test_a_gripper_with_no_profile_is_refused_with_the_known_names(tmp_path):
    write_profile(tmp_path, "first", np.eye(4))
    write_profile(tmp_path, "second", np.eye(4))
    words = "^no gripper profile for third; the known profiles are first, second$"
    with pytest.raises(ProfileError, match=words):
        load_profiles(["first", "third"], folder=tmp_path)
    assert set(load_profiles(["second", "first"], folder=tmp_path)) == {
        "first",
        "second",
    }
