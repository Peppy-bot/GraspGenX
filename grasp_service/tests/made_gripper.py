"""A gripper asset that a test writes: a palm and two jaws that slide, each a
box, as a URDF with the joint of the second jaw as a mimic of the first."""

import json
from pathlib import Path

import trimesh

PALM_M = (0.10, 0.06, 0.10)
FINGER_M = (0.015, 0.05, 0.07)
TIPS_M = PALM_M[2] + FINGER_M[2]
OPEN_WIDTH_M = 0.12

URDF = f"""<robot name="made">
  <link name="palm">
    <collision>
      <origin xyz="0 0 {PALM_M[2] / 2}"/>
      <geometry><mesh filename="palm.stl"/></geometry>
    </collision>
  </link>
  <link name="right">
    <collision><geometry><mesh filename="finger.stl"/></geometry></collision>
  </link>
  <link name="left">
    <collision><geometry><mesh filename="finger.stl"/></geometry></collision>
  </link>
  <joint name="right_jaw" type="prismatic">
    <origin xyz="{FINGER_M[0] / 2} 0 {PALM_M[2] + FINGER_M[2] / 2}"/>
    <parent link="palm"/><child link="right"/><axis xyz="1 0 0"/>
  </joint>
  <joint name="left_jaw" type="prismatic">
    <origin xyz="{-FINGER_M[0] / 2} 0 {PALM_M[2] + FINGER_M[2] / 2}"/>
    <parent link="palm"/><child link="left"/><axis xyz="1 0 0"/>
    <mimic joint="right_jaw" multiplier="-1"/>
  </joint>
</robot>
"""


def write_gripper(folder: Path, urdf: str = URDF, **config) -> Path:
    """Writes the asset to `folder`, with the changes `config` of its
    config.json, and gives the folder back."""
    trimesh.creation.box(extents=PALM_M).export(folder / "palm.stl")
    trimesh.creation.box(extents=FINGER_M).export(folder / "finger.stl")
    (folder / "gripper.urdf").write_text(urdf)
    made = {
        "close": {"right_jaw": 0.0},
        "open": {"right_jaw": OPEN_WIDTH_M / 2},
        "sweep_volume": {"extents": [OPEN_WIDTH_M, FINGER_M[1], 0.05]},
    }
    (folder / "config.json").write_text(json.dumps(made | config))
    return folder
