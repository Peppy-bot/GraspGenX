"""The shape of a gripper's hand, for the scene test of `scene.py`.

It is built at start from the files that the gripper asset already has, the
`gripper.urdf`, its collision meshes and `config.json`, so no other file has
to be kept in step with them. The URDF gives the links at `OPENINGS` jaw
openings, from closed to open, and points are spread on their surfaces.

The frame is the gripper base of the model: +Z along the approach and +X
along the axis that the jaws close on.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
import trimesh.transformations as tra

OPENINGS = 6
POINT_SPACING_M = 0.005
# The part of the fingers that holds an item: this far from the tips, along
# the approach.
PAD_LENGTH_M = 0.04
# The part of the fingers between which the free width is read: this far from
# the tips, and this far to each side of the middle of the finger.
JAW_WIDTH_LENGTH_M = 0.03
JAW_WIDTH_HALF_SIDE_M = 0.01


class HandError(ValueError):
    """The files of a gripper give no hand shape."""


@dataclass(frozen=True)
class Hand:
    """Points on the surface of a hand, for each of its jaw openings.

    The hand at opening `i` has the points whose `first_opening` is `i` or
    less: the palm, the fingers at that opening and at each smaller one. So
    it holds the whole way of the fingers when the jaws shut.
    """

    points: np.ndarray
    """(M, 3) float32, in metres."""
    first_opening: np.ndarray
    """(M,) int64."""
    jaw_widths: np.ndarray
    """The free width in metres between the jaws at each opening."""
    pad_half_width_m: float
    """Half the width of a finger, across the closing axis."""
    tips_m: float
    """How deep the finger tips reach along the approach, at the opening
    where they reach deepest."""


def _numbers(text: str) -> np.ndarray:
    return np.array([float(number) for number in text.split()])


def _origin(element: ET.Element) -> np.ndarray:
    """The transform of the `<origin>` of a joint or a collision element."""
    origin = element.find("origin")
    if origin is None:
        return np.eye(4)
    transform = tra.euler_matrix(*_numbers(origin.get("rpy", "0 0 0")))
    transform[:3, 3] = _numbers(origin.get("xyz", "0 0 0"))
    return transform


def _joint_value(joint: ET.Element, joints: Mapping[str, float]) -> float:
    """The value of a joint: its own in `joints`, else that of the joint it
    follows (`<mimic>`)."""
    name, mimic = joint.get("name"), joint.find("mimic")
    if name in joints:
        return joints[name]
    if mimic is None or mimic.get("joint") not in joints:
        raise HandError(f"config.json has no value for the joint {name}")
    followed = joints[mimic.get("joint")]
    return float(mimic.get("multiplier", 1)) * followed + float(mimic.get("offset", 0))


def _motion(joint: ET.Element, joints: Mapping[str, float]) -> np.ndarray:
    """The transform that a joint adds at the joint values `joints`."""
    kind = joint.get("type")
    if kind == "fixed":
        return np.eye(4)
    value = _joint_value(joint, joints)
    axis = joint.find("axis")
    axis = np.array([1.0, 0.0, 0.0]) if axis is None else _numbers(axis.get("xyz"))
    if kind in ("revolute", "continuous"):
        return tra.rotation_matrix(value, axis)
    if kind == "prismatic":
        return tra.translation_matrix(value * axis / np.linalg.norm(axis))
    raise HandError(f"the joint {joint.get('name')} is of the kind {kind}")


class _Links:
    """The links of a URDF and the collision mesh of each."""

    def __init__(self, urdf: Path):
        robot = ET.parse(urdf).getroot()
        self._joint_above = {
            joint.find("child").get("link"): joint for joint in robot.findall("joint")
        }
        self._meshes = {
            link.get("name"): [
                self._mesh(collision, urdf.parent)
                for collision in link.findall("collision")
            ]
            for link in robot.findall("link")
        }

    @staticmethod
    def _mesh(collision: ET.Element, folder: Path) -> trimesh.Trimesh:
        shape = collision.find("geometry/mesh")
        if shape is None:
            raise HandError("a collision element of the URDF has no mesh")
        mesh = trimesh.load(folder / shape.get("filename"), force="mesh")
        mesh.apply_scale(_numbers(shape.get("scale", "1 1 1")))
        return mesh.apply_transform(_origin(collision))

    def _is_moved(self, link: str) -> bool:
        joint = self._joint_above.get(link)
        if joint is None:
            return False
        return joint.get("type") != "fixed" or self._is_moved(
            joint.find("parent").get("link")
        )

    def _pose(self, link: str, joints: Mapping[str, float]) -> np.ndarray:
        joint = self._joint_above.get(link)
        if joint is None:
            return np.eye(4)
        above = self._pose(joint.find("parent").get("link"), joints)
        return above @ _origin(joint) @ _motion(joint, joints)

    def mesh(self, joints: Mapping[str, float], *, fingers: bool) -> trimesh.Trimesh:
        """The links that the joints move (`fingers`) or the other links, as
        one mesh, at the joint values `joints`."""
        parts = [
            mesh.copy().apply_transform(self._pose(link, joints))
            for link, meshes in self._meshes.items()
            if self._is_moved(link) == fingers
            for mesh in meshes
        ]
        if not parts:
            raise HandError(f"the URDF has no mesh {'on' if fingers else 'off'} a jaw")
        return trimesh.util.concatenate(parts)


def _surface_points(mesh: trimesh.Trimesh) -> np.ndarray:
    count = int(round(mesh.area / POINT_SPACING_M**2))
    return trimesh.sample.sample_surface(mesh, count, seed=0)[0].astype(np.float32)


def _jaw_width(fingers: trimesh.Trimesh) -> float:
    """The free width between the ends of `fingers`, read on the cut mesh: a
    large triangle can come nearer to the middle than each of its corners in
    the part that is read."""
    start = fingers.bounds[1, 2] - JAW_WIDTH_LENGTH_M
    side = JAW_WIDTH_HALF_SIDE_M
    ends = fingers.slice_plane(
        plane_origin=[[0, 0, start], [0, -side, 0], [0, side, 0]],
        plane_normal=[[0, 0, 1], [0, 1, 0], [0, -1, 0]],
    )
    if ends.is_empty:
        raise HandError("the fingers have no surface in the middle of their ends")
    return 2.0 * float(np.abs(ends.vertices[:, 0]).min())


def load_hand(asset: Path) -> Hand:
    """The hand of the gripper asset folder `asset`.

    Raises `HandError` for a URDF with a collision shape that is not a mesh,
    a joint of an unknown kind or with no value, no finger, or fingers whose
    ends give no width.
    """
    config = json.loads((asset / "config.json").read_text())
    base = np.array(config.get("base_rotation", np.eye(4)))
    links = _Links(asset / "gripper.urdf")
    closed, opened = config["close"], config["open"]
    fingers = [
        links.mesh(
            {
                name: closed[name] + share * (opened[name] - closed[name])
                for name in opened
            },
            fingers=True,
        ).apply_transform(base)
        for share in np.linspace(0.0, 1.0, OPENINGS)
    ]
    palm = links.mesh(closed, fingers=False).apply_transform(base)
    parts = [_surface_points(palm), *map(_surface_points, fingers)]
    return Hand(
        points=np.concatenate(parts),
        first_opening=np.repeat(
            [0, *range(OPENINGS)], [len(points) for points in parts]
        ),
        jaw_widths=np.array([_jaw_width(mesh) for mesh in fingers]),
        pad_half_width_m=config["sweep_volume"]["extents"][1] / 2.0,
        tips_m=max(float(mesh.bounds[1, 2]) for mesh in fingers),
    )
