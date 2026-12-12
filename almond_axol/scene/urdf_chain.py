"""Forward kinematics of the robot's URDF, in NumPy.

Enough to place a camera that rides the lift or an arm in the base frame:
the scene's posing (:mod:`.posing`) and the 3D view's camera poses
(:mod:`almond_axol.serve.scene_link`) use it.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..lidar.config import pose_matrix

# The links a URDF's base frame may be, in order of preference.
BASE_LINKS = ("floor", "jelly", "cart")
LIFT_JOINT = "lift"


@dataclass(frozen=True)
class _Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    mimic: tuple[str, float, float] | None


def _floats(text: str | None, default: str) -> list[float]:
    return [float(v) for v in (text or default).split()]


class UrdfChain:
    """Forward kinematics of a URDF's fixed, prismatic and revolute joints, in NumPy.

    Enough to place a link (a camera) that hangs from a lift or rides an arm.
    Revolute and continuous joints turn about their axis by the angle in
    ``q`` (radians); a joint missing from ``q`` is taken at zero. Mimic joints
    follow the joint they mimic.
    """

    def __init__(self, xml: str) -> None:
        root = ET.fromstring(xml)
        self.joints: dict[str, _Joint] = {}
        self._by_child: dict[str, _Joint] = {}
        for el in root.findall("joint"):
            origin = el.find("origin")
            xyz = _floats(origin.get("xyz") if origin is not None else None, "0 0 0")
            rpy = _floats(origin.get("rpy") if origin is not None else None, "0 0 0")
            axis_el = el.find("axis")
            axis = np.array(
                _floats(axis_el.get("xyz") if axis_el is not None else None, "1 0 0")
            )
            mimic_el = el.find("mimic")
            mimic = None
            if mimic_el is not None:
                mimic = (
                    str(mimic_el.get("joint")),
                    float(mimic_el.get("multiplier", "1")),
                    float(mimic_el.get("offset", "0")),
                )
            joint = _Joint(
                str(el.get("name")),
                str(el.get("type")),
                str(el.find("parent").get("link")),  # type: ignore[union-attr]
                str(el.find("child").get("link")),  # type: ignore[union-attr]
                pose_matrix(*xyz, *rpy),
                axis / (np.linalg.norm(axis) or 1.0),
                mimic,
            )
            self.joints[joint.name] = joint
            self._by_child[joint.child] = joint
        self.links = {str(el.get("name")) for el in root.findall("link")}

    @classmethod
    def load(cls, path: Path) -> UrdfChain:
        return cls(Path(path).read_text())

    @staticmethod
    def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
        """4x4 rotation by ``angle`` (rad) about the unit ``axis`` (Rodrigues)."""
        x, y, z = axis
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        out = np.eye(4)
        out[:3, :3] = (
            np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
        )
        return out

    def _value(self, joint: _Joint, q: dict[str, float]) -> float:
        if joint.mimic is not None:
            source, mult, offset = joint.mimic
            return q.get(source, 0.0) * mult + offset
        return q.get(joint.name, 0.0)

    def world(self, link: str, q: dict[str, float] | None = None) -> np.ndarray:
        """4x4 pose of ``link`` in the tree's root frame."""
        q = q or {}
        out = np.eye(4)
        seen = set()
        while link in self._by_child:
            if link in seen:
                raise ValueError(f"the URDF's joints loop at {link}")
            seen.add(link)
            joint = self._by_child[link]
            local = joint.origin.copy()
            if joint.kind == "prismatic":
                shift = np.eye(4)
                shift[:3, 3] = joint.axis * self._value(joint, q)
                local = local @ shift
            elif joint.kind in ("revolute", "continuous"):
                angle = self._value(joint, q)
                if angle:
                    local = local @ self._rotation(joint.axis, angle)
            out = local @ out
            link = joint.parent
        return out

    def relative(
        self, link: str, base: str, q: dict[str, float] | None = None
    ) -> np.ndarray:
        """4x4 pose of ``link`` in ``base``'s frame."""
        return np.linalg.inv(self.world(base, q)) @ self.world(link, q)


def lift_travel(path: Path, joint: str = LIFT_JOINT) -> float:
    """The lift joint's travel (m) in the URDF at ``path``, or 0 without one."""
    root = ET.fromstring(Path(path).read_text())
    for el in root.findall("joint"):
        if el.get("name") == joint:
            limit = el.find("limit")
            if limit is not None:
                return float(limit.get("upper", "0"))
    return 0.0
