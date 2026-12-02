"""The robot's URDF as a transform tree, in plain numpy.

The MCAP recorder publishes the tree the way ROS's ``robot_state_publisher``
does: each fixed joint once on ``/tf_static`` and each moving joint on
``/tf`` whenever its value changes, as the transform from the joint's parent
link to its child link. It also computes end-effector poses by chaining those
transforms. Doing it here keeps JAX and the IK model out of the recorder
process.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def rpy_from_matrix(rotation: np.ndarray) -> tuple[float, float, float]:
    """URDF ``(roll, pitch, yaw)`` of a rotation matrix (inverse of
    :func:`rpy_matrix`)."""
    m = rotation
    sp = -float(m[2, 0])
    if abs(sp) < 1.0 - 1e-12:
        pitch = math.asin(sp)
        roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    else:  # pitch at +-90 degrees: only roll - yaw (or + yaw) is defined
        pitch = math.copysign(math.pi / 2, sp)
        roll = 0.0
        yaw = math.atan2(-float(m[0, 1]), float(m[1, 1]))
    return roll, pitch, yaw


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def quaternion_xyzw(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Unit quaternion ``(x, y, z, w)`` with ``w >= 0`` for a rotation matrix."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if w < 0.0:
        norm = -norm
    return (x / norm, y / norm, z / norm, w / norm)


def pose7(transform: np.ndarray) -> tuple[float, ...]:
    """``[x, y, z, qx, qy, qz, qw]`` for a 4x4 transform."""
    t = transform[:3, 3]
    return (float(t[0]), float(t[1]), float(t[2]), *quaternion_xyzw(transform[:3, :3]))


# Batched forms of the helpers above, for the recorder's 240 Hz joint feed
# (see JointSet). Same formulas, so the results match the per-sample helpers
# to rounding.


def quaternions_xyzw(rotations: np.ndarray) -> np.ndarray:
    """:func:`quaternion_xyzw` for each rotation: ``(n, 3, 3)`` -> ``(n, 4)``."""
    m = rotations
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    trace = m00 + m11 + m22
    # The branch quaternion_xyzw takes for each sample (NaN falls through to
    # the last one, as there).
    b0 = trace > 0.0
    b1 = ~b0 & (m00 > m11) & (m00 > m22)
    b2 = ~b0 & ~b1 & (m11 > m22)
    b3 = ~(b0 | b1 | b2)
    out = np.empty((len(m), 4))  # x, y, z, w
    with np.errstate(invalid="ignore", divide="ignore"):
        if b0.any():
            s = np.sqrt(trace[b0] + 1.0) * 2.0
            out[b0, 3] = 0.25 * s
            out[b0, 0] = (m21[b0] - m12[b0]) / s
            out[b0, 1] = (m02[b0] - m20[b0]) / s
            out[b0, 2] = (m10[b0] - m01[b0]) / s
        if b1.any():
            s = np.sqrt(1.0 + m00[b1] - m11[b1] - m22[b1]) * 2.0
            out[b1, 3] = (m21[b1] - m12[b1]) / s
            out[b1, 0] = 0.25 * s
            out[b1, 1] = (m01[b1] + m10[b1]) / s
            out[b1, 2] = (m02[b1] + m20[b1]) / s
        if b2.any():
            s = np.sqrt(1.0 + m11[b2] - m00[b2] - m22[b2]) * 2.0
            out[b2, 3] = (m02[b2] - m20[b2]) / s
            out[b2, 0] = (m01[b2] + m10[b2]) / s
            out[b2, 1] = 0.25 * s
            out[b2, 2] = (m12[b2] + m21[b2]) / s
        if b3.any():
            s = np.sqrt(1.0 + m22[b3] - m00[b3] - m11[b3]) * 2.0
            out[b3, 3] = (m10[b3] - m01[b3]) / s
            out[b3, 0] = (m02[b3] + m20[b3]) / s
            out[b3, 1] = (m12[b3] + m21[b3]) / s
            out[b3, 2] = 0.25 * s
        x, y, z, w = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        norm = np.sqrt(x * x + y * y + z * z + w * w)
        norm = np.where(w < 0.0, -norm, norm)
        return out / norm[:, None]


def poses7(transforms: np.ndarray) -> np.ndarray:
    """:func:`pose7` for each transform: ``(n, 4, 4)`` -> ``(n, 7)``."""
    return np.concatenate(
        [transforms[:, :3, 3], quaternions_xyzw(transforms[:, :3, :3])], axis=1
    )


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray  # unit 3-vector
    lower: float | None
    upper: float | None
    mimic: tuple[str, float, float] | None  # (joint, multiplier, offset)

    @property
    def moving(self) -> bool:
        return self.type in ("revolute", "continuous", "prismatic")

    def transform(self, q: float) -> np.ndarray:
        """Parent link to child link at joint value ``q``."""
        if not self.moving:
            return self.origin
        out = self.origin.copy()
        if self.type == "prismatic":
            out[:3, 3] += self.origin[:3, :3] @ (self.axis * q)
        else:
            out[:3, :3] = self.origin[:3, :3] @ axis_angle_matrix(self.axis, q)
        return out


def _floats(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text:
        return default
    return tuple(float(v) for v in text.split())


class UrdfTree:
    """Joints and links of one URDF."""

    def __init__(self, xml_text: str) -> None:
        root = ElementTree.fromstring(xml_text)
        self.xml = xml_text
        self.joints: dict[str, UrdfJoint] = {}
        self.parent_joint: dict[str, UrdfJoint] = {}
        links = {link.get("name") for link in root.findall("link")}
        for el in root.findall("joint"):
            origin_el = el.find("origin")
            xyz = _floats(
                origin_el.get("xyz") if origin_el is not None else None, (0.0,) * 3
            )
            rpy = _floats(
                origin_el.get("rpy") if origin_el is not None else None, (0.0,) * 3
            )
            origin = np.eye(4)
            origin[:3, :3] = rpy_matrix(*rpy)
            origin[:3, 3] = xyz
            axis_el = el.find("axis")
            axis = np.array(
                _floats(
                    axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0)
                )
            )
            norm = float(np.linalg.norm(axis))
            axis = axis / norm if norm > 0 else np.array([1.0, 0.0, 0.0])
            limit = el.find("limit")
            lower = upper = None
            if limit is not None:
                lower = float(limit.get("lower")) if limit.get("lower") else None
                upper = float(limit.get("upper")) if limit.get("upper") else None
            mimic_el = el.find("mimic")
            mimic = None
            if mimic_el is not None:
                mimic = (
                    str(mimic_el.get("joint")),
                    float(mimic_el.get("multiplier", "1")),
                    float(mimic_el.get("offset", "0")),
                )
            joint = UrdfJoint(
                name=str(el.get("name")),
                type=str(el.get("type")),
                parent=str(el.find("parent").get("link")),  # type: ignore[union-attr]
                child=str(el.find("child").get("link")),  # type: ignore[union-attr]
                origin=origin,
                axis=axis,
                lower=lower,
                upper=upper,
                mimic=mimic,
            )
            self.joints[joint.name] = joint
            self.parent_joint[joint.child] = joint
        children = set(self.parent_joint)
        roots = sorted(link for link in links if link not in children)
        self.root = roots[0] if roots else ""
        self.links = links

    @classmethod
    def load(cls, path: Path) -> UrdfTree:
        return cls(Path(path).read_text())

    def has_link(self, link: str) -> bool:
        return link in self.links

    def value(self, joint: UrdfJoint, q: Mapping[str, float]) -> float:
        """A joint's value, following ``<mimic>``; zero when not given."""
        if joint.mimic is not None:
            source, multiplier, offset = joint.mimic
            return float(q.get(source, 0.0)) * multiplier + offset
        return float(q.get(joint.name, 0.0))

    def static_transforms(self) -> list[tuple[str, str, np.ndarray]]:
        """``(parent, child, transform)`` for every fixed joint."""
        return [
            (j.parent, j.child, j.origin) for j in self.joints.values() if not j.moving
        ]

    def moving_joints(self) -> list[UrdfJoint]:
        return [j for j in self.joints.values() if j.moving]

    def path(self, base: str, tip: str) -> list[UrdfJoint]:
        """Joints from ``base`` down to ``tip`` (``tip`` must hang below ``base``)."""
        chain: list[UrdfJoint] = []
        link = tip
        while link != base:
            joint = self.parent_joint.get(link)
            if joint is None:
                raise KeyError(f"{tip} does not hang below {base}")
            chain.append(joint)
            link = joint.parent
        chain.reverse()
        return chain

    def fk(self, base: str, tip: str, q: Mapping[str, float]) -> np.ndarray:
        """``tip``'s pose in ``base``'s frame for joint values ``q``."""
        out = np.eye(4)
        for joint in self.path(base, tip):
            out = out @ joint.transform(self.value(joint, q))
        return out


class JointSet:
    """Fixed joints of a tree, posed for many samples at once.

    The recorder poses the arms 240 times a second. Done one joint and one
    sample at a time that is a few hundred small numpy calls per sample, too
    slow for the CPU the recorder gets on an 8-core Jetson. Here every joint
    of every sample in a batch goes through the same few calls. The formulas
    are :meth:`UrdfJoint.transform`'s and :func:`axis_angle_matrix`'s.
    """

    def __init__(self, joints: list[UrdfJoint]) -> None:
        self.joints = list(joints)
        self.index = {j.name: i for i, j in enumerate(self.joints)}
        self._origin_r = np.array([j.origin[:3, :3] for j in self.joints]).reshape(
            -1, 3, 3
        )
        self._origin_t = np.array([j.origin[:3, 3] for j in self.joints]).reshape(-1, 3)
        axes = np.array([j.axis for j in self.joints]).reshape(-1, 3)
        self._x, self._y, self._z = axes[:, 0], axes[:, 1], axes[:, 2]
        self._revolute = np.array(
            [j.type in ("revolute", "continuous") for j in self.joints], dtype=bool
        )
        prismatic = np.array([j.type == "prismatic" for j in self.joints], dtype=bool)
        # A prismatic joint moves its child along origin_rotation @ axis.
        self._slide = np.where(
            prismatic[:, None], np.einsum("jab,jb->ja", self._origin_r, axes), 0.0
        )
        self._sources = []
        for j in self.joints:
            if j.mimic is not None:
                self._sources.append(j.mimic)
            else:
                self._sources.append((j.name, 1.0, 0.0))

    def values(self, q: Mapping[str, np.ndarray], n: int) -> np.ndarray:
        """Each joint's value per sample, ``(n, J)``, following ``<mimic>``;
        a joint missing from ``q`` is zero, as in :meth:`UrdfTree.value`."""
        out = np.zeros((n, len(self.joints)))
        for i, (source, multiplier, offset) in enumerate(self._sources):
            given = q.get(source)
            if given is None:
                out[:, i] = offset
            elif multiplier == 1.0 and offset == 0.0:
                out[:, i] = given
            else:
                out[:, i] = given * multiplier + offset
        return out

    def transforms(self, values: np.ndarray) -> np.ndarray:
        """Parent link to child link for each sample and joint: ``(n, J)`` ->
        ``(n, J, 4, 4)``."""
        n, count = values.shape
        x, y, z = self._x, self._y, self._z
        c, s = np.cos(values), np.sin(values)
        t = 1.0 - c
        rot = np.empty((n, count, 3, 3))
        rot[..., 0, 0] = t * x * x + c
        rot[..., 0, 1] = t * x * y - s * z
        rot[..., 0, 2] = t * x * z + s * y
        rot[..., 1, 0] = t * x * y + s * z
        rot[..., 1, 1] = t * y * y + c
        rot[..., 1, 2] = t * y * z - s * x
        rot[..., 2, 0] = t * x * z - s * y
        rot[..., 2, 1] = t * y * z + s * x
        rot[..., 2, 2] = t * z * z + c
        rot[:, ~self._revolute] = np.eye(3)
        out = np.zeros((n, count, 4, 4))
        out[..., :3, :3] = self._origin_r @ rot
        out[..., :3, 3] = self._origin_t + self._slide * values[..., None]
        out[..., 3, 3] = 1.0
        return out

    def chain(self, path: list[UrdfJoint], tail: np.ndarray | None = None) -> list:
        """The steps :meth:`pose` multiplies for ``path`` (then ``tail``):
        an index into this set for a moving joint, a 4x4 for fixed ones
        (neighbouring fixed joints already multiplied together)."""
        steps: list = []
        for joint in path:
            if joint.name in self.index:
                steps.append(self.index[joint.name])
            elif joint.moving:
                raise KeyError(f"{joint.name} moves but is not in this joint set")
            elif steps and not isinstance(steps[-1], int):
                steps[-1] = steps[-1] @ joint.origin
            else:
                steps.append(joint.origin)
        if tail is not None:
            if steps and not isinstance(steps[-1], int):
                steps[-1] = steps[-1] @ tail
            else:
                steps.append(tail)
        return steps

    @staticmethod
    def pose(steps: list, transforms: np.ndarray) -> np.ndarray:
        """``[x, y, z, qx, qy, qz, qw]`` per sample at the end of a
        :meth:`chain`, from :meth:`transforms`' output: ``(n, 7)``."""
        out = None
        for step in steps:
            m = transforms[:, step] if isinstance(step, int) else step
            out = m if out is None else out @ m
        if out is None:
            out = np.eye(4)
        if out.ndim == 2:
            out = np.repeat(out[None], len(transforms), axis=0)
        return poses7(out)
