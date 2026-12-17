"""From a picked scene point to gripper poses: the page's pick, in Python.

The same math as ``web/app/src/lib/grasp.ts`` (the Teleop page's pick on
the 3D scene), so the agent picks the way an operator's click does. The
gripper comes in along the surface normal, or straight down with
``approach="above"``: its fingers (the tip frame's -Z) point into the
surface, so the tip's +Z is the approach axis. The turn about that axis
stays as close as it can to how the gripper is turned now, unless ``angle``
sets it. Poses are in Axol's torso frame; quaternions are ``[x, y, z, w]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

Approach = Literal["surface", "above"]

DEFAULT_STANDOFF = 0.1


@dataclass(frozen=True)
class Grasp:
    grasp: tuple[list[float], list[float]]
    """The pose at the point (plus ``depth`` into the surface)."""
    approach: tuple[list[float], list[float]]
    """The same pose, ``standoff`` back along the approach axis."""
    point: np.ndarray
    axis: np.ndarray


def _normalize(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 and math.isfinite(n) else None


def quat_axes(q: list[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rotation's x, y and z axes (matrix columns) of ``[x, y, z, w]``."""
    x, y, z, w = (float(v) for v in q)
    return (
        np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)]),
        np.array([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)]),
        np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]),
    )


def axes_quat(xa: np.ndarray, ya: np.ndarray, za: np.ndarray) -> list[float]:
    """``[x, y, z, w]`` (w >= 0) of the rotation with these axes as columns."""
    m00, m10, m20 = xa
    m01, m11, m21 = ya
    m02, m12, m22 = za
    trace = m00 + m11 + m22
    if trace > 0:
        s = math.sqrt(trace + 1) * 2
        q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4]
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1 + m00 - m11 - m22) * 2
        q = [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    elif m11 > m22:
        s = math.sqrt(1 + m11 - m00 - m22) * 2
        q = [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s]
    else:
        s = math.sqrt(1 + m22 - m00 - m11) * 2
        q = [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s]
    n = math.hypot(*q)
    sign = -1.0 if q[3] < 0 else 1.0
    return [float(v / n * sign) for v in q]


def orient_along(axis: np.ndarray, current: list[float]) -> list[float]:
    """The tip orientation whose +Z is ``axis``, its X as close as it can
    be to the current tip's X (or its Y, when the X lines up with the axis)."""
    z = _normalize(np.asarray(axis, np.float64))
    if z is None:
        z = np.array([0.0, 0.0, 1.0])
    cx, cy, _ = quat_axes(current)
    x = _normalize(cx - z * float(cx @ z))
    if x is None or abs(float(cx @ z)) > 0.95:
        y = _normalize(cy - z * float(cy @ z))
        if y is not None:
            x = np.cross(y, z)
        else:
            x = _normalize(np.cross([0.0, 1.0, 0.0], z))
            if x is None:
                x = np.array([1.0, 0.0, 0.0])
    return axes_quat(x, np.cross(z, x), z)


def orient_at(axis: np.ndarray, angle: float, current: list[float]) -> list[float]:
    """The tip orientation whose +Z is ``axis``, turned ``angle`` (rad) about
    it. 0 lines the tip's X up with the torso's forward axis (its up axis
    when the gripper comes in along forward). A gripper is the same turned
    half a turn, so the closer of the two to the gripper now is used."""
    z = _normalize(np.asarray(axis, np.float64))
    if z is None:
        z = np.array([0.0, 0.0, 1.0])
    forward = (
        np.array([0.0, 0.0, 1.0]) if abs(z[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    )
    x0 = _normalize(forward - z * float(forward @ z))
    if x0 is None:
        x0 = np.array([1.0, 0.0, 0.0])
    y0 = np.cross(z, x0)
    x = x0 * math.cos(angle) + y0 * math.sin(angle)
    cx, _, _ = quat_axes(current)
    if float(x @ cx) < 0:
        x = -x
    return axes_quat(x, np.cross(z, x), z)


def closest_arm(point: np.ndarray, T_torso_scene: np.ndarray) -> str:
    """The arm on the point's side of the torso's midline."""
    p = np.asarray(T_torso_scene)[:3, :3] @ point + np.asarray(T_torso_scene)[:3, 3]
    return "left" if p[1] >= 0 else "right"


def grasp_from_hit(
    point: np.ndarray,
    normal: np.ndarray,
    current_tip: list[float],
    T_torso_scene: np.ndarray,
    *,
    approach: Approach = "above",
    standoff: float = DEFAULT_STANDOFF,
    depth: float = 0.0,
    angle: float | None = None,
) -> Grasp:
    """The grasp and approach poses (torso frame) for a scene point and the
    surface normal there (pointing back toward the viewer)."""
    T = np.asarray(T_torso_scene, np.float64)
    p = T[:3, :3] @ np.asarray(point, np.float64) + T[:3, 3]
    n = _normalize(T[:3, :3] @ np.asarray(normal, np.float64))
    if n is None:
        n = np.array([0.0, 0.0, 1.0])
    axis = np.array([0.0, 0.0, 1.0]) if approach == "above" else n
    quaternion = (
        orient_along(axis, current_tip)
        if angle is None
        else orient_at(axis, angle, current_tip)
    )
    grasp = p - axis * depth
    back = p + axis * standoff
    return Grasp(
        grasp=([float(v) for v in grasp], quaternion),
        approach=([float(v) for v in back], quaternion),
        point=p,
        axis=axis,
    )
