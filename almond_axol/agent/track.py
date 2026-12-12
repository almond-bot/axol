"""Following the object the agent chose, in the overhead camera's depth.

The agent chooses an object once, by its pixels in the overhead camera's
image. An approach then takes several seconds, and the object can move
(someone nudges it, the arm bumps it). :class:`ObjectTrack` finds the object
again in the overhead camera's newest depth, near where it was:

- **The object.** Depth points in a :data:`SEARCH_M` circle around the
  chosen point (across the approach axis), at least :data:`ABOVE_SURFACE_M`
  above the surface it stands on and at most :data:`ABOVE_TOP_M` above its
  top, away from the arms. On a 1 cm grid across the approach axis, the
  object is the patch of those points that touches the cell nearest where
  it was (another object in the circle is a separate patch). Its place is
  the patch's centre.
- **Where it was.** The same patch in the image the agent picked on (its
  depth is kept with it), so a move between the agent's look and the pick
  shows too.
- **Hidden.** The overhead camera can't see the object while an arm is
  between them (the gripper over it, lined up). Those frames say nothing:
  the object neither moves nor goes.

Only the overhead camera is used: a wrist camera's depth doesn't line up
with the scene well enough yet (``fuses_into_scene`` in
``scene/worker.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# The circle (m, across the approach axis) the object is looked for in.
SEARCH_M = 0.10
# Object points are at least this far above the surface it stands on (m) ...
ABOVE_SURFACE_M = 0.012
# ... and at most this far above the top the agent chose (m).
ABOVE_TOP_M = 0.06
# The grid the object's patch is found on (m).
CELL_M = 0.01
# Fewest points that make an object.
MIN_POINTS = 15
# Depth points this close to an arm (m) are left out: the arm, or its
# outline where the depth lagged it.
ARM_CLEAR_M = 0.05
# The camera can't see the object while an arm comes this close to the
# line from the camera to it (m, past the object's half width).
HIDDEN_PAD_M = 0.04
# How many points along that line are checked.
_LINE_POINTS = 32


@dataclass(frozen=True)
class Seen:
    """Where the object is in one frame."""

    centre: np.ndarray
    """Its centre on the plane across the approach axis through the chosen
    point (torso frame)."""
    points: int


class ObjectTrack:
    """The object the agent chose, found again in the overhead depth.

    Built with :meth:`from_look`; :meth:`sample` reads the newest frame.
    Positions are kept in the scene frame, so a lift or base move between
    samples doesn't read as the object moving.
    """

    def __init__(
        self,
        scene: Any,
        *,
        point_scene: np.ndarray,
        axis_scene: np.ndarray,
        width: float,
        surface_m: float,
        reference_scene: np.ndarray,
        epoch: int | None,
        slot: str,
    ) -> None:
        self._scene = scene
        self.point_scene = np.asarray(point_scene, np.float64)
        self.axis_scene = np.asarray(axis_scene, np.float64)
        self.width = float(width)
        self.surface_m = float(surface_m)
        self.reference_scene = np.asarray(reference_scene, np.float64)
        self.last_scene = self.reference_scene.copy()
        self._epoch = epoch
        self._slot = slot
        self._seq: int | None = None
        self.applied = np.zeros(3)
        """How far the agent's moves were already moved after the object
        (torso frame, m)."""

    @classmethod
    def from_look(
        cls,
        scene: Any,
        look: Any,
        point: np.ndarray,
        axis: np.ndarray,
        width: float,
        surface_m: float,
        T_torso_scene: np.ndarray,
    ) -> ObjectTrack | None:
        """A track of the object around ``point`` (torso frame, its top
        along ``axis``) in the image ``look`` (a
        :class:`~almond_axol.agent.robot.Look`), standing ``surface_m``
        below that top. None when the image isn't the overhead camera's or
        the object can't be found in it."""
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        if look.camera != HEAD_SLOT:
            return None
        T = np.asarray(T_torso_scene, np.float64)
        T_torso_cam = T @ np.asarray(look.T_scene_cam, np.float64)
        depth = np.asarray(look.depth)
        window = _window(look.K, T_torso_cam, np.asarray(point, np.float64), look.grid)
        if window is None:
            return None
        rows, cols = window
        points = _window_points(
            depth[rows[0] : rows[1], cols[0] : cols[1]],
            look.K,
            T_torso_cam,
            rows,
            cols,
        )
        seen = find_object(
            points,
            np.asarray(point, np.float64),
            np.asarray(axis, np.float64),
            surface_m,
            near=np.asarray(point, np.float64),
            arms=None,
        )
        if seen is None:
            return None
        to_scene = np.linalg.inv(T)
        return cls(
            scene,
            point_scene=to_scene[:3, :3] @ point + to_scene[:3, 3],
            axis_scene=to_scene[:3, :3] @ axis,
            width=width,
            surface_m=surface_m,
            reference_scene=to_scene[:3, :3] @ seen.centre + to_scene[:3, 3],
            epoch=getattr(scene, "epoch", None),
            slot=HEAD_SLOT,
        )

    def shift(self, T_torso_scene: np.ndarray) -> np.ndarray:
        """How far the object moved from where the agent chose it, as last
        seen (torso frame, m)."""
        R = np.asarray(T_torso_scene, np.float64)[:3, :3]
        return R @ (self.last_scene - self.reference_scene)

    def sample(self, arms: Any = None) -> tuple[str, np.ndarray | None] | None:
        """Look at the overhead camera's newest frame, if it is new.

        ``arms`` gives the arms' capsules now (``(a, b, radius)``, torso
        frame) to leave out of the depth and to tell when they hide the
        object. Returns None when there is nothing new to say (no new
        frame, the object hidden, the scene restarted), else ``("seen",
        shift)`` (torso frame, m: from where the agent chose it) or
        ``("gone", None)``.
        """
        from ..scene import clouds as live_clouds  # noqa: PLC0415

        epoch = getattr(self._scene, "epoch", None)
        if epoch != self._epoch:
            return None
        msg = self._scene.latest_cloud(self._slot)
        to_torso = self._scene.torso_from_scene()
        if msg is None or to_torso is None:
            return None
        info = live_clouds.cloud_info(msg)
        if info.seq == self._seq:
            return None
        self._seq = info.seq
        T = np.asarray(to_torso, np.float64)
        R, t = T[:3, :3], T[:3, 3]
        point = R @ self.point_scene + t
        axis = R @ self.axis_scene
        last = R @ self.last_scene + t
        T_torso_cam = T @ info.T_scene_cam
        if arms is not None and _hidden(
            T_torso_cam[:3, 3], last, arms, self.width / 2.0
        ):
            return None
        window = _window(info.K, T_torso_cam, last, info.grid)
        if window is None:
            return None
        rows, cols = window
        depth = live_clouds.cloud_depth_window(msg, rows, cols)
        points = _window_points(depth, info.K, T_torso_cam, rows, cols)
        seen = find_object(points, point, axis, self.surface_m, near=last, arms=arms)
        if seen is None:
            return "gone", None
        to_scene = np.linalg.inv(T)
        self.last_scene = to_scene[:3, :3] @ seen.centre + to_scene[:3, 3]
        reference = R @ self.reference_scene + t
        return "seen", seen.centre - reference


def find_object(
    points: np.ndarray,
    point: np.ndarray,
    axis: np.ndarray,
    surface_m: float,
    *,
    near: np.ndarray,
    arms: Any,
) -> Seen | None:
    """The object among ``points`` (torso frame): see the module docs.
    ``point`` is the chosen top, ``axis`` the approach axis (up), the
    surface ``surface_m`` below the top, and ``near`` where the object was
    last. None when no patch near there has :data:`MIN_POINTS`."""
    from scipy import ndimage  # noqa: PLC0415

    from ..kinematics.arm_ik import capsule_gaps  # noqa: PLC0415

    if not len(points):
        return None
    rel = points - point
    h = rel @ axis
    across = rel - np.outer(h, axis)
    off = across - ((near - point) - axis * float((near - point) @ axis))
    keep = (
        ((off * off).sum(1) <= SEARCH_M * SEARCH_M)
        & (h >= -surface_m + ABOVE_SURFACE_M)
        & (h <= ABOVE_TOP_M)
    )
    if arms is not None and keep.any():
        a, b, radius = arms
        idx = np.flatnonzero(keep)
        keep[idx[capsule_gaps(points[idx], a, b, radius) < ARM_CLEAR_M]] = False
    if int(keep.sum()) < MIN_POINTS:
        return None
    e1, e2 = _plane_axes(axis)
    flat = np.c_[across[keep] @ e1, across[keep] @ e2]
    centre = np.array([(near - point) @ e1, (near - point) @ e2])
    lo = centre - SEARCH_M
    cells = np.floor((flat - lo) / CELL_M).astype(int)
    n = int(math.ceil(2 * SEARCH_M / CELL_M)) + 1
    cells = np.clip(cells, 0, n - 1)
    grid = np.zeros((n, n), dtype=bool)
    grid[cells[:, 0], cells[:, 1]] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return None
    occupied = np.argwhere(grid)
    middle = np.floor((centre - lo) / CELL_M)
    start = occupied[np.argmin(((occupied - middle) ** 2).sum(1))]
    if float(np.linalg.norm(start - middle)) * CELL_M > SEARCH_M / 2.0:
        return None
    mine = labels[cells[:, 0], cells[:, 1]] == labels[start[0], start[1]]
    if int(mine.sum()) < MIN_POINTS:
        return None
    middle_xy = flat[mine].mean(0)
    return Seen(point + e1 * middle_xy[0] + e2 * middle_xy[1], int(mine.sum()))


def _plane_axes(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(axis, e1)


def _window(
    K: tuple[float, float, float, float],
    T_torso_cam: np.ndarray,
    centre: np.ndarray,
    grid: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The depth grid rows and columns that can hold points within
    :data:`SEARCH_M` of ``centre`` (torso frame), or None when it is
    behind the camera or out of view."""
    fx, fy, cx, cy = K
    T_cam_torso = np.linalg.inv(T_torso_cam)
    c = T_cam_torso[:3, :3] @ centre + T_cam_torso[:3, 3]
    if c[2] <= 0.05:
        return None
    reach = SEARCH_M + ABOVE_TOP_M
    r = max(fx, fy) * reach / max(0.05, c[2] - reach)
    u, v = fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy
    w, h = grid
    rows = (int(math.floor(v - r)), int(math.ceil(v + r)) + 1)
    cols = (int(math.floor(u - r)), int(math.ceil(u + r)) + 1)
    if rows[1] <= 0 or cols[1] <= 0 or rows[0] >= h or cols[0] >= w:
        return None
    return (max(0, rows[0]), min(h, rows[1])), (max(0, cols[0]), min(w, cols[1]))


def _window_points(
    depth: np.ndarray,
    K: tuple[float, float, float, float],
    T_torso_cam: np.ndarray,
    rows: tuple[int, int],
    cols: tuple[int, int],
) -> np.ndarray:
    """``depth``, the grid's ``rows`` and ``cols``, as torso-frame points."""
    fx, fy, cx, cy = (float(k) for k in K)
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0.05))
    z = depth[v, u].astype(np.float64)
    cam = np.c_[(u + cols[0] - cx) / fx * z, (v + rows[0] - cy) / fy * z, z]
    return cam @ T_torso_cam[:3, :3].T + T_torso_cam[:3, 3]


def _hidden(camera: np.ndarray, target: np.ndarray, arms: Any, half: float) -> bool:
    """Whether an arm is between the camera and ``target`` (torso frame)."""
    from ..kinematics.arm_ik import capsule_gaps  # noqa: PLC0415

    a, b, radius = arms
    f = np.linspace(0.0, 1.0, _LINE_POINTS)[:, None]
    line = camera + (target - camera) * f
    return bool(np.any(capsule_gaps(line, a, b, radius) < half + HIDDEN_PAD_M))
