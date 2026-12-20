"""Steady the lidar's base pose before the scene uses it.

The lidar localizes the base on the map ten times a second, and each scan
lands a little differently: on a parked robot the pose jumps by a centimetre
or two and up to a degree in pitch and roll, about the lidar, from scan to
scan. The head camera sits a metre above the lidar, so the jumps swing
everything it sees by several centimetres: the live view shakes and fusion
smears each surface over a few cells.

:class:`BasePoseFilter` takes each lidar pose and returns a steadied one:

* **Height, roll and pitch** follow slowly (``TILT_GAIN`` per pose). On a
  flat floor they never change, so their scan-to-scan spread is all noise.
* **x, y and yaw** follow slowly while the base stands still
  (``STILL_GAIN``) and closely while it drives (``MOVING_GAIN``).
* Whether the base is still comes from the base's own odometry when the
  operation publishes it (Teleop on Jelly integrates its wheel commands, so it
  reads exactly zero while nobody drives), else from the filtered speed.
  Odometry also carries the pose forward between lidar poses, so the
  steadied pose doesn't lag a driving base.
* A pose further than ``SNAP_M`` / ``SNAP_RAD`` from the prediction (the
  localizer found the robot somewhere else) is taken as is.

Only past samples are used, so a steadied pose never changes once handed out.
"""

from __future__ import annotations

import bisect
import math
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

# Share of a pose's disagreement taken per lidar pose (about 10 a second).
STILL_GAIN = 0.06
MOVING_GAIN = 0.5
TILT_GAIN = 0.03
# Velocity gain of the lidar-only filter (no odometry).
VELOCITY_GAIN = 0.05
# A disagreement past this is a new localization, taken at once (m, rad).
SNAP_M = 0.25
SNAP_RAD = math.radians(8.0)
# Odometry faster than this is driving (m/s, rad/s) ...
MOVING_MPS = 0.01
MOVING_RADPS = 0.02
# ... and the base counts as driving this long after it stops (s).
SETTLE_S = 0.5
# Odometry samples kept (s), and how far past the newest one it's trusted.
ODOM_KEEP_S = 5.0
ODOM_STALE_S = 0.3
# Lidar-only: filtered speed above this is driving.
LIDAR_MOVING_MPS = 0.05
LIDAR_MOVING_RADPS = 0.08


def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def pose_params(T: np.ndarray) -> np.ndarray:
    """``[x, y, z, roll, pitch, yaw]`` of a 4x4 (``R = Rz(yaw) Ry(pitch) Rx(roll)``)."""
    T = np.asarray(T, float)
    yaw, pitch, roll = Rotation.from_matrix(T[:3, :3]).as_euler("ZYX")
    return np.array([T[0, 3], T[1, 3], T[2, 3], roll, pitch, yaw])


def params_pose(p: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pose_params`."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYX", [p[5], p[4], p[3]]).as_matrix()
    T[:3, 3] = p[:3]
    return T


class BasePoseFilter:
    """Steadies one map's lidar base poses (see the module docstring)."""

    def __init__(self) -> None:
        self._odom: deque[tuple[float, float, float, float]] = deque()
        self.reset()

    def reset(self) -> None:
        """Forget the filtered pose (a new map). Odometry is kept."""
        self._p: np.ndarray | None = None
        self._v = np.zeros(3)
        self._t = 0.0
        self._moved_at = -math.inf

    # -- odometry -------------------------------------------------------------

    def odometry(self, t: float, T_odom_base: np.ndarray) -> None:
        """An odometry pose, in its own world frame (only its motion is used)."""
        T = np.asarray(T_odom_base, float)
        item = (float(t), float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))
        if self._odom and item[0] <= self._odom[-1][0]:
            if item[0] < self._odom[-1][0]:
                return
            self._odom.pop()
        self._odom.append(item)
        while self._odom and self._odom[0][0] < item[0] - ODOM_KEEP_S:
            self._odom.popleft()

    def _odom_at(self, t: float) -> np.ndarray | None:
        odom = self._odom
        if not odom or t < odom[0][0] or t > odom[-1][0] + ODOM_STALE_S:
            return None
        if t >= odom[-1][0]:
            # Past the newest sample (samples reach the scene in batches,
            # about 10 a second): carry on at the newest sample's rate, so a
            # frame between batches doesn't stop and the next one jump.
            b = odom[-1]
            if len(odom) < 2 or t == b[0]:
                return np.array(b[1:])
            a = odom[-2]
            dt = b[0] - a[0]
            if dt <= 0.0 or dt > ODOM_STALE_S:
                return np.array(b[1:])
            f = (t - b[0]) / dt
            return np.array(
                [
                    b[1] + (b[1] - a[1]) * f,
                    b[2] + (b[2] - a[2]) * f,
                    b[3] + float(_wrap(b[3] - a[3])) * f,
                ]
            )
        i = bisect.bisect_left(odom, (t,))
        if i == 0 or odom[i][0] == t:
            return np.array(odom[i][1:])
        a, b = odom[i - 1], odom[i]
        f = (t - a[0]) / (b[0] - a[0])
        return np.array(
            [
                a[1] + (b[1] - a[1]) * f,
                a[2] + (b[2] - a[2]) * f,
                a[3] + float(_wrap(b[3] - a[3])) * f,
            ]
        )

    def _odom_delta(self, t0: float, t1: float) -> np.ndarray | None:
        """``(dx, dy, dyaw)`` the odometry moved over ``[t0, t1]``, in the base
        frame at ``t0``; None without odometry covering it."""
        a, b = self._odom_at(t0), self._odom_at(t1)
        if a is None or b is None:
            return None
        c, s = math.cos(a[2]), math.sin(a[2])
        dx, dy = b[0] - a[0], b[1] - a[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy, float(_wrap(b[2] - a[2]))])

    def _odom_moving(self, t0: float, t1: float) -> bool:
        odom = self._odom
        lo = bisect.bisect_left(odom, (t0,))
        for i in range(max(lo, 1), len(odom)):
            a, b = odom[i - 1], odom[i]
            if a[0] > t1:
                break
            dt = b[0] - a[0]
            if dt <= 0:
                continue
            lin = math.hypot(b[1] - a[1], b[2] - a[2]) / dt
            ang = abs(float(_wrap(b[3] - a[3]))) / dt
            if lin > MOVING_MPS or ang > MOVING_RADPS:
                return True
        return False

    def carry(
        self, T_world_base: np.ndarray, t0: float, t1: float
    ) -> np.ndarray | None:
        """``T_world_base`` at ``t0`` moved on by the odometry to ``t1``, or None
        without odometry covering it."""
        delta = self._odom_delta(t0, t1)
        if delta is None:
            return None
        step = np.eye(4)
        c, s = math.cos(delta[2]), math.sin(delta[2])
        step[:2, :2] = [[c, -s], [s, c]]
        step[:2, 3] = delta[:2]
        return np.asarray(T_world_base, float) @ step

    # -- lidar ------------------------------------------------------------------

    def still(self, t: float) -> bool:
        """Whether the base stands still around ``t`` (False when unknown)."""
        if self._p is None:
            return False
        if self._odom_at(t) is not None:
            return not self._odom_moving(t - SETTLE_S, t)
        return bool(
            math.hypot(self._v[0], self._v[1]) < LIDAR_MOVING_MPS
            and abs(self._v[2]) < LIDAR_MOVING_RADPS
        )

    def update(self, t: float, T_world_base: np.ndarray) -> np.ndarray | None:
        """The steadied pose for the lidar pose ``T_world_base`` at ``t``, or
        None for a pose older than the last one (it can't be steadied)."""
        m = pose_params(T_world_base)
        p = self._p
        if p is None:
            self._p, self._t, self._v = m, float(t), np.zeros(3)
            return params_pose(m)
        dt = float(t) - self._t
        if dt <= 0.0:
            return None
        delta = self._odom_delta(self._t, float(t))
        pred = p.copy()
        if delta is not None:
            c, s = math.cos(p[5]), math.sin(p[5])
            pred[0] += c * delta[0] - s * delta[1]
            pred[1] += s * delta[0] + c * delta[1]
            pred[5] += delta[2]
            if self._odom_moving(self._t, float(t)):
                self._moved_at = float(t)
            moving = float(t) - self._moved_at < SETTLE_S
        else:
            pred[[0, 1, 5]] += self._v * dt
            moving = not self.still(t)
        e = m - pred
        e[3:] = _wrap(e[3:])
        if np.linalg.norm(e[:3]) > SNAP_M or np.max(np.abs(e[3:])) > SNAP_RAD:
            self._p, self._t, self._v = m, float(t), np.zeros(3)
            return params_pose(m)
        gain = MOVING_GAIN if moving else STILL_GAIN
        out = pred
        out[[0, 1, 5]] += gain * e[[0, 1, 5]]
        out[[2, 3, 4]] += TILT_GAIN * e[[2, 3, 4]]
        if delta is None:
            self._v = self._v + VELOCITY_GAIN * e[[0, 1, 5]] / max(dt, 1e-3)
        else:
            self._v = np.array([delta[0], delta[1], delta[2]]) / max(dt, 1e-3)
        out[3:] = _wrap(out[3:])
        self._p, self._t = out, float(t)
        return params_pose(out)
