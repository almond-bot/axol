"""Moving a gripper while feeling what it touches, until something happens.

Every other move of the agent's is planned and then played; a contact ends
it. :class:`Comply` is the one loop for moves whose point is the contact:
pressing a button, pulling a door, turning a lid, wiping, finding a hole.
:mod:`.contact` makes the agent's tools of it.

**The move.** The gripper follows a :class:`Path` at a bounded speed: a
:class:`Line`, an :class:`Arc` about a hinge, a :class:`Turn` about an axis, a
:class:`Spiral` over a surface, or a :class:`Swing` whose hinge is found from
how the thing moves. Along the path it never pushes harder than
:attr:`Motion.force`: the closer to it, the slower it goes. Axes across the
path can be soft (:class:`Soft`: they give way to a push, up to a limit) or
hold a set force (:class:`Press`); the others are held stiff.

**How it is done.** The arms' motors hold positions, so a force is made by
sending the gripper a little past where it is. Each tick reads the push on the
gripper (:class:`~.force.Wrench`), moves the point it is sent to, and sends
the gripper there through the same jog the page's buttons and the servo use
(:class:`JogArm`): the arm's limits, its body and the other arm are kept to
there. How far the gripper is sent past where it is, is bounded by the arm's
own stiffness (:func:`stiffness`), so the push stays bounded even if the force
readings were wrong.

**When it ends.** :class:`Until` conditions, any number of them, or the end of
the path. The result says which, how far it went and how the force went.

**What stops it.** Limits the caller can't raise (:class:`Limits`,
:func:`limits`), checked every tick: the force on the gripper, a push from
the side that isn't part of the task, torques no push on the gripper explains
(the arm itself touches something, or someone holds it: the arms then go limp
as after any collision), lost readings, the 3D scene, the operator's Stop.
After most of them the gripper backs off the way it came.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

from ..kinematics.arm_ik import exp_rotation, rotation_vector
from .force import Load, Reading, Wrench

_logger = logging.getLogger(__name__)

RATE_HZ = 50.0

# No push is ever asked to be harder than HARD_FORCE_N, whatever the settings
# say. Without a setting: DEFAULT_FORCE_N.
HARD_FORCE_N = 25.0
DEFAULT_FORCE_N = 10.0
FORCE_SETTING = "agent.max_push_n"
# The same for turning something (Nm).
HARD_TORQUE_NM = 3.0
# Fastest the gripper moves (m/s) and turns (rad/s) in contact, and the
# furthest one move goes.
MAX_SPEED = 0.05
MAX_TURN_SPEED = 0.6
MAX_TRAVEL_M = 0.6
MAX_TURN_RAD = math.radians(200.0)
# Longest one move lasts (s).
MAX_TIME_S = 90.0

# The push on the gripper may pass what was asked by this share and this much
# (N) before the move stops: a knock, the estimate's own noise.
OVER_SHARE = 1.4
OVER_N = 3.0
# A push from the side that isn't part of the task (N).
SIDE_N = 8.0
# All the push on the gripper, whichever way, on top of what the move makes (N).
WHOLE_N = 12.0
# A moment on the gripper that isn't part of the task (Nm).
SIDE_NM = 2.5
# A joint torque no push on the gripper explains (Nm).
LEFTOVER_NM = 3.0
# Each must last this long (s).
GUARD_S = 0.1
# On top of the force asked for, a joint's torque may be off its baseline by
# this much before the control loop itself lets the arms go limp (Nm).
LOOP_MARGIN_NM = 6.0
# ... and by what it is off already before the move, up to this (Nm): the weight
# the gripper holds.
HELD_NM = 12.0
# Readings older than this (s) hold the gripper still, and end the move.
STALE_S = 0.15
LOST_S = 0.4
# The jaws closing further by this much (of their full stroke) while they
# should hold something: it slipped.
SLIP = 0.04

# Before it starts: still for this long (s), for the first baseline. A better
# one is taken once the arm has been moving for this long (s) and this far (m).
STILL_S = 0.3
MOVING_S = 0.35
MOVING_M = 0.002
# Touching: a push of at least this (N, Nm), and this many standard
# deviations of the estimate.
TOUCH_N = 2.5
TOUCH_NM = 0.3
# ... this many times it while only the first baseline is there: the joints'
# friction as they set off reads as a push of 2 to 4 N.
UNSETTLED = 2.5
TOUCH_SIGMAS = 3.0
# Free again: less than this share of what counts as touching.
FREE_SHARE = 0.5
# A press is on the surface once it has pushed as asked for this long (s).
FIRM_S = 0.2
# Pushed back by less than this share of what it presses with, the surface has
# gone from under it.
LIFTED_SHARE = 0.35
# A condition must last this long (s).
HOLD_S = 0.05
FREE_S = 0.2
# Giving way: the push fell this much (N, Nm), and by this share of what it
# was, within this long (s).
DROP_N = 1.8
DROP_NM = 0.25
DROP_SHARE = 0.35
DROP_S = 0.35
# ... or the gripper jumped ahead this far (m, rad) further than it was sent,
# within this long (s).
JUMP_M = 0.0016
JUMP_RAD = math.radians(5.0)
JUMP_S = 0.12
# At the end of the path (m, rad).
END_M = 0.0005
END_RAD = math.radians(1.0)
# Stuck: less than this much further (m, rad) in this long (s) while pushing.
STUCK_M = 0.0006
STUCK_RAD = math.radians(0.5)
STUCK_S = 1.0

# How a push becomes a speed (N per m/s; Nm per rad/s).
GIVE_N = 300.0
GIVE_NM = 6.0
# The fastest a soft or a pressing axis gives way (m/s, rad/s).
GIVE_SPEED = 0.02
GIVE_TURN = 0.3
# A push under this isn't given way to (N, Nm), nor under half its sd.
DEAD_N = 1.0
DEAD_NM = 0.15
# The gripper is sent at most this much further (m, rad) than the push asked
# for takes at the arm's stiffness: what friction holds the arm back by.
SLACK_M = 0.006
SLACK_RAD = math.radians(4.0)
# Held axes: the joints' friction leaves the arm a few millimetres off where it
# is sent. It is sent further by this share of what it is off by, plus this
# much more per second (1/s), up to this (m) in all.
TRUE_SHARE = 0.4
TRUE_GAIN = 4.0
TRUE_M = 0.008
# ... and while a search drags a part over a surface (m).
TRUE_DRAG_M = 0.015
# The arm is taken to hang off where it is sent by at most this (m).
SAG_M = 0.015
# A hinge found from an arc of one radian is this sure (m).
HINGE_SD_M = 0.003
# The gripper goes to where it is sent at this rate (1/s).
FOLLOW_GAIN = 8.0
# How far from where it is sent the jog may fall behind (m) and for how long
# (s) before something holds the arm: a joint limit, its body, the other arm.
BLOCKED_M = 0.008
BLOCKED_S = 0.5

# Backing off after something went wrong: this far (m), at this speed (m/s).
BACK_M = 0.01
BACK_SPEED = 0.02
BACK_TURN = 0.3
BACK_TIME_S = 30.0

# Taking back the push at the end: for at most this long (s), sent at most this
# far past where it is (m).
RELAX_S = 0.8
RELAX_M = 0.002
RELAX_N = 1.5
RELAX_STEP_M = 0.0003

# Joint stiffness when the session doesn't say (Nm/rad), shoulder to wrist.
JOINT_KP = np.array([250.0, 250.0, 180.0, 130.0, 180.0, 130.0, 130.0])

PROFILE_POINTS = 10

EndedBy = Literal[
    "end", "force", "contact", "gives_way", "free", "stuck", "seen", "time",
    "seated", "caught", "stopped", "side", "force_limit", "arm", "pushed", "lost",
    "obstacle", "blocked", "slipped", "refused",
]  # fmt: skip
# What ends a move because something went wrong.
TROUBLE = frozenset(
    {
        "stopped", "side", "force_limit", "arm", "pushed", "lost", "obstacle",
        "blocked", "slipped", "refused",
    }
)  # fmt: skip


def _unit(v: Any) -> np.ndarray:
    a = np.asarray(v, np.float64)
    return a / np.linalg.norm(a)


def _clip(v: np.ndarray, most: float) -> np.ndarray:
    size = float(np.linalg.norm(v))
    return v * (most / size) if size > most else v


def stiffness(
    jacobian: np.ndarray, axis: np.ndarray, kp: np.ndarray, *, turn: bool = False
) -> float:
    """How hard the arm pushes along ``axis`` per metre the gripper is sent
    past where it is (N/m), or about it per radian (Nm/rad)."""
    J = jacobian[3:] if turn else jacobian[:3]
    lever = J.T @ axis
    return 1.0 / max(float(lever @ (lever / kp)), 1e-6)


# -- limits --------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """What no tool call can go past."""

    force_n: float = DEFAULT_FORCE_N
    torque_nm: float = HARD_TORQUE_NM
    speed: float = MAX_SPEED
    turn_speed: float = MAX_TURN_SPEED
    travel_m: float = MAX_TRAVEL_M
    turn_rad: float = MAX_TURN_RAD
    time_s: float = MAX_TIME_S

    def __post_init__(self) -> None:
        # Whatever made them, they stay under the hard limits.
        for name, most in (
            ("force_n", HARD_FORCE_N),
            ("torque_nm", HARD_TORQUE_NM),
            ("speed", MAX_SPEED),
            ("turn_speed", MAX_TURN_SPEED),
            ("travel_m", MAX_TRAVEL_M),
            ("turn_rad", MAX_TURN_RAD),
            ("time_s", MAX_TIME_S),
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive number")
            object.__setattr__(self, name, min(value, most))


def limits() -> Limits:
    """The robot's limits, from its settings (:data:`FORCE_SETTING`)."""
    try:
        from ..settings import load_store  # noqa: PLC0415

        value = load_store(strict=False).snapshot()["values"].get(FORCE_SETTING)
        force = DEFAULT_FORCE_N if value is None else float(value)
        if not math.isfinite(force) or force <= 0.0:
            force = DEFAULT_FORCE_N
    except Exception:  # noqa: BLE001 - a broken settings file keeps the default
        _logger.debug("agent: could not read the push limit", exc_info=True)
        force = DEFAULT_FORCE_N
    return Limits(force_n=force)


# -- paths ---------------------------------------------------------------------


class Path:
    """Where the gripper goes: a pose for each distance ``s`` along it."""

    length: float
    turns: bool = False
    """``s`` is an angle (rad), not a distance (m)."""

    def begin(self, position: np.ndarray, rotation: np.ndarray) -> None:
        """Start at this pose of the point the path is for."""
        self.p0 = np.asarray(position, np.float64).copy()
        self.R0 = np.asarray(rotation, np.float64).copy()

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def tangent(self, s: float) -> np.ndarray:
        """The way it goes at ``s`` (unit): a direction, or the axis it
        turns about."""
        raise NotImplementedError

    def progress(self, s: float, position: np.ndarray, rotation: np.ndarray) -> float:
        """How far along the path the gripper is, sent to ``s``."""
        t = self.tangent(s)
        p, R = self.pose(s)
        if self.turns:
            return s + float(rotation_vector(rotation @ R.T) @ t)
        return s + float((position - p) @ t)

    def moved(
        self, position: np.ndarray, rotation: np.ndarray, reading: Reading | None
    ) -> None:
        """The gripper is there now, pushed like that (for a path that
        learns)."""


class Line(Path):
    def __init__(self, direction: Any, length: float) -> None:
        self.direction = _unit(direction)
        self.length = float(length)

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        return self.p0 + self.direction * s, self.R0

    def tangent(self, s: float) -> np.ndarray:
        return self.direction


class Arc(Path):
    """Round a hinge: ``axis`` through ``centre``, by ``angle`` (rad,
    right-handed). ``turn``: the gripper turns with it."""

    def __init__(
        self, centre: Any, axis: Any, angle: float, *, turn: bool = True
    ) -> None:
        self.centre = np.asarray(centre, np.float64)
        self.axis = _unit(axis) * (1.0 if angle >= 0.0 else -1.0)
        self.angle = abs(float(angle))
        self.turn = turn

    def begin(self, position: np.ndarray, rotation: np.ndarray) -> None:
        super().begin(position, rotation)
        arm = self.p0 - self.centre
        self._arm = arm - self.axis * float(arm @ self.axis)
        self.radius = float(np.linalg.norm(self._arm))
        self.length = self.angle * self.radius

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        R = exp_rotation(self.axis * (s / max(self.radius, 1e-6)))
        p = self.p0 - self._arm + R @ self._arm
        return p, (R @ self.R0 if self.turn else self.R0)

    def tangent(self, s: float) -> np.ndarray:
        R = exp_rotation(self.axis * (s / max(self.radius, 1e-6)))
        return _unit(np.cross(self.axis, R @ self._arm))


class Turn(Path):
    """Turn about ``axis`` through the point by ``angle`` (rad), moving
    along it by ``pitch`` (m per turn)."""

    turns = True

    def __init__(self, axis: Any, angle: float, *, pitch: float = 0.0) -> None:
        self.axis = _unit(axis) * (1.0 if angle >= 0.0 else -1.0)
        self.length = abs(float(angle))
        self._rise = _unit(axis) * float(pitch) / (2.0 * math.pi)

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        return self.p0 + self._rise * s, exp_rotation(self.axis * s) @ self.R0

    def tangent(self, s: float) -> np.ndarray:
        return self.axis


class Spiral(Path):
    """Out from the point over the plane across ``axis``: rings ``pitch``
    (m) apart, to ``reach`` (m) from it."""

    def __init__(self, axis: Any, pitch: float, reach: float) -> None:
        n = _unit(axis)
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        self._x = _unit(a - n * float(a @ n))
        self._y = np.cross(n, self._x)
        self._b = float(pitch) / (2.0 * math.pi)
        self.length = float(reach) ** 2 / (2.0 * self._b)

    def _angle(self, s: float) -> float:
        # An even speed along the spiral, near enough.
        return math.sqrt(2.0 * max(s, 0.0) / self._b)

    def _at(self, s: float) -> np.ndarray:
        a = self._angle(s)
        r = self._b * a
        return r * (math.cos(a) * self._x + math.sin(a) * self._y)

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        return self.p0 + self._at(s), self.R0

    def tangent(self, s: float) -> np.ndarray:
        step = 1e-4
        return _unit(self._at(s + step) - self._at(max(0.0, s)))

    def progress(self, s: float, position: np.ndarray, rotation: np.ndarray) -> float:
        return s  # the plane's friction holds the gripper back a little


class Poses(Path):
    """Through a list of points one after another (m), turned as it was."""

    def __init__(self, points: Any) -> None:
        self.points = np.asarray(points, np.float64).reshape(-1, 3)

    def begin(self, position: np.ndarray, rotation: np.ndarray) -> None:
        super().begin(position, rotation)
        pts = np.concatenate([self.p0[None], self.points])
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = np.concatenate([[True], steps > 1e-6])
        self._pts = pts[keep]
        self._at_s = np.concatenate([[0.0], np.cumsum(steps[steps > 1e-6])])
        self.length = float(self._at_s[-1])

    def _leg(self, s: float) -> int:
        i = int(np.searchsorted(self._at_s, s, side="right")) - 1
        return min(max(i, 0), len(self._pts) - 2)

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        i = self._leg(s)
        return self._pts[i] + self.tangent(s) * (s - self._at_s[i]), self.R0

    def tangent(self, s: float) -> np.ndarray:
        i = self._leg(s)
        return _unit(self._pts[i + 1] - self._pts[i])


class Swing(Path):
    """Along ``direction`` at first, then whichever way the thing goes: a
    door or a lid whose hinge isn't known.

    The gripper is held only along the way it goes, and gives way across it,
    so its track is the thing's own. From the last :data:`TRACK_M` of the
    track comes the way to go next. A firm grip is turned by the thing, and the
    gripper lets it (``turn``): it is sent where it is turned to, and helped on
    by :data:`HELP_RAD` while nothing turns it the other way. How it has turned
    tells the way to go too. ``angle`` (rad) ends it: how far the way has
    turned since the start."""

    TRACK_M = 0.04
    STEP_M = 0.0015
    BEND_RAD = math.radians(3.0)
    HELP_RAD = math.radians(1.2)
    HELP_NM = 1.0
    AGREE_RAD = math.radians(12.0)
    # What the thing turns the gripper with, over YIELD_DEAD (Nm), turns it on
    # by YIELD (rad per Nm, at most YIELD_MOST) over about a third of a second:
    # the arm's own joints would hold it back.
    YIELD = math.radians(1.2)
    YIELD_MOST = math.radians(3.0)
    YIELD_DEAD = 0.3
    YIELD_SHARE = 0.06

    def __init__(
        self,
        direction: Any,
        length: float,
        *,
        angle: float | None = None,
        turn: bool = True,
    ) -> None:
        self.direction = _unit(direction)
        self.length = float(length)
        self.angle = None if angle is None else abs(float(angle))
        self.turn = turn

    def begin(self, position: np.ndarray, rotation: np.ndarray) -> None:
        super().begin(position, rotation)
        self._t = self.direction.copy()
        self._track = [self.p0.copy()]
        self._s = [0.0]
        self._here = self.p0.copy()
        self._here_s = 0.0
        self._Rm0: np.ndarray | None = None
        self._R = self.R0.copy()
        self._yield = np.zeros(3)
        self.swung = np.zeros(3)
        """How the way has turned since the start (a rotation vector)."""

    def pose(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        return self._here + self._t * (s - self._here_s), self._R

    def tangent(self, s: float) -> np.ndarray:
        return self._t

    def progress(self, s: float, position: np.ndarray, rotation: np.ndarray) -> float:
        return self._here_s + float((position - self._here) @ self._t)

    def moved(
        self, position: np.ndarray, rotation: np.ndarray, reading: Reading | None
    ) -> None:
        if self._Rm0 is None:
            self._Rm0 = rotation.copy()
        turned = rotation_vector(rotation @ self._Rm0.T)
        if self.turn:
            # Turned as the thing turns it, and a little on toward where the
            # track says.
            on = self.swung - turned
            size = float(np.linalg.norm(on))
            if size > 1e-6:
                against = 0.0
                if reading is not None:
                    against = max(0.0, -float(reading.moment @ on) / size)
                most = self.HELP_RAD * max(0.0, 1.0 - against / self.HELP_NM)
                on = on * min(1.0, most / size)
            want = np.zeros(3)
            if reading is not None:
                m = float(np.linalg.norm(reading.moment))
                if m > self.YIELD_DEAD:
                    by = min(self.YIELD * (m - self.YIELD_DEAD), self.YIELD_MOST)
                    want = reading.moment / m * by
            self._yield = self._yield + self.YIELD_SHARE * (want - self._yield)
            self._R = exp_rotation(on + self._yield) @ exp_rotation(turned) @ self.R0
        # The line goes through where the gripper is: nothing holds it
        # across the way.
        gone = float((position - self._here) @ self._t)
        self._here = position.copy()
        self._here_s += gone
        step = float(np.linalg.norm(position - self._track[-1]))
        if step < self.STEP_M or gone < -1e-3:
            return
        self._track.append(position.copy())
        self._s.append(self._s[-1] + step)
        far = self._s[-1]
        if far < 0.4 * self.TRACK_M:
            return
        pts = [p for p, at in zip(self._track, self._s) if far - at <= self.TRACK_M]
        at = [a - far for a in self._s if far - a <= self.TRACK_M]
        if len(pts) < 5:
            return
        # Fit a bent line; the way to go is its direction at the end.
        order = 2 if far > 0.7 * self.TRACK_M else 1
        A = np.vander(np.asarray(at), order + 1, increasing=True)
        fit, *_ = np.linalg.lstsq(A, np.asarray(pts), rcond=None)
        size = float(np.linalg.norm(fit[1]))
        if size < 0.3 or float(fit[1] @ self._t) / size < 0.5:
            return
        new = fit[1] / size
        if order == 1:
            # The middle of the track so far: it bends as much again.
            new = _unit(2.0 * new - self.direction)
        if self.turn:
            with_it = exp_rotation(turned) @ self.direction
            if math.acos(float(np.clip(with_it @ new, -1.0, 1.0))) < self.AGREE_RAD:
                new = _unit(new + with_it)
        self._t = _unit(0.7 * self._t + 0.3 * new)
        bend = np.cross(self.direction, self._t)
        sine = float(np.linalg.norm(bend))
        angle = math.atan2(sine, float(self.direction @ self._t))
        self.swung = bend / sine * angle if angle > self.BEND_RAD else np.zeros(3)
        if self.angle is not None and angle >= self.angle:
            self.length = self._here_s

    def hinge(self) -> dict[str, Any] | None:
        """The hinge the track goes round (its axis, centre and radius,
        torso frame), or None when it is too straight or short to say."""
        pts = np.asarray(self._track)
        if len(pts) < 12 or self._s[-1] < 0.05:
            return None
        mean = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - mean)
        u, v, n = vt
        x, y = (pts - mean) @ u, (pts - mean) @ v
        A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
        (cx, cy, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
        radius = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
        if not 0.03 <= radius <= 1.5:
            return None
        centre = mean + cx * u + cy * v
        if float(np.cross(pts[0] - centre, pts[-1] - centre) @ n) < 0.0:
            n = -n
        arc = self._s[-1] / radius
        # From doors in the contact lab: the shorter the arc, the less sure.
        sd = HINGE_SD_M / min(max(arc, 0.1), math.pi / 2.0)
        return {"centre": centre, "axis": n, "radius": radius, "sd": sd}


# -- the rest of a motion -------------------------------------------------------


@dataclass(frozen=True)
class Soft:
    """An axis across the path that gives way to a push."""

    axis: np.ndarray
    reach: float = 0.015
    """How far it gives way at most (m, rad with :attr:`turn`)."""
    spring: float = 120.0
    """What it pushes back with (N/m, Nm/rad)."""
    turn: bool = False


@dataclass(frozen=True)
class Press:
    """An axis across the path that keeps pushing: ``force`` (N) along
    ``axis``, following the surface up to ``reach`` (m) either way."""

    axis: np.ndarray
    force: float
    reach: float = 0.03


@dataclass(frozen=True)
class Until:
    """Something that ends the move.

    - ``force``: it pushes back with ``value`` (N, Nm).
    - ``contact``: it starts pushing back (``value``: from this much).
    - ``gives_way``: the push fell suddenly, by ``value`` (N, Nm): a click, a
      part coming loose.
    - ``free``: it no longer pushes back, after it did.
    - ``stuck``: no further, while pushing as hard as asked.
    - ``seen``: ``check()`` returns what a camera shows (a short phrase).
    - ``time``: ``value`` seconds.
    - ``deep``: the pressing axis went ``value`` (m) further than where it
      first touched (:class:`Press`).
    - ``caught``: sliding over a surface, something holds it with ``value``
      (N): more than friction does.
    """

    kind: Literal[
        "force",
        "contact",
        "gives_way",
        "free",
        "stuck",
        "seen",
        "time",
        "deep",
        "caught",
    ]
    value: float | None = None
    check: Callable[[], str | None] | None = None


@dataclass
class Motion:
    """One move in contact."""

    path: Path
    speed: float = 0.02
    """m/s; rad/s for a path that turns."""
    force: float = 5.0
    """The most it pushes along the path (N), or turns with (Nm)."""
    until: Sequence[Until] = ()
    soft: Sequence[Soft] = ()
    press: Press | None = None
    then: Literal["stay", "back", "press"] = "stay"
    """After it ended well: stop pushing and stay, go back to the start, or
    stay as it is, still pushing (something else lets go next)."""
    hold_s: float = 0.0
    """Keep pushing this long after ``force`` was reached (s)."""
    gripped: bool = False
    """It starts in contact (holding on to the thing): no baseline on the way."""
    going_on: bool = False
    """It goes on from the move before, touching the thing already: that
    move's baseline holds."""
    offset: np.ndarray | None = None
    """The point that touches, from the fingertips (tip frame, m)."""
    load: Load | None = None
    holding: bool = False
    """The jaws hold something: their closing further means it slipped."""
    facing: np.ndarray | None = None
    """How the gripper should be turned (tip's axes, torso frame): it turns
    back to that on the way. None: as it is sent now."""
    over: np.ndarray | None = None
    """The path goes through here, across the way it goes (the fingertips,
    torso frame): the gripper comes to it on the way. None: from where it is."""
    side_n: float = SIDE_N
    moment_sd: float | None = None
    time_s: float = 45.0


@dataclass
class Result:
    ended: EndedBy
    moved: float
    """How far along the path (m, rad)."""
    turns: bool
    message: str = ""
    force: float = 0.0
    """The push along the path at the end (N, Nm)."""
    peak: float = 0.0
    sd: float = 0.0
    """The uncertainty of both."""
    known: bool = True
    side: float = 0.0
    """The largest push across it (N)."""
    pressed: float = 0.0
    """How far the pressing axis went from where it first touched (m)."""
    seconds: float = 0.0
    backed: bool = False
    seen: str | None = None
    profile: list[tuple[float, float]] = field(default_factory=list)
    tip: np.ndarray | None = None
    """The gripper's tip as measured at the end of the move (torso frame)."""
    touched_at: float | None = None
    """How far along it first touched (m, rad)."""
    hinge: dict[str, Any] | None = None
    limited: float | None = None
    """The push it was held to (N, Nm) when it was asked for more."""
    log: list[tuple[float, ...]] = field(default_factory=list)
    """Each tick: time, far along (measured), sent, push along, its sd, push
    across, largest leftover, pressing push, pressing travel."""

    @property
    def trouble(self) -> bool:
        return self.ended in TROUBLE


# -- the arm ---------------------------------------------------------------------


class ComplyArm(Protocol):
    """The gripper :class:`Comply` moves."""

    side: str
    kinematics: Any
    kp: np.ndarray

    def command(self) -> np.ndarray:
        """The joints it is sent to now ``(7,)``."""

    def measured(self) -> np.ndarray | None:
        """The joints as measured, or None without a fresh reading."""

    def residual(self) -> np.ndarray | None:
        """Each joint's torque less gravity (Nm), or None."""

    def opening(self) -> float | None:
        """How open the jaws are (0..1), as measured."""

    def drive(self, linear: np.ndarray, angular: np.ndarray) -> None:
        """Move at this torso-frame velocity until the next call. Raises
        :class:`~almond_axol.servo.control.ArmBlocked`."""

    def allow(self, torque: np.ndarray | float | None) -> None:
        """How far a joint's torque may be off gravity before the control
        loop lets the arms go limp (Nm); None: no move in contact runs."""

    def settle(self) -> None:
        """Stop now, pushing on nothing: hold where the arm is."""

    def release(self) -> None:
        """Ramp to a stop."""

    def halt(self) -> None:
        """Stop in this tick."""

    def limp(self, reason: str) -> bool:
        """Let the arms go limp. False when this session can't."""


class Comply:
    """One move in contact (module docs). :meth:`run` blocks until it ends."""

    def __init__(
        self,
        arm: ComplyArm,
        motion: Motion,
        *,
        most: Limits | None = None,
        stopped: Callable[[], bool] = lambda: False,
        guards: Sequence[Callable[[np.ndarray, np.ndarray], str | None]] = (),
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rate: float = RATE_HZ,
        wrench: Wrench | None = None,
        sag: np.ndarray | None = None,
        friction: np.ndarray | None = None,
    ) -> None:
        """``guards``: each tick, given the measured joints and the ones the
        arm is sent to, returns what is in the way, or None. ``wrench``: the
        readings of the move it goes on from (:attr:`Motion.going_on`).
        ``sag``: how far the arm hangs off where it is sent with nothing
        pushing (m), from the first move of a row: a later one may start
        pressed against something. ``friction``: :attr:`.force.Wrench.friction`
        of an earlier move."""
        self.arm = arm
        self.motion = motion
        self.most = most or limits()
        self.stopped = stopped
        self.guards = guards
        self._clock = clock
        self._sleep = sleep
        self._period = 1.0 / rate
        path = motion.path
        self._turns = path.turns
        cap = self.most.torque_nm if self._turns else self.most.force_n
        self.force = min(max(0.0, float(motion.force)), cap)
        self.limited = self.force if float(motion.force) > cap + 1e-9 else None
        self.speed = min(
            abs(float(motion.speed)),
            self.most.turn_speed if self._turns else self.most.speed,
        )
        self._press_n = (
            0.0
            if motion.press is None
            else min(max(0.0, float(motion.press.force)), self.most.force_n)
        )
        self._time = min(float(motion.time_s), self.most.time_s)
        self._going_on = (
            motion.going_on and wrench is not None and wrench.zeroed and not path.turns
        )
        self.wrench = (wrench if self._going_on else None) or Wrench(
            arm.kinematics,
            arm.side,
            offset=motion.offset,
            load=motion.load,
            turning=None,
            friction=friction,
            **({} if motion.moment_sd is None else {"moment_sd": motion.moment_sd}),
        )
        self._log: list[tuple[float, ...]] = []
        self.joints: list[np.ndarray] = []
        """The measured joints at each row of the log."""
        self.torques: list[np.ndarray] = []
        """Each joint's torque less gravity there (Nm), as read."""
        self._trail: list[tuple[np.ndarray, np.ndarray]] = []
        self._since: dict[str, float] = {}
        self._recent: deque[tuple[float, float]] = deque()
        self._went: deque[tuple[float, float]] = deque()
        self._peak = 0.0
        self._side = 0.0
        self._touching = False
        self._dragged = 0.0
        self._settled = motion.gripped or self._going_on
        """Whether the baseline is from moving: good for a light touch."""
        self._touched_at: float | None = None
        self._seen: str | None = None
        self._true_sum = np.zeros(3)
        self.sag = sag
        self._now = (0.0, 0.0, 0.0, 0.0)

    # -- running ---------------------------------------------------------------

    def run(self) -> Result:
        from ..servo.control import ArmBlocked  # noqa: PLC0415

        started = self._clock()
        result: Result | None = None
        try:
            try:
                ended, message = self._move()
            except ArmBlocked as exc:
                ended, message = "refused", str(exc)
            result = self._result(ended, message, self._clock() - started)
            self._finish(result)
            result.seconds = self._clock() - started
            return result
        finally:
            if result is None:  # an error: never leave the arm pushing
                self.arm.halt()
                self.arm.settle()
            self.arm.allow(None)

    def _tick_start(self) -> float:
        now = self._clock()
        self._tick_at = now
        return now

    def _tick_end(self) -> None:
        self._sleep(max(0.0, self._period - (self._clock() - self._tick_at)))

    def _read(self, now: float) -> tuple[np.ndarray | None, bool]:
        """The measured joints, and whether the readings are fresh."""
        q = self.arm.measured()
        r = self.arm.residual()
        ok = q is not None and r is not None and self.wrench.feed(q, r, now)
        if ok:
            self._r = np.asarray(r, np.float64)[:7]
            self._good_at = now
            self._q = np.asarray(q, np.float64)
        return self._q, now - self._good_at <= STALE_S

    def _lasting(self, name: str, on: bool, now: float, seconds: float) -> bool:
        if not on:
            self._since.pop(name, None)
            return False
        return now - self._since.setdefault(name, now) >= seconds - 1e-9

    def _point(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, Any]:
        """The touching point and the gripper's rotation at joints ``q``."""
        frames = self.arm.kinematics.frames(q, self.arm.side)
        return (
            self.wrench.point(frames),
            np.asarray(frames.tip[1], np.float64),
            frames,
        )

    def _drive(self, goal: tuple[np.ndarray, np.ndarray], speed: np.ndarray) -> float:
        """Send the touching point toward ``goal``, which moves at ``speed``
        (a twist). Returns how far behind it the gripper is sent (m)."""
        p, R, frames = self._point(self.arm.command())
        off = goal[0] - p
        turn = rotation_vector(goal[1] @ R.T)
        angular = _clip(FOLLOW_GAIN * turn + speed[3:], 1.5 * self.most.turn_speed)
        linear = _clip(FOLLOW_GAIN * off + speed[:3], 1.5 * self.most.speed)
        # The jog moves the fingertips; the point is further out.
        tip = np.asarray(frames.tip[0], np.float64)
        self.arm.drive(linear + np.cross(angular, tip - p), angular)
        return float(np.linalg.norm(off))

    def _idle(self) -> None:
        self.arm.drive(np.zeros(3), np.zeros(3))

    # -- the move ----------------------------------------------------------------

    def _baseline(self) -> tuple[str, str] | None:
        """Read a moment with the arm still, before anything moves."""
        began = self._clock()
        self._good_at = began
        self._q = None
        while True:
            now = self._tick_start()
            if self.stopped():
                return "stopped", ""
            self._read(now)
            if now - self._good_at > LOST_S or (
                self._q is None and now - began > LOST_S
            ):
                return "lost", "The arm's force readings stopped, so it didn't move."
            if self._q is not None and now - began >= STILL_S:
                if self._going_on or self.wrench.zero(seconds=STILL_S):
                    return None
            self._tick_end()

    def _move(self) -> tuple[EndedBy, str]:
        motion, path = self.motion, self.motion.path
        ended = self._baseline()
        if ended is not None:
            return ended  # type: ignore[return-value]
        # Where the point is sent and where it is, at the start. The path is
        # followed by the second; the first hangs on to it.
        c0, R0, _ = self._point(self.arm.command())
        m0, _, frames = self._point(self._q)
        if self.sag is None:
            self.sag = _clip(m0 - c0, SAG_M)
        sag = self.sag
        facing = R0 if motion.facing is None else motion.facing
        begin = m0
        if motion.over is not None:
            keep = path.tangent(0.0) if motion.press is None else motion.press.axis
            keep = _unit(keep)
            begin = np.asarray(motion.over, np.float64) + facing @ self.wrench.offset
            begin = begin + keep * float((m0 - begin) @ keep)
        path.begin(begin, facing)
        if self._turns:
            self.wrench.turning = R0.T @ path.tangent(0.0)
        farthest = self.most.turn_rad if self._turns else self.most.travel_m
        if isinstance(path, Spiral):
            farthest = path.length  # round and round, never far
        self._allow(frames)
        opening = self.arm.opening()
        began = last = self._clock()
        self._moving_at: float | None = None
        sent = there = 0.0
        soft = np.zeros(len(motion.soft))
        pressed = press_at = 0.0
        press_from: float | None = None
        true = np.zeros(3)
        reached: float | None = None
        n = None if motion.press is None else _unit(motion.press.axis)
        self._went.append((began, 0.0))
        while True:
            now = self._tick_start()
            dt = min(max(now - last, 0.0), 0.1)
            last = now
            if self.stopped():
                return "stopped", ""
            q, fresh = self._read(now)
            if not fresh:
                if now - self._good_at > LOST_S:
                    return "lost", "The arm's force readings stopped, so it stopped."
                self._idle()
                self._tick_end()
                continue
            m, Rm, frames = self._point(q)
            path.moved(m, Rm, self.wrench.reading)
            length = min(path.length, farthest)
            t = path.tangent(sent)
            there = path.progress(sent, m, Rm)
            self._zero(m - m0, now, there)
            reading = self.wrench.reading
            assert reading is not None
            push, sd = reading.about(t) if self._turns else reading.along(t)
            push = -push  # what the thing pushes back with
            on_press = 0.0 if n is None else -reading.along(n)[0]
            side = self._sideways(reading, t, n)
            self._peak = max(self._peak, push)
            self._side = max(self._side, side)
            left = float(np.max(np.abs(reading.leftover)))
            self._now = (there, push, sd, side)
            self._known = sd <= (1.2 if self._turns else 5.0)
            press_at = 0.0 if n is None else float((m - m0) @ n)
            firm = max(TOUCH_N, 0.8 * self._press_n)
            if (
                n is not None
                and press_from is None
                and self._lasting("firm", on_press >= firm, now, FIRM_S)
            ):
                press_from = press_at
            pressed_by = 0.0 if press_from is None else press_at - press_from
            self._pressed = pressed_by
            if len(self._log) < 10_000:
                self._log.append(
                    (now, there, sent, push, sd, side, left, on_press, press_at)
                )
                self.joints.append(q.copy())
                self.torques.append(self._r.copy())
            # Something wrong?
            trouble = self._trouble(reading, push, side, left, on_press, now)
            if trouble is not None:
                return trouble
            if motion.holding and opening is not None:
                jaws = self.arm.opening()
                if self._lasting(
                    "slip", jaws is not None and jaws < opening - SLIP, now, 0.1
                ):
                    return "slipped", "What the gripper held slipped out of the jaws."
            for guard in self.guards:
                why = guard(q, self.arm.command())
                if why:
                    return "obstacle", why
            # Done?
            done = self._done(push, sd, there, pressed_by, now - began, now)
            if done is not None:
                if done[0] != "force" or motion.hold_s <= 0.0:
                    return done
                reached = now if reached is None else reached
            if reached is not None and now - reached >= motion.hold_s:
                return "force", ""
            if there >= length - (END_RAD if self._turns else END_M):
                return "end", ""
            if self._lasting("end_late", sent >= length - 1e-9, now, 3.0):
                return "end", ""
            if now - began > self._time:
                return "time", ""
            # How fast along the path: slower the nearer the push is to its
            # limit, and back when it is over.
            give = GIVE_NM if self._turns else GIVE_N
            cap = self._cap(reached is not None)
            along = (cap - max(push, 0.0)) / give
            if n is not None and press_from is None:
                along = 0.0  # not before it presses on the surface
            elif n is not None and on_press < LIFTED_SHARE * self._press_n:
                along = min(along, 0.0)  # over a hole or a step: let it sink
            v = float(np.clip(along, -self.speed, self.speed))
            if motion.force <= 0.0:
                v = 0.0
            if reached is not None:
                v = float(np.clip(v, -self.speed / 2, self.speed / 2))
            lead = self._lead(frames, t)
            # Past the end too: friction holds the arm back, and a push at
            # the very end must be able to build up.
            far = length if isinstance(path, Spiral) else length + lead
            ahead = min(far, there + lead)
            sent_before = sent
            sent = float(np.clip(sent + v * dt, max(0.0, there - lead), ahead))
            v = (sent - sent_before) / dt if dt > 0.0 else 0.0
            # The soft axes give way, the pressing one keeps its force.
            at = np.zeros(3)
            bent = np.zeros(3)
            moving = np.zeros(6)
            for i, s in enumerate(motion.soft):
                soft[i], rate = self._give(s, soft[i], reading, dt)
                if s.turn:
                    bent += _unit(s.axis) * soft[i]
                    moving[3:] += _unit(s.axis) * rate
                else:
                    at += _unit(s.axis) * soft[i]
                    moving[:3] += _unit(s.axis) * rate
            if n is not None:
                assert motion.press is not None
                rate = float(
                    np.clip(
                        (self._press_n - on_press) / GIVE_N,
                        -GIVE_SPEED,
                        GIVE_SPEED if press_from is not None else GIVE_SPEED / 2,
                    )
                )
                reach = motion.press.reach
                room = self._lead(frames, n, self._press_n)
                new = float(
                    np.clip(
                        pressed + rate * dt,
                        max(-reach, press_at - room),
                        min(reach, press_at + room),
                    )
                )
                moving[:3] += n * ((new - pressed) / dt if dt > 0.0 else 0.0)
                pressed = new
                at += n * pressed
                if press_at >= reach - 1e-4 and press_from is None:
                    return "end", "It found no surface to press on."
            # The held axes: make up for what the arm hangs off by.
            p, R = path.pose(sent)
            true = self._true(true, m, path.pose(there)[0] + at, t, n, side, dt)
            goal = (p - sag + at + true, exp_rotation(bent) @ R)
            if self._turns:
                moving[3:] += t * v
            else:
                moving[:3] += t * v
            behind = self._drive(goal, moving)
            if self._lasting("blocked", behind > BLOCKED_M, now, BLOCKED_S):
                return "blocked", (
                    "The arm can't go further that way: a joint limit, the "
                    "robot's body or the other arm holds it back."
                )
            self._mark()
            self._tick_end()

    def _allow(self, frames: Any) -> None:
        """Tell the control loop what torques this move may cause."""
        J = frames.jacobian(self.wrench.point(frames))
        if self._turns:
            most = float(np.max(np.abs(J[3:].T @ self.motion.path.tangent(0.0))))
            torque = most * self.force
        else:
            torque = float(np.linalg.norm(J[:3], axis=0).max()) * self.force
        torque += float(np.linalg.norm(J[:3], axis=0).max()) * self._press_n
        # What it holds, weighed or not, is there before it starts.
        torque += min(float(np.nanmax(np.abs(self._r))), HELD_NM)
        self._allowed = torque + LOOP_MARGIN_NM
        self.arm.allow(self._allowed)

    def _cap(self, reached: bool) -> float:
        """The push along the path it slows down for (N, Nm): a little over
        what was asked, so that is reached; and while the first baseline is
        all there is, enough to get over the joints' friction."""
        cap = self.force * (1.0 if reached else 1.1)
        if not self._settled:
            cap = max(cap, 1.2 * UNSETTLED * (TOUCH_NM if self._turns else TOUCH_N))
        return cap

    def _zero(self, gone: np.ndarray, now: float, there: float) -> None:
        """Take the baseline again once the arm moves, and let it follow
        while nothing touches."""
        if self.motion.gripped or self._going_on or self._touching:
            return
        if self._moving_at is None:
            far = abs(there) > 0.02 if self._turns else False
            if far or float(np.linalg.norm(gone)) > MOVING_M:
                self._moving_at = now
            return
        reading = self.wrench.reading
        # Nothing seems to push, along the way least of all: a push that rises
        # slowly must not become the baseline.
        quiet = reading is None or (
            float(np.linalg.norm(reading.force)) < 1.5 * TOUCH_N
            and self._now[1] < (0.4 * TOUCH_NM if self._turns else 0.4 * TOUCH_N)
        )
        moved = now - self._moving_at
        if moved >= MOVING_S and not self._settled:
            # What the first baseline (the arm still) makes of it: more than
            # the joints' friction setting off is a touch already.
            if reading is None or float(np.linalg.norm(reading.force)) < 3 * TOUCH_N:
                self.wrench.zero(seconds=MOVING_S)
                self._settled = True
                self._peak = 0.0
                self._side = 0.0
                self._recent.clear()
            return
        if self._settled and quiet and moved > 2 * MOVING_S:
            self.wrench.roll()

    def _sideways(self, reading: Reading, t: np.ndarray, n: np.ndarray | None) -> float:
        """The push (N) along the axes that are held, less what the
        estimate's uncertainty may make up."""
        held = np.eye(3)
        free = [] if self._turns else [t]
        free += [_unit(s.axis) for s in self.motion.soft if not s.turn]
        if n is not None:
            free.append(n)
        if isinstance(self.motion.path, Swing):
            return 0.0  # it gives way to all of them
        for a in free:
            a = held @ a
            size = float(np.linalg.norm(a))
            if size > 1e-6:
                a = a / size
                held = held - np.outer(a, a)
        side = held @ reading.force
        size = float(np.linalg.norm(side))
        if size < 1e-6:
            return 0.0
        _, sd = reading.along(side / size)
        return max(0.0, size - sd)

    def _trouble(
        self,
        reading: Reading,
        push: float,
        side: float,
        left: float,
        on_press: float,
        now: float,
    ) -> tuple[EndedBy, str] | None:
        sd = self._now[2]
        if self._lasting("arm", left > LEFTOVER_NM, now, GUARD_S):
            return "arm", (
                "Something pushes on the arm itself, not on the gripper: it "
                "touches something, or someone holds it."
            )
        over = self._cap(True) * OVER_SHARE + (0.5 if self._turns else OVER_N) + sd
        total = push
        if not self._turns and self._press_n > 0.0:
            press_over = self._press_n * OVER_SHARE + OVER_N + sd
            if self._lasting("press", on_press > press_over, now, GUARD_S):
                return "force_limit", (
                    f"The surface pushed back with {on_press:.0f} N, more than "
                    f"the {self._press_n:.0f} N asked for."
                )
        if self._lasting("over", total > over, now, GUARD_S):
            unit = "Nm" if self._turns else "N"
            return "force_limit", (
                f"It pushed back with {total:.1f} {unit}, more than the "
                f"{self.force:.1f} {unit} asked for."
            )
        most_side = max(self.motion.side_n, 0.6 * self.force if not self._turns else 0)
        if self._lasting("side", side > most_side, now, GUARD_S):
            return "side", (
                f"Something pushed the gripper sideways with {side:.0f} N, which "
                "isn't part of the move."
            )
        # All of it together, the ways that give way too: those only go so far.
        whole = float(np.linalg.norm(reading.force)) - sd
        asked = math.hypot(0.0 if self._turns else self.force, self._press_n)
        if self._lasting("whole", whole > asked * OVER_SHARE + WHOLE_N, now, GUARD_S):
            return "side", (
                f"Something pushed the gripper with {whole:.0f} N, more than the "
                "move makes."
            )
        limit = -(1.0 if self._turns else SIDE_N) - sd
        if not isinstance(self.motion.path, Spiral) and self._lasting(
            "pushed", push < limit, now, GUARD_S
        ):
            return "pushed", "Something pushed the gripper along the way it moves."
        turned = reading.moment
        if self._turns:
            t = self.motion.path.tangent(0.0)
            turned = turned - t * float(turned @ t)
        most_nm = SIDE_NM + 0.05 * (self.force if not self._turns else 0.0)
        if not any(s.turn for s in self.motion.soft) and self._lasting(
            "moment", float(np.linalg.norm(turned)) > most_nm, now, GUARD_S
        ):
            return "side", (
                "Something turned the gripper with "
                f"{float(np.linalg.norm(turned)):.1f} Nm, which isn't part of the "
                "move."
            )
        return None

    def _done(
        self, push: float, sd: float, there: float, deep: float, ran: float, now: float
    ) -> tuple[EndedBy, str] | None:
        least = TOUCH_NM if self._turns else TOUCH_N
        if not self._settled:
            least = UNSETTLED * least
        touch = max(least, TOUCH_SIGMAS * sd)
        # Before the baseline from moving, the joints' friction may be all
        # there is to a push.
        sure = 0.0 if self._settled else least
        if self._lasting(
            "touch", push >= max(min(touch, 0.8 * self.force), sure), now, HOLD_S
        ):
            if not self._touching:
                self._touching = True
                self._touched_at = there
        self._recent.append((now, push))
        while now - self._recent[0][0] > DROP_S:
            self._recent.popleft()
        self._went.append((now, there))
        while now - self._went[0][0] > STUCK_S and len(self._went) > 2:
            self._went.popleft()
        for until in self.motion.until:
            kind, value = until.kind, until.value
            if kind == "force":
                want = min(self.force if value is None else value, self.force)
                want = max(want, sure)
                if self._lasting("force", push >= want, now, HOLD_S):
                    return "force", ""
            elif kind == "contact":
                want = touch if value is None else max(value, TOUCH_SIGMAS * sd)
                want = max(min(want, 0.95 * self.force), sure)
                if self._lasting("contact", push >= want, now, HOLD_S):
                    return "contact", ""
            elif kind == "gives_way":
                drop = (DROP_NM if self._turns else DROP_N) if value is None else value
                top = max(v for _, v in self._recent)
                fell = top - push
                if self._lasting(
                    "drop",
                    self._settled
                    and top >= 0.9 * least
                    and fell >= max(drop, DROP_SHARE * top),
                    now,
                    0.02,
                ):
                    return "gives_way", ""
                # The arm is a spring: what lets go of it lets it jump ahead.
                past = [a for t, a in self._went if now - t <= JUMP_S]
                jump = there - past[0] - self.speed * JUMP_S
                held = self.motion.gripped or self._touching
                if held and jump > (JUMP_RAD if self._turns else JUMP_M):
                    return "gives_way", ""
            elif kind == "free":
                # Steady drag counts as pushing back before a touch is sure.
                drag = max(sure, least, 2.0 * sd)
                if self._lasting("dragged", push >= drag, now, 0.15):
                    self._dragged = max(self._dragged, push)
                low = FREE_SHARE * min(self._dragged, touch)
                if self._dragged > 0.0 and self._lasting(
                    "free", push < low, now, FREE_S
                ):
                    return "free", ""
            elif kind == "stuck":
                span = self._went[-1][0] - self._went[0][0]
                gone = max(v for _, v in self._went) - self._went[0][1]
                still = gone < (STUCK_RAD if self._turns else STUCK_M)
                if (
                    span >= STUCK_S - 0.05
                    and still
                    and push >= min(0.75 * self.force, self.force - sd)
                ):
                    return "stuck", ""
            elif kind == "seen":
                assert until.check is not None
                what = until.check()
                if what:
                    self._seen = what
                    return "seen", ""
            elif kind == "deep":
                assert value is not None
                if self._lasting("deep", deep >= value, now, HOLD_S):
                    return "seated", ""
            elif kind == "caught":
                assert value is not None
                held = math.hypot(push, self._now[3])
                if self._lasting("caught", held >= value, now, 0.15):
                    return "caught", ""
            elif kind == "time":
                if ran >= float(value or 0.0):
                    return "time", ""
        return None

    def _lead(self, frames: Any, t: np.ndarray, force: float | None = None) -> float:
        """How far past where it is the gripper may be sent along ``t``."""
        J = frames.jacobian(self.wrench.point(frames))
        turn = self._turns and force is None
        k = stiffness(J, t, self.arm.kp, turn=turn)
        most = (self.force if force is None else force) * 1.2 / k
        return most + (SLACK_RAD if turn else SLACK_M)

    def _give(
        self, soft: Soft, now_at: float, reading: Reading, dt: float
    ) -> tuple[float, float]:
        """The next offset of a soft axis and its rate."""
        a = _unit(soft.axis)
        f, sd = reading.about(a) if soft.turn else reading.along(a)
        dead = max(DEAD_NM if soft.turn else DEAD_N, 0.5 * sd)
        f = math.copysign(max(0.0, abs(f) - dead), f)
        gain = GIVE_NM if soft.turn else GIVE_N
        most = GIVE_TURN if soft.turn else GIVE_SPEED
        rate = float(np.clip((f - soft.spring * now_at) / gain, -most, most))
        new = float(np.clip(now_at + rate * dt, -soft.reach, soft.reach))
        return new, (new - now_at) / dt if dt > 0.0 else 0.0

    def _true(
        self,
        true: np.ndarray,
        m: np.ndarray,
        want: np.ndarray,
        t: np.ndarray,
        n: np.ndarray | None,
        side: float,
        dt: float,
    ) -> np.ndarray:
        """Send the gripper a little further across the path when it hangs
        off it, unless something pushes it there. That goes for a soft axis
        too: pushing one way bends the arm another, and only what pushes on
        the gripper may move it."""
        path = self.motion.path
        if isinstance(path, Swing):
            return true
        touching = self._touching or self._going_on or self.motion.gripped
        searching = isinstance(path, Spiral)  # drag, not something in its way
        if side > (1.5 if touching else 2.5) * TOUCH_N and not searching:
            return self._true_sum
        off = want - m
        free = [] if self._turns or isinstance(path, Spiral) else [t]
        if n is not None:
            free.append(n)
        for a in free:
            off = off - a * float(off @ a)
        total = self._true_sum + _clip(off, 0.004) * TRUE_GAIN * dt
        for a in free:
            total = total - a * float(total @ a)
        most = TRUE_DRAG_M if searching else TRUE_M
        self._true_sum = _clip(total, most)
        return _clip(self._true_sum + TRUE_SHARE * off, most)

    def _mark(self) -> None:
        """Keep where the gripper was sent, for the way back."""
        p, R, _ = self._point(self.arm.command())
        if self._trail:
            at, turned = self._trail[-1]
            near = float(np.linalg.norm(p - at)) < 0.001
            if near and float(np.linalg.norm(rotation_vector(R @ turned.T))) < 0.02:
                return
        self._trail.append((p, R))

    # -- the end -------------------------------------------------------------------

    def _result(self, ended: EndedBy, message: str, seconds: float) -> Result:
        there, push, sd, _ = self._now
        tip = None
        if self._q is not None:
            tip = self._point(self._q)[2].tip[0]
        path = self.motion.path
        return Result(
            ended,
            there,
            self._turns,
            message,
            force=push,
            peak=self._peak,
            sd=sd,
            known=getattr(self, "_known", True),
            side=self._side,
            pressed=getattr(self, "_pressed", 0.0),
            seconds=seconds,
            seen=self._seen,
            profile=self._profile(),
            tip=None if tip is None else np.asarray(tip, np.float64),
            touched_at=self._touched_at,
            hinge=path.hinge() if isinstance(path, Swing) and self._trail else None,
            limited=self.limited,
            log=self._log,
        )

    def _profile(self) -> list[tuple[float, float]]:
        """The push along the way, in at most :data:`PROFILE_POINTS` points:
        evenly spread in time, the hardest one always among them."""
        if not self._log:
            return []
        log = np.asarray([(row[1], row[3]) for row in self._log])
        picks = set(np.linspace(0, len(log) - 1, PROFILE_POINTS - 1).astype(int))
        picks.add(int(np.argmax(log[:, 1])))
        return [(float(log[i, 0]), float(log[i, 1])) for i in sorted(picks)]

    def _finish(self, result: Result) -> None:
        """Leave the arm safe: not pushing, and where it should be."""
        ended = result.ended
        if ended == "stopped":
            self.arm.halt()
            self.arm.settle()
            return
        if ended == "arm" and self.arm.limp(result.message):
            return
        if ended in ("lost", "refused", "arm"):
            self.arm.halt()
            self.arm.settle()
            return
        try:
            if result.trouble:
                result.backed = self._back(BACK_M)
            elif self.motion.then == "back":
                result.backed = self._back(None)
            elif self.motion.then != "press":
                self._relax()
        except Exception:
            self.arm.halt()
            self.arm.settle()
            raise
        if self.stopped():
            result.ended = "stopped"
            self.arm.halt()
            self.arm.settle()
        else:
            self.arm.release()

    def _relax(self) -> None:
        """Take back the push: along the way it pushed, bring where the
        gripper is sent to where it is now, and a little further back while the
        joints' friction still holds it against the thing. Across it, it is
        held as before: it never runs from a push."""
        if self._q is None:
            return
        began = self._clock()
        sag = np.zeros(3) if self.sag is None else self.sag
        here, R, _ = self._point(self._q)
        p, sent, _ = self._point(self.arm.command())
        away = np.zeros(3)
        axes = []
        if self.motion.press is not None:
            axes.append(_unit(self.motion.press.axis))
        if not self._turns:
            axes.append(self.motion.path.tangent(self._now[0]))
            R = sent
        for a in axes:
            p = p - a * float((p - (here - sag)) @ a)
        if self.motion.gripped or self.motion.soft:
            axes = []  # held by the thing, or inside it: no further back
        while self._clock() - began < RELAX_S and not self.stopped():
            self._tick_start()
            _, fresh = self._read(self._tick_at)
            reading = self.wrench.reading
            if not fresh or reading is None:
                break
            pushing = False
            for a in axes:
                f = float(reading.force @ a)  # negative: it is pushed back
                if f < -RELAX_N and float(away @ a) > -RELAX_M:
                    away = away - a * RELAX_STEP_M
                    pushing = True
            behind = self._drive((p + away, R), np.zeros(6))
            if behind < 0.001 and not pushing:
                break
            self._tick_end()

    def _back(self, far: float | None) -> bool:
        """Go back the way it came: ``far`` (m) and until nothing pushes, or
        all the way (None). Stops when something is in the way back too."""
        if not self._trail or self._q is None:
            return False
        start, _, _ = self._point(self._q)
        speed = BACK_TURN if self._turns else BACK_SPEED
        started = self._clock()
        worst = None
        i = float(len(self._trail) - 1)
        last = started
        lost = False
        while True:
            now = self._tick_start()
            if self.stopped():
                return False
            q, fresh = self._read(now)
            if not fresh or q is None:
                lost = now - self._good_at > LOST_S
                if lost:
                    break
                self._idle()
                self._tick_end()
                continue
            reading = self.wrench.reading
            size = 0.0 if reading is None else float(np.linalg.norm(reading.force))
            worst = size if worst is None else min(worst, size)
            m, _, _ = self._point(q)
            gone = float(np.linalg.norm(m - start))
            if far is not None and (
                (gone >= far and size < 2 * TOUCH_N) or gone >= 4 * far
            ):
                break
            if size > max(self.force if not self._turns else 0.0, SIDE_N) + worst + 4.0:
                break  # held on the way back
            if now - started > BACK_TIME_S:
                break
            p, R = self._trail[int(i)]
            behind = self._drive((p, R), np.zeros(6))
            if behind < 0.004:
                if i <= 0.0 and behind < 0.001:
                    break
                step = 0.02 if self._turns else 0.001
                i = max(0.0, i - speed * min(max(now - last, 0.0), 0.1) / step)
            last = now
            self._tick_end()
        if lost:
            self.arm.halt()
            self.arm.settle()
            return False
        self._relax()
        return True


# -- the session's arm -----------------------------------------------------------


class JogArm:
    """One gripper of a Teleop session as :class:`Comply`'s arm: the page's
    gripper jog (:class:`~almond_axol.servo.arm.SessionArm`) with the arm's
    measured joints and torques."""

    def __init__(self, session: Any, arm: str) -> None:
        from ..servo.arm import SessionArm  # noqa: PLC0415

        self._jog = SessionArm(session, arm)
        self.session = session
        self.side = arm
        self._span = slice(0, 7) if arm == "left" else slice(7, 14)
        controller = session.controller
        self.kinematics = controller.planner.kinematics
        self.kp = joint_stiffness(arm)
        self._robot = getattr(getattr(controller, "_robot", None), "mode", None)
        self._allowed: float | None = None
        self._last: np.ndarray | None = None
        self._last_at = 0.0

    @property
    def on_robot(self) -> bool:
        return self._robot == "hardware"

    @property
    def cancelled(self) -> bool:
        return self._jog.cancelled

    def watch_stop(self) -> None:
        self._jog.watch_stop()

    def close(self) -> None:
        self._jog.close()

    def command(self) -> np.ndarray:
        return np.asarray(self.session.current_q(), np.float64)[self._span]

    def measured(self) -> np.ndarray | None:
        read = getattr(self.session, "measured_arms", None)
        if read is not None:  # a simulated arm with its own physics
            q = read()
            return None if q is None else np.asarray(q, np.float64)[self._span]
        if not self.on_robot:
            return self.command()
        from ..scene import feed  # noqa: PLC0415
        from .guard import MEASURED_FRESH_S  # noqa: PLC0415

        sample = feed.latest_joints()
        if sample is None or feed.now() - sample.t > MEASURED_FRESH_S:
            return None
        q = sample.q_left if self.side == "left" else sample.q_right
        return np.asarray(q[:7], np.float64)

    def residual(self) -> np.ndarray | None:
        read = None
        if self.on_robot:
            from ..servo.contact import residuals_reader  # noqa: PLC0415

            read = residuals_reader()
        if read is None:
            read = getattr(self.session, "contact_torques", None)
        try:
            both = None if read is None else read()
        except Exception:  # noqa: BLE001 - no reading this tick
            return None
        mine = None if both is None else both[0 if self.side == "left" else 1]
        if mine is None or not self.on_robot:
            return mine
        # A motor that stopped reporting leaves the same numbers standing.
        now = time.monotonic()
        mine = np.array(mine, np.float64)
        if self._last is None or not np.array_equal(mine, self._last, equal_nan=True):
            self._last, self._last_at = mine, now
        return mine if now - self._last_at <= STALE_S else None

    def opening(self) -> float | None:
        read = getattr(self.session, "measured_grip", None)
        value = None if read is None else read()[0 if self.side == "left" else 1]
        return None if value is None or not math.isfinite(value) else float(value)

    def drive(self, linear: np.ndarray, angular: np.ndarray) -> None:
        if self._allowed is not None:
            self.allow(self._allowed)
        self._jog.drive(linear, angular)

    def allow(self, torque: np.ndarray | float | None) -> None:
        self._allowed = None if torque is None else float(np.max(torque))
        allow = getattr(self.session.controller, "allow_contact", None)
        if allow is not None:
            allow(self.side, self._allowed)

    def settle(self) -> None:
        q = self.measured()
        hold = getattr(self.session.controller, "hold_arm", None)
        if q is None or hold is None:
            return
        from .guard import RELIEVE_RAD  # noqa: PLC0415

        if float(np.max(np.abs(q - self.command()))) <= RELIEVE_RAD:
            hold(self.side, q)

    def release(self) -> None:
        self._jog.release()

    def halt(self) -> None:
        self._jog.halt()

    def limp(self, reason: str) -> bool:
        limp = getattr(self.session, "request_limp", None)
        if limp is None or not self.on_robot:
            return False
        self._jog.halt()
        limp(reason)
        return True


def joint_stiffness(arm: str) -> np.ndarray:
    """``arm``'s joint stiffness (Nm/rad) as the motors run it: the gains in
    the robot's settings, blended by its stiffness."""
    try:
        from ..constants import ARM_JOINTS  # noqa: PLC0415
        from ..robot.config import _apply_stiffness  # noqa: PLC0415
        from ..settings import shared_axol_config  # noqa: PLC0415

        config = shared_axol_config()
        joints = _apply_stiffness(
            getattr(config, arm), getattr(config, f"{arm}_stiffness")
        )
        kp = np.array([float(getattr(joints, j.value).kp) for j in ARM_JOINTS])
        if np.all(np.isfinite(kp)) and np.all(kp > 1.0):
            return kp
    except Exception:  # noqa: BLE001 - the usual gains
        _logger.debug("agent: could not read the joint gains", exc_info=True)
    return JOINT_KP.copy()
