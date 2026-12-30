"""What the agent does by feel: push, pull, twist, slide, insert, set down, weigh.

Each is a few lines over one loop (:class:`~.comply.Comply`): a path, how hard,
which axes give way, and what ends it. :class:`Feeler` runs them on one arm,
in the torso frame, in metres and newtons; :mod:`.contact_tools` makes the
agent's tools of them.

**Finding a place once.** What a contact finds (a surface, a hole's centre, a
hinge) comes back as a :class:`Found`: the arm's joints as measured there, as
they are with nothing pushing the gripper, and how sure that is. Sent back to
the same joints, an arm comes back to the same place, so a repeated task
needs the search only once. Two things make it exact:

- A surface is where the push began, not where it ended the move: by then the
  fingers and the arm have bent.
- A hole's centre is the middle between two touches on opposite sides
  (:meth:`Feeler.centre`). What friction in the joints and the flexible
  fingers add to one touch, they take from the other.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from .comply import (
    Arc,
    Comply,
    ComplyArm,
    Limits,
    Line,
    Motion,
    Path,
    Press,
    Result,
    Soft,
    Spiral,
    Swing,
    Turn,
    Until,
    limits,
)
from .force import GRAVITY, Load

_logger = logging.getLogger(__name__)

UP = np.array([0.0, 0.0, 1.0])

# Usual pushes (N) and how far apart the two ends of a search are (m).
PRESS_N = 5.0
PULL_N = 8.0
SEARCH_N = 3.0
# A search presses harder than the joints' friction holds (3 to 4 N), or the arm
# hangs over the opening instead of sinking in.
FIND_N = 5.0
SEAT_N = 8.0
SEARCH_REACH_M = 0.006
# Over the opening, the part has this long to sink into it (s), at a speed
# between these (m/s).
SINK_S = 0.15
SEARCH_SPEED = (0.004, 0.01)
# In the hole: this much deeper than the surface around it (m).
IN_HOLE_M = 0.0015
# A surface further than it was said to be at most by this (m) isn't one.
PAST_M = 0.002
# Deeper than it can be by this (m): the part slid back in the jaws.
TOO_DEEP_M = 0.005
# Caught on its rim: the surface holds the part sideways by more than this (N)
# and this share of the push on it. Friction alone does not.
CAUGHT_N = 4.0
CAUGHT_SHARE = 1.0
# Where it was caught the hole is close: the next search goes this far (m).
NEAR_M = 0.003
# Finding the middle of a hole: each side is pressed this hard (N), more than
# the joints' friction, from at most this far (m).
CENTRE_N = 6.0
CENTRE_REACH_M = 0.004
# A push's beginning is looked for over this much of the way before it was sure
# (m).
ONSET_M = 0.012
# An arm sent back to the same joints is this close to where it was (m).
REPEAT_M = 0.0002
# Where a grip on a handle is, along the way the fingers don't centre it (m).
GRIP_SD_M = 0.001
# Weighing: up and down by this far (m), this fast (m/s).
WEIGH_M = 0.015
WEIGH_SPEED = 0.015
# How far each joint's torque may be off by the arm's own model (Nm), alone
# and against the same arm weighed empty at about the same pose.
MODEL_NM = np.array([0.35, 0.35, 0.20, 0.20, 0.12, 0.10, 0.10])
TARED_NM = np.array([0.15, 0.15, 0.10, 0.10, 0.06, 0.05, 0.05])
TARE_NEAR_M = 0.15
TARE_NEAR_RAD = math.radians(25.0)
# One grip turns something at most this far (rad), then takes it again.
GRIP_TURN_RAD = math.radians(100.0)


@dataclass(frozen=True)
class Found:
    """A place found by touch."""

    what: str
    arm: str
    joints: np.ndarray
    """The arm's seven joints there as measured (rad), nothing pushing."""
    sent: np.ndarray
    """The joints it was sent to there (rad): the arm hangs a little off."""
    position: np.ndarray
    """The fingertips there (torso frame, m)."""
    rotation: np.ndarray
    sd: np.ndarray
    """How sure it is, along the torso's x, y and z (m, one standard
    deviation)."""
    along: np.ndarray | None = None
    """The only way it is known, for a surface (unit); None: every way."""

    @property
    def sd_m(self) -> float:
        """Its uncertainty in the way it is known (m)."""
        if self.along is None:
            return float(np.max(self.sd))
        return float(np.linalg.norm(self.sd * self.along))


@dataclass
class Outcome:
    """What one action did."""

    ok: bool
    say: str
    result: Result
    steps: list[Result] = field(default_factory=list)
    found: Found | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Weight:
    """What the gripper holds."""

    kg: float
    sd_kg: float
    centre: np.ndarray
    """Its centre from the fingertips (tip frame, m)."""
    sd_m: np.ndarray
    tared: bool

    @property
    def load(self) -> Load:
        return Load(max(0.0, self.kg), self.centre, self.sd_kg, float(self.sd_m.max()))


@dataclass(frozen=True)
class Tare:
    """An empty gripper's readings at a pose."""

    torques: np.ndarray
    position: np.ndarray
    rotation: np.ndarray


def _across(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two directions across ``axis`` (unit)."""
    a = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    x = a - axis * float(a @ axis)
    x = x / np.linalg.norm(x)
    return x, np.cross(axis, x)


def _onset(far: np.ndarray, push: np.ndarray) -> tuple[float, float]:
    """Where a push began, and how sure that is (m): level before, and then
    growing evenly with how far the gripper went on."""
    best = None
    tried = np.arange(float(far[0]), float(far[-1]), 1e-4)
    errors = np.full(len(tried), np.inf)
    for i, x0 in enumerate(tried):
        A = np.column_stack([np.maximum(0.0, far - x0), np.ones(len(far))])
        fit, *_ = np.linalg.lstsq(A, push, rcond=None)
        if fit[0] <= 0.0:
            continue
        errors[i] = float(((A @ fit - push) ** 2).sum())
        if best is None or errors[i] < errors[best]:
            best = i
    if best is None:
        return float(far[-1]), 0.002
    # The readings are smoothed: about one in three stands alone.
    each = 3.0 * max(errors[best] / max(len(far) - 3, 1), 0.2**2)
    near = tried[errors <= errors[best] + each]
    return float(tried[best]), max(0.0002, float(np.ptp(near)) / 2.0)


def settle(direction: np.ndarray) -> Motion:
    """Take back a push along ``direction`` without going anywhere."""
    return Motion(Line(-direction, 0.002), speed=0.01, force=3.0)


class Feeler:
    """The actions on one arm (module docs)."""

    def __init__(
        self,
        arm: ComplyArm,
        *,
        most: Limits | None = None,
        stopped: Callable[[], bool] = lambda: False,
        guards: Sequence[Callable[[np.ndarray, np.ndarray], str | None]] = (),
        load: Load | None = None,
        holding: bool = False,
        offset: np.ndarray | None = None,
        friction: np.ndarray | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.arm = arm
        self.most = most or limits()
        self.stopped = stopped
        self.guards = guards
        self.load = load
        self.holding = holding
        self.offset = offset
        self._clock = clock
        self._sleep = sleep
        self.last: Comply | None = None
        self._facing: np.ndarray | None = None
        self._friction = friction

    # -- helpers -----------------------------------------------------------------

    def run(self, motion: Motion) -> Result:
        motion = replace(
            motion,
            load=motion.load or self.load,
            holding=motion.holding or self.holding,
            offset=self.offset if motion.offset is None else motion.offset,
            facing=self._facing if motion.facing is None else motion.facing,
        )
        last = self.last
        before = None if last is None else last.wrench
        self.last = Comply(
            self.arm, motion, wrench=before,
            sag=None if last is None else last.sag,
            friction=self._friction if before is None else before.friction,
            most=self.most, stopped=self.stopped,
            guards=self.guards, clock=self._clock, sleep=self._sleep,
        )  # fmt: skip
        result = self.last.run()
        _logger.info(
            "agent: %s by feel ended with %s after %.1f s: %.4f %s, %.1f (peak %.1f)",
            type(motion.path).__name__, result.ended, result.seconds, result.moved,
            "rad" if result.turns else "m", result.force, result.peak,
        )  # fmt: skip
        return result

    def _frames(self, q: np.ndarray) -> Any:
        return self.arm.kinematics.frames(q, self.arm.side)

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The fingertips as measured (as sent without a reading)."""
        q = self.arm.measured()
        p, R = self._frames(self.arm.command() if q is None else q).tip
        return np.asarray(p, np.float64), np.asarray(R, np.float64)

    def found(
        self,
        what: str,
        q: np.ndarray,
        position: np.ndarray | None,
        sd: np.ndarray,
        *,
        along: np.ndarray | None = None,
    ) -> Found:
        """A place at the measured joints ``q``, or a little off them at
        ``position`` (the fingertips)."""
        q = np.asarray(q, np.float64).copy()
        sent = self.arm.command() - (q if self._q_now is None else self._q_now)
        if position is not None:
            for _ in range(3):
                frames = self._frames(q)
                p = np.asarray(frames.tip[0], np.float64)
                J = frames.jacobian(p)
                off = np.concatenate([position - p, np.zeros(3)])
                q = q + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), off)
        p, R = self._frames(q).tip
        return Found(
            what,
            self.arm.side,
            q,
            q + sent,
            np.asarray(p, np.float64),
            np.asarray(R, np.float64),
            np.hypot(np.asarray(sd, np.float64), REPEAT_M),
            along,
        )

    @property
    def _q_now(self) -> np.ndarray | None:
        return self.arm.measured()

    def _touched(self, what: str, axis: np.ndarray) -> Found | None:
        """Where the last move's push began: the surface."""
        run = self.last
        if run is None or run._touched_at is None:  # noqa: SLF001
            return None
        log = np.asarray([row[:5] for row in run._log])  # noqa: SLF001
        far, push = log[:, 1], log[:, 3]
        at = int(np.argmax(far >= run._touched_at - 1e-9))  # noqa: SLF001
        end = at
        while end + 1 < len(push) and push[end + 1] > push[end]:
            end += 1
        start = int(np.argmax(far >= far[at] - ONSET_M))
        begin, sd = _onset(far[start : end + 1], push[start : end + 1])
        k = max(0, int(np.argmax(far >= begin)))
        p, _ = self._frames(run.joints[k]).tip
        place = np.asarray(p, np.float64) + axis * (begin - float(far[k]))
        return self.found(what, run.joints[k], place, np.abs(axis) * sd, along=axis)

    # -- the actions -----------------------------------------------------------------

    def push(
        self,
        direction: np.ndarray,
        distance: float = 0.10,
        *,
        force: float = PRESS_N,
        speed: float = 0.02,
        until: Sequence[Until] | None = None,
        path: Path | None = None,
        then: Literal["stay", "back"] = "back",
        hold_s: float = 0.0,
        what: str = "surface",
    ) -> Outcome:
        """Push along ``direction`` until it clicks, gives way or pushes back
        with ``force``."""
        until = (
            [Until("force"), Until("gives_way"), Until("stuck")]
            if until is None
            else list(until)
        )
        axis = direction / np.linalg.norm(direction)
        result = self.run(
            Motion(
                path or Line(axis, distance), speed=speed, force=force, until=until,
                then=then, hold_s=hold_s, time_s=self.most.time_s,
            )
        )  # fmt: skip
        # Touching nothing at all is no success, whatever was asked.
        ok = not result.trouble and result.ended not in ("time",)
        if until and result.ended == "end":
            ok = False
        return Outcome(ok, "", result, [result], self._touched(what, axis))

    def pull(
        self,
        direction: np.ndarray,
        distance: float = 0.15,
        *,
        force: float = PULL_N,
        speed: float = 0.03,
        until: Sequence[Until] = (),
        hinge: tuple[np.ndarray, np.ndarray] | Literal["find"] | None = None,
        angle: float | None = None,
        turn: bool = True,
        then: Literal["stay", "back"] = "stay",
    ) -> Outcome:
        """Pull what the gripper holds along ``direction``: straight, or round
        a ``hinge`` (a point and an axis, or ``"find"``), giving way across
        it."""
        axis = direction / np.linalg.norm(direction)
        soft: list[Soft] = []
        path: Path
        if hinge == "find":
            path = Swing(axis, distance, angle=angle, turn=turn)
        elif hinge is not None:
            centre, about = hinge
            about = np.asarray(about, np.float64) / np.linalg.norm(about)
            arm = self.pose()[0] - centre
            arm = arm - about * float(arm @ about)
            radius = float(np.linalg.norm(arm))
            swing = distance / max(radius, 0.02) if angle is None else abs(angle)
            # Round the way that starts along ``direction``.
            way = 1.0 if float(np.cross(about, arm) @ axis) >= 0.0 else -1.0
            path = Arc(centre, about, way * swing, turn=turn)
            soft = [Soft(about), Soft(arm / max(radius, 1e-6))]
        else:
            path = Line(axis, distance)
            soft = [Soft(a, reach=0.02) for a in _across(axis)]
        result = self.run(
            Motion(
                path, speed=speed, force=force, until=[*until, Until("stuck")],
                soft=soft, gripped=True, then=then, moment_sd=1.0,
                time_s=self.most.time_s,
            )
        )  # fmt: skip
        wanted = {u.kind for u in until}
        ok = result.ended in wanted or (not wanted and result.ended == "end")
        # Where it was held at the start, before anything pulled on it.
        held = None
        if self.last is not None and self.last.joints:
            sd = np.full(3, GRIP_SD_M)
            held = self.found("grip", self.last.joints[0], None, sd)
        return Outcome(ok, "", result, [result], held)

    def slide(
        self,
        direction: np.ndarray,
        distance: float,
        press: np.ndarray,
        *,
        press_n: float = SEARCH_N,
        force: float = PULL_N,
        speed: float = 0.03,
        until: Sequence[Until] = (),
        path: Path | None = None,
        back_after: bool = True,
        reach: float = 0.03,
    ) -> Outcome:
        """Press along ``press`` with ``press_n`` and go along ``direction``."""
        n = press / np.linalg.norm(press)
        way = direction - n * float(direction @ n)
        way = way / np.linalg.norm(way)
        result = self.run(
            Motion(
                path or Line(way, distance), speed=speed, force=force, until=until,
                press=Press(n, press_n, reach), time_s=self.most.time_s,
            )
        )  # fmt: skip
        ok = result.ended in ({u.kind for u in until} | {"end", "seated"})
        if result.ended == "end" and result.message:
            ok = False  # it found no surface
        steps = [result]
        if back_after and not result.trouble and not self.stopped():
            steps.append(self.run(Motion(Line(-n, 0.01), speed=0.02, force=5.0)))
        return Outcome(ok, "", result, steps)

    def twist(
        self,
        axis: np.ndarray,
        angle: float,
        *,
        torque: float = 1.0,
        speed: float = 0.4,
        until: Sequence[Until] = (),
        regrasp: Callable[[bool], None] | None = None,
        pull_n: float = 0.0,
        per_grip: float = GRIP_TURN_RAD,
    ) -> Outcome:
        """Turn what the gripper holds about ``axis`` by ``angle`` (rad,
        right-handed) with at most ``torque`` (Nm), taking it again as often
        as needed: ``regrasp(False)`` opens the jaws, ``regrasp(True)``
        closes them."""
        a = axis / np.linalg.norm(axis)
        sign = 1.0 if angle >= 0.0 else -1.0
        left = abs(float(angle))
        turned = 0.0
        steps: list[Result] = []
        along = [Soft(a, reach=0.02, spring=60.0)]
        while True:
            go = min(left, per_grip)
            result = self.run(
                Motion(
                    Turn(a, sign * go), speed=speed, force=torque, soft=along,
                    until=[*until, Until("stuck")], gripped=True,
                    time_s=self.most.time_s,
                )
            )  # fmt: skip
            steps.append(result)
            turned += max(0.0, result.moved)
            left -= max(0.0, result.moved)
            reached = result.ended == "blocked" and result.moved > math.radians(10.0)
            if result.ended != "end" and not reached:
                break
            if left <= math.radians(3.0) or regrasp is None or self.stopped():
                break
            if len(steps) > 40:
                break
            regrasp(False)
            back = self.run(
                Motion(
                    Turn(a, -sign * min(result.moved, per_grip)),
                    speed=self.most.turn_speed, force=torque, holding=False,
                )
            )  # fmt: skip
            steps.append(back)
            if back.trouble:
                result = back
                break
            regrasp(True)
        wanted = {u.kind for u in until}
        ok = result.ended in wanted or (not wanted and result.ended == "end")
        return Outcome(ok, "", result, steps, extra={"turned": turned})

    def insert(
        self,
        axis: np.ndarray,
        depth: float,
        *,
        gap: float = 0.03,
        reach: float = SEARCH_REACH_M,
        clearance: float = 0.001,
        force: float = SEAT_N,
        press_n: float = FIND_N,
        measure: bool = True,
        tries: int = 6,
    ) -> Outcome:
        """Bring the tip of what the gripper holds to a surface along
        ``axis``, find the opening near there by feel, push it in by
        ``depth`` until it is seated, and measure where that is."""
        self._facing = self._frames(self.arm.command()).tip[1]
        try:
            return self._insert(
                axis / np.linalg.norm(axis), depth, gap, reach, clearance, force,
                press_n, measure, tries,
            )  # fmt: skip
        finally:
            self._facing = None

    def _insert(
        self,
        a: np.ndarray,
        depth: float,
        gap: float,
        reach: float,
        clearance: float,
        force: float,
        press_n: float,
        measure: bool,
        tries: int,
    ) -> Outcome:
        steps: list[Result] = []
        aimed = self.pose()[0]
        first = self.run(
            Motion(
                Line(a, gap + depth), speed=0.015, force=SEARCH_N,
                until=[Until("contact")], over=aimed,
            )
        )  # fmt: skip
        steps.append(first)
        surface = self._touched("surface", a)
        if first.trouble or first.ended != "contact" or surface is None:
            return Outcome(False, "no_surface", first, steps)
        # The search is round where the part was aimed at.
        start = aimed + a * float((surface.position - aimed) @ a)
        level = float(start @ a)
        in_hole = False
        result = first
        centre, far = start, reach
        found, straight = None, False
        if first.moved > gap + PAST_M:
            # Past where the surface can be: straight in, when it goes on to
            # the bottom or has walls round it.
            mouth = float(aimed @ a) + gap
            result = self._press_in(
                a, max(gap + depth - first.moved, 0.0) + 0.003, force
            )
            steps.append(result)
            deep = float(self.pose()[0] @ a) - mouth
            walls = 0
            if not result.trouble and deep < 0.7 * depth:
                found, walls = self.centre(a, steps, loose=clearance)
            straight = deep >= 0.7 * depth or walls == 2
            if straight:
                level, in_hole = mouth, not result.trouble
            else:
                found = None
            if straight or result.trouble or steps[-1].trouble:
                result = result if straight else steps[-1]
                tries = 0
        caught = max(CAUGHT_N, CAUGHT_SHARE * press_n)
        for attempt in range(tries):
            if self.stopped():
                break
            if attempt:
                # Down again from just above: the readings start afresh.
                if self._go_to(centre - a * 0.006, steps):
                    result = steps[-1] if steps else result
                    break
                down = self.run(
                    Motion(
                        Line(a, 0.012), speed=0.012, force=SEARCH_N,
                        until=[Until("contact")], over=centre,
                    )
                )  # fmt: skip
                steps.append(down)
                result = down
                if down.trouble:
                    break
            # Past where the surface is: it fell into the opening on the way.
            fell = attempt > 0 and result.ended == "end"
            if not fell:
                pitch = (
                    float(np.clip(clearance, 0.0004, 0.002))
                    * (0.8, 0.6, 0.5)[min(attempt, 2)]
                )
                pace = float(np.clip(clearance / SINK_S, *SEARCH_SPEED))
                result = self.run(
                    Motion(
                        Spiral(a, pitch, far), speed=pace, force=self.most.force_n,
                        press=Press(a, press_n, 0.01), side_n=15.0, going_on=True,
                        until=[Until("deep", IN_HOLE_M), Until("caught", caught)],
                        over=centre,
                        time_s=self.most.time_s,
                    )
                )  # fmt: skip
                steps.append(result)
                if result.trouble:
                    break
                if result.ended not in ("seated", "caught"):
                    centre, far = start, reach
                    continue
            # The hole is near here, if it was the hole.
            off = self.pose()[0] - start
            off = off - a * float(off @ a)
            size = float(np.linalg.norm(off))
            near = start + off * min(1.0, reach / max(size, 1e-9))
            centre, far = near, min(reach, NEAR_M)
            went = float(self.pose()[0] @ a) - level
            result = self._press_in(a, max(depth - went, 0.001) + 0.003, force)
            steps.append(result)
            went = float(self.pose()[0] @ a) - level
            if result.trouble:
                break
            if went >= 0.7 * depth:
                in_hole = True
                break
            if attempt == 0:
                # Walls all round it: it met no surface on its way, and
                # stands at the bottom already.
                found, walls = self.centre(a, steps, loose=clearance)
                if walls == 2:
                    in_hole = straight = True
                    break
                found = None
                if steps[-1].trouble:
                    result = steps[-1]
                    break
        went = float(self.pose()[0] @ a) - level
        extra: dict[str, Any] = {"surface": surface, "straight_in": straight}
        extra["too_deep"] = went > depth + TOO_DEEP_M
        if not straight:
            extra["depth"] = went
        if not in_hole:
            return Outcome(False, "no_hole", result, steps, extra=extra)
        seat = float(self.pose()[0] @ a)
        if measure and found is None and not self.stopped():
            found, _ = self.centre(a, steps, along=seat, loose=clearance)
        if found is not None:
            found = replace(found, what="seated")
            # Touching the sides lifted it a little: home again.
            if not self.stopped():
                steps.append(self._press_in(a, 0.01, force))
        off = self.pose()[0] - start
        extra["off"] = off - a * float(off @ a)
        return Outcome(not self.stopped(), "seated", result, steps, found, extra)

    def _press_in(self, a: np.ndarray, far: float, force: float) -> Result:
        """Push on along ``a``, the part finding its own way sideways."""
        x, y = _across(a)
        return self.run(
            Motion(
                Line(a, far), speed=0.015, force=force, until=[Until("stuck")],
                going_on=True,
                soft=[
                    Soft(x, 0.004, 60.0), Soft(y, 0.004, 60.0),
                    Soft(x, 0.10, 1.0, turn=True), Soft(y, 0.10, 1.0, turn=True),
                ],
            )
        )  # fmt: skip

    def _go_to(self, position: np.ndarray, steps: list[Result]) -> bool:
        """Straight to ``position``, lightly. Whether something went wrong."""
        way = position - self.pose()[0]
        far = float(np.linalg.norm(way))
        if self.stopped():
            return True
        if far < 3e-4:
            return False
        steps.append(
            self.run(Motion(Line(way, far), speed=0.015, force=6.0, going_on=True))
        )
        return steps[-1].trouble

    def centre(
        self,
        axis: np.ndarray,
        steps: list[Result] | None = None,
        *,
        along: float | None = None,
        loose: float = 0.001,
    ) -> tuple[Found | None, int]:
        """The middle of the hole the gripper's tool is in (along ``axis``):
        touch its sides, two and two, and go to where all four are as far.
        ``along``: how deep it stands (along ``axis``); None: as now.
        ``loose``: how much wider the hole is (m). Also how many of the two
        directions had a wall on both sides: what the jaws hold can tip
        between them one way, and then that way is only known to within the
        play it has. ``(None, 0)`` when something went wrong."""
        a = axis / np.linalg.norm(axis)
        steps = [] if steps is None else steps
        start, _ = self.pose()
        middle = start.copy()
        spread = np.zeros(3)
        walls = 0
        for side in _across(a):
            ends: list[float] = []
            for way in (side, -side):
                result = self.run(
                    Motion(
                        Line(way, loose + CENTRE_REACH_M), speed=0.006, force=CENTRE_N,
                        until=[Until("stuck")], going_on=True, side_n=12.0,
                    )
                )  # fmt: skip
                steps.append(result)
                if result.trouble or result.tip is None:
                    return None, 0
                if result.ended != "stuck":
                    break
                ends.append(float((result.tip - start) @ side))
            if len(ends) < 2:
                # No wall that way: back, and on with the other.
                if self._go_to(start, steps):
                    return None, 0
                spread = spread + side**2 * (max(0.5 * loose, 0.0005)) ** 2
                continue
            walls += 1
            middle = middle + side * (sum(ends) / 2.0)
            # What friction may leave between the two.
            spread = spread + side**2 * (0.08 * abs(ends[0] - ends[1])) ** 2
        if self._go_to(middle, steps):
            return None, 0
        q = self.arm.measured()
        if q is None:
            return None, 0
        sd = np.sqrt(spread) + 0.0001
        # Along the hole: it stands where the push left it.
        deep = float(start @ a) if along is None else along
        place = middle + a * (deep - float(middle @ a))
        return self.found("hole centre", q, place, sd), walls

    def set_down(
        self,
        distance: float = 0.15,
        *,
        press_n: float | None = None,
        speed: float = 0.02,
        down: np.ndarray = -UP,
    ) -> Outcome:
        """Lower what the gripper holds until it stands: most of its weight,
        when that is known, or a light push."""
        weight = 0.0 if self.load is None else self.load.weight
        want = press_n
        if want is None:
            want = min(max(SEARCH_N, 0.8 * weight), self.most.force_n)
        # The reading starts with the weight in it: it must read the push of
        # the surface alone.
        load, self.load = self.load, None
        try:
            result = self.run(
                Motion(
                    Line(down, distance), speed=speed, force=want,
                    until=[Until("force", 0.95 * want), Until("stuck")],
                    then="press", time_s=self.most.time_s,
                )
            )  # fmt: skip
        finally:
            self.load = load
        stands = result.ended in ("force", "stuck")
        return Outcome(
            stands, "", result, [result], self._touched("surface", down),
            extra={"weight": weight},
        )  # fmt: skip

    def weigh(self, tare: Tare | None = None) -> tuple[Weight | None, Tare, Outcome]:
        """What the gripper holds: a little up and down again, so friction
        cancels. ``tare``: the same arm weighed empty."""
        steps: list[Result] = []
        means: list[np.ndarray] = []
        poses: list[np.ndarray] = []
        load, self.load = self.load, None
        try:
            for way in (UP, -UP, UP, -UP):
                result = self.run(
                    Motion(Line(way, WEIGH_M), speed=WEIGH_SPEED, force=8.0)
                )
                steps.append(result)
                assert self.last is not None
                if result.ended != "end":
                    break
                far = np.asarray([row[1] for row in self.last._log])  # noqa: SLF001
                keep = (far > 0.2 * WEIGH_M) & (far < 0.9 * WEIGH_M)
                means.append(np.asarray(self.last.torques)[keep].mean(0))
                poses.append(np.asarray(self.last.joints)[keep].mean(0))
        finally:
            self.load = load
        p, R = self.pose()
        if len(means) < 4:
            return None, Tare(np.zeros(7), p, R), Outcome(False, "", steps[-1], steps)
        torques = np.mean(means, 0)
        frames = self._frames(np.mean(poses, 0))
        p, R = (np.asarray(v, np.float64) for v in frames.tip)
        mine = Tare(torques, p, R)
        tared = (
            tare is not None
            and float(np.linalg.norm(tare.position - p)) <= TARE_NEAR_M
            and math.acos(
                float(np.clip((np.trace(tare.rotation.T @ R) - 1.0) / 2.0, -1.0, 1.0))
            )
            <= TARE_NEAR_RAD
        )
        y = torques - tare.torques if tared and tare is not None else torques
        sd = TARED_NM if tared else MODEL_NM
        # y = J_z * g * m + (the weight's moment about the fingertips)
        J = frames.jacobian(p)
        pull = np.array([0.0, 0.0, -GRAVITY])
        # (R c m) x g  =  -[g]x R (m c)
        cross = np.array(
            [[0, -pull[2], pull[1]], [pull[2], 0, -pull[0]], [-pull[1], pull[0], 0]]
        )
        A = np.column_stack([J[2] * GRAVITY, J[3:].T @ (cross @ R)])
        info = (A.T / sd**2) @ A + np.diag([1 / 5.0**2] + [1 / 0.03**2] * 3)
        cov = np.linalg.inv(info)
        theta = cov @ ((A.T / sd**2) @ y)
        kg = float(theta[0])
        sd_kg = math.sqrt(float(cov[0, 0]))
        size = max(kg, 2.0 * sd_kg, 0.05)
        weight = Weight(
            kg, sd_kg, theta[1:] / size, np.sqrt(np.diag(cov)[1:]) / size, tared
        )
        return weight, mine, Outcome(True, "", steps[-1], steps)
