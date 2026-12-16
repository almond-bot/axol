"""Putting a gripper in the same place again, to less than a millimetre.

An arm sent to the same joint angles doesn't stop in the same place. Each
motor holds its joint like a spring, and the gearbox's friction stops the
joint anywhere within a band round where the spring pulls it. Where in that
band depends on how the joint came. Two camera calibration recordings from a
robot (the joints measured each time the arms came back to one pose) show it:

- **Come from different sides**, the measured joints ended up to 0.8 degrees
  apart under one command (:data:`BAND_DEG`), and the gripper up to 7.7 mm.
- **Come the same way**, they ended within 0.11 degrees, and the gripper within
  0.3 to 0.9 mm of the middle.

So a repeat is made of these:

1. **The same way in.** :func:`program` makes one fixed joint path to a point:
   the *wind*, where every joint is :data:`WIND_DEG` (more than its friction
   band) back from the way out, then *out*, a little away from the point, then
   straight *in*, slowly. Whatever the arm did before, the wind leg drags every
   joint to the same edge of its band. The path is played as it is
   (:meth:`~almond_axol.jog.controller.JogController.play_joints`), never
   planned anew. Only the way to the wind is planned.
2. **The measured joints decide.** A point is the joints as *measured* there.
   After the arm stopped, :func:`arrive` compares them. When the gripper is off
   by more than asked, it goes back out, adds the difference to what it sends,
   and comes in again the same way.
3. **What it sends is learned.** The difference between the joints to have and
   the joints to send is kept per point (``offset``), so the next time the
   first try lands.

**What the joints can't tell.** They read in steps of :data:`JOINT_LSB_DEG`,
0.2 mm at a gripper 60 cm out, and don't see play or bending past the encoder.
The wrist camera does (:mod:`.locate`).

:func:`nudge` moves a gripper by tenths of a millimetre. A command that small
only loads the spring, and then friction lets go all at once. So a nudge is a
new point that far on, and comes in to it from outside like any other.

:func:`measure` is the measurement on the robot that says what this arm really
does: the same point, over and over, from different sides.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .guard import MoveGuard, Watch
from .robot import AgentError, RobotTools, _Guarded, _zone

_logger = logging.getLogger(__name__)

ARM_JOINTS = 7
# How far apart each joint's measured angle ended under one command, come from
# different sides (degrees, the shoulder first): the widest over both arms in
# two recordings of a camera calibration (15 arrivals at two poses).
BAND_DEG = np.array([0.19, 0.79, 0.27, 0.75, 0.45, 0.23, 0.32])
# How far it ended from its middle come the same way (one standard deviation,
# the same recordings), and what that is at the gripper (mm).
SAME_WAY_DEG = np.array([0.04, 0.04, 0.05, 0.05, 0.03, 0.06, 0.02])
SAME_WAY_MM = 0.6
# A joint's reading changes in steps of this (degrees).
JOINT_LSB_DEG = 0.022
# What the joints don't show of where the gripper ends (mm): their steps, and
# play and bending past the encoders. To be measured on the robot (measure()).
UNSEEN_MM = 0.25
# How far back every joint is wound before the way in (degrees): over twice
# the widest band, so friction holds each from the same side whatever was
# before.
WIND_DEG = 2.0
# A joint that turns less than this on the way in (degrees) has no side of its
# own there: the wind gives it one.
IDLE_DEG = 0.3
# The way in: how far out it starts (m), its speed there (m/s), a pose every
# so far along it (m), and the speed of everything else (rad/s of the fastest
# joint).
STANDOFF_M = 0.05
SPEED_M_S = 0.02
KNOT_M = 0.01
WIND_SPEED = 0.25
# Settled: no joint's reading moves more than this (degrees) in this long (s).
STILL_DEG = 0.05
STILL_S = 0.35
SETTLE_S = 3.0
READ_S = 0.02
# How near the measured gripper has to be (mm) when nothing else is said, and
# how often it comes in again for it.
WITHIN_MM = 0.8
TRIES = 6
# What is sent is at most this far from what is to be measured (degrees):
# past it something holds or pushes the arm.
OFFSET_MAX_DEG = 2.5
# How much of the difference a try adds, when it is more than chance (this many
# times the spread of the same way in) and when it may be, and how much of the
# last one's is kept for the next time.
TRY_GAIN, CHANCE_GAIN = 0.9, 0.4
CHANCE_TIMES = 2.5
KEEP_GAIN = 0.35
# A nudge's way in starts this far out (m), and its steps (m).
NUDGE_BACK_M = 0.015
NUDGE_MIN_M, NUDGE_MAX_M = 0.0001, 0.010
# Touching this much before the point (mm) is something in the way.
EARLY_MM = 1.5
# Sent past a point to touch it, and this much short of that (mm) at the end:
# something holds it up. Three standard deviations of where it ends in free air.
HELD_UP_MM = 1.2
# A push at the fingertips of at least this much (N) when it is there, about
# four times the reading's noise over its last few checks: it pressed on
# something.
PRESSED_N = 0.6


def span(arm: str) -> slice:
    return slice(0, ARM_JOINTS) if arm == "left" else slice(ARM_JOINTS, 2 * ARM_JOINTS)


def kinematics(session: Any) -> Any:
    kin = getattr(
        getattr(getattr(session, "controller", None), "planner", None),
        "kinematics",
        None,
    )
    if kin is None or not hasattr(kin, "frames"):
        raise AgentError("The arms are still starting. Try again in a moment.")
    return kin


def pose(position: Any, rotation: Any) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, np.float64)
    T[:3, 3] = np.asarray(position, np.float64)
    return T


def tip_of(session: Any, arm: str, q_arm: Any) -> np.ndarray:
    """``arm``'s gripper tip (4x4, torso frame) with its joints at ``q_arm``."""
    return pose(
        *kinematics(session).frames(np.asarray(q_arm, np.float64), arm).tip
    )  # fmt: skip


def apart(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How far apart two poses are: mm, and degrees."""
    turn = (float(np.trace(a[:3, :3].T @ b[:3, :3])) - 1.0) / 2.0
    return (
        float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1000.0,
        math.degrees(math.acos(max(-1.0, min(1.0, turn)))),
    )


# -- reading the joints ---------------------------------------------------------------


def measured_now(session: Any) -> np.ndarray | None:
    """Both arms' joints as measured (``(14,)`` rad), or None when the robot
    has no fresh reading. In the kinematic sim, where they are sent."""
    read = getattr(session, "measured_arms", None)
    if read is not None:
        q = read()
        return None if q is None else np.asarray(q, np.float64)
    robot = getattr(getattr(session, "controller", None), "_robot", None)
    if getattr(robot, "mode", None) != "hardware":
        return np.asarray(session.current_q(), np.float64)
    from ..scene import feed  # noqa: PLC0415
    from .guard import MEASURED_FRESH_S  # noqa: PLC0415

    sample = feed.latest_joints()
    if sample is None or feed.now() - sample.t > MEASURED_FRESH_S:
        return None
    return np.concatenate([sample.q_left[:7], sample.q_right[:7]])


def settle(tools: RobotTools, session: Any, arm: str) -> np.ndarray:
    """Wait until ``arm`` stands still and give its measured joints (``(7,)``
    rad), averaged over the time it stood."""
    own = span(arm)
    start = tools._clock()  # noqa: SLF001
    seen: list[tuple[float, np.ndarray]] = []
    while True:
        tools._check()  # noqa: SLF001
        now = tools._clock()  # noqa: SLF001
        q = measured_now(session)
        if q is not None:
            seen.append((now, q[own]))
        seen = [s for s in seen if now - s[0] <= STILL_S + READ_S]
        if len(seen) >= 5 and now - start >= STILL_S:
            stack = np.array([v for _, v in seen])
            if float(np.degrees(np.ptp(stack, axis=0)).max()) <= STILL_DEG:
                return stack.mean(0)
        if now - start > SETTLE_S:
            if len(seen) < 5:
                raise AgentError(
                    "The arm's joints aren't being read. Ask the operator to "
                    "restart Teleop."
                )
            raise AgentError(
                f"The {arm} arm doesn't stand still, so its place can't be read. "
                "Ask the operator to check for shaking before you go on."
            )
        tools._sleep(READ_S)  # noqa: SLF001


# -- the way in -----------------------------------------------------------------------


@dataclass
class Goal:
    """Where a gripper has to be, and how it comes there."""

    q: np.ndarray
    """The arm's joints there, as measured (``(7,)`` rad)."""
    away: np.ndarray
    """The way back out (torso frame, unit)."""
    offset: np.ndarray = field(default_factory=lambda: np.zeros(ARM_JOINTS))
    """What is sent beyond :attr:`q` for the joints to be measured there."""
    standoff: float = STANDOFF_M
    speed: float = SPEED_M_S
    beyond: float = 0.0
    """How far past the point it goes to touch something (m): 0 for a point
    that isn't a touch."""
    force: float | None = None
    """The push (N) that counts as that touch; None: the usual one."""
    press: bool = False
    """The point is where it touches: ``beyond`` is how far past it the gripper
    is sent, to push there, and nothing has to be felt."""


@dataclass
class Program:
    """One way in, as joints to send (see the module docs)."""

    wind: np.ndarray
    inward: np.ndarray
    """From *out* (its first row) straight in to the point (its last)."""
    speed: float
    """Of the way in (rad/s of the joint that moves most)."""
    short: list[int] = field(default_factory=list)
    """Joints (1 to 7) that a limit keeps from being wound all the way."""


def solve(
    session: Any, arm: str, seed: np.ndarray, target: np.ndarray, *, within: float
) -> np.ndarray:
    """``arm``'s joints for the tip pose ``target`` in the posture of
    ``seed`` (``(7,)``). Raises when it isn't reached to ``within`` (m)."""
    kin = kinematics(session)
    q = np.asarray(session.current_q(), np.float64).copy()
    q[span(arm)] = seed
    # The last tenths of a millimetre: the solver's own limit is 0.1 mm.
    at = kin.solve(
        q, arm, (target[:3, 3], target[:3, :3]), position_tolerance=2e-6,
        orientation_tolerance=1e-5, max_iterations=120,
    )  # fmt: skip
    own = np.asarray(at.q, np.float64)[span(arm)]
    mm, deg = apart(tip_of(session, arm, own), target)
    if mm > within * 1000.0 or deg > 0.2:
        raise AgentError(
            f"The {arm} arm can't get there in the posture it was taught in "
            f"({mm:.1f} mm and {deg:.1f} degrees short). Park the robot closer to "
            "where it stood, or teach the point again from here."
        )
    return own


def program(session: Any, arm: str, goal: Goal) -> Program:
    """The fixed way in to ``goal``."""
    kin = kinematics(session)
    at = np.asarray(goal.q, np.float64)
    away = np.asarray(goal.away, np.float64)
    away = away / np.linalg.norm(away)
    T = tip_of(session, arm, at)
    steps = max(2, math.ceil(goal.standoff / KNOT_M))
    rows = [at]
    for k in range(1, steps + 1):
        there = T.copy()
        there[:3, 3] += away * goal.standoff * k / steps
        rows.append(solve(session, arm, rows[-1], there, within=3e-4))
    inward = np.array(rows[::-1])
    if goal.beyond > 0.0:
        there = T.copy()
        there[:3, 3] -= away * goal.beyond
        inward = np.vstack([inward, solve(session, arm, at, there, within=3e-4)])
    out = inward[0]
    turn = inward[-1] - out
    # Each joint comes the way it goes in. One that hardly moves there comes
    # the way that has the wind further from the point.
    lever = kin.frames(out, arm).jacobian(T[:3, 3])[:3].T @ away
    side = np.where(
        np.abs(turn) > math.radians(IDLE_DEG), np.sign(turn), -np.sign(lever)
    )
    side[side == 0.0] = 1.0
    back = np.full(ARM_JOINTS, math.radians(WIND_DEG))
    offset = np.asarray(goal.offset, np.float64)
    low = np.asarray(kin.lower)[span(arm)]
    high = np.asarray(kin.upper)[span(arm)]
    wind = np.clip(out + offset - side * back, low, high)
    sent = np.clip(inward + offset, low, high)
    short = [
        j + 1
        for j in range(ARM_JOINTS)
        if abs(wind[j] - sent[0, j]) < math.radians(BAND_DEG[j]) * 1.2
    ]
    far = float(np.linalg.norm(T[:3, 3] - tip_of(session, arm, out)[:3, 3]))
    most = float(np.max(np.abs(turn)))
    total = far + max(0.0, goal.beyond)
    speed = goal.speed * most / max(total, 1e-6)
    return Program(wind, sent, max(speed, 0.004), short)


def run(
    tools: RobotTools,
    session: Any,
    arm: str,
    legs: list[np.ndarray],
    speeds: list[float],
    *,
    touch: bool = False,
    away: np.ndarray | None = None,
    force: float | None = None,
) -> dict[str, Any]:
    """Play ``legs`` (joints to send), guarded as every move is. With
    ``touch`` the last one may end on something: ``touched``, and where
    (``contact``, torso frame)."""
    from ..jog.session import JogError  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    tools._check_scene()  # noqa: SLF001
    play = getattr(session, "play_joints", None)
    if play is None:
        raise AgentError("This robot's arms can't repeat a joint path.")
    obstacles = tools._obstacles(touch=True)  # noqa: SLF001
    end = tip_of(session, arm, legs[-1][-1])[:3, 3]
    watch = Watch(
        arm=arm,
        target=end,
        target_m=_zone(obstacles),
        touch=touch,
        feel=away if touch else None,
        feel_force=force,
    )
    guard = MoveGuard(session, tools._scene, watch)  # noqa: SLF001
    tools._guard = guard  # noqa: SLF001
    try:
        with guard:
            move = play(arm, legs, speeds=speeds, touch=touch, obstacles=obstacles)
            if move.get("id") is not None:
                tools._wait(session, int(move["id"]), reach=False, guard=guard)  # noqa: SLF001
    except JogError as exc:
        raise AgentError(str(exc)) from exc
    except _Guarded as stop:
        if stop.verdict.kind == "contact" and touch:
            return {"touched": True, "contact": stop.verdict.tip}
        raise AgentError(stop.verdict.message) from None
    contact = guard.felt_tip() if touch else None
    feel = guard.feel
    return {
        "touched": False,
        "contact": contact,
        "felt_n": (
            float(np.median([v[2] for v in feel.log[-8:]]))
            if feel and feel.log
            else None
        ),
        "felt": None
        if feel is None
        else [
            len(feel.log),
            round(max((v[2] for v in feel.log), default=0.0), 2),
            round(feel.threshold, 2),
            guard.watched,
        ],
    }


def leave(tools: RobotTools, session: Any, arm: str, way: Program) -> None:
    """Back out the way it came in, to *out*."""
    here = np.asarray(session.current_q(), np.float64)[span(arm)]
    # From where it stands: a touch may have ended it before the point.
    gaps = np.abs(way.inward - here).max(axis=1)
    back = way.inward[: int(np.argmin(gaps))][::-1]
    run(
        tools, session, arm, [back if len(back) else way.inward[:1]],
        [max(2.0 * way.speed, 0.05)],
    )  # fmt: skip


def go_before(tools: RobotTools, session: Any, arm: str, way: Program) -> None:
    """To the wind of ``way``, planned clear like any joint move."""
    from .direct import _joint_move  # noqa: PLC0415

    q = np.asarray(session.current_q(), np.float64).copy()
    q[span(arm)] = way.wind
    out = _joint_move(tools, session, q)
    if out.get("reached") is False:
        raise AgentError(
            "Something is in the way of the point's way in, so the arm stopped "
            "short of it. Look, clear it or teach another way in."
        )


@dataclass
class Arrival:
    """How a gripper came to a point."""

    way: Program
    q: np.ndarray
    """The joints measured there."""
    offset: np.ndarray
    """What to send beyond the point's joints the next time."""
    first_mm: float = 0.0
    """How far off the first try was."""
    off_mm: float = 0.0
    off_deg: float = 0.0
    tries: int = 1
    touched: bool = False
    short_mm: float = 0.0
    """With a touch: how far before the point it was (negative: past it)."""
    good: bool = True
    felt: Any = None

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "off_mm": round(self.off_mm, 2),
            "off_deg": round(self.off_deg, 2),
            "first_try_off_mm": round(self.first_mm, 2),
            "tries": self.tries,
        }
        if self.felt is not None:
            out["felt"] = self.felt
        if self.touched:
            out["touched"] = True
            out["touched_before_mm"] = round(self.short_mm, 2)
        if self.way.short:
            joints = ", ".join(str(j) for j in self.way.short)
            out["near_limit"] = (
                f"Joint {joints} is next to its limit there, so it can't come "
                "from the same side every time. Expect this point to repeat worse."
            )
        return out


def arrive(
    tools: RobotTools,
    session: Any,
    arm: str,
    goal: Goal,
    *,
    within_mm: float = WITHIN_MM,
    tries: int = TRIES,
) -> Arrival:
    """Bring ``arm`` to ``goal`` its one way in, as often as it takes for the
    measured gripper to be within ``within_mm``."""
    offset = np.asarray(goal.offset, np.float64).copy()
    want = tip_of(session, arm, goal.q)
    away = np.asarray(goal.away, np.float64) / np.linalg.norm(goal.away)
    result: Arrival | None = None
    for n in range(1, max(1, tries) + 1):
        way = program(
            session, arm,
            Goal(
                goal.q, away, offset, goal.standoff, goal.speed, goal.beyond,
                goal.force, goal.press,
            ),
        )  # fmt: skip
        if n == 1:
            go_before(tools, session, arm, way)
        else:
            run(tools, session, arm, [way.wind[None]], [WIND_SPEED])
        run(tools, session, arm, [way.wind[None], way.inward[:1]], [WIND_SPEED] * 2)
        felt = run(
            tools, session, arm, [way.inward[1:]], [way.speed], touch=True,
            away=away, force=goal.force,
        )  # fmt: skip
        q = settle(tools, session, arm)
        have = tip_of(session, arm, q)
        mm, deg = apart(have, want)
        first = mm if result is None else result.first_mm
        result = Arrival(way, q, offset.copy(), first, mm, deg, n)
        result.felt = felt.get("felt")
        error = np.asarray(goal.q) - q
        if goal.press and not felt["touched"]:
            # Pushing where it was taught: how far aside it is is what counts.
            error, result.off_mm = _aside(session, arm, q, have, want, away)
            mm = result.off_mm
            if result.tries == 1:
                result.first_mm = mm
        elif felt["touched"]:
            result.touched = True
            tip = felt["contact"]
            at = have[:3, 3] if tip is None else np.asarray(tip, np.float64)
            result.short_mm = float((at - want[:3, 3]) @ away) * 1000.0
            if result.short_mm > max(EARLY_MM, within_mm):
                result.good = False  # something else is in the way
                return result
            # What it touched says how deep it is; the joints, how far aside.
            error, aside = _aside(session, arm, q, have, want, away)
            result.off_mm = mm = aside
            if result.tries == 1:
                result.first_mm = mm
        elif goal.beyond > 0.0 and (
            _held_up(result, have, want, away, goal.beyond)
            or (felt.get("felt_n") or 0.0) >= PRESSED_N
        ):
            # Too light a push to stop the way in, but it pressed on something.
            result.touched = True
            error, result.off_mm = _aside(session, arm, q, have, want, away)
            mm = result.off_mm
            if result.tries == 1:
                result.first_mm = mm
        elif goal.beyond > 0.0:
            # It went past the point and met nothing.
            _, result.off_mm = _aside(session, arm, q, have, want, away)
            result.good = False
            return result
        result.good = mm <= within_mm
        if result.good:
            result.offset = _bounded(offset + KEEP_GAIN * error)
            return result
        if n < tries:
            chance = mm <= CHANCE_TIMES * SAME_WAY_MM
            offset = _bounded(offset + (CHANCE_GAIN if chance else TRY_GAIN) * error)
            leave(tools, session, arm, way)
    assert result is not None
    return result


def _held_up(
    result: Arrival,
    have: np.ndarray,
    want: np.ndarray,
    away: np.ndarray,
    beyond: float,
) -> bool:
    """Whether a gripper sent ``beyond`` a point stayed well short of that: what
    it touched holds it up. Keeps how deep it is."""
    result.short_mm = float((have[:3, 3] - want[:3, 3]) @ away) * 1000.0
    return result.short_mm > -1000.0 * beyond + HELD_UP_MM


def _aside(
    session: Any,
    arm: str,
    q: np.ndarray,
    have: np.ndarray,
    want: np.ndarray,
    away: np.ndarray,
) -> tuple[np.ndarray, float]:
    """For a gripper that touched: how far it is aside of the point (mm), and
    the turn of the joints that takes it there at the same depth."""
    from ..kinematics.arm_ik import rotation_vector  # noqa: PLC0415

    off = want[:3, 3] - have[:3, 3]
    off = off - away * float(off @ away)
    frames = kinematics(session).frames(q, arm)
    J = frames.jacobian(have[:3, 3])
    turn = rotation_vector(want[:3, :3] @ have[:3, :3].T)
    # Millimetres and tenths of a degree count about the same.
    A = J * np.r_[np.ones(3), np.full(3, 0.3)][:, None]
    b = np.r_[off, 0.3 * turn]
    dq = A.T @ np.linalg.solve(A @ A.T + 1e-6 * np.eye(6), b)
    return dq, float(np.linalg.norm(off)) * 1000.0


def _bounded(offset: np.ndarray) -> np.ndarray:
    most = math.radians(OFFSET_MAX_DEG)
    if float(np.max(np.abs(offset))) > most:
        joint = int(np.argmax(np.abs(offset))) + 1
        raise AgentError(
            f"Joint {joint} stays over {OFFSET_MAX_DEG:g} degrees from where it is "
            "sent. Something holds the arm or weighs on it. Check what the "
            "gripper holds and touches."
        )
    return offset


# -- by tenths of a millimetre ---------------------------------------------------------


def nudge(
    tools: RobotTools,
    session: Any,
    arm: str,
    aim: Goal,
    step: np.ndarray,
    *,
    turn: np.ndarray | None = None,
) -> tuple[Goal, Arrival]:
    """Move ``arm``'s gripper by ``step`` (torso frame, m) from ``aim``, the
    point it is at, and turn it by ``turn`` (a rotation). Returns the new point
    and how it came there. The measured gripper moved by that much, to a fifth
    of the step or 0.2 mm, or ``good`` is False."""
    size = float(np.linalg.norm(step))
    if size > NUDGE_MAX_M:
        raise AgentError(
            f"A nudge is at most {NUDGE_MAX_M * 1000:g} mm. Use move_gripper to go "
            "further."
        )
    if 0.0 < size < NUDGE_MIN_M or (size == 0.0 and turn is None):
        raise AgentError(f"A nudge is at least {NUDGE_MIN_M * 1000:g} mm.")
    want = tip_of(session, arm, aim.q)
    want[:3, 3] += step
    if turn is not None:
        want[:3, :3] = np.asarray(turn, np.float64) @ want[:3, :3]
    q = solve(session, arm, np.asarray(aim.q), want, within=5e-5)
    goal = Goal(
        q, aim.away, aim.offset, max(aim.standoff, NUDGE_BACK_M), aim.speed,
    )  # fmt: skip
    within = max(0.2, 0.2 * size * 1000.0)
    got = arrive(tools, session, arm, goal, within_mm=within)
    goal.offset = got.offset
    return goal, got


# -- measuring it on the robot -----------------------------------------------------------


SIDES_OF_APPROACH = ("the same way", "the other way", "as it comes")


def measure(
    tools: RobotTools,
    session: Any,
    arm: str,
    goal: Goal,
    *,
    times: int = 10,
    look: Callable[[], np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Go to ``goal`` ``times`` times each way: the same way in as every
    repeat, with every joint wound the other way, and straight from a place
    chosen at random. ``look`` gives where the target is from the gripper by
    the wrist camera each time (4x4, torso frame, its motion since the first
    look), or None. Nothing is corrected between the tries: this is what the
    arm does, not what the corrections make of it.

    Each way's ``joints_mm`` is the gripper's spread as the joints have it,
    ``camera_mm`` as the camera saw it (three dimensions, root mean square),
    and ``joint_deg`` each joint's standard deviation. ``between_mm`` is how
    far apart the ways' middles are.
    """
    rng = np.random.default_rng(0)
    away = np.asarray(goal.away) / np.linalg.norm(goal.away)
    way = program(session, arm, goal)
    other = way.inward[0] - (way.wind - way.inward[0])
    kin = kinematics(session)
    low, high = np.asarray(kin.lower)[span(arm)], np.asarray(kin.upper)[span(arm)]
    out: dict[str, Any] = {"times": times, "ways": {}}
    middles: dict[str, np.ndarray] = {}
    for name in SIDES_OF_APPROACH:
        joints, seen = [], []
        for _ in range(max(2, times)):
            if name == "the same way":
                wind = way.wind
            elif name == "the other way":
                wind = np.clip(other, low, high)
            else:
                far = np.radians(WIND_DEG) * rng.uniform(-1.0, 1.0, ARM_JOINTS)
                wind = np.clip(way.inward[0] + far, low, high)
            go_before(
                tools, session, arm, Program(wind, way.inward, way.speed)
            )  # fmt: skip
            run(tools, session, arm, [wind[None], way.inward[:1]], [WIND_SPEED] * 2)
            run(
                tools, session, arm, [way.inward[1:]], [way.speed], touch=True,
                away=away, force=goal.force,
            )  # fmt: skip
            joints.append(settle(tools, session, arm))
            if look is not None:
                at = look()
                if at is not None:
                    seen.append(np.asarray(at)[:3, 3])
            leave(tools, session, arm, way)
        q = np.array(joints)
        tips = np.array([tip_of(session, arm, v)[:3, 3] for v in q]) * 1000.0
        middles[name] = tips.mean(0)
        entry: dict[str, Any] = {
            "joint_deg": [round(float(v), 3) for v in np.degrees(q.std(0, ddof=1))],
            "joints_mm": round(_spread(tips), 2),
        }
        if len(seen) >= 2:
            entry["camera_mm"] = round(_spread(np.array(seen) * 1000.0), 2)
        out["ways"][name] = entry
    first = middles["the same way"]
    out["between_mm"] = {
        name: round(float(np.linalg.norm(m - first)), 2)
        for name, m in middles.items()
        if name != "the same way"
    }
    return out


def _spread(points: np.ndarray) -> float:
    return float(np.sqrt(((points - points.mean(0)) ** 2).sum(1).mean()))
