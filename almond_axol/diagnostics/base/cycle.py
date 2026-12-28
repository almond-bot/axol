"""
diag.base-cycle

Normal-operation cycle for Jelly Mobile, in a loop: drive the base a short way
in each direction, turn it in place both ways, and run the lift up and down.
Use it as the "normal operation" for an EMC test or as a soak test, the base
counterpart of ``diag.arm-cycle`` for the arms.

One cycle:

1. forward to ``--distance``, then back to the start point
2. left to ``--distance``, then right back to the start point
3. turn counter-clockwise by ``--angle``, then clockwise back to the start heading
4. lift up to ``--lift-high`` percent, then down to ``--lift-low`` percent

Every target is absolute, measured from where Jelly stood when the test
started. Position comes from wheel odometry
(:class:`~almond_axol.recording.mcap.odometry.XDriveOdometry`, the same dead
reckoning MCAP recordings use), so each return leg lands back on the start
point and errors don't build up from cycle to cycle. ``--distance`` is capped
at :data:`MAX_DISTANCE_M` (0.5 m). The test stops with an error if odometry
ever places Jelly more than :data:`OVERSHOOT_LIMIT_M` beyond that radius, or
turned more than :data:`TURN_OVERSHOOT_LIMIT` past ``--angle``. Odometry can't
see a wheel slipping on the floor, so keep the area around Jelly clear and the
E-Stop in reach.

Each move slows down as it nears its target and stops within
:data:`POSITION_TOLERANCE_M` (1 cm) or :data:`YAW_TOLERANCE` (1°). While
driving, a small heading correction keeps Jelly square to its start heading.
The wheels run through the Rust realtime core (:class:`~almond_axol.robot.jelly.Jelly`),
the same control path as teleop, so the slew limit, parking and the wheels'
loss-of-comms alarm all apply. The lift jogs through the same driver, with
the jelly_legs board's own jog deadman behind it.

The lift must be homed (``axol lift.home``) so its height is known. With Axol
mounted on Jelly, make sure the arms clear the base at ``--lift-low``, or run
with ``--no-lift``.

The test runs for ``--duration`` minutes (default 60), finishing the cycle
it is in when the time is up. ``--duration 0`` runs until Ctrl-C, and
``--cycles`` stops it after a set number of cycles instead.

Before Jelly moves, the test asks the operator to confirm the area is clear:
a terminal prompt, or with ``--web-prompts`` a ``[prompt]`` marker the control
panel turns into a **Start** button (it writes a line to stdin).

Run via the CLI or directly:
    axol diag.base-cycle
    axol diag.base-cycle --cycles 10
    axol diag.base-cycle --duration 120
    uv run -m almond_axol.diagnostics.base.cycle --distance 0.3 --no-lift
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ...cli.web_prompt import PROMPT_DONE, ask
from ...constants import CAN_BASE, CAN_CHEST
from ...recording.mcap.odometry import (
    WHEEL_HALF_SPACING_M,
    WHEEL_RADIUS_M,
    XDriveOdometry,
)
from ...robot.jelly import WHEEL_SIGNS, JellyConfig, WheelSample
from ...robot.lift import DOWN, STOP, TRAVEL_COUNTS, UP, LiftStatus

# Hard cap on how far from its start point the test drives Jelly.
MAX_DISTANCE_M = 0.5
# Odometry placing Jelly this far beyond --distance from its start point stops
# the test: something other than this controller is moving the base.
OVERSHOOT_LIMIT_M = 0.10

DEFAULT_SPEED_M_S = 0.15
MAX_SPEED_M_S = 0.5
# Floor of the approach slowdown, so the last centimetres don't stall.
MIN_SPEED_M_S = 0.03
# Approach slowdown: commanded speed is this gain times the remaining distance.
APPROACH_GAIN = 1.0  # 1/s
POSITION_TOLERANCE_M = 0.01

DEFAULT_ANGLE_DEG = 90.0
MAX_ANGLE_DEG = 180.0
DEFAULT_TURN_SPEED_DEG_S = 30.0
MAX_TURN_SPEED_DEG_S = 60.0
MIN_TURN_SPEED = math.radians(5.0)  # rad/s
TURN_GAIN = 1.5  # 1/s
YAW_TOLERANCE = math.radians(1.0)
TURN_OVERSHOOT_LIMIT = math.radians(15.0)

# Heading correction while driving straight: rad/s per rad of heading error.
HEADING_GAIN = 1.0
HEADING_MAX = 0.2  # rad/s

DEFAULT_LIFT_LOW = 10.0  # percent of travel
DEFAULT_LIFT_HIGH = 90.0
LIFT_TOLERANCE = 1.0  # percent
# The lift needs at least this much range for a meaningful up/down move.
MIN_LIFT_SPAN = 5.0
# Lift status older than this is a lost controller.
LIFT_STATUS_FRESH_S = 1.0

CONTROL_HZ = 50.0
DEFAULT_PAUSE_S = 1.0
DEFAULT_DURATION_MIN = 60.0
# After each move the wheels must spin below this before the next one starts.
SETTLED_WHEEL_RAD_S = 0.3
SETTLE_HOLD_S = 0.3
SETTLE_TIMEOUT_S = 3.0
# How long to wait for the first wheel reading after enable, and the oldest
# reading a move accepts.
FIRST_WHEEL_SAMPLE_S = 3.0
WHEEL_SAMPLE_FRESH_S = 0.5
# A move gets this many times its nominal duration, plus a fixed allowance.
MOVE_TIMEOUT_FACTOR = 3.0
MOVE_TIMEOUT_EXTRA_S = 5.0


class DiagnosticFailure(RuntimeError):
    """A safety, communication or progress check failed."""


class JellyLike(Protocol):
    """The parts of :class:`~almond_axol.robot.jelly.Jelly` this test uses."""

    @property
    def config(self) -> JellyConfig: ...

    @property
    def has_wheels(self) -> bool: ...

    @property
    def has_lift(self) -> bool: ...

    @property
    def lift_status(self) -> LiftStatus | None: ...

    @property
    def lift_raised(self) -> float | None: ...

    wheel_sample: WheelSample | None
    wheel_fault: bool
    send_failed: bool

    def set_command(
        self, vx: float, vy: float, wz: float, lift: int = STOP
    ) -> None: ...


def linear_speed_per_command(cfg: JellyConfig) -> float:
    """Body speed (m/s) of a full-scale (1.0) translation command."""
    return math.sqrt(2.0) * cfg.max_speed * WHEEL_RADIUS_M


def turn_speed_per_command(cfg: JellyConfig) -> float:
    """Body turn rate (rad/s) of a full-scale (1.0) rotation command."""
    lever = math.sqrt(2.0) * WHEEL_HALF_SPACING_M
    return cfg.turn_scale * cfg.max_speed * WHEEL_RADIUS_M / lever


def lift_travel_time_s(cfg: JellyConfig) -> float:
    """Seconds for the lift to cover its full travel at the jog speed."""
    return TRAVEL_COUNTS / max(1, cfg.lift_speed)


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class CyclePlan:
    """What one cycle does. Distances in m, angles in rad, lift in percent."""

    distance: float = 0.5
    speed: float = DEFAULT_SPEED_M_S
    angle: float = math.radians(DEFAULT_ANGLE_DEG)
    turn_speed: float = math.radians(DEFAULT_TURN_SPEED_DEG_S)
    lift_low: float = DEFAULT_LIFT_LOW
    lift_high: float = DEFAULT_LIFT_HIGH
    drive: bool = True
    lift: bool = True
    pause: float = DEFAULT_PAUSE_S

    def validate(self) -> None:
        if not self.drive and not self.lift:
            raise ValueError("Nothing to test: both the base and the lift are off.")
        if not 0.0 < self.distance <= MAX_DISTANCE_M:
            raise ValueError(
                f"Distance must be more than 0 and at most {MAX_DISTANCE_M} m."
            )
        if not MIN_SPEED_M_S <= self.speed <= MAX_SPEED_M_S:
            raise ValueError(f"Speed must be {MIN_SPEED_M_S} to {MAX_SPEED_M_S} m/s.")
        if not 0.0 < self.angle <= math.radians(MAX_ANGLE_DEG):
            raise ValueError(
                f"Angle must be more than 0 and at most {MAX_ANGLE_DEG:g}°."
            )
        if not MIN_TURN_SPEED <= self.turn_speed <= math.radians(MAX_TURN_SPEED_DEG_S):
            raise ValueError(
                f"Turn speed must be {math.degrees(MIN_TURN_SPEED):g} to "
                f"{MAX_TURN_SPEED_DEG_S:g}°/s."
            )
        if not 0.0 <= self.lift_low < self.lift_high <= 100.0:
            raise ValueError("Lift range must satisfy 0 <= low < high <= 100.")
        if self.lift_high - self.lift_low < MIN_LIFT_SPAN:
            raise ValueError(f"Lift range must span at least {MIN_LIFT_SPAN:g}%.")
        if self.pause < 0.0:
            raise ValueError("Pause can't be negative.")


@dataclass(frozen=True)
class Move:
    """One step of a cycle."""

    label: str
    kind: str  # "drive" | "turn" | "lift"
    x: float = 0.0  # drive target, m from the start point
    y: float = 0.0
    yaw: float = 0.0  # turn target, rad from the start heading
    lift: float = 0.0  # lift target, percent of travel
    direction: int = STOP  # lift direction


def cycle_moves(plan: CyclePlan) -> list[Move]:
    """The moves of one cycle, in order."""
    d = plan.distance
    moves: list[Move] = []
    if plan.drive:
        moves += [
            Move(f"forward {d:.2f} m", "drive", x=d),
            Move(f"back {d:.2f} m to start", "drive"),
            Move(f"left {d:.2f} m", "drive", y=d),
            Move(f"right {d:.2f} m to start", "drive"),
            Move(f"turn left {math.degrees(plan.angle):.0f}°", "turn", yaw=plan.angle),
            Move(f"turn right {math.degrees(plan.angle):.0f}° to start", "turn"),
        ]
    if plan.lift:
        moves += [
            Move(
                f"lift up to {plan.lift_high:.0f}%",
                "lift",
                lift=plan.lift_high,
                direction=UP,
            ),
            Move(
                f"lift down to {plan.lift_low:.0f}%",
                "lift",
                lift=plan.lift_low,
                direction=DOWN,
            ),
        ]
    return moves


class BaseCycle:
    """Runs :func:`cycle_moves` on a running Jelly.

    ``clock`` and ``sleep`` default to the real monotonic clock and
    :func:`asyncio.sleep`. Tests swap them for a simulated clock.
    """

    def __init__(
        self,
        jelly: JellyLike,
        plan: CyclePlan,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        out: Callable[[str], None] = print,
    ) -> None:
        plan.validate()
        self.jelly = jelly
        self.plan = plan
        self._clock = clock
        self._sleep = sleep
        self._out = out
        self._period = 1.0 / CONTROL_HZ
        cfg = jelly.config
        self._linear_scale = linear_speed_per_command(cfg)
        self._turn_scale = turn_speed_per_command(cfg)
        self._lift_travel_s = lift_travel_time_s(cfg)
        self.odometry = XDriveOdometry(WHEEL_SIGNS)
        self._sample_at: float | None = None
        self._last_yaw = 0.0
        # Heading from the start, continuous across the ±π wrap.
        self.yaw = 0.0
        self.cycles = 0

    # -- feedback ---------------------------------------------------------

    @property
    def position(self) -> tuple[float, float]:
        return self.odometry.x, self.odometry.y

    def _update_odometry(self) -> None:
        sample = self.jelly.wheel_sample
        if sample is None or sample.at <= 0.0 or sample.at == self._sample_at:
            return
        self._sample_at = sample.at
        self.odometry.update(sample.at, sample.positions, sample.velocities)
        self.yaw += _wrap(self.odometry.yaw - self._last_yaw)
        self._last_yaw = self.odometry.yaw

    def _check_health(self) -> None:
        if self.jelly.send_failed:
            raise DiagnosticFailure(
                "Lost contact with Jelly's wheel controller. Check the wheel "
                "CAN adapter, then run the test again."
            )
        if self.jelly.wheel_fault:
            raise DiagnosticFailure(
                "A wheel motor faulted. Check the wheels and their cables, "
                "then run the test again."
            )
        if self.plan.drive:
            sample = self.jelly.wheel_sample
            if sample is None or self._clock() - sample.at > WHEEL_SAMPLE_FRESH_S:
                raise DiagnosticFailure(
                    "Jelly's wheels stopped reporting their positions. Check the "
                    "wheel CAN adapter, then run the test again."
                )
            x, y = self.position
            radius = math.hypot(x, y)
            if radius > self.plan.distance + OVERSHOOT_LIMIT_M:
                raise DiagnosticFailure(
                    f"Jelly is {radius:.2f} m from its start point, past the "
                    f"{self.plan.distance:.2f} m limit. Stopped."
                )
            if abs(self.yaw) > self.plan.angle + TURN_OVERSHOOT_LIMIT:
                raise DiagnosticFailure(
                    f"Jelly turned {math.degrees(self.yaw):.0f}°, past the "
                    f"{math.degrees(self.plan.angle):.0f}° limit. Stopped."
                )

    async def _tick(self, vx: float, vy: float, wz: float, lift: int = STOP) -> None:
        """Send one command, wait one control period, then read feedback."""
        self.jelly.set_command(
            _clamp(vx / self._linear_scale, -1.0, 1.0),
            _clamp(vy / self._linear_scale, -1.0, 1.0),
            _clamp(wz / self._turn_scale, -1.0, 1.0),
            lift,
        )
        await self._sleep(self._period)
        self._update_odometry()
        self._check_health()

    async def _hold(self, seconds: float) -> None:
        end = self._clock() + seconds
        while self._clock() < end:
            await self._tick(0.0, 0.0, 0.0)

    async def _settle(self) -> None:
        """Command zero until the wheels have stopped, then pause."""
        if self.plan.drive:
            deadline = self._clock() + SETTLE_TIMEOUT_S
            still_since: float | None = None
            while self._clock() < deadline:
                await self._tick(0.0, 0.0, 0.0)
                sample = self.jelly.wheel_sample
                slow = sample is not None and all(
                    abs(v) < SETTLED_WHEEL_RAD_S for v in sample.velocities
                )
                now = self._clock()
                if not slow:
                    still_since = None
                elif still_since is None:
                    still_since = now
                elif now - still_since >= SETTLE_HOLD_S:
                    break
            else:
                raise DiagnosticFailure(
                    "The wheels didn't stop after a move. Check the wheels, "
                    "then run the test again."
                )
        await self._hold(self.plan.pause)

    # -- moves ------------------------------------------------------------

    def _timeout(self, nominal_s: float) -> float:
        return self._clock() + MOVE_TIMEOUT_FACTOR * nominal_s + MOVE_TIMEOUT_EXTRA_S

    async def _drive_to(self, move: Move) -> None:
        x, y = self.position
        deadline = self._timeout(math.hypot(move.x - x, move.y - y) / self.plan.speed)
        while True:
            x, y = self.position
            ex, ey = move.x - x, move.y - y
            dist = math.hypot(ex, ey)
            if dist <= POSITION_TOLERANCE_M:
                return
            if self._clock() > deadline:
                raise DiagnosticFailure(
                    f"Jelly didn't reach its target ({move.label}): "
                    f"{dist:.2f} m short. Check the wheels and the floor, then "
                    "run the test again."
                )
            speed = _clamp(APPROACH_GAIN * dist, MIN_SPEED_M_S, self.plan.speed)
            wx, wy = ex / dist * speed, ey / dist * speed
            c, s = math.cos(self.odometry.yaw), math.sin(self.odometry.yaw)
            wz = _clamp(-HEADING_GAIN * self.yaw, -HEADING_MAX, HEADING_MAX)
            await self._tick(c * wx + s * wy, -s * wx + c * wy, wz)

    async def _turn_to(self, move: Move) -> None:
        deadline = self._timeout(abs(move.yaw - self.yaw) / self.plan.turn_speed)
        while True:
            err = move.yaw - self.yaw
            if abs(err) <= YAW_TOLERANCE:
                return
            if self._clock() > deadline:
                raise DiagnosticFailure(
                    f"Jelly didn't finish turning ({move.label}): "
                    f"{math.degrees(abs(err)):.0f}° short. Check the wheels and "
                    "the floor, then run the test again."
                )
            rate = _clamp(TURN_GAIN * abs(err), MIN_TURN_SPEED, self.plan.turn_speed)
            await self._tick(0.0, 0.0, math.copysign(rate, err))

    def lift_height(self) -> float:
        """The lift's height in percent of travel, from a fresh status."""
        status = self.jelly.lift_status
        if status is not None and not status.homed:
            raise DiagnosticFailure(
                "The lift isn't homed, so its height is unknown. Run "
                "axol lift.home, then run the test again."
            )
        raised = self.jelly.lift_raised
        if raised is None:
            raise DiagnosticFailure(
                "The lift isn't reporting its height. Check the lift CAN "
                "cable, then run the test again."
            )
        return raised * 100.0

    async def _lift_to(self, move: Move) -> None:
        height = self.lift_height()
        span = abs(move.lift - height)
        deadline = self._timeout(span / 100.0 * self._lift_travel_s)
        while True:
            status = self.jelly.lift_status
            if status is not None and status.legs_uneven:
                raise DiagnosticFailure(
                    "The lift's legs are at different heights. Don't move the "
                    "lift. Inspect both columns and contact support@almond.bot."
                )
            if status is not None and status.stall_fault:
                raise DiagnosticFailure(
                    "The lift stalled. Check for anything blocking it and that "
                    "both columns are at the same height, then run the test "
                    "again."
                )
            height = self.lift_height()
            if move.direction == UP:
                done = height >= move.lift - LIFT_TOLERANCE or (
                    status is not None and status.at_upper
                )
            else:
                done = height <= move.lift + LIFT_TOLERANCE or (
                    status is not None and status.at_lower
                )
            if done:
                break
            if self._clock() > deadline:
                raise DiagnosticFailure(
                    f"The lift didn't reach {move.lift:.0f}% (it is at "
                    f"{height:.0f}%). Check the lift, then run the test again."
                )
            await self._tick(0.0, 0.0, 0.0, move.direction)

    async def run_move(self, move: Move) -> None:
        start = self._clock()
        if move.kind == "drive":
            await self._drive_to(move)
        elif move.kind == "turn":
            await self._turn_to(move)
        else:
            await self._lift_to(move)
        elapsed = self._clock() - start
        await self._settle()
        x, y = self.position
        where = (
            f"lift {self.lift_height():.0f}%"
            if move.kind == "lift"
            else f"x={x:+.2f} m  y={y:+.2f} m  heading={math.degrees(self.yaw):+.0f}°"
        )
        self._out(f"  {move.label:<24} {elapsed:5.1f} s   {where}")

    async def start(self) -> None:
        """Check feedback before the first move."""
        if self.plan.drive:
            if not self.jelly.has_wheels:
                raise DiagnosticFailure("Jelly's wheels are not enabled.")
            deadline = self._clock() + FIRST_WHEEL_SAMPLE_S
            while self.jelly.wheel_sample is None or self.jelly.wheel_sample.at <= 0:
                if self._clock() > deadline:
                    raise DiagnosticFailure(
                        "Jelly's wheels aren't reporting their positions, so the "
                        "test can't limit how far Jelly drives. Update the "
                        "software with axol rt.install, then run the test again."
                    )
                self.jelly.set_command(0.0, 0.0, 0.0)
                await self._sleep(self._period)
            self._update_odometry()
        if self.plan.lift:
            if not self.jelly.has_lift:
                raise DiagnosticFailure(
                    "The lift didn't answer. Check the lift CAN cable, or run "
                    "with --no-lift."
                )
            deadline = self._clock() + FIRST_WHEEL_SAMPLE_S
            while self.jelly.lift_raised is None:
                status = self.jelly.lift_status
                if (status is not None and not status.homed) or (
                    self._clock() > deadline
                ):
                    self.lift_height()  # raises with the reason
                self.jelly.set_command(0.0, 0.0, 0.0)
                await self._sleep(self._period)

    async def stop(self) -> None:
        """Command zero for a moment so the wheels ramp down and park."""
        await self._hold(0.5)

    async def run(self, cycles: int = 0, duration_s: float = 0.0) -> int:
        """Run cycles until ``cycles`` are done or ``duration_s`` has passed.

        0 for either means no limit. Returns the number of finished cycles.
        """
        await self.start()
        began = self._clock()
        moves = cycle_moves(self.plan)
        while True:
            self._out(f"Cycle {self.cycles + 1}")
            for move in moves:
                await self.run_move(move)
            self.cycles += 1
            if cycles and self.cycles >= cycles:
                return self.cycles
            if duration_s and self._clock() - began >= duration_s:
                return self.cycles


# -- CLI ----------------------------------------------------------------------


def plan_from_args(args: argparse.Namespace) -> CyclePlan:
    plan = CyclePlan(
        distance=args.distance,
        speed=args.speed,
        angle=math.radians(args.angle),
        turn_speed=math.radians(args.turn_speed),
        lift_low=args.lift_low,
        lift_high=args.lift_high,
        drive=not args.no_drive,
        lift=not args.no_lift,
        pause=args.pause,
    )
    try:
        plan.validate()
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    return plan


def jelly_config(args: argparse.Namespace, base: JellyConfig) -> JellyConfig:
    """The robot's Jelly settings with this test's overrides."""
    return replace(
        base,
        channel=None if args.no_drive else (args.channel or base.channel or CAN_BASE),
        lift=not args.no_lift,
        lift_channel=args.lift_channel or base.lift_channel,
        # The heading correction here comes from odometry, not the board IMU.
        imu=False,
        yaw_log=False,
    )


def describe(plan: CyclePlan) -> str:
    lines = ["Each cycle, Jelly will:"]
    if plan.drive:
        lines += [
            f"  - drive {plan.distance:.2f} m forward and back, then "
            f"{plan.distance:.2f} m left and back, at up to {plan.speed:.2f} m/s",
            f"  - turn {math.degrees(plan.angle):.0f}° left and back",
        ]
    if plan.lift:
        lines.append(
            f"  - raise the lift to {plan.lift_high:.0f}%, then lower it to "
            f"{plan.lift_low:.0f}%"
        )
    if plan.lift:
        lines.append(
            f"If Axol is mounted, make sure its arms clear the base at "
            f"{plan.lift_low:.0f}% lift height."
        )
    return "\n".join(lines)


def _confirm(args: argparse.Namespace, plan: CyclePlan) -> None:
    """Wait for the operator to confirm before anything moves."""
    if args.web_prompts:
        if not ask(f"[prompt] {start_prompt(plan)} [button: Start]"):
            raise SystemExit("Cancelled before Jelly moved.")
        print(PROMPT_DONE, flush=True)
        return
    if not sys.stdin.isatty():
        raise SystemExit(
            "ERROR: Jelly will move, so the test asks you to confirm first. Run it "
            "in a terminal, or start it from the control panel."
        )
    input("Press Enter to start, or Ctrl-C to cancel. ")


def start_prompt(plan: CyclePlan) -> str:
    if plan.drive:
        return (
            f"Clear at least {plan.distance + 0.5:.1f} m around Jelly and keep the "
            "E-Stop in reach."
        )
    return "Clear the lift's travel and keep the E-Stop in reach."


async def _run(args: argparse.Namespace, plan: CyclePlan, config: JellyConfig) -> None:
    from ...robot.jelly import Jelly

    jelly = Jelly(config)
    await jelly.enable()
    test = BaseCycle(jelly, plan)
    finished = False
    try:
        await test.run(args.cycles, args.duration * 60.0)
        finished = True
        # Ramp the wheels to a stop and let them park before disabling.
        await test.stop()
    finally:
        await jelly.disable()
        print(
            f"{'Done' if finished else 'Stopped'} after {test.cycles} full "
            "cycle(s). Jelly is disabled."
        )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_MIN,
        metavar="MINUTES",
        help="How long to run, in minutes. The cycle in progress finishes first. "
        "0 runs until you stop it (default: %(default)g).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=0,
        help="Stop after this many cycles, even if time is left. 0 means no "
        "limit (default: 0).",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=MAX_DISTANCE_M,
        metavar="M",
        help=f"How far to drive in each direction, at most {MAX_DISTANCE_M} m "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED_M_S,
        metavar="M_S",
        help=f"Top driving speed in m/s, {MIN_SPEED_M_S} to {MAX_SPEED_M_S} "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--angle",
        type=float,
        default=DEFAULT_ANGLE_DEG,
        metavar="DEG",
        help=f"How far to turn each way, in degrees, at most {MAX_ANGLE_DEG:g} "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--turn-speed",
        type=float,
        default=DEFAULT_TURN_SPEED_DEG_S,
        metavar="DEG_S",
        help="Top turn rate in degrees per second (default: %(default)s).",
    )
    parser.add_argument(
        "--lift-low",
        type=float,
        default=DEFAULT_LIFT_LOW,
        metavar="PCT",
        help="Lowest lift height, in percent of travel (default: %(default)s).",
    )
    parser.add_argument(
        "--lift-high",
        type=float,
        default=DEFAULT_LIFT_HIGH,
        metavar="PCT",
        help="Highest lift height, in percent of travel (default: %(default)s).",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=DEFAULT_PAUSE_S,
        metavar="SECONDS",
        help="Pause after each move (default: %(default)s).",
    )
    parser.add_argument(
        "--no-drive",
        action="store_true",
        help="Don't drive or turn the base. Only run the lift.",
    )
    parser.add_argument("--no-lift", action="store_true", help="Don't move the lift.")
    parser.add_argument(
        "--channel",
        default=None,
        metavar="IFACE",
        help=f"CAN interface for the wheels (default: {CAN_BASE}).",
    )
    parser.add_argument(
        "--lift-channel",
        default=None,
        metavar="IFACE",
        help=f"CAN interface for the lift (default: {CAN_CHEST} if it exists, "
        f"otherwise the wheel bus {CAN_BASE}).",
    )
    parser.add_argument(
        "--web-prompts",
        action="store_true",
        help="Show the start check as a Start button in the control panel "
        "instead of a terminal prompt (set by the control panel).",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register ``diag.base-cycle`` for dashboard schema introspection."""
    parser = subparsers.add_parser(
        "diag.base-cycle",
        help="Drive Jelly a short way each direction, turn it, and cycle the lift.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    _add_arguments(parser)
    parser.set_defaults(func=run_cli)


def run_cli(args: argparse.Namespace) -> None:
    from ...settings import shared_config

    plan = plan_from_args(args)
    config = jelly_config(args, shared_config(JellyConfig, "teleop", "jelly"))
    if (
        config.channel is not None
        and not (Path("/sys/class/net") / config.channel).exists()
    ):
        raise SystemExit(
            f"ERROR: Jelly's wheel bus {config.channel} was not found. Check the "
            "wheel CAN adapter, then run axol can.setup."
        )
    if args.cycles < 0 or args.duration < 0:
        raise SystemExit("ERROR: --cycles and --duration can't be negative.")
    print(describe(plan), flush=True)
    try:
        _confirm(args, plan)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nCancelled before Jelly moved.") from None
    try:
        asyncio.run(_run(args, plan, config))
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. Jelly is stopped and disabled.") from None
    except DiagnosticFailure as exc:
        raise SystemExit(f"ERROR: {exc}") from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="axol diag.base-cycle",
        description="Drive Jelly a short way in each direction, turn it both ways, "
        "and run the lift up and down, in a loop.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    _add_arguments(parser)
    run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    main()
