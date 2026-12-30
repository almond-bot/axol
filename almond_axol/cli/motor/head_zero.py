"""The motorized head's side of ``axol motor.set-zero-pos`` (``--head``).

Each head motor is zeroed against one of its axis's end stops, like the arm
joints: pan at the left stop and tilt at the lower stop. The guided walk starts
from straight ahead, so it also learns which way each motor counts. That is
saved with the zero in ``~/.almond/head_zero.json`` (see
:func:`almond_axol.robot.head.save_zero`), and the head won't run without it.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ...constants import CAN_LEFT, CAN_RIGHT
from ...motor.bus import CanBus
from ...motor.damiao import DamiaoMotor
from ...motor.errors import MotorError
from ...robot.head import (
    AXES,
    MOTOR_IDS,
    STOPS_DEG,
    ZERO_STOP_DEG,
    AxisZero,
    HeadConfig,
    HeadError,
    load_zero,
    make_motor,
    now_text,
    save_zero,
)

# How far the travel from straight ahead to the stop may be off (deg). The
# start is set by eye. Tilt's two stops are 20 deg apart in travel, so more
# than this could be the wrong stop.
_TRAVEL_TOLERANCE_DEG = 10.0
_STOP_WORDS = {
    "pan": "all the way to the robot's left",
    "tilt": "all the way down",
}
# A zero that took effect reads this close to 0 while still at its stop.
_APPLIED_RAD = math.radians(5.0)


@dataclass
class _NamedMotor:
    """A head motor under the name the shared power-cycle step prints."""

    axis: str
    motor: DamiaoMotor

    @property
    def joint(self) -> Any:
        return SimpleNamespace(name=f"head {self.axis}")

    async def get_position(self) -> float:
        return await self.motor.get_position()


def head_channel(args: argparse.Namespace) -> str:
    """The head's CAN interface: ``--channel``, else this robot's setting."""
    if getattr(args, "l", False) or getattr(args, "r", False):
        raise SystemExit("error: --head zeroes the head. Leave out --l and --r.")
    channel = getattr(args, "channel", None)
    if not channel:
        from ...settings import shared_config

        channel = shared_config(HeadConfig, "teleop", "head").channel
    if channel in (CAN_LEFT, CAN_RIGHT):
        raise SystemExit(f"error: {channel} is an arm's CAN bus, not the head's.")
    return channel


def parse_axes(spec: str | None) -> list[str]:
    """``--joints`` for the head: ``pan``, ``tilt`` or both (the default)."""
    names = [n.strip().lower() for n in (spec or "").split(",") if n.strip()]
    for name in names:
        if name not in AXES:
            raise SystemExit(
                f"Unknown head joint '{name}'. Valid joints: {', '.join(AXES)}"
            )
    return [axis for axis in AXES if not names or axis in names]


def _saved_zeros() -> dict[str, AxisZero]:
    try:
        return load_zero()
    except HeadError:
        return {}  # unreadable: zeroing writes a fresh record


async def run_single(args: argparse.Namespace) -> None:
    """Zero one head motor where it stands, at its end stop."""
    by_id = {motor_id: axis for axis, motor_id in MOTOR_IDS.items()}
    axis = by_id.get(args.id)
    if axis is None:
        raise SystemExit("error: the head's CAN IDs are 0x01 (pan) and 0x02 (tilt).")
    saved = _saved_zeros().get(axis)
    if saved is None:
        raise SystemExit(
            f"The head's {axis} motor was never zeroed on this robot. Run "
            "`axol motor.set-zero-pos --head --guided` first."
        )
    channel = head_channel(args)
    print(f"\nset-zero-pos --head — {channel}  {axis}")
    async with CanBus(channel, publishes_stall=False) as bus:
        motor = make_motor(bus, axis)
        before = await motor.get_position()
        print(f"  before: {before:+.4f} rad")
        await motor.set_zero_position()
        save_zero(axis, AxisZero(saved.sign, now_text(), round(before, 6)))
        print(f"  zeroed at the {ZERO_STOP_DEG[axis]:+.0f}° end stop")
        print("\n  ⚠  Damiao motor — power-cycle required to apply.")


async def _zero_axis(
    motor: DamiaoMotor,
    axis: str,
    start: float,
    saved: AxisZero | None,
    web_prompts: bool,
) -> bool:
    """Zero ``axis`` at its stop. ``start`` is its reading straight ahead."""
    from .set_zero_pos import _fmt, _prompt

    stop = ZERO_STOP_DEG[axis]
    expected = abs(stop)
    other = next(abs(s) for s in STOPS_DEG[axis] if s != stop)
    print(f"\n— head {axis}  →  end stop {stop:+.0f}° —")
    print(f"     start: {_fmt(start)}")
    step = f"Head {axis}: turn the head {_STOP_WORDS[axis]}, against its END STOP"
    instruction = step
    confirmed_reversal = False
    while True:
        if not _prompt(instruction, web_prompts):
            return False
        end = await motor.get_position()
        moved = end - start
        moved_deg = abs(math.degrees(moved))
        print(f"     end:   {_fmt(end)}")
        print(f"     moved: {_fmt(moved)}")
        if abs(moved_deg - expected) > _TRAVEL_TOLERANCE_DEG:
            hint = (
                " That is about the travel to the other end stop."
                if abs(moved_deg - other) < abs(moved_deg - expected)
                else ""
            )
            print(f"    ✗ expected about {expected:.0f}°.{hint} Retry.")
            instruction = (
                f"Head {axis} moved {moved_deg:.0f}° from straight ahead, but this "
                f"end stop is about {expected:.0f}° away.{hint} {step}. If it is "
                "there already, skip this step and start over from straight ahead"
            )
            continue
        # The stop is on the side the axis counts toward (or away from), so
        # the way the reading moved is the way the motor counts.
        sign = 1 if (moved > 0) == (stop > 0) else -1
        if saved is not None and sign != saved.sign and not confirmed_reversal:
            # Pan's two stops are the same distance away, so only the last
            # zeroing can tell a head turned to the wrong one.
            print("    ✗ this is the opposite way from the last zeroing.")
            confirmed_reversal = True
            instruction = (
                f"Head {axis} turned the opposite way from the last time it was "
                f"zeroed. Check that you turned it {_STOP_WORDS[axis]}. Continue "
                "only if it is there now"
            )
            continue
        await motor.set_zero_position()
        save_zero(axis, AxisZero(sign, now_text(), round(end, 6)))
        print(f"    ✓ zeroed at {_fmt(end)}.")
        return True


async def run_guided(args: argparse.Namespace) -> None:
    """Walk the head's axes, zeroing each at its end stop."""
    from .set_zero_pos import _apply_damiao_zeros, _fmt, _prompt

    axes = parse_axes(args.joints)
    channel = head_channel(args)
    saved = _saved_zeros()
    print(f"\nset-zero-pos --head --guided  ({channel})  |  {', '.join(axes)}")
    async with CanBus(channel, publishes_stall=False) as bus:
        motors = {axis: make_motor(bus, axis) for axis in axes}
        if not _prompt(
            "Turn the head by hand so it looks straight ahead and level, and hold "
            "it there",
            args.web_prompts,
        ):
            print("\naborted.")
            return
        starts = {axis: await motors[axis].get_position() for axis in axes}
        for axis in axes:
            print(f"  head {axis:<5} start: {_fmt(starts[axis])}")

        zeroed: list[str] = []
        failed: tuple[str, MotorError] | None = None
        try:
            for axis in axes:
                try:
                    if await _zero_axis(
                        motors[axis],
                        axis,
                        starts[axis],
                        saved.get(axis),
                        args.web_prompts,
                    ):
                        zeroed.append(axis)
                except MotorError as exc:
                    failed = (axis, exc)
                    break
        finally:
            print("\n— summary —")
            for axis in axes:
                print(
                    f"  head {axis:<5} {'zeroed' if axis in zeroed else 'not zeroed'}"
                )
            if zeroed:
                print("  A new zero takes effect after a power cycle.")
        if failed is not None:
            axis, exc = failed
            raise SystemExit(
                f"The head's {axis} motor did not save its zero ({exc}). Check its "
                "cable, power-cycle Axol, then zero the head again."
            )
        if not zeroed:
            return
        cycled = await _apply_damiao_zeros(
            [_NamedMotor(axis, motors[axis]) for axis in zeroed], args.web_prompts
        )
        if not cycled:
            return
        # The safety board may not switch the head's supply. The last axis
        # zeroed is still at its stop, so it tells.
        try:
            applied = abs(await motors[zeroed[-1]].get_position()) < _APPLIED_RAD
        except MotorError:
            applied = False
        if not applied:
            print(
                "\n⚠  The head didn't take its new zeros. Turn its power off and on "
                "before you use it."
            )
