"""Turning a wrist joint whose position is unknown, from the Jog page.

A wrist joint (:data:`~almond_axol.robot.axol.EITHER_STOP_JOINTS`) parked at
an end stop reads the same for both ways its zero can lie, so its joint
angle is unknown and the arms refuse to start
(:class:`~almond_axol.robot.axol.UnknownJointPositionError`). The fix is to
turn the joint off the stop, which otherwise needs someone at the robot.

When Jog's arm startup is refused for that reason, the session runs a
:class:`JointRecovery` instead of the arms. It moves only the joints whose
position is unknown, one at a time, while the operator holds a button:

- **Motor frame, relative.** The joint angle is unknown, so moves are
  relative to where the motor reads now. Nothing else on the arm is touched.
- **Gentle.** Damiao position-force mode at :data:`SPEED` with the output
  torque capped at :data:`TORQUE`, so pushing into a stop is harmless.
- **Bounded.** Each joint moves at most :data:`TRAVEL` from where it
  started this session.
- **Stall stop.** At an end stop the joint falls behind its target; past
  :data:`STALL_LAG` the target snaps back to the measured position and that
  direction is blocked until the operator turns the other way. Which way
  is free is exactly what the reading cannot tell: the two possible zeros
  put the joint against opposite stops.

Once the joint has moved clear of the stop, a single reading resolves it
again (:func:`~almond_axol.robot.axol.either_stop_zero`, which also unwraps
a reading that powered up 360° off), and the state reports it as found.
Stopping Jog torques the moved joints off; starting it again brings the
arms up normally.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Mapping

from ..constants import Joint
from ..motor import ControlMode, Motor, MotorError
from ..robot.axol import EITHER_STOP_JOINTS, UnknownJointPositionError, either_stop_zero

_logger = logging.getLogger(__name__)

SPEED = math.radians(10.0)
"""Turn rate while a button is held (rad/s)."""
TORQUE = 3.0
"""Output torque cap (Nm): enough to turn a wrist, harmless against a stop."""
TRAVEL = math.radians(45.0)
"""Furthest a joint moves from where it started this session (rad)."""
STALL_LAG = math.radians(6.0)
"""How far the joint may fall behind its target before it counts as stopped."""
REFRESH_S = 0.2
"""How often an idle joint's reading is refreshed for the page (s)."""


@dataclass
class _UnknownJoint:
    side: str
    joint: Joint
    motor: Motor
    start: float
    reading: float
    read_at: float = 0.0
    #: Motor-frame target while engaged; None while the motor is off.
    target: float | None = None
    #: The direction last held, to settle the target on release.
    moving: int = 0
    #: A direction the joint may not turn (stopped, or at the travel limit).
    blocked: int = 0
    blocked_by: str | None = None
    error: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.side, self.joint.value)


def _found(joint: Joint, reading: float) -> float | None:
    """The joint angle a reading resolves to, or None while it is unknown."""
    try:
        stop, wrap = either_stop_zero(joint, reading)
    except MotorError:
        return None
    return reading + stop + wrap


class JointRecovery:
    """Turns the wrist joints whose position is unknown, one at a time."""

    def __init__(self, joints: list[_UnknownJoint]) -> None:
        self._joints = joints

    @classmethod
    async def probe(cls, arms: Mapping[str, Any]) -> JointRecovery | None:
        """Find the joints whose position is unknown.

        ``arms`` maps ``"left"`` / ``"right"`` to an
        :class:`~almond_axol.robot.axol.AxolArm` on an open bus (connected,
        not enabled). Only joints that are unknown because they sit at an end
        stop are offered: one outside its travel needs re-zeroing, which
        turning cannot fix. Returns None when there are none.
        """
        found: list[_UnknownJoint] = []
        for side, arm in arms.items():
            for joint in Joint:
                if joint not in EITHER_STOP_JOINTS or joint not in arm.motors:
                    continue
                motor = arm.motors[joint]
                reading = await motor.get_position()
                try:
                    either_stop_zero(joint, reading)
                except UnknownJointPositionError:
                    _logger.warning(
                        "jog: %s %s position is unknown (motor %+.1f°); "
                        "offering to turn it off the end stop",
                        side,
                        joint.name,
                        math.degrees(reading),
                    )
                    found.append(
                        _UnknownJoint(
                            side, joint, motor, reading, reading, time.monotonic()
                        )
                    )
                except MotorError:
                    continue
        return cls(found) if found else None

    def keys(self) -> set[tuple[str, str]]:
        """``(arm, joint)`` of every joint that can be turned."""
        return {j.key for j in self._joints}

    async def step(self, command: tuple[str, str, int] | None, dt: float) -> None:
        """Advance one tick.

        ``command`` is ``(arm, joint, direction)`` for the button held, or
        None for none (a dead command source included). Engaged joints are
        sent a target every tick, which keeps the motor's command timeout
        fed. A motor error is reported on that joint and turns it off; it
        never stops the session.
        """
        now = time.monotonic()
        for j in self._joints:
            direction = 0
            if command is not None and (command[0], command[1]) == j.key:
                direction = command[2]
            try:
                if j.target is None:
                    if direction == 0:
                        if now - j.read_at >= REFRESH_S:
                            j.reading = await j.motor.get_position()
                            j.read_at = now
                        continue
                    await self._engage(j)
                await self._drive(j, direction, dt)
            except MotorError as exc:
                _logger.warning("jog: turning %s %s failed: %s", *j.key, exc)
                j.error = f"The motor did not respond: {exc}"
                await self._turn_off(j)

    async def _engage(self, j: _UnknownJoint) -> None:
        motor = j.motor
        # A Damiao takes a mode change only while disabled. A joint left
        # holding by an earlier session drops torque for a moment here.
        if await motor.is_holding():
            await motor.disable()
        await motor.set_control_mode(ControlMode.POSITION_FORCE)
        await motor.enable()
        position = await motor.get_position()
        await motor.set_position_force(position, SPEED, TORQUE)
        j.reading = position
        j.target = position
        j.error = None
        _logger.info(
            "jog: %s %s on, turning from motor %+.1f°", *j.key, math.degrees(position)
        )

    async def _drive(self, j: _UnknownJoint, direction: int, dt: float) -> None:
        assert j.target is not None
        if direction and direction == j.blocked:
            direction = 0
        elif direction:
            j.blocked, j.blocked_by = 0, None
            lo, hi = j.start - TRAVEL, j.start + TRAVEL
            target = j.target + direction * SPEED * dt
            if not lo <= target <= hi:
                target = min(hi, max(lo, target))
                j.blocked, j.blocked_by = direction, "limit"
            j.target = target
        await j.motor.set_position_force(j.target, SPEED, TORQUE)
        position = await j.motor.get_position()
        j.reading = position
        j.read_at = time.monotonic()
        if direction and abs(j.target - position) > STALL_LAG:
            # Against a stop: stop pushing and refuse this way until the
            # operator turns the other way.
            j.target = position
            j.blocked, j.blocked_by = direction, "stop"
            await j.motor.set_position_force(position, SPEED, TORQUE)
        elif not direction and j.moving:
            # Let go: hold where the joint is, not where the target ran to.
            j.target = position
            await j.motor.set_position_force(position, SPEED, TORQUE)
        j.moving = direction

    async def _turn_off(self, j: _UnknownJoint) -> None:
        j.target = None
        j.moving = 0
        try:
            await j.motor.disable()
        except MotorError:
            _logger.warning("jog: could not turn %s %s off", *j.key, exc_info=True)

    async def close(self) -> None:
        """Turn off every joint this session turned on."""
        for j in self._joints:
            if j.target is not None:
                await self._turn_off(j)

    def state(self) -> list[dict[str, Any]]:
        """Per joint, for the page."""
        out = []
        for j in self._joints:
            angle = _found(j.joint, j.reading)
            out.append(
                {
                    "arm": j.side,
                    "joint": j.joint.value,
                    "reading": j.reading,
                    "moved": j.reading - j.start,
                    "travel": TRAVEL,
                    "engaged": j.target is not None,
                    "moving": j.moving,
                    "blocked": j.blocked,
                    "blockedBy": j.blocked_by,
                    "found": angle is not None,
                    "angle": angle,
                    "error": j.error,
                }
            )
        return out
