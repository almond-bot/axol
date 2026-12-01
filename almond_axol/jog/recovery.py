"""Turning single joints from the Jog page while a wrist's position is unknown.

A wrist joint (:data:`~almond_axol.robot.axol.EITHER_STOP_JOINTS`) parked at
an end stop reads the same for both ways its zero can lie, so its joint
angle is unknown and the arms refuse to start
(:class:`~almond_axol.robot.axol.UnknownJointPositionError`). The fix is to
turn the joint off the stop. Something around the robot (a table, a part)
can block the wrist, so the rest of the arm may have to move first.

Jog brings the arms up anyway in that case: the unknown wrist on a
stand-in zero (``AxolArm.accept_unknown_position``; it reads 0 where it
stands, midway between the two angles it can be at), every other joint as
usual, through the realtime core with gravity compensation and holding.
Cartesian jogging and planned moves need the true angle, so the page
offers only a :class:`JointRecovery`: hold a button to turn one joint of
either arm.

- **Slow.** Every joint turns at :data:`SPEED`.
- **Gentle.** :data:`SPRING_CAPS` caps each joint's spring torque for the
  whole run (gravity compensation stays outside the cap), so a joint that
  meets an obstacle or an end stop leans on it lightly.
- **Stall stop.** A joint that falls :data:`STALL_LAG` behind its target is
  stopped: the target snaps back to where the joint is and that direction
  is blocked until the operator turns the other way. Which way the unknown
  wrist is free is what its reading cannot tell, so trying the wrong way is
  expected and harmless.
- **Bounded.** Known joints stay inside their limits. An unknown joint
  moves at most :data:`TRAVEL` from where it started.

Once an unknown wrist has moved clear of its stop, its motor reading
resolves again (:func:`~almond_axol.robot.axol.either_stop_zero`, which also
unwraps a reading that powered up 360° off) and the state reports it as
found. Stopping Jog parks the known joints at rest and leaves the unknown
ones where they are, and starting it again brings the arms up normally.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..constants import ARM_JOINTS, Joint
from ..motor import MotorError
from ..robot.axol import arm_limits, either_stop_zero

SPEED = math.radians(10.0)
"""Turn rate while a button is held (rad/s)."""
TRAVEL = math.radians(45.0)
"""Furthest an unknown joint moves from where it started this run (rad)."""
STALL_LAG = math.radians(6.0)
"""How far a joint may fall behind its target before it counts as stopped."""
SETTLE = math.radians(1.0)
"""On release, a joint further than this behind its target holds where it is."""
SPRING_CAPS: Mapping[Joint, float] = {
    Joint.SHOULDER_1: 10.0,
    Joint.SHOULDER_2: 10.0,
    Joint.SHOULDER_3: 8.0,
    Joint.ELBOW: 8.0,
    Joint.WRIST_1: 5.0,
    Joint.WRIST_2: 3.0,
    Joint.WRIST_3: 3.0,
}
"""Spring torque cap per joint (Nm) while recovering."""

SIDES = ("left", "right")
DOF = len(ARM_JOINTS)


@dataclass
class _Unknown:
    side: str
    joint: Joint
    #: Joint-frame command (stand-in zero) at the start of the run.
    start: float
    #: Latest motor-frame reading.
    reading: float


class JointRecovery:
    """Held single-joint turns of both arms, for the session's arm command.

    Works on the session's ``(14,)`` joint-frame command (left then right)
    and the measured pose; it never touches the hardware itself.
    """

    def __init__(
        self,
        unknown: list[tuple[str, Joint, float]],
        command: np.ndarray,
        arms: set[str],
    ) -> None:
        """
        Args:
            unknown: ``(arm, joint, motor reading)`` per joint on a stand-in
                     zero.
            command: The session's ``(14,)`` arm command at the start.
            arms:    The arms present (``"left"`` / ``"right"``).
        """
        self._arms = set(arms)
        self._unknown = {
            (side, joint.value): _Unknown(
                side, joint, float(command[self._index(side, joint)]), reading
            )
            for side, joint, reading in unknown
        }
        lo = np.empty(2 * DOF)
        hi = np.empty(2 * DOF)
        for side in SIDES:
            for joint in ARM_JOINTS:
                i = self._index(side, joint)
                lo[i], hi[i] = arm_limits(joint, side == "left")
        for u in self._unknown.values():
            i = self._index(u.side, u.joint)
            lo[i] = max(lo[i], u.start - TRAVEL)
            hi[i] = min(hi[i], u.start + TRAVEL)
        self._lo, self._hi = lo, hi
        #: Index of the joint being turned and its direction.
        self._moving: tuple[int, int] | None = None
        #: Per joint index: the direction it may not turn, and why.
        self._blocked: dict[int, tuple[int, str]] = {}

    @staticmethod
    def _index(side: str, joint: Joint) -> int:
        return SIDES.index(side) * DOF + ARM_JOINTS.index(joint)

    def offers(self, arm: Any, joint: Any) -> bool:
        """Whether ``joint`` (a :class:`Joint` value) of ``arm`` can be turned."""
        return arm in self._arms and joint in {j.value for j in ARM_JOINTS}

    def update_readings(self, read: Callable[[str, Joint], float | None]) -> None:
        """Refresh the unknown joints' motor readings with ``read(arm, joint)``."""
        for u in self._unknown.values():
            value = read(u.side, u.joint)
            if value is not None and math.isfinite(value):
                u.reading = float(value)

    def step(
        self,
        command: np.ndarray,
        measured: np.ndarray,
        turn: tuple[str, str, int] | None,
        dt: float,
    ) -> np.ndarray:
        """Advance one tick; returns the new ``(14,)`` arm command.

        ``turn`` is ``(arm, joint, direction)`` for the button held, or None
        for none (a dead command source included).
        """
        command = command.copy()
        index, direction = -1, 0
        if turn is not None:
            index = self._index(turn[0], Joint(turn[1]))
            direction = turn[2]
            if self._blocked.get(index, (0, ""))[0] == direction:
                direction = 0
        previous = self._moving
        if previous is not None and (previous[0] != index or direction == 0):
            # Let go: hold where the joint is if the target ran ahead.
            i = previous[0]
            if abs(command[i] - measured[i]) > SETTLE:
                command[i] = measured[i]
            self._moving = None
        if direction == 0:
            return command
        if self._blocked.get(index, (0, ""))[0] == -direction:
            del self._blocked[index]
        target = command[index] + direction * SPEED * dt
        lo, hi = self._lo[index], self._hi[index]
        if not lo <= target <= hi:
            target = min(hi, max(lo, target))
            self._blocked[index] = (direction, "limit")
        if (target - measured[index]) * direction > STALL_LAG:
            # Against something: stop pushing and refuse this way until the
            # operator turns the other way.
            command[index] = measured[index]
            self._blocked[index] = (direction, "stop")
            self._moving = None
            return command
        command[index] = target
        self._moving = (index, direction)
        return command

    def park_target(self, rest: np.ndarray, command: np.ndarray) -> np.ndarray:
        """The pose to park at on stop: rest, with the unknown joints left as they are."""
        target = rest.copy()
        for u in self._unknown.values():
            i = self._index(u.side, u.joint)
            target[i] = command[i]
        return target

    def state(self, command: np.ndarray) -> dict[str, Any]:
        """For the page: each arm's joints, and the unknown ones' progress."""
        joints = []
        for side in SIDES:
            if side not in self._arms:
                continue
            for joint in ARM_JOINTS:
                i = self._index(side, joint)
                u = self._unknown.get((side, joint.value))
                blocked, by = self._blocked.get(i, (0, None))
                entry: dict[str, Any] = {
                    "arm": side,
                    "joint": joint.value,
                    "unknown": u is not None,
                    "angle": None if u is not None else float(command[i]),
                    "moving": self._moving[1]
                    if self._moving and self._moving[0] == i
                    else 0,
                    "blocked": blocked,
                    "blockedBy": by,
                }
                if u is not None:
                    found = _found(u.joint, u.reading)
                    entry.update(
                        reading=u.reading,
                        moved=float(command[i]) - u.start,
                        travel=TRAVEL,
                        found=found is not None,
                        foundAngle=found,
                    )
                joints.append(entry)
        return {"joints": joints}


def _found(joint: Joint, reading: float) -> float | None:
    """The joint angle a motor reading resolves to, or None while it is unknown."""
    try:
        stop, wrap = either_stop_zero(joint, reading)
    except MotorError:
        return None
    return reading + stop + wrap
