"""A joint that read a full turn off with the motors off is checked again once
turning them on has reset it, so commands and readings stay in one frame."""

from __future__ import annotations

import asyncio
import inspect
import math
import unittest
from unittest.mock import AsyncMock

import numpy as np

from almond_axol.constants import Joint
from almond_axol.robot.axol import EITHER_STOP_JOINTS, AxolArm, closer_end_stop
from almond_axol.rt import robot as rt_robot


class _Motor:
    """Reads ``position``, with an old sample left in its cache."""

    telemetry_active = False
    has_position = True

    def __init__(self, position: float) -> None:
        self.at = self.position = position

    async def get_position(self) -> float:
        return self.at


def _arm(joint: Joint, motor: _Motor) -> AxolArm:
    arm = object.__new__(AxolArm)
    arm._is_left = False
    arm.motors = {joint: motor}
    arm._joint_offsets = np.zeros(len(Joint))
    arm._unresolved_offsets = set()
    arm._unverified_zeros = {joint}
    arm._offset_lock = asyncio.Lock()
    return arm


class JointWrapRecheckTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_reset_that_clears_the_wrap_clears_its_correction(self) -> None:
        joint = Joint.SHOULDER_3
        self.assertNotIn(joint, EITHER_STOP_JOINTS)
        stop, _ = closer_end_stop(joint, False)
        index = list(Joint).index(joint)
        hanging = -math.radians(3.0)
        motor = _Motor(hanging - stop - math.copysign(2 * math.pi, hanging - stop))
        arm = _arm(joint, motor)

        await arm.resolve_joint_offsets()  # the motors-off start
        self.assertAlmostEqual(motor.at + arm._joint_offsets[index], hanging)

        motor.at = hanging - stop  # the reset; the cache keeps the old reading
        await arm.recheck_joint_wraps([joint])
        self.assertAlmostEqual(motor.at + arm._joint_offsets[index], hanging)
        self.assertEqual(arm._unverified_zeros, set())

    async def test_joints_that_kept_holding_are_left_alone(self) -> None:
        arm = _arm(Joint.SHOULDER_3, _Motor(0.0))
        arm.resolve_joint_offsets = AsyncMock()
        await arm.recheck_joint_wraps([])
        arm.resolve_joint_offsets.assert_not_awaited()

    def test_the_realtime_bring_up_checks_the_joints_it_reset(self) -> None:
        source = inspect.getsource(rt_robot.Axol._enable)
        reset = source.index("self._link.prep()")
        recheck = source.index("arm.recheck_joint_wraps(cold_joints.get(side, []))")
        self.assertLess(reset, recheck)
        self.assertLess(recheck, source.index("self._link.arm()"))


if __name__ == "__main__":
    unittest.main()
