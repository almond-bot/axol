"""Joint Tracker in AxolArm: queued targets, the max-step reference and resets.

Most tests replace ``JointTrackerShaper`` with a fake that records what AxolArm
does with it and keeps the send callback. The test plays the shaper's worker by
calling that callback with a compensated target. The real-shaper class stubs
reforge_core instead, so the shaper's own worker sends.
"""

from __future__ import annotations

import asyncio
import threading
import sys
import unittest
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from almond_axol.constants import ARM_JOINTS, Joint
from almond_axol.robot.axol import AxolArm, AxolHardware
from almond_axol.robot.config import ArmConfig, AxolConfig
from almond_axol.robot.gravity import GravityCompensator
from tests.test_joint_tracker_shaper import (
    COMPENSATION_RAD,
    FakeTracker,
    fake_reforge_core,
)

_SHOULDER_1 = list(Joint).index(Joint.SHOULDER_1)
_MODEL_DIR = "/models/left"
_TIMEOUT_S = 5.0
_gravity: GravityCompensator | None = None


class _FakeShaper:
    """Stands in for JointTrackerShaper and records the calls it receives."""

    instances: list[_FakeShaper] = []

    def __init__(
        self, model_dir, sample_time_s, send, *, label, batch_size, send_now=None
    ) -> None:
        self.model_dir = model_dir
        self.sample_time_s = sample_time_s
        self.send = send
        self.send_now = send_now
        self.label = label
        self.batch_size = batch_size
        self.submitted: list[np.ndarray] = []
        self.resets = 0
        self.closed = 0
        _FakeShaper.instances.append(self)

    def submit(self, q: np.ndarray) -> None:
        self.submitted.append(q)

    def reset(self) -> None:
        self.resets += 1

    async def aclose(self) -> None:
        self.closed += 1


def _motor() -> SimpleNamespace:
    return SimpleNamespace(
        position=0.0,
        velocity=0.0,
        feedback_ts=0.0,
        set_impedance=AsyncMock(),
        set_position_force=AsyncMock(),
        set_position_velocity=AsyncMock(),
        disable=AsyncMock(),
    )


def _target(shoulder_1: float = 0.0) -> np.ndarray:
    q = np.zeros(len(Joint))
    q[_SHOULDER_1] = shoulder_1
    return q


def _arm(
    *, is_left: bool = True, model_dir: str | None = None, hz: float | None = None
) -> AxolArm:
    global _gravity
    if _gravity is None:
        _gravity = GravityCompensator()
    config = AxolConfig()
    if model_dir is not None:
        side = "left" if is_left else "right"
        arm_config = replace(getattr(config, side), joint_tracker_model_dir=model_dir)
        if hz is not None:
            arm_config = replace(arm_config, joint_tracker_hz=hz)
        config = replace(config, **{side: arm_config})
    arm = AxolArm(MagicMock(), config, _gravity, is_left=is_left)
    # Fake motors and offsets keep the send path off the bus; the offset
    # resolution would otherwise read encoders.
    arm.motors = {joint: _motor() for joint in Joint}
    arm.resolve_joint_offsets = AsyncMock()
    arm._joint_offsets = np.zeros(len(Joint))
    arm._unresolved_offsets = set()
    arm._unverified_zeros = set()
    return arm


def _sent_shoulder_1(arm: AxolArm) -> float:
    motor = arm.motors[Joint.SHOULDER_1]
    motor.set_impedance.assert_awaited()
    return float(motor.set_impedance.await_args.args[0])


async def _wait_until(predicate: Callable[[], object]) -> None:
    """Yield to the event loop until `predicate` is truthy, or fail after a timeout."""
    async with asyncio.timeout(_TIMEOUT_S):
        while not predicate():
            await asyncio.sleep(0.001)


class JointTrackerWiringTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        _FakeShaper.instances = []
        patcher = patch("almond_axol.robot.axol.JointTrackerShaper", _FakeShaper)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_without_a_model_dir_the_target_is_sent_inline(self) -> None:
        arm = _arm()

        self.assertIsNone(arm._joint_tracker)
        self.assertEqual(_FakeShaper.instances, [])
        await arm.motion_control(_target(0.2))

        self.assertAlmostEqual(_sent_shoulder_1(arm), 0.2)
        np.testing.assert_array_equal(arm._last_q_commanded, _target(0.2))

    async def test_with_a_model_dir_the_caller_queues_and_the_shaper_sends(
        self,
    ) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances
        self.assertEqual((shaper.model_dir, shaper.label), (_MODEL_DIR, "left"))
        self.assertEqual(shaper.sample_time_s, 1 / 30)  # the config's 30 Hz, in s
        self.assertEqual(shaper.send, arm._send_motion_target)

        await arm.motion_control(_target(0.2))

        np.testing.assert_array_equal(shaper.submitted[0], _target(0.2))
        arm.motors[Joint.SHOULDER_1].set_impedance.assert_not_awaited()
        # The shaper's worker hands back the compensated target, which then
        # goes through the same clip and send as an inline command.
        await shaper.send(_target(0.25))
        self.assertAlmostEqual(_sent_shoulder_1(arm), 0.25)

    async def test_send_now_sends_from_another_thread_only_with_the_core(
        self,
    ) -> None:
        """The shaper's thread sends through the realtime core directly; without
        the core it hands the target back for the event loop."""
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances
        self.assertEqual(shaper.send_now, arm._send_motion_target_now)

        # Without the realtime core, sending awaits the motors on the loop.
        self.assertFalse(await asyncio.to_thread(shaper.send_now, _target(0.25)))
        arm.motors[Joint.SHOULDER_1].set_impedance.assert_not_awaited()

        sunk: list[tuple[str, list[tuple[float, ...]]]] = []
        arm._command_sink = lambda cmds: sunk.append(
            (threading.current_thread().name, cmds)
        )
        sent = await asyncio.to_thread(shaper.send_now, _target(0.25))
        self.assertTrue(sent)
        ((thread_name, cmds),) = sunk
        self.assertNotEqual(thread_name, threading.current_thread().name)
        self.assertAlmostEqual(cmds[_SHOULDER_1][0], 0.25)
        np.testing.assert_allclose(arm._last_sent_arm[_SHOULDER_1], 0.25)

    async def test_the_shaper_gets_the_configured_rate_as_a_time_step_in_seconds(
        self,
    ) -> None:
        _arm(model_dir=_MODEL_DIR, hz=50.0)
        (shaper,) = _FakeShaper.instances
        self.assertEqual(shaper.sample_time_s, 0.02)

    async def test_max_step_compares_the_callers_targets_not_the_sent_ones(
        self,
    ) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances
        await arm.motion_control(_target(0.0))
        # Compensation moves the sent target 0.3 rad from the caller's.
        await shaper.send(_target(0.3))

        # 0.6 rad from the caller's last target is dropped. Measured from the
        # sent 0.3 it would pass, so this shows the reference is the caller's.
        await arm.motion_control(_target(0.6))
        self.assertEqual(len(shaper.submitted), 1)

        await arm.motion_control(_target(0.4))
        self.assertEqual(len(shaper.submitted), 2)
        np.testing.assert_array_equal(arm._last_q_commanded, _target(0.4))

    async def test_reset_and_takeovers_drop_the_queued_target(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances

        arm.reset_command_state()
        self.assertEqual(shaper.resets, 1)
        self.assertIsNone(arm._last_q_commanded)

        await arm.gravity_compensate()
        await arm.set_position_velocity(_target(0.1), 1.0)
        self.assertEqual(shaper.resets, 3)

    async def test_disable_closes_the_shaper_before_torque_off(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances
        closed_at_torque_off: list[int] = []
        arm.motors[Joint.SHOULDER_1].disable.side_effect = lambda: (
            closed_at_torque_off.append(shaper.closed)
        )

        await arm.disable()

        self.assertEqual(closed_at_torque_off, [1])
        self.assertIsNone(arm._joint_tracker)

    async def test_a_failed_close_is_logged_and_torque_off_still_runs(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances
        shaper.aclose = AsyncMock(side_effect=RuntimeError("stream busy"))

        with self.assertLogs("almond_axol.robot.axol", level="ERROR"):
            await arm.disable()

        arm.motors[Joint.SHOULDER_1].disable.assert_awaited_once()
        self.assertIsNone(arm._joint_tracker)

    async def test_disconnect_closes_the_shaper_and_the_next_target_reopens_it(
        self,
    ) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (first,) = _FakeShaper.instances
        arm.stop_telemetry = AsyncMock()
        robot = object.__new__(AxolHardware)
        robot._shutdown_pending = False
        robot.left = arm
        robot.right = None
        robot._left_bus = SimpleNamespace(start=AsyncMock(), close=AsyncMock())

        await robot.disconnect()
        self.assertEqual(first.closed, 1)
        self.assertIsNone(arm._joint_tracker)

        # A target after the reconnect goes through a new shaper, never inline.
        await robot.connect(purge_stale=False)
        await arm.motion_control(_target(0.1))
        self.assertEqual(len(_FakeShaper.instances), 2)
        second = _FakeShaper.instances[1]
        self.assertIs(arm._joint_tracker, second)
        self.assertEqual(second.model_dir, _MODEL_DIR)
        self.assertEqual(len(second.submitted), 1)
        arm.motors[Joint.SHOULDER_1].set_impedance.assert_not_awaited()

    async def test_open_joint_tracker_reopens_before_the_priming_motion(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        await arm.disable()
        self.assertIsNone(arm._joint_tracker)

        # The enable path opens the shaper before the core takes the bus, so the
        # priming motion finds it open and builds nothing.
        arm.open_joint_tracker()
        arm.open_joint_tracker()  # already open: builds nothing
        _, reopened = _FakeShaper.instances
        await arm.motion_control(_target(0.1))

        self.assertEqual(len(_FakeShaper.instances), 2)
        self.assertIs(arm._joint_tracker, reopened)
        np.testing.assert_array_equal(reopened.submitted[0], _target(0.1))

    async def test_enabling_with_held_joints_resets_a_live_shaper(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        (shaper,) = _FakeShaper.instances
        arm._has_gripper = False  # the gripper calibration is not under test
        arm.get_positions = AsyncMock(return_value=_target())
        arm.motors[Joint.SHOULDER_1].attach = AsyncMock()

        with patch("almond_axol.robot.axol.apply_firmware_gains", AsyncMock()):
            await arm._enable_from_holding_state([Joint.SHOULDER_1], [], hold=False)

        self.assertEqual(shaper.resets, 1)


class JointTrackerRealShaperTest(unittest.IsolatedAsyncioTestCase):
    """Runs the real shaper through AxolArm, with reforge_core stubbed."""

    def setUp(self) -> None:
        self.trackers: list[FakeTracker] = []
        self.enterContext(patch.dict(sys.modules, fake_reforge_core(self.trackers)))

    async def test_the_right_arm_uses_its_own_label_and_folder(self) -> None:
        arm = _arm(is_left=False, model_dir="/models/right")

        self.assertEqual(arm._joint_tracker._label, "right")
        self.assertEqual(self.trackers[0].config.model_directory, "/models/right")
        await arm.disable()

    async def test_the_compensated_target_reaches_the_motor(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        motor = arm.motors[Joint.SHOULDER_1]
        await arm.motion_control(_target(0.2))

        await _wait_until(lambda: motor.set_impedance.await_count)
        self.assertAlmostEqual(_sent_shoulder_1(arm), 0.2 + COMPENSATION_RAD)
        await arm.disable()

    async def test_the_compensated_target_reaches_the_command_sink(self) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        sent: list[list[tuple[float, ...]]] = []
        arm._command_sink = sent.append
        await arm.motion_control(_target(0.2))

        await _wait_until(lambda: sent)
        shoulder_1_slot = ARM_JOINTS.index(Joint.SHOULDER_1)
        self.assertAlmostEqual(sent[-1][shoulder_1_slot][0], 0.2 + COMPENSATION_RAD)
        arm.motors[Joint.SHOULDER_1].set_impedance.assert_not_awaited()
        await arm.disable()

    async def test_a_target_during_the_close_raises_and_nothing_is_sent_after(
        self,
    ) -> None:
        arm = _arm(model_dir=_MODEL_DIR)
        motor = arm.motors[Joint.SHOULDER_1]
        await arm.motion_control(_target(0.2))
        await _wait_until(lambda: motor.set_impedance.await_count)

        close = asyncio.create_task(arm.disable())
        await asyncio.sleep(0)  # the close is under way and waits for the worker
        self.assertFalse(close.done())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await arm.motion_control(_target(0.25))
        await close

        self.assertIsNone(arm._joint_tracker)
        self.assertEqual(len(self.trackers), 1)  # no second shaper was built
        sends_at_close = motor.set_impedance.await_count
        await asyncio.sleep(0.1)  # a live worker would keep sending
        self.assertEqual(motor.set_impedance.await_count, sends_at_close)


class JointTrackerConfigTest(unittest.TestCase):
    def test_joint_tracker_is_off_at_30_hz(self) -> None:
        arm = ArmConfig()

        self.assertIsNone(arm.joint_tracker_model_dir)
        self.assertEqual(arm.joint_tracker_hz, 30.0)

    def test_a_blank_model_dir_is_rejected(self) -> None:
        for blank in ("", "   "):
            with (
                self.subTest(model_dir=blank),
                self.assertRaisesRegex(ValueError, "joint_tracker_model_dir"),
            ):
                ArmConfig(joint_tracker_model_dir=blank)

    def test_the_rate_must_be_finite_and_positive(self) -> None:
        for bad in (0.0, -30.0, float("nan"), float("inf")):
            with (
                self.subTest(hz=bad),
                self.assertRaisesRegex(ValueError, "joint_tracker_hz"),
            ):
                ArmConfig(joint_tracker_hz=bad)

    def test_the_mirrored_arm_gets_no_model_dir(self) -> None:
        mirrored = ArmConfig(joint_tracker_model_dir=_MODEL_DIR).mirror_to_right()
        self.assertIsNone(mirrored.joint_tracker_model_dir)


if __name__ == "__main__":
    unittest.main()
