"""Bring-up sends a motor's correction only to the motor it was measured on."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from almond_axol.cli.tune import factory
from almond_axol.cli.tune.motor import Outcome, Result
from almond_axol.motor import Joint, MotorError
from almond_axol.motor.myactuator import MyActuatorMotor
from almond_axol.robot import known_corrections
from almond_axol.robot.config import ArmConfig
from almond_axol.robot.motor_correction import MotorCorrection, MotorIdentity
from almond_axol.rt import robot as rt_robot

MOTOR = MotorIdentity(2026051001, 260516, 1841, 1, 11765, 524288)
KEY = ("right", "shoulder_1")
GAINS = {"kd": 5.0, "kd_host": 10.0}


def correction() -> MotorCorrection:
    speed = ((1 + 1j, 2 + 0j),) * 2
    return MotorCorrection(
        motor=MOTOR,
        cycles_per_turn=196.1,
        delay_s=0.0055,
        speeds_deg=(25.0, 50.0),
        loads_nm=(0.0, 20.0),
        push=((speed, speed), (speed, speed)),
        gains={"kd": 5.0, "kd_host": 10.0},
    )


class BringUpTest(unittest.IsolatedAsyncioTestCase):
    async def send(
        self,
        corrections,
        firmware=MOTOR.firmware,
        zero=MOTOR.encoder_zero,
        calibration=MOTOR.encoder_calibration,
    ):
        driver = MagicMock(spec=MyActuatorMotor)
        driver.get_firmware_version = AsyncMock(return_value=firmware)
        driver.get_encoder_zero = AsyncMock(
            return_value=zero, side_effect=zero if isinstance(zero, Exception) else None
        )
        driver.get_factory_data = AsyncMock(
            return_value=(MOTOR.built, calibration, 1, MOTOR.encoder_counts)
        )
        arm = SimpleNamespace(
            motors={Joint.SHOULDER_1: SimpleNamespace(_driver=driver)},
            _joint_offsets=np.zeros(8),
            _arm_config=ArmConfig(),
        )
        self.gains = arm._arm_config.shoulder_1
        if corrections is not None:
            self.gains.kd, self.gains.kd_host = 5.0, 10.0
        robot = SimpleNamespace(
            motor_corrections=corrections,
            _arms=lambda: [(1, arm)],
            _link=SimpleNamespace(correct=AsyncMock()),
            _drop_correction_gains=rt_robot.Axol._drop_correction_gains,
        )
        robot._known_corrections = lambda *a: rt_robot.Axol._known_corrections(
            robot,  # type: ignore[arg-type]
            *a,
        )
        await rt_robot.Axol._send_motor_corrections(robot)  # type: ignore[arg-type]
        return robot

    async def test_the_measured_motor_gets_it(self) -> None:
        robot = await self.send({KEY: correction()})
        (text,) = robot._link.correct.await_args.args
        self.assertTrue(text.startswith("motor 1 1\npush 196.1 0.0055\n"), text)
        self.assertEqual(robot.corrected_motors, {KEY})
        self.assertEqual((self.gains.kd, self.gains.kd_host), (5.0, 10.0))

    async def test_a_joint_zeroed_again_gets_it_at_the_same_place(self) -> None:
        # The core works in motor angles. At one place of the shaft the motor
        # reads (raw - zero), so the push there must not depend on the zero.
        def push_at(text: str, raw: int, zero: int) -> complex:
            q = 2 * np.pi * (raw - zero) / MOTOR.encoder_counts
            row = next(r for r in text.splitlines() if r.startswith("up 1 25.0 0.0"))
            c = complex(*map(float, row.split()[4:]))
            return (c * np.exp(1j * 196.1 * q)).real

        (before,) = (await self.send({KEY: correction()}))._link.correct.await_args.args
        for counts in (-9000, 700, 1337, 9000, MOTOR.encoder_counts + 700):
            zero = MOTOR.encoder_zero + counts
            robot = await self.send_known({}, zero=zero)
            self.assertEqual(robot.corrected_motors, {KEY})
            (after,) = robot._link.correct.await_args.args
            self.assertNotEqual(after, before)
            # A whole turn more is the same place on the shaft.
            same_turn = zero if abs(counts) < 1e5 else zero - MOTOR.encoder_counts
            for raw in (0, 500, 1000, 40000):
                self.assertAlmostEqual(
                    push_at(after, raw, same_turn),
                    push_at(before, raw, MOTOR.encoder_zero),
                    places=3,
                )

    async def test_nothing_is_sent_to_a_robot_without_one(self) -> None:
        robot = await self.send({})
        robot._link.correct.assert_not_awaited()

    async def test_another_motor_runs_without_and_says_so(self) -> None:
        for changed in (
            {"firmware": 1},
            {"calibration": 5},
            {"zero": MOTOR.encoder_zero + MOTOR.encoder_counts // 8},
            {"zero": MotorError("silent")},
        ):
            with self.subTest(changed), self.assertLogs(rt_robot._logger) as logs:
                robot = await self.send({KEY: correction()}, **changed)
                robot._link.correct.assert_not_awaited()
                self.assertEqual(robot.corrected_motors, set())
                self.assertIn("shoulder_1", logs.output[0])
                # Back on the damping of a joint without a correction.
                plain = ArmConfig().shoulder_1
                self.assertEqual(self.gains.kd, plain.kd)
                self.assertEqual(self.gains.kd_host, plain.kd_host)

    async def send_known(self, entry, gains=None, hub="new hub", by_hub=None, **motor):
        """Bring-up on a robot whose calibration file, if any, is ``entry``."""
        shipped = {(*KEY, MOTOR): replace(correction(), gains=gains or GAINS)}
        plain = SimpleNamespace(right=ArmConfig())
        with (
            patch.object(rt_robot, "hub_serial", lambda: hub),
            patch.object(rt_robot, "load_motor_corrections", lambda _: by_hub or {}),
            patch.object(rt_robot, "joint_calibration", lambda *_: entry),
            patch.object(rt_robot, "AxolConfig", lambda: plain),
            patch.object(known_corrections, "_shipped", lambda: shipped),
        ):
            return await self.send(None, **motor)

    async def test_a_shipped_correction_finds_its_motor_on_any_hub(self) -> None:
        for hub in ("new hub", None):
            robot = await self.send_known({}, hub=hub)
            self.assertEqual(robot.corrected_motors, {KEY})
            robot._link.correct.assert_awaited_once()
            self.assertEqual((self.gains.kd, self.gains.kd_host), (5.0, 10.0))

    async def test_a_shipped_correction_leaves_other_motors_alone(self) -> None:
        plain = ArmConfig().shoulder_1
        silent, broken = MotorError("silent"), RuntimeError("anything")
        for motor in (
            {"firmware": 1},
            {"calibration": 5},
            {"zero": silent},
            {"zero": broken},
        ):
            with self.subTest(motor), self.assertNoLogs(rt_robot._logger, "INFO"):
                robot = await self.send_known({}, **motor)
                robot._link.correct.assert_not_awaited()
                self.assertEqual(self.gains, plain)

    async def test_the_hub_comes_first_and_then_the_motor(self) -> None:
        def pushing(c: complex, motor=MOTOR):
            row = ((c, c),) * 2
            return replace(correction(), motor=motor, push=((row, row),) * 2)

        for of, sent in ((MOTOR, "7.0"), (replace(MOTOR, built=1), "1.0")):
            own = pushing(7 + 0j, of)
            entry = {"motor_correction": own.to_json()}
            robot = await self.send_known(entry, by_hub={KEY: own})
            (text,) = robot._link.correct.await_args.args
            self.assertIn(f"up 1 25.0 0.0 {sent}", text)
            self.assertEqual(robot.corrected_motors, {KEY})
        self.assertEqual(self.gains.kd, 5.0)  # the config sets the hub's own
        # Neither knows the motor: it runs without, and the operator is told.
        with self.assertLogs(rt_robot._logger, "WARNING"):
            robot = await self.send_known(entry, by_hub={KEY: own}, calibration=5)
        robot._link.correct.assert_not_awaited()

    async def test_what_was_measured_on_the_robot_wins(self) -> None:
        # Measured, and it needs none.
        robot = await self.send_known({"motor_correction": None})
        robot._link.correct.assert_not_awaited()
        # Its friction was calibrated since: other gains, so not this one.
        with self.assertLogs(rt_robot._logger, "WARNING"):
            robot = await self.send_known({"stribeck_dfs": 0.7})
        robot._link.correct.assert_not_awaited()

    def test_the_shipped_file_is_valid(self) -> None:
        with self.assertNoLogs(known_corrections._logger):
            known_corrections._shipped.cache_clear()
            shipped = known_corrections._shipped()
        for side, joint, _motor in shipped:
            self.assertIn(side, ("left", "right"))
            self.assertIn(joint, ("shoulder_1", "shoulder_2"))


class FactoryStepTest(unittest.TestCase):
    def run_step(self, outcomes, saved):
        document = {"version": 1, "hub_serial": "hub", "left": {}, "right": {}}
        calls = []

        def tune(joint, is_left, channel, *, hub):
            calls.append((joint, is_left, channel, hub))
            outcome = outcomes.get((is_left, joint), Outcome(Result.HEALTHY))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with (
            patch.object(factory, "tune_joint", tune),
            patch.object(factory, "load_calibration", lambda **_: saved),
            patch("builtins.print"),
        ):
            failed = factory._correct_motors(
                document, [("left", "canl"), ("right", "canr")]
            )
        return document, failed, calls

    def test_every_shoulder_is_checked_and_a_correction_is_uploaded(self) -> None:
        doc = correction().to_json()
        saved = {"left": {}, "right": {"shoulder_1": {"motor_correction": doc}}}
        fixed = Outcome(Result.CORRECTED, "50% less vibration", correction())
        document, failed, calls = self.run_step(
            {(False, Joint.SHOULDER_1): fixed}, saved
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(failed, [])
        self.assertEqual(document["right"], {"shoulder_1": {"motor_correction": doc}})
        self.assertEqual(document["left"], {})

    def test_a_failure_is_named_and_a_stop_ends_the_step(self) -> None:
        saved = {"left": {}, "right": {}}
        bad = Outcome(Result.FAILED, "no")
        _, failed, calls = self.run_step({(True, Joint.SHOULDER_2): bad}, saved)
        self.assertEqual((failed, len(calls)), (["left shoulder_2"], 4))
        lost = MotorError("no reply")
        _, failed, calls = self.run_step({(True, Joint.SHOULDER_2): lost}, saved)
        self.assertEqual((failed, len(calls)), (["left shoulder_2"], 4))
        stopped = Outcome(Result.FAILED, "stopped", interrupted=True)
        _, _, calls = self.run_step({(True, Joint.SHOULDER_1): stopped}, saved)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
