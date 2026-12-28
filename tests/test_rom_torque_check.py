"""The arm cycle's torque check: reading the slope, and what it may write."""

from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.constants import ARM_JOINTS, Joint
from almond_axol.diagnostics.rom import torque_check as tc
from almond_axol.motor import MotorError

S1, S2, EL = Joint.SHOULDER_1, Joint.SHOULDER_2, Joint.ELBOW
_PEAK_NM = {S1: 21.0, S2: 21.0, EL: 5.5}


def _gravity(q: np.ndarray) -> np.ndarray:
    g = np.zeros(len(ARM_JOINTS))
    for joint, peak in _PEAK_NM.items():
        i = ARM_JOINTS.index(joint)
        g[i] = peak * np.sin(q[i])
    return g


def _cycle(scale: dict[Joint, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep each joint out and back at 0.6 rad/s; reported torque is scaled."""
    dt = 0.05
    out = np.arange(0.0, 1.5, 0.6 * dt)
    path = np.concatenate((out, out[::-1]))
    q = np.zeros((3 * len(path), len(ARM_JOINTS)))
    for n, joint in enumerate((S1, S2, EL)):
        q[n * len(path) : (n + 1) * len(path), ARM_JOINTS.index(joint)] = path
    speed = np.gradient(q, dt, axis=0)
    rng = np.random.default_rng(0)
    torque = np.array([_gravity(pose) for pose in q]) + 0.8 * np.sign(speed)
    torque += rng.normal(0.0, 0.2, torque.shape)
    for joint, factor in scale.items():
        torque[:, ARM_JOINTS.index(joint)] *= factor
    return np.arange(len(q)) * dt, q, torque


def _readings(**ratios: float) -> list[tc.TorqueReading]:
    return [tc.TorqueReading("left", Joint(j), r) for j, r in ratios.items()]


class JointReadingsTest(unittest.TestCase):
    def test_each_joint_reads_its_own_scale(self) -> None:
        got = {
            r.joint: r
            for r in tc.joint_readings("left", *_cycle({S1: 0.5, EL: 1.5}), _gravity)
        }
        self.assertAlmostEqual(got[S1].ratio, 0.5, delta=0.05)
        self.assertAlmostEqual(got[S2].ratio, 1.0, delta=0.05)
        self.assertAlmostEqual(got[EL].ratio, 1.5, delta=0.1)
        self.assertEqual([got[j].ok for j in (S1, S2, EL)], [False, True, False])

    def test_a_joint_that_did_not_sweep_is_left_out(self) -> None:
        t, q, torque = _cycle({})
        q[:, ARM_JOINTS.index(S2)] = 0.0
        joints = [r.joint for r in tc.joint_readings("left", t, q, torque, _gravity)]
        self.assertEqual(joints, [S1, EL])

    def test_too_little_gravity_or_a_poor_fit_is_not_judged(self) -> None:
        t, q, torque = _cycle({})
        self.assertEqual(
            tc.joint_readings("left", t, q, torque, lambda p: 0.1 * _gravity(p)), []
        )
        noise = np.random.default_rng(1).normal(0.0, 10.0, torque.shape)
        self.assertEqual(tc.joint_readings("left", t, q, noise, _gravity), [])
        self.assertEqual(
            tc.joint_readings("left", t[:3], q[:3], torque[:3], _gravity), []
        )


class MatchingResistorTest(unittest.TestCase):
    def test_measured_ratios_name_the_resistor(self) -> None:
        for setting, ratio, fitted in (
            (2.0, 0.55, 1.0),  # the RMD-X8-P20-120s of 2026-12-24
            (1.0, 1.85, 2.0),
            (3.0, 0.67, 2.0),
            (2.0, 1.5, 3.0),
        ):
            self.assertEqual(tc.matching_resistor(setting, ratio), fitted)

    def test_a_ratio_between_resistors_names_none(self) -> None:
        self.assertIsNone(tc.matching_resistor(1.0, 0.3))
        self.assertIsNone(tc.matching_resistor(3.0, 1.6))


class RefusalTest(unittest.TestCase):
    def _refused(self, readings: list[tc.TorqueReading], kg: float) -> dict:
        return {
            r.joint: tc.refusal(r, readings, kg) is not None
            for r in readings
            if not r.ok
        }

    def test_a_shoulder_needs_the_elbow_to_read_right(self) -> None:
        both = _readings(shoulder_1=0.55, shoulder_2=0.56, elbow=1.0)
        self.assertEqual(self._refused(both, 2.0), {S1: False, S2: False})
        self.assertEqual(self._refused(_readings(shoulder_1=0.55), 0.0), {S1: True})

    def test_a_wrong_payload_changes_nothing(self) -> None:
        # Empty grippers on a run told 2 kg: every joint reads low.
        off = _readings(shoulder_1=0.6, shoulder_2=0.6, elbow=0.45)
        self.assertEqual(self._refused(off, 2.0), {S1: True, S2: True, EL: True})

    def test_an_elbow_needs_empty_grippers_and_a_good_shoulder(self) -> None:
        off = _readings(shoulder_1=1.0, shoulder_2=1.0, elbow=0.6)
        self.assertEqual(self._refused(off, 0.0), {EL: False})
        self.assertEqual(self._refused(off, 1.0), {EL: True})

    def test_the_other_arm_is_no_evidence(self) -> None:
        readings = _readings(shoulder_1=0.55)
        readings.append(tc.TorqueReading("right", EL, 1.0))
        self.assertEqual(self._refused(readings, 0.0), {S1: True})


class _FakeMotor:
    holding = False
    stored: dict[Joint, float] = {}
    writes: list[tuple[Joint, float]] = []

    def __init__(self, _bus: Any, joint: Joint) -> None:
        self.joint = joint

    async def is_holding(self) -> bool:
        return self.holding

    async def read_config(self, _param: Any) -> float:
        return self.stored[self.joint]

    async def write_config(self, _param: Any, value: float) -> None:
        self.writes.append((self.joint, value))
        self.stored[self.joint] = value


class CorrectMotorsTest(unittest.IsolatedAsyncioTestCase):
    async def _correct(
        self, readings: list[tc.TorqueReading], holding: bool = False
    ) -> tuple[bool, list[tuple[Joint, float]], str]:
        class Fake(_FakeMotor):
            stored = {S1: 2.0, S2: 1.0, EL: 3.0}
            writes: list[tuple[Joint, float]] = []

        Fake.holding = holding
        bus = mock.MagicMock(start=mock.AsyncMock(), close=mock.AsyncMock())
        with (
            mock.patch.object(tc, "CanBus", return_value=bus),
            mock.patch.object(tc, "Motor", Fake),
            mock.patch("builtins.print") as out,
        ):
            ok = await tc.correct_motors(readings, {"left": "can0"}, 0.0)
        bus.close.assert_awaited_once()
        return ok, Fake.writes, " ".join(str(c.args[0]) for c in out.call_args_list)

    async def test_only_the_wrong_motor_is_written(self) -> None:
        ok, writes, out = await self._correct(
            _readings(shoulder_1=0.55, shoulder_2=1.03, elbow=1.0)
        )
        self.assertTrue(ok)
        self.assertEqual(writes, [(S1, 1.0)])
        self.assertIn("left shoulder_1's current sample resistor from 2 to 1", out)

    async def test_an_enabled_motor_is_never_written(self) -> None:
        ok, writes, _ = await self._correct(
            _readings(shoulder_1=0.55, elbow=1.0), holding=True
        )
        self.assertFalse(ok)
        self.assertEqual(writes, [])

    async def test_a_ratio_no_resistor_explains_is_not_written(self) -> None:
        ok, writes, out = await self._correct(_readings(shoulder_2=0.4, elbow=1.0))
        self.assertFalse(ok)
        self.assertEqual(writes, [])
        self.assertIn("Contact Almond", out)

    async def test_a_silent_motor_does_not_hide_the_result(self) -> None:
        with mock.patch.object(
            tc, "_correct_motor", mock.AsyncMock(side_effect=MotorError("no reply"))
        ):
            ok, _, out = await self._correct(_readings(shoulder_1=0.55, elbow=1.0))
        self.assertFalse(ok)
        self.assertIn("Did not change left shoulder_1", out)


if __name__ == "__main__":
    unittest.main()
