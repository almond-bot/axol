"""The arm cycle's push check: which motors fail it and what it tells people."""

from __future__ import annotations

import math
import unittest

import numpy as np

from almond_axol.constants import Joint
from almond_axol.diagnostics.rom.push_check import (
    PushReading,
    PushSampler,
    UnevenPush,
    print_push_readings,
)
from almond_axol.tuning.motor_push import CYCLES_PER_TURN


def sweep(ripple: float, rate: float = 240.0) -> tuple[np.ndarray, np.ndarray]:
    """Two moves at the arm cycle's 0.6 rad/s with speed ripple (rad/s RMS)."""
    t = np.arange(0, 8, 1 / rate)
    q = 0.6 * np.where(t < 4, t, 8 - t)
    amplitude = ripple * math.sqrt(2) / (CYCLES_PER_TURN * 0.6)
    return t, q + amplitude * np.sin(CYCLES_PER_TURN * q)


class PushSamplerTest(unittest.TestCase):
    def readings(self, sides=("left", "right"), corrected=(), absent=None, **ripple):
        sampler = PushSampler(sides, corrected)
        t, flat = sweep(0.0)
        rows = np.zeros((len(t), 16), dtype=np.float32)
        for column in (0, 1, 8, 9):
            rows[:, column] = flat
        for name, value in ripple.items():
            side, joint = name.split("_", 1)
            column = list(Joint).index(Joint(joint)) + (8 if side == "right" else 0)
            rows[:, column] = sweep(value)[1]
        if absent == "left":
            rows[:, :8] = np.nan
        for now, row in zip(t, rows):
            sampler(now, row, row, row, (0, 0, 0, 0))
        return {r.name: r for r in sampler.readings()}

    def test_only_the_uneven_motor_fails(self) -> None:
        got = self.readings(right_shoulder_1=0.3, left_shoulder_2=0.06)
        self.assertEqual(len(got), 4)
        self.assertFalse(got["right shoulder_1"].ok)
        self.assertGreater(got["right shoulder_1"].level, 0.25)
        for name in ("left shoulder_1", "left shoulder_2", "right shoulder_2"):
            self.assertTrue(got[name].ok, got[name])

    def test_one_arm_robot(self) -> None:
        got = self.readings(sides=("right",), absent="left", right_shoulder_1=0.3)
        self.assertEqual(set(got), {"right shoulder_1", "right shoulder_2"})
        self.assertFalse(got["right shoulder_1"].ok)

    def test_a_joint_that_did_not_sweep_is_left_out(self) -> None:
        sampler = PushSampler(("left",))
        for now in np.arange(0, 5, 1 / 240):
            sampler(now, np.zeros(16))
        self.assertEqual(sampler.readings(), [])
        self.assertEqual(PushSampler(("left",)).readings(), [])
        print_push_readings([])


class AdviceTest(unittest.TestCase):
    def test_names_the_motor_and_the_command(self) -> None:
        bad = PushReading("right", Joint.SHOULDER_1, 0.3)
        failed = UnevenPush([bad, PushReading("left", Joint.SHOULDER_1, 0.05)])
        self.assertEqual(str(failed), "Right shoulder_1 pushes unevenly.")
        self.assertIn("`axol tune.motor --r --joint shoulder_1`", failed.advice())
        self.assertNotIn("Contact", failed.advice())

    def test_a_corrected_motor_is_not_sent_round_again(self) -> None:
        bad = PushReading("right", Joint.SHOULDER_1, 0.3, corrected=True)
        self.assertIn("Contact Almond", UnevenPush([bad]).advice())
        self.assertNotIn("axol tune.motor", UnevenPush([bad]).advice())


if __name__ == "__main__":
    unittest.main()
