"""Passive observer: MyActuator temperature from the realtime core's 0x9C reads.

MIT feedback carries no temperature, so the realtime core sends one 0x9C
status read per MyActuator joint about once a second. The observer takes the
temperature from each reply. While MIT feedback is flowing it keeps the
motion stream's torque and speed and ignores the reply's.
"""

from __future__ import annotations

import struct
import unittest

from almond_axol.motor.observer import JointObservation, _MyActuatorDecoder


def _status2(temp_c: int, current_a: float, speed_dps: int) -> bytes:
    return struct.pack("<BbhhH", 0x9C, temp_c, round(current_a * 100), speed_dps, 0)


def _mit_feedback() -> bytes:
    # Mid-scale position, velocity and torque: all decode to zero.
    return bytes([0x01, 0x80, 0x00, 0x80, 0x08, 0x00, 0x00, 0x00])


class StatusReplyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.obs = JointObservation()
        self.decoder = _MyActuatorDecoder(self.obs, kt=1.0)

    def test_reply_during_mit_control_updates_only_temperature(self) -> None:
        self.decoder.on_motion_feedback(_mit_feedback(), 100.0)
        torque, velocity, fast_ts = self.obs.torque, self.obs.velocity, self.obs.fast_ts
        self.decoder.on_standard_reply(_status2(41, 3.0, 90), 100.02)
        self.assertEqual(self.obs.temperature, 41.0)
        self.assertEqual(self.obs.slow_ts, 100.02)
        self.assertEqual(self.obs.torque, torque)
        self.assertEqual(self.obs.velocity, velocity)
        self.assertEqual(self.obs.fast_ts, fast_ts)

    def test_reply_without_mit_feedback_updates_everything(self) -> None:
        self.decoder.on_standard_reply(_status2(35, 2.0, 0), 50.0)
        self.assertEqual(self.obs.temperature, 35.0)
        self.assertAlmostEqual(self.obs.torque, 2.0)
        self.assertEqual(self.obs.fast_ts, 50.0)
        self.assertEqual(self.obs.slow_ts, 50.0)

    def test_stale_mit_feedback_no_longer_masks_the_reply(self) -> None:
        self.decoder.on_motion_feedback(_mit_feedback(), 10.0)
        self.decoder.on_standard_reply(_status2(30, 1.5, 0), 20.0)
        self.assertAlmostEqual(self.obs.torque, 1.5)


if __name__ == "__main__":
    unittest.main()
