"""Joint feedback keeps its CAN receive time however late Python reads it.

The core stamps each `F` packet on CLOCK_MONOTONIC and gives every slot's
age against that stamp. A reader that stalls (the control loop blocked for
180 ms) used to stamp the backlog with its own late read time, so a burst
of readings landed microseconds apart once it resumed.
"""

from __future__ import annotations

import struct
import time
import unittest

from almond_axol.rt.link import RtLink


def _packet(
    *, ages_us: dict[int, int], applied_age_us: int, sent_mono: float | None
) -> bytes:
    payload = b"F" + bytes([0, sum(1 << i for i in ages_us)])
    for i in range(8):
        payload += struct.pack("<3dI", float(i), 0.0, 0.0, ages_us.get(i, 0))
    payload += struct.pack("<BII", 1, 42, applied_age_us)
    if sent_mono is not None:
        payload += struct.pack("<d", sent_mono)
    return payload


class FeedbackStampTest(unittest.TestCase):
    def test_a_packet_read_late_keeps_its_receive_times(self) -> None:
        # Built 200 ms ago; slot 0 was received 1.2 ms before that.
        payload = _packet(
            ages_us={0: 1200, 3: 0},
            applied_age_us=700,
            sent_mono=time.monotonic() - 0.2,
        )
        now = time.time()
        _, slots = RtLink._parse_feedback(payload)
        _, applied_at = RtLink._parse_applied(payload)
        self.assertAlmostEqual(slots[0][3], now - 0.2 - 0.0012, delta=0.005)
        self.assertAlmostEqual(slots[3][3], now - 0.2, delta=0.005)
        self.assertAlmostEqual(applied_at, now - 0.2 - 0.0007, delta=0.005)

    def test_one_packet_time_serves_every_slot(self) -> None:
        payload = _packet(
            ages_us={0: 1000, 1: 3000}, applied_age_us=0, sent_mono=time.monotonic()
        )
        sent = RtLink._packet_time(payload)
        _, slots = RtLink._parse_feedback(payload, sent)
        self.assertAlmostEqual(slots[0][3] - slots[1][3], 0.002, delta=1e-6)

    def test_a_packet_without_the_stamp_counts_as_built_now(self) -> None:
        payload = _packet(ages_us={0: 1000}, applied_age_us=0, sent_mono=None)
        before = time.time()
        _, slots = RtLink._parse_feedback(payload)
        self.assertGreaterEqual(slots[0][3], before - 0.001 - 0.005)
        self.assertLessEqual(slots[0][3], time.time() - 0.001)


if __name__ == "__main__":
    unittest.main()
