from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from almond_axol.robot import battery_packs
from almond_axol.robot.battery_packs import (
    LOAD_PATTERN_S,
    LoadPulser,
    LoadResponse,
    PackPairing,
    ZERO_BAND_DRAW_A,
    PairedPack,
    RuntimeEstimator,
    combine,
    load_windows,
    pack_draw,
    run_load_test,
    score_load_response,
    suggest_by_signal,
)
from almond_axol.robot.litime import (
    MANUFACTURER_ID,
    SERVICE_UUID,
    STATUS_REQUEST,
    FrameAssembler,
    checksum,
    decode_status,
    is_pack_name,
    normalize_address,
    parse_advertisement,
    request,
    unit_code,
)

# Read from L-24050BNNA70-C01957 while it powered a robot (2.33 A discharge).
FRAME_DISCHARGING = bytes.fromhex(
    "000065019355aa005367000086670000f10cf10cf10cf10cf10cf00cf10cf00c"
    "00000000000000000000000000000000e3f6ffff1e001d001f0000000000e00f"
    "82140000000001000000000000000000000000000000000002004d0069000000"
    "020000006f00000065"
)
# Read from L-24050BNNA70-C01989 on a shelf.
FRAME_IDLE = bytes.fromhex(
    "000065019355aa00bc660000b0660000d60cd60cd60cd60cd60cd60cd60cd60c"
    "000000000000000000000000000000000000000014001400150000000000c10a"
    "1e14000000000100000000000000000000000000000000000000350067000000"
    "000000001f00000036"
)
# aiobmsble's Redodo test frame (an 8S pack discharging at 1.435 A).
FRAME_AIOBMSBLE = bytes.fromhex(
    "000065019355aa0046660000bc670000f50cf70cfc0cfb0cf80cf20cfa0cf50c"
    "0000000000000000000000000000000065faffff17001600feff00000000e91a"
    "0429000000000000000000000000000000000000000000000000410064000000"
    "030000005f010000a2"
)


class RequestTest(unittest.TestCase):
    def test_status_request_bytes(self) -> None:
        self.assertEqual(
            STATUS_REQUEST, bytes.fromhex("00000401135 5aa17".replace(" ", ""))
        )

    def test_checksum_is_low_byte_of_sum(self) -> None:
        self.assertEqual(checksum(FRAME_DISCHARGING[:-1]), FRAME_DISCHARGING[-1])
        self.assertEqual(checksum(bytes([0xFF, 0x02])), 0x01)

    def test_refuses_anything_but_read_only_queries(self) -> None:
        for op in (0x0A, 0x0B, 0x0C, 0x0D, 0x60, 0x01, 0x02):
            with self.assertRaises(ValueError):
                request(op)
        self.assertEqual(request(0x16)[-1], (0x16 + 4) & 0xFF)


class DecodeTest(unittest.TestCase):
    def test_discharging_pack(self) -> None:
        s = decode_status(FRAME_DISCHARGING)
        self.assertAlmostEqual(s.terminal_voltage, 26.451)
        self.assertAlmostEqual(s.voltage, 26.502)
        self.assertAlmostEqual(s.current, -2.333)
        self.assertEqual(len(s.cell_voltages), 8)
        self.assertAlmostEqual(sum(s.cell_voltages), s.voltage, places=3)
        self.assertEqual((s.cell_temperature, s.bms_temperature), (30, 29))
        self.assertAlmostEqual(s.remaining_ah, 40.64)
        self.assertAlmostEqual(s.full_capacity_ah, 52.50)
        self.assertEqual((s.soc, s.soh, s.cycles), (77, 105, 2))
        self.assertEqual(s.discharged_ah_total, 111)
        self.assertEqual(s.state, "discharging")
        self.assertFalse(s.charging)
        self.assertEqual(s.protections, ())
        self.assertFalse(s.discharge_off)
        self.assertAlmostEqual(s.cell_spread, 0.001)
        self.assertLess(s.power, 0)

    def test_idle_pack(self) -> None:
        s = decode_status(FRAME_IDLE)
        self.assertEqual(s.current, 0.0)
        self.assertEqual(s.state, "idle")
        self.assertEqual(s.soc, 53)
        self.assertAlmostEqual(s.remaining_ah, 27.53)
        self.assertAlmostEqual(s.full_capacity_ah, 51.50)

    def test_published_reference_frame(self) -> None:
        s = decode_status(FRAME_AIOBMSBLE)
        self.assertAlmostEqual(s.voltage, 26.556)
        self.assertAlmostEqual(s.current, -1.435)
        self.assertEqual(
            (s.cell_temperature, s.bms_temperature, s.extra_temperature), (23, 22, -2)
        )
        self.assertAlmostEqual(s.remaining_ah, 68.89)
        self.assertAlmostEqual(s.full_capacity_ah, 105.0)
        self.assertEqual((s.soc, s.soh, s.cycles), (65, 100, 3))

    def test_protection_bits(self) -> None:
        frame = bytearray(FRAME_IDLE)
        frame[76:80] = (0x4000 | 0x0004).to_bytes(4, "little")
        frame[-1] = checksum(frame[:-1])
        s = decode_status(bytes(frame))
        self.assertEqual(set(s.protections), {"short_circuit", "overcharge"})

    def test_rejects_bad_frames(self) -> None:
        with self.assertRaises(ValueError):
            decode_status(FRAME_IDLE[:-1])
        corrupt = bytearray(FRAME_IDLE)
        corrupt[20] ^= 0x01
        with self.assertRaises(ValueError):
            decode_status(bytes(corrupt))


class AssemblerTest(unittest.TestCase):
    def test_reassembles_mtu_chunks_with_leading_noise(self) -> None:
        asm = FrameAssembler()
        data = b"\x01\x02" + FRAME_IDLE + FRAME_DISCHARGING
        frames: list[bytes] = []
        for i in range(0, len(data), 20):
            frames += asm.feed(data[i : i + 20])
        self.assertEqual(frames, [FRAME_IDLE, FRAME_DISCHARGING])

    def test_drops_corrupt_frame_and_resyncs(self) -> None:
        asm = FrameAssembler()
        bad = bytearray(FRAME_IDLE)
        bad[30] ^= 0xFF
        self.assertEqual(asm.feed(bytes(bad) + FRAME_DISCHARGING), [FRAME_DISCHARGING])


class AdvertTest(unittest.TestCase):
    def test_names(self) -> None:
        self.assertTrue(is_pack_name("L-24050BNNA70-C01952"))
        self.assertTrue(is_pack_name("LT-24100B-A00473"))
        self.assertFalse(is_pack_name("L-12V100AH-0001"))  # Lithtech, other BMS
        self.assertFalse(is_pack_name("Quest 3"))
        self.assertFalse(is_pack_name(None))
        self.assertEqual(unit_code("L-24050BNNA70-C01952"), "C01952")

    def test_address_from_manufacturer_data(self) -> None:
        pack = parse_advertisement(
            "1E5A7C2B-0000-4000-8000-000000000000",  # macOS hides the MAC
            None,
            {MANUFACTURER_ID: bytes.fromhex("c84780545b3b")},
            [SERVICE_UUID],
            -70,
        )
        assert pack is not None
        self.assertEqual(pack.address, "C8:47:80:54:5B:3B")
        self.assertIsNone(pack.name)

    def test_ignores_other_devices(self) -> None:
        self.assertIsNone(
            parse_advertisement("AA:BB:CC:DD:EE:FF", "Quest 3", {76: b"\x01"})
        )
        # Company ID without the FFE0 service or a pack name: not a pack.
        self.assertIsNone(
            parse_advertisement(
                "AA:BB:CC:DD:EE:FF", None, {MANUFACTURER_ID: b"\x00" * 6}
            )
        )

    def test_normalize_address(self) -> None:
        self.assertEqual(normalize_address("c8-47-80-54-5b-3b"), "C8:47:80:54:5B:3B")
        with self.assertRaises(ValueError):
            normalize_address("C8:47")


def _simulate(windows, start, end, *, idle_a, step_a, noise=(), dt=0.5):
    """(t, current) readings for a pack drawing ``idle_a`` plus ``step_a`` when on."""
    out = []
    t = start
    k = 0
    while t <= end:
        on = any(a <= t < b for a, b in windows)
        jitter = noise[k % len(noise)] if noise else 0.0
        current = -(idle_a + (step_a if on else 0.0)) + jitter
        out.append((t, round(current / 0.0444) * 0.0444))  # BMS reading step
        t += dt
        k += 1
    return out


class LoadResponseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.start = 100.0
        self.windows = load_windows(self.start)
        self.end = self.start + sum(LOAD_PATTERN_S)

    def test_windows_follow_pattern(self) -> None:
        self.assertEqual(self.windows[0], (105.0, 110.0))
        self.assertEqual(len(self.windows), len(LOAD_PATTERN_S) // 2)

    def test_pack_powering_this_robot_matches(self) -> None:
        samples = _simulate(
            self.windows,
            self.start,
            self.end,
            idle_a=2.3,
            step_a=0.4,
            noise=(0, 0.04, -0.04),
        )
        r = score_load_response("A", samples, self.windows, self.end, start=self.start)
        self.assertTrue(r.matched, r)
        self.assertAlmostEqual(r.step, 0.4, delta=0.06)

    def test_shelf_pack_and_other_robot_do_not_match(self) -> None:
        shelf = _simulate(self.windows, self.start, self.end, idle_a=0.0, step_a=0.0)
        r = score_load_response("S", shelf, self.windows, self.end, start=self.start)
        self.assertFalse(r.matched)
        # Another robot whose load changes on its own schedule.
        other_windows = [(103.0, 108.0), (118.0, 121.0), (130.0, 134.0)]
        other = _simulate(other_windows, self.start, self.end, idle_a=2.3, step_a=0.8)
        r = score_load_response("O", other, self.windows, self.end, start=self.start)
        self.assertFalse(r.matched, r)

    def test_too_few_readings_never_match(self) -> None:
        r = score_load_response(
            "A", [(101.0, -2.0)], self.windows, self.end, start=self.start
        )
        self.assertFalse(r.matched)
        self.assertEqual(r.samples, 0)


class _FakePulser:
    def __init__(self) -> None:
        self.on = False

    def open(self) -> None:
        pass

    def start(self) -> None:
        self.on = True

    def stop(self) -> None:
        self.on = False

    def close(self) -> None:
        self.on = False


class _FakeClient:
    def __init__(self, name, pulser, step, idle=2.0):
        self.name = name
        self.connected = True
        self._pulser = pulser
        self._step = step
        self._idle = idle

    async def read_status(self):
        frame = bytearray(FRAME_IDLE)
        amps = -(self._idle + (self._step if self._pulser.on else 0.0))
        frame[48:52] = int(amps * 1000).to_bytes(4, "little", signed=True)
        frame[-1] = checksum(frame[:-1])
        return decode_status(bytes(frame))


class RunLoadTestTest(unittest.TestCase):
    def test_finds_the_packs_that_follow(self) -> None:
        pulser = _FakePulser()
        clients = {
            "OURS-1": _FakeClient("L-1", pulser, 0.4),
            "OURS-2": _FakeClient("L-2", pulser, 0.35),
            "SHELF": _FakeClient("L-3", pulser, 0.0, idle=0.0),
        }
        pattern = (0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3)
        result = asyncio.run(
            run_load_test(
                clients, pattern=pattern, pulser=pulser, poll_interval=0.01, settle=0.05
            )
        )
        self.assertEqual(result.unreachable, {})
        self.assertEqual({r.address for r in result.matched}, {"OURS-1", "OURS-2"})
        self.assertFalse(pulser.on)


def _flat(address: str, mean: float = 0.0, matched: bool = False) -> LoadResponse:
    return LoadResponse(address, 0.0, 0.0, 0.0, 40, matched, mean)


class SuggestBySignalTest(unittest.TestCase):
    def test_two_close_packs_stand_clear(self) -> None:
        responses = [_flat("A"), _flat("B"), _flat("C")]
        rssi = {"A": -31, "B": -29, "C": -89}
        self.assertEqual(suggest_by_signal(responses, rssi), ["B", "A"])

    def test_one_close_pack(self) -> None:
        responses = [_flat("A"), _flat("B"), _flat("C")]
        rssi = {"A": -30, "B": -72, "C": -89}
        self.assertEqual(suggest_by_signal(responses, rssi), ["A"])

    def test_nothing_when_a_pack_followed_the_load(self) -> None:
        responses = [_flat("A", -1.0, matched=True), _flat("B")]
        self.assertEqual(suggest_by_signal(responses, {"A": -30, "B": -30}), [])

    def test_nothing_without_a_clear_gap(self) -> None:
        # A neighbouring robot's pack close by: ambiguous.
        responses = [_flat("A"), _flat("B"), _flat("C")]
        rssi = {"A": -30, "B": -32, "C": -45}
        self.assertEqual(suggest_by_signal(responses, rssi), [])

    def test_unreachable_packs_count_against(self) -> None:
        # D could not be read, but its strong signal still makes it ambiguous.
        responses = [_flat("A"), _flat("B")]
        rssi = {"A": -30, "B": -31, "D": -35}
        self.assertEqual(suggest_by_signal(responses, rssi), [])

    def test_nothing_when_the_strongest_is_far(self) -> None:
        responses = [_flat("A"), _flat("B")]
        self.assertEqual(suggest_by_signal(responses, {"A": -65, "B": -90}), [])

    def test_nothing_when_the_closest_pack_shows_current(self) -> None:
        responses = [_flat("A", -1.4), _flat("B")]
        self.assertEqual(suggest_by_signal(responses, {"A": -30, "B": -90}), [])

    def test_nothing_with_a_paired_pack_of_unknown_signal(self) -> None:
        responses = [_flat("A"), _flat("B")]
        self.assertEqual(suggest_by_signal(responses, {"A": -30, "B": None}), [])

    def test_nothing_when_a_paired_pack_drops_out_of_the_test(self) -> None:
        # P is paired (no advert, so no signal) and could not be read: it is
        # in rssi but not in the responses. A must not be suggested over it.
        responses = [_flat("A")]
        rssi = {"A": -30, "P": None}
        self.assertEqual(suggest_by_signal(responses, rssi), [])


class LoadPulserTest(unittest.TestCase):
    def test_workers_pause_resume_and_die(self) -> None:
        pulser = LoadPulser(processes=2, gpu=False)
        try:
            pulser.open()
            self.assertEqual(len(pulser._procs), 2)
            pulser.start()
            self.assertTrue(pulser.on)
            pulser.stop()
            self.assertFalse(pulser.on)
        finally:
            procs = list(pulser._procs)
            pulser.close()
        for proc in procs:
            self.assertIsNotNone(proc.poll())

    def test_gpu_worker_joins_the_load(self) -> None:
        # A stand-in for the CUDA worker: reports ready, then spins.
        source = "import sys\nsys.stdout.write('ready\\n')\nsys.stdout.flush()\nwhile True:\n pass\n"
        with mock.patch.object(battery_packs, "_GPU_SPIN_SOURCE", source):
            pulser = LoadPulser(processes=1)
            try:
                pulser.open()
                self.assertTrue(pulser.gpu_active)
                self.assertEqual(len(pulser._procs), 2)
                pulser.start()
                pulser.stop()
            finally:
                procs = list(pulser._procs)
                pulser.close()
        self.assertFalse(pulser.gpu_active)
        for proc in procs:
            self.assertIsNotNone(proc.poll())

    def test_no_gpu_falls_back_to_cpu(self) -> None:
        # What the CUDA worker does on a host without libcuda or a GPU.
        with mock.patch.object(
            battery_packs, "_GPU_SPIN_SOURCE", "import sys\nsys.exit(0)\n"
        ):
            pulser = LoadPulser(processes=1)
            try:
                pulser.open()
                self.assertFalse(pulser.gpu_active)
                self.assertEqual(len(pulser._procs), 1)
            finally:
                pulser.close()


class CombineTest(unittest.TestCase):
    def test_parallel_packs_sum(self) -> None:
        a = decode_status(FRAME_DISCHARGING)
        b = decode_status(FRAME_IDLE)
        c = combine([a, b])
        assert c is not None
        self.assertAlmostEqual(c["remainingAh"], 40.64 + 27.53, places=2)
        self.assertAlmostEqual(
            c["soc"], 100 * (40.64 + 27.53) / (52.5 + 51.5), places=1
        )
        self.assertAlmostEqual(c["current"], -2.333)
        self.assertIsNone(combine([]))


class RuntimeEstimatorTest(unittest.TestCase):
    def test_needs_a_span_then_averages_the_draw(self) -> None:
        drawing = decode_status(FRAME_DISCHARGING)  # -2.333 A
        est = RuntimeEstimator(window_s=600, min_span_s=30)
        est.add([drawing], 0.0)
        est.add([drawing], 10.0)
        self.assertIsNone(est.hours_left(50.0))
        est.add([drawing], 40.0)
        self.assertAlmostEqual(est.average_draw or 0, 2.333, places=3)
        self.assertAlmostEqual(est.hours_left(46.66) or 0, 20.0, places=1)

    def test_zero_band_counts_as_some_draw(self) -> None:
        idle = replace(decode_status(FRAME_DISCHARGING), current=0.0, state="idle")
        self.assertEqual(pack_draw(idle), ZERO_BAND_DRAW_A)
        est = RuntimeEstimator(window_s=600, min_span_s=30)
        for t in range(0, 61, 2):
            est.add([idle, idle], float(t))
        self.assertAlmostEqual(est.average_draw or 0, 2 * ZERO_BAND_DRAW_A)
        self.assertAlmostEqual(est.hours_left(100.0) or 0, 100.0)

    def test_old_samples_drop_and_charging_clears(self) -> None:
        drawing = decode_status(FRAME_DISCHARGING)
        busy = replace(drawing, current=-10.0)
        est = RuntimeEstimator(window_s=60, min_span_s=30)
        for t in range(0, 60, 2):
            est.add([busy], float(t))
        for t in range(60, 181, 2):
            est.add([drawing], float(t))
        # Only the last minute of light draw is left in the window.
        self.assertAlmostEqual(est.average_draw or 0, 2.333, places=3)
        est.add([replace(drawing, current=5.0, state="charging")], 182.0)
        self.assertIsNone(est.average_draw)
        self.assertEqual(est.span_s, 0.0)


class PairingTest(unittest.TestCase):
    def test_round_trip_and_bad_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "battery_packs.json"
            PackPairing([PairedPack("c8:47:80:54:5b:3b", "L-24050BNNA70-C01952")]).save(
                path
            )
            loaded = PackPairing.load(path)
            self.assertEqual(loaded.addresses, ["C8:47:80:54:5B:3B"])
            self.assertEqual(loaded.packs[0].name, "L-24050BNNA70-C01952")
            path.write_text(json.dumps({"packs": [{"address": "nope"}, {}]}))
            self.assertEqual(PackPairing.load(path).packs, [])
            self.assertEqual(PackPairing.load(Path(tmp) / "missing.json").packs, [])


if __name__ == "__main__":
    unittest.main()
