from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.robot.battery_packs import (
    LoadResponse,
    LoadTestResult,
    PackPairing,
    RuntimeEstimator,
)
from almond_axol.robot.litime import PackAdvert, decode_status
from almond_axol.serve import battery_link as bl
from tests.test_litime import FRAME_DISCHARGING, FRAME_IDLE

OURS = "C8:47:80:54:54:C3"
SHELF = "C8:47:80:54:5B:8B"


class _FakeClient:
    frames = {OURS: FRAME_DISCHARGING, SHELF: FRAME_IDLE}
    unreachable: set[str] = set()
    connect_delay = 0.0
    # Every client currently connected, across instances.
    open_clients: set[_FakeClient] = set()

    def __init__(self, address: str, name: str | None = None) -> None:
        self.address = address
        self.name = name
        self.connected = False

    @property
    def label(self) -> str:
        return self.name or self.address

    async def connect(self, timeout: float = 0, device=None) -> None:
        if self.connect_delay:
            await asyncio.sleep(self.connect_delay)
        if self.address in self.unreachable:
            raise TimeoutError("battery pack not found")
        self.connected = True
        _FakeClient.open_clients.add(self)

    async def disconnect(self) -> None:
        self.connected = False
        _FakeClient.open_clients.discard(self)

    async def read_status(self):
        return decode_status(self.frames[self.address])


async def _fake_scan(timeout: float = 0):
    return [
        (PackAdvert(OURS, "L-24050BNNA70-C01957", -72), object()),
        (PackAdvert(SHELF, "L-24050BNNA70-C01989", -60), object()),
    ]


async def _fake_load_test(clients, **kwargs):
    progress = kwargs.get("progress")
    if progress:
        progress(1.0)
    return LoadTestResult(
        responses=[
            LoadResponse(OURS, 0.84, 131.0, 1.0, 55, True, -2.7),
            LoadResponse(SHELF, 0.0, 0.0, 0.0, 55, False, 0.0),
        ],
        names={a: c.name for a, c in clients.items()},
        unreachable={},
    )


async def _close_scan(timeout: float = 0):
    # OURS inside this robot's Jelly, SHELF across the room.
    return [
        (PackAdvert(OURS, "L-24050BNNA70-C01957", -30), object()),
        (PackAdvert(SHELF, "L-24050BNNA70-C01989", -89), object()),
    ]


async def _flat_load_test(clients, **kwargs):
    # A robot too small to lift its packs past the BMS's zero band.
    return LoadTestResult(
        responses=[
            LoadResponse(OURS, 0.0, 0.0, 0.0, 55, False, 0.0),
            LoadResponse(SHELF, 0.0, 0.0, 0.0, 55, False, 0.0),
        ],
        names={a: c.name for a, c in clients.items()},
        unreachable={},
    )


def _wait(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


class BatteryLinkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "battery_packs.json"
        self.busy = False
        patches = [
            patch.object(bl, "PackClient", _FakeClient),
            patch.object(bl, "scan_devices", _fake_scan),
            patch.object(bl, "run_load_test", _fake_load_test),
            patch.object(bl, "_POLL_INTERVAL_S", 0.05),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _FakeClient.unreachable = set()
        _FakeClient.connect_delay = 0.0
        _FakeClient.open_clients = set()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _link(self) -> bl.BatteryLink:
        link = bl.BatteryLink(pairing_path=self.path, busy=lambda: self.busy)
        self.addCleanup(link.shutdown)
        return link

    def test_nothing_paired_is_quiet(self) -> None:
        status = self._link().status()
        self.assertFalse(status["paired"])
        self.assertEqual(status["packs"], [])
        self.assertIsNone(status["combined"])
        self.assertEqual(status["find"]["state"], "idle")

    def test_find_then_pair_then_read(self) -> None:
        link = self._link()
        link.start_find()
        _wait(lambda: link.status()["find"]["state"] == "done")
        results = link.status()["find"]["results"]
        self.assertEqual([r["address"] for r in results if r["matched"]], [OURS])
        self.assertEqual(results[0]["unit"], "C01957")

        link.pair([{"address": OURS}])
        saved = json.loads(self.path.read_text())
        self.assertEqual(
            saved["packs"], [{"address": OURS, "name": "L-24050BNNA70-C01957"}]
        )
        _wait(lambda: link.status()["allLive"])
        status = link.status()
        pack = status["packs"][0]
        self.assertTrue(pack["live"])
        self.assertEqual(pack["status"]["soc"], 77)
        self.assertAlmostEqual(status["combined"]["current"], -2.333)

        link.unpair(OURS)
        self.assertFalse(link.status()["paired"])
        self.assertEqual(json.loads(self.path.read_text())["packs"], [])

    def test_run_time_from_the_average_draw(self) -> None:
        with patch.object(
            bl, "RuntimeEstimator", lambda: RuntimeEstimator(min_span_s=0.5)
        ):
            link = self._link()
            link.pair([{"address": OURS}])
            _wait(lambda: (link.status()["combined"] or {}).get("hoursLeft"), 10.0)
        combined = link.status()["combined"]
        self.assertAlmostEqual(combined["averageDraw"], 2.33, places=2)
        self.assertAlmostEqual(
            combined["hoursLeft"], round(combined["remainingAh"] / 2.333, 1), places=1
        )

    def test_find_suggests_the_closest_pack_when_nothing_follows(self) -> None:
        with (
            patch.object(bl, "scan_devices", _close_scan),
            patch.object(bl, "run_load_test", _flat_load_test),
        ):
            link = self._link()
            link.start_find()
            _wait(lambda: link.status()["find"]["state"] == "done")
        results = {r["address"]: r for r in link.status()["find"]["results"]}
        self.assertFalse(any(r["matched"] for r in results.values()))
        self.assertTrue(results[OURS]["suggested"])
        self.assertFalse(results[SHELF]["suggested"])
        self.assertFalse(link.status()["paired"])

    def test_forgetting_a_pack_mid_connect_lets_it_go(self) -> None:
        # The poll loop is still connecting when the pack is forgotten. The
        # pack must not stay connected (it would stop advertising).
        _FakeClient.connect_delay = 0.3
        link = self._link()
        link.pair([{"address": OURS}])
        _wait(lambda: link.status()["packs"][0]["connecting"])
        link.unpair()
        time.sleep(0.6)
        self.assertEqual(_FakeClient.open_clients, set())

    def test_forgetting_connected_packs_releases_them(self) -> None:
        link = self._link()
        link.pair([{"address": OURS}, {"address": SHELF}])
        _wait(lambda: link.status()["allLive"])
        link.unpair()
        time.sleep(0.3)
        self.assertEqual(_FakeClient.open_clients, set())

    def test_deferred_start_runs_no_thread_until_used(self) -> None:
        link = bl.BatteryLink(pairing_path=self.path, start=False)
        self.addCleanup(link.shutdown)
        self.assertIsNone(link._thread)
        self.assertFalse(link.status()["paired"])
        self.assertIsNone(link._thread)
        link.pair([{"address": OURS}])
        self.assertTrue(link._thread.is_alive())
        _wait(lambda: link.status()["allLive"])

    def test_shutdown_stops_the_thread(self) -> None:
        link = bl.BatteryLink(pairing_path=self.path)
        thread = link._thread
        link.shutdown()
        thread.join(5.0)
        self.assertFalse(thread.is_alive())
        with self.assertRaises(RuntimeError):
            link.start()

    def test_shutdown_before_start_is_a_no_op(self) -> None:
        link = bl.BatteryLink(pairing_path=self.path, start=False)
        link.shutdown()
        self.assertIsNone(link._thread)

    def test_pairing_persists_across_restarts(self) -> None:
        self._link().pair([{"address": OURS.lower(), "name": "L-24050BNNA70-C01957"}])
        link = self._link()
        self.assertEqual([p["address"] for p in link.status()["packs"]], [OURS])

    def test_unreachable_pack_reports_error(self) -> None:
        _FakeClient.unreachable = {OURS}
        link = self._link()
        link.pair([{"address": OURS}])
        _wait(lambda: link.status()["packs"][0]["error"] is not None)
        status = link.status()
        self.assertFalse(status["packs"][0]["live"])
        self.assertFalse(status["allLive"])

    def test_one_or_two_packs_only(self) -> None:
        link = self._link()
        link.pair([{"address": OURS}])
        self.assertEqual(len(link.status()["packs"]), 1)
        link.pair([{"address": OURS}, {"address": SHELF}])
        self.assertEqual(len(link.status()["packs"]), 2)
        with self.assertRaises(ValueError):
            link.pair(
                [
                    {"address": OURS},
                    {"address": SHELF},
                    {"address": "C8:47:80:00:00:09"},
                ]
            )
        self.assertEqual(len(link.status()["packs"]), 2)

    def test_find_refused_while_busy(self) -> None:
        link = self._link()
        self.busy = True
        with self.assertRaises(RuntimeError):
            link.start_find()

    def test_scan_lists_connected_paired_pack(self) -> None:
        link = self._link()
        link.pair([{"address": "C8:47:80:00:00:01", "name": "L-24050BNNA70-C09999"}])
        packs = link.scan()["packs"]
        by_address = {p["address"]: p for p in packs}
        self.assertTrue(by_address["C8:47:80:00:00:01"]["paired"])
        self.assertFalse(by_address[SHELF]["paired"])


class AutoPairTest(unittest.TestCase):
    """The link finds and pairs the packs by itself on a Jelly with none paired."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "battery_packs.json"
        self.busy = False
        self.jelly = True
        self.tests_run = 0
        patches = [
            patch.object(bl, "PackClient", _FakeClient),
            patch.object(bl, "scan_devices", _fake_scan),
            patch.object(bl, "run_load_test", self._counting_load_test),
            patch.object(bl, "_POLL_INTERVAL_S", 0.05),
            patch.object(bl, "_AUTO_START_DELAY_S", 0.0),
            patch.object(bl, "_AUTO_JITTER_S", 0.0),
            patch.object(bl, "_AUTO_CHECK_S", 0.05),
            patch.object(bl, "_AUTO_RETRY_S", 0.1),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _FakeClient.unreachable = set()
        _FakeClient.connect_delay = 0.0
        _FakeClient.open_clients = set()

    async def _counting_load_test(self, clients, **kwargs):
        self.tests_run += 1
        return await _fake_load_test(clients, **kwargs)

    def _link(self) -> bl.BatteryLink:
        link = bl.BatteryLink(
            pairing_path=self.path,
            busy=lambda: self.busy,
            jelly_present=lambda: self.jelly,
        )
        self.addCleanup(link.shutdown)
        return link

    def _wait_paired(self, link: bl.BatteryLink) -> None:
        # The pairing file is written after the status shows the packs.
        _wait(lambda: link.status()["paired"] and self.path.exists())

    def test_pairs_the_matched_pack_on_a_jelly(self) -> None:
        link = self._link()
        self._wait_paired(link)
        status = link.status()
        self.assertEqual([p["address"] for p in status["packs"]], [OURS])
        self.assertTrue(status["find"].get("auto"))
        self.assertTrue(status["find"].get("autoPaired"))
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved["packs"][0]["address"], OURS)
        self.assertTrue(saved["auto_find"])
        # One pack paired and every pack reached: a one-pack robot. No rerun.
        time.sleep(0.4)
        self.assertEqual(self.tests_run, 1)

    def test_nothing_without_jelly(self) -> None:
        self.jelly = False
        link = self._link()
        time.sleep(0.4)
        self.assertEqual(self.tests_run, 0)
        self.assertFalse(link.status()["paired"])

    def test_waits_while_an_operation_runs(self) -> None:
        self.busy = True
        link = self._link()
        time.sleep(0.4)
        self.assertEqual(self.tests_run, 0)
        self.busy = False
        self._wait_paired(link)

    def test_never_after_the_operator_forgot_the_packs(self) -> None:
        PackPairing(auto_find=False).save(self.path)
        link = self._link()
        time.sleep(0.4)
        self.assertEqual(self.tests_run, 0)
        self.assertFalse(link.status()["autoFind"])

    def test_forget_switches_it_off_and_pair_back_on(self) -> None:
        self.jelly = False
        link = self._link()
        link.pair([{"address": OURS}])
        link.unpair()
        self.assertFalse(json.loads(self.path.read_text())["auto_find"])
        link.pair([{"address": OURS}])
        self.assertTrue(json.loads(self.path.read_text())["auto_find"])

    def test_never_pairs_a_suggestion_by_itself(self) -> None:
        with (
            patch.object(bl, "scan_devices", _close_scan),
            patch.object(bl, "run_load_test", _flat_load_test),
        ):
            link = self._link()
            _wait(lambda: link.status()["find"].get("results"))
            results = link.status()["find"]["results"]
            time.sleep(0.3)
        self.assertTrue(any(r["suggested"] for r in results))
        self.assertFalse(link.status()["paired"])
        self.assertFalse(self.path.exists())

    def test_retries_when_a_pack_was_out_of_reach(self) -> None:
        _FakeClient.unreachable = {SHELF}
        link = self._link()
        self._wait_paired(link)
        # SHELF could not be reached and only one pack paired: try again later,
        # up to the run limit, without ever pairing more than matched.
        _wait(lambda: self.tests_run >= bl._AUTO_MAX_RUNS, timeout=5.0)
        time.sleep(0.3)
        self.assertEqual(self.tests_run, bl._AUTO_MAX_RUNS)
        self.assertEqual([p["address"] for p in link.status()["packs"]], [OURS])


if __name__ == "__main__":
    unittest.main()
