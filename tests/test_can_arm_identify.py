"""Left/right identification of arms on separate CAN adapters."""

from __future__ import annotations

import asyncio
import contextlib
import io
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from almond_axol.cli.can import arm_motion, driver, setup
from almond_axol.cli.can.arm_motion import (
    MOVE_THRESHOLD_RAD,
    ArmIdentification,
    ArmMotionDetector,
    ArmMotionError,
)
from almond_axol.cli.can.setup import ArmAdapters
from almond_axol.constants import CAN_BASE, CAN_LEFT, CAN_RIGHT, Joint
from almond_axol.robot import identity
from almond_axol.serve import app as app_module
from almond_axol.serve.settings import SettingsStore
from tests import test_can_discovery
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401
from tests.test_can_discovery import _adapter, _state
from tests.test_serve_session_reservation import _Manager, _Robot, _Runner, _test_app

ELBOW, WRIST = Joint.ELBOW, Joint.WRIST_1


class ArmMotionDetectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = ArmMotionDetector(["A", "B"])
        self.feed(0.0, 0.0)

    def feed(self, a: float, b: float, times: int = 1) -> str | None:
        moved = None
        for _ in range(times):
            # Each arm rests at its own angle: only the change counts.
            moved = self.detector.update({"A": {ELBOW: 1.0 + a}, "B": {ELBOW: b - 2.0}})
        return moved

    def test_reports_the_arm_that_moved_in_either_direction(self) -> None:
        self.assertEqual(self.feed(-0.4, 0.01, times=5), "A")
        self.detector.reset()
        self.feed(0.0, 0.0)
        self.assertEqual(self.feed(0.0, 0.4, times=5), "B")

    def test_noise_and_sway_decide_nothing(self) -> None:
        self.assertIsNone(self.feed(MOVE_THRESHOLD_RAD * 0.9, 0.0, times=20))
        self.assertGreater(self.detector.progress, 0.8)

    def test_one_corrupt_sample_decides_nothing(self) -> None:
        self.assertIsNone(self.feed(3.0, 0.0))
        self.assertIsNone(self.feed(0.0, 0.0, times=5))

    def test_a_clear_lead_is_required(self) -> None:
        self.assertIsNone(self.feed(0.3, 0.2, times=10))
        self.assertEqual(self.feed(0.7, 0.2, times=5), "A")

    def test_both_arms_moving_starts_over(self) -> None:
        self.assertIsNone(self.feed(1.0, 0.5, times=5))
        self.assertTrue(self.detector.both_moved)
        # The pose they stopped in is the new starting point.
        self.assertIsNone(self.feed(1.0, 0.5, times=5))
        self.assertEqual(self.feed(1.0, 0.9, times=5), "B")

    def test_any_joint_counts_and_a_missing_one_does_not(self) -> None:
        detector = ArmMotionDetector(["A", "B"])
        detector.update({"A": {ELBOW: 0.0, WRIST: 0.0}, "B": {ELBOW: 0.0}})
        detector.update({"A": {}, "B": {ELBOW: 0.0}})
        moved = None
        for _ in range(3):
            moved = detector.update({"A": {WRIST: 0.5}, "B": {}})
        self.assertEqual(moved, "A")


class _FakeBus:
    """Stands in for CanBus; positions come from ``poses[iface]``."""

    poses: dict[str, float | None] = {}
    opened: list[str] = []
    closed: list[str] = []

    def __init__(self, channel: str, **_kwargs: object) -> None:
        self.channel = channel

    async def start(self) -> None:
        self.opened.append(self.channel)

    async def close(self) -> None:
        self.closed.append(self.channel)


class _FakeMotor:
    """Only position reads exist: anything else would raise AttributeError."""

    def __init__(self, bus: _FakeBus, joint: Joint) -> None:
        self._bus = bus

    async def get_position(self) -> float:
        pose = _FakeBus.poses[self._bus.channel]
        if pose is None:
            raise TimeoutError
        return pose


class WatchForMotionTest(unittest.TestCase):
    def setUp(self) -> None:
        _FakeBus.poses = {"can0": 0.0, "can1": 0.0}
        _FakeBus.opened, _FakeBus.closed = [], []
        self.session = ArmIdentification()

    def watch(self, script=None, interfaces=None, **kwargs):  # noqa: ANN001, ANN003, ANN202
        ticks = 0

        def on_tick(_detector: ArmMotionDetector) -> None:
            nonlocal ticks
            ticks += 1
            if script is not None:
                script(ticks)

        with (
            patch("almond_axol.motor.CanBus", _FakeBus),
            patch("almond_axol.motor.Motor", _FakeMotor),
            patch.object(arm_motion, "_POLL_INTERVAL_S", 0.001),
            patch.object(arm_motion, "_LOST_AFTER_S", 0.05),
        ):
            return asyncio.run(
                arm_motion.watch_for_motion(
                    interfaces or {"LEFT": "can0", "RIGHT": "can1"},
                    self.session,
                    on_tick=on_tick,
                    **kwargs,
                )
            )

    def tearDown(self) -> None:
        self.assertEqual(sorted(_FakeBus.closed), ["can0", "can1"])

    def test_returns_the_moved_bus(self) -> None:
        def script(tick: int) -> None:
            if tick == 3:
                _FakeBus.poses["can1"] = 0.5

        self.assertEqual(self.watch(script, timeout=2), "RIGHT")
        self.assertEqual(self.session.payload()["armsAnswering"], 2)
        self.assertEqual(self.session.payload()["progress"], 1.0)

    def test_timeout_and_cancel_return_none(self) -> None:
        self.assertIsNone(self.watch(timeout=0.02))
        _FakeBus.closed = []
        self.assertIsNone(self.watch(lambda _tick: self.session.cancel()))

    def test_an_arm_that_loses_power_is_reported(self) -> None:
        def script(tick: int) -> None:
            if tick == 2:
                _FakeBus.poses["can1"] = None

        with self.assertRaisesRegex(ArmMotionError, "stopped answering"):
            self.watch(script, timeout=2)

    def test_a_lone_arm_decides_nothing_until_its_side_is_confirmed(self) -> None:
        self.session = ArmIdentification(confirm_lone=True)
        asked: list[bool] = []

        def script(tick: int) -> None:
            if tick == 2:
                asked.append(self.session.payload()["sideNeeded"])
                _FakeBus.poses["can0"] = 1.0
            if tick == 20:
                self.session.choose("right", confirm=True)
            if tick == 25:
                _FakeBus.poses["can0"] = 0.0

        ticks: list[int] = []
        moved = self.watch(
            lambda tick: (ticks.append(tick), script(tick)),
            timeout=2,
            interfaces={"LEFT": "can0"},
        )
        self.assertEqual((moved, asked), ("LEFT", [True]))
        self.assertGreater(ticks[-1], 20)
        self.assertEqual(self.session.settle(), "right")
        # tearDown expects both buses of the other tests.
        _FakeBus.closed.append("can1")

    def test_switching_arms_forgets_earlier_movement(self) -> None:
        def script(tick: int) -> None:
            if tick == 2:
                _FakeBus.poses["can0"] = 0.2
            if tick == 5:
                self.session.choose("right")
            if tick == 8:
                _FakeBus.poses["can0"] = 0.4  # 0.2 since the switch
            if tick == 12:
                _FakeBus.poses["can1"] = 1.0

        self.assertEqual(self.watch(script, timeout=2), "RIGHT")
        self.assertEqual(self.session.settle(), "right")
        self.session.choose("left")
        self.assertEqual(self.session.arm, "right")


class ArmAssignmentTest(unittest.TestCase):
    def test_the_other_adapter_is_the_other_arm(self) -> None:
        assign = setup._assign_moved_arm
        self.assertEqual(
            assign("A", "left", ["A", "B"], ArmAdapters()), ArmAdapters("A", "B")
        )
        self.assertEqual(
            assign("A", "right", ["A", "B"], ArmAdapters("A", "B")),
            ArmAdapters("B", "A"),
        )

    def test_a_lone_arm_keeps_the_saved_other_side(self) -> None:
        assign = setup._assign_moved_arm
        self.assertEqual(
            assign("N", "left", ["N"], ArmAdapters("OLD", "R")), ArmAdapters("N", "R")
        )
        self.assertEqual(
            assign("R", "left", ["R"], ArmAdapters(None, "R")), ArmAdapters("R", None)
        )

    def test_known_needs_every_answering_arm_saved(self) -> None:
        self.assertTrue(setup._arms_are_known(["A"], ArmAdapters("A", "B")))
        self.assertFalse(setup._arms_are_known(["A", "N"], ArmAdapters("A", "B")))
        self.assertFalse(setup._arms_are_known(["A"], ArmAdapters("A", "A")))

    def test_more_than_two_arms_is_refused(self) -> None:
        with self.assertRaisesRegex(ArmMotionError, "More than two"):
            setup._watch_arms(["A", "B", "C"], ArmIdentification(), timeout=1)


class RulesTest(unittest.TestCase):
    """Rules written for separate arm adapters, read back from disk."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.rules = Path(directory.name) / "90-can.rules"
        for patcher in (
            patch.object(setup, "_UDEV_RULES_FILE", self.rules),
            patch.object(identity, "_UDEV_RULES_FILE", self.rules),
            patch.object(
                setup,
                "_publish_privileged_text",
                side_effect=lambda _path, text, **_kwargs: self.rules.write_text(text),
            ),
            patch.object(setup.ethernet, "bridged_interfaces", return_value=set()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, *args: str | None, **kwargs: object) -> str:
        with contextlib.redirect_stdout(io.StringIO()):
            setup._write_udev_rules(*args, **kwargs)
        return self.rules.read_text()

    def test_arms_round_trip_and_survive_other_rewrites(self) -> None:
        arms = ArmAdapters("AAA", "BBB")
        text = self.write(None, "WHEEL", None, arms=arms)
        self.assertEqual(setup._configured_arm_adapters(), arms)
        # Each adapter pulls in the bring-up when it is plugged back in.
        self.assertEqual(text.count("SYSTEMD_WANTS"), 3)
        # A rewrite that says nothing about the arms keeps them...
        self.write(None, None, None)
        self.assertEqual(setup._configured_arm_adapters(), arms)
        # ...except an adapter that got another role...
        self.write(None, "AAA", None)
        self.assertEqual(setup._configured_arm_adapters(), ArmAdapters(None, "BBB"))
        # ...and a hub carries both arms itself.
        self.write("HUB", None, None)
        self.assertEqual(setup._configured_arm_adapters(), ArmAdapters())

    def test_separate_arms_are_not_a_hub(self) -> None:
        self.write(None, None, None, arms=ArmAdapters("AAA", "BBB"))
        self.assertIsNone(setup._configured_serial())
        with (
            patch.object(setup, "_detect_serials", return_value=[]),
            patch.object(setup, "_mantis_claimed_serials", return_value=set()),
        ):
            self.assertEqual(setup.hub_serial(), "AAA")
        # The identity is the left adapter even while only the right is there.
        with patch.object(identity, "serial_of_interface", return_value="BBB"):
            self.assertEqual(identity.configured_hub_serial(), "AAA")

    def test_one_adapter_cannot_be_two_arms(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "cannot be assigned to both"):
            setup._apply_setup(None, None, None, arms=ArmAdapters("AAA", "AAA"))

    def hub_state(self, names: tuple[str, str]) -> setup.AttachedHubState:
        devices = (("1-1", "AAA"), ("1-2", "BBB"))
        adapters = {
            serial: _adapter(serial, port, (name,), (0,))
            for (port, serial), name in zip(devices, names, strict=True)
        }
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(
                setup,
                "_configured_profile_usb_serials",
                return_value={"axol": None, "mantis": None},
            ),
            patch.object(setup, "_bus_key_of_interface", return_value=None),
            patch.object(setup, "_scan_adapters", return_value=adapters),
        ):
            return setup.attached_hub_state()

    def test_saved_arms_make_axol_present_under_the_right_names(self) -> None:
        self.assertEqual(self.hub_state(("can0", "can1")).candidate_count, 2)
        self.write(None, None, None, arms=ArmAdapters("AAA", "BBB"))
        settled = self.hub_state((CAN_LEFT, CAN_RIGHT))
        self.assertEqual(settled.configured_profiles, frozenset({"axol"}))
        self.assertEqual(settled.candidate_count, 0)
        self.assertTrue(settled.validation_identity)
        for wrong in ((CAN_RIGHT, CAN_LEFT), ("can0", "can1")):
            state = self.hub_state(wrong)
            self.assertEqual(state.configured_profiles, frozenset())
            self.assertEqual(state.candidate_count, 2)


class HeadlessArmDiscoveryTest(unittest.TestCase):
    """Hosted discovery never assigns a side; it asks for one."""

    def run_discovery(self, saved: ArmAdapters, singles, **kwargs):  # noqa: ANN001, ANN003, ANN202
        with patch.object(setup, "_configured_arm_adapters", return_value=saved):
            return test_can_discovery.HeadlessHubResolverTest()._run(
                kwargs.pop("hubs", {}), single_adapters=singles, **kwargs
            )

    def test_unknown_arms_are_asked_for_and_jelly_is_still_set_up(self) -> None:
        result, operations = self.run_discovery(
            ArmAdapters(), {"A": "arm", "B": "arm", "W": "shared"}
        )
        self.assertEqual(result.status, "identify_arms")
        operations["apply"].assert_called_once_with(None, "W", None)

    def test_arm_on_the_saved_wheel_adapter_frees_that_role(self) -> None:
        result, operations = self.run_discovery(
            ArmAdapters(), {"A": "arm", "W": "shared"}, wheels="A"
        )
        self.assertEqual(result.status, "identify_arms")
        operations["apply"].assert_called_once_with(None, "W", None)

    def test_a_replaced_adapter_asks_again(self) -> None:
        result, _ = self.run_discovery(
            ArmAdapters("A", "OLD"), {"A": "arm", "N": "arm"}
        )
        self.assertEqual(result.status, "identify_arms")

    def test_saved_arms_are_not_asked_for_again(self) -> None:
        saved = ArmAdapters("A", "B")
        result, operations = self.run_discovery(saved, {"A": "arm", "B": "arm"})
        self.assertIn(result.status, {"ready", "configured"})
        # Raw kernel names are repaired to the saved sides.
        operations["apply"].assert_called_once_with(None, None, None, arms=saved)

    def test_silent_saved_arms_ask_for_power(self) -> None:
        result, _ = self.run_discovery(ArmAdapters("A", "B"), {"A": None, "B": None})
        self.assertEqual(result.status, "unidentified")
        self.assertIn("Axol", result.message or "")

    def test_an_attached_hub_wins(self) -> None:
        result, operations = self.run_discovery(
            ArmAdapters(), {"A": "arm"}, hubs={"HUB": "axol"}
        )
        self.assertNotEqual(result.status, "identify_arms")
        operations["apply"].assert_called_once_with("HUB", None, None)


class IdentifyAdapterTest(unittest.TestCase):
    def test_an_arm_is_told_from_jelly_by_its_shoulder(self) -> None:
        with (
            patch.object(setup, "_iface_for_serial", return_value="can0"),
            patch.object(setup, "iface_up", return_value=True),
            patch.object(setup, "bring_up_interfaces"),
            patch.object(setup, "_send_once"),
            patch.object(setup.time, "sleep"),
            patch.object(setup, "_probe_wheels", return_value=False),
            patch.object(setup, "_probe_chest", return_value=False),
            patch.object(setup, "_probe_axol_shoulder", return_value=True),
        ):
            self.assertEqual(setup._identify_adapter("A"), "arm")


class SilentAdapterResetTest(unittest.TestCase):
    """A silent adapter is reset once, not on every search."""

    def setUp(self) -> None:
        self.identity = "usb-1@dev4"
        self.answers = False
        self.bring_up = Mock()
        for patcher in (
            patch.object(setup, "_reset_while_silent", set()),
            patch.object(setup, "_usb_identity_of", lambda _key: self.identity),
            patch.object(setup, "_iface_for_serial", return_value="can0"),
            patch.object(setup, "iface_up", return_value=True),
            patch.object(setup, "bring_up_interfaces", self.bring_up),
            patch.object(setup, "_send_once"),
            patch.object(setup.time, "sleep"),
            patch.object(setup, "_probe_wheels", side_effect=lambda _i: self.answers),
            patch.object(setup, "_probe_chest", return_value=False),
            patch.object(setup, "_probe_axol_shoulder", return_value=False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def search(self, **options: bool) -> int:
        """Run one search and return how many times it reset the adapter."""
        self.bring_up.reset_mock()
        with contextlib.redirect_stdout(io.StringIO()):
            self.found = setup._identify_adapter("A", **options)
        return sum(call.kwargs["force_cycle"] for call in self.bring_up.mock_calls)

    def test_repeated_searches_reset_it_once(self) -> None:
        self.assertEqual([self.search() for _ in range(4)], [1, 0, 0, 0])

    def test_it_is_still_found_once_it_has_power(self) -> None:
        self.search()
        self.search()
        self.answers = True
        self.assertEqual(self.search(), 0)
        self.assertEqual(self.found, "wheels")

    def test_answering_or_replugging_allows_another_reset(self) -> None:
        self.search()
        self.answers = True
        self.search()
        self.answers = False
        self.assertEqual(self.search(), 1)
        self.identity = "usb-1@dev5"
        self.assertEqual(self.search(), 1)

    def test_can_setup_resets_it_once_each_run(self) -> None:
        self.assertEqual([self.search(reset=True) for _ in range(2)], [1, 1])


class IdentifyArmsTest(unittest.TestCase):
    def run_identify(self, moved: str | None, topology=(1, 1)):  # noqa: ANN001, ANN202
        with (
            patch.object(
                setup, "_global_setup_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(setup, "_configured_serial", return_value="UNPLUGGED-HUB"),
            patch.object(setup, "_detect_serials", return_value=[]),
            patch.object(setup, "_find_answering_arms", return_value=["A", "B"]),
            patch.object(
                setup, "_headless_topology_snapshot", side_effect=list(topology)
            ),
            patch.object(setup, "_watch_arms", return_value=moved),
            patch.object(setup, "_configured_arm_adapters", return_value=ArmAdapters()),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: "A" if name == CAN_BASE else None,
            ),
            patch.object(setup, "_pull_factory_calibration") as pull,
            patch.object(setup, "attached_hub_state", return_value=_state()),
            patch.object(setup, "_apply_setup") as apply_setup,
        ):
            try:
                result = setup.identify_arms(ArmIdentification("right"))
            finally:
                self.apply_setup, self.pull = apply_setup, pull
        return result

    def test_saves_both_sides_and_drops_a_stale_wheel_pin(self) -> None:
        result = self.run_identify("A")
        self.assertEqual(result.status, "configured")
        self.apply_setup.assert_called_once_with(
            None, None, None, arms=ArmAdapters("B", "A")
        )
        self.pull.assert_called_once_with("B")

    def test_nothing_is_written_without_movement_or_after_a_replug(self) -> None:
        self.assertIsNone(self.run_identify(None))
        self.apply_setup.assert_not_called()
        with self.assertRaisesRegex(ArmMotionError, "plugged in or removed"):
            self.run_identify("A", topology=(1, 2))
        self.apply_setup.assert_not_called()


class TerminalTest(unittest.TestCase):
    def ask(
        self,
        typed: str | None,
        moved: str | None,
        saved: ArmAdapters,
        found: tuple[str, ...] = ("A", "B"),
    ) -> tuple[ArmAdapters, str]:
        """``typed`` is one line the operator enters, None for no terminal."""

        def watch(_found, session, *, timeout, on_tick):  # noqa: ANN001, ANN202
            self.timeout = timeout
            on_tick(ArmMotionDetector(["A", "B"]))
            return None if session.cancelled else moved

        output = io.StringIO()
        ready = Mock(return_value=([object()] if typed is not None else [], [], []))
        with (
            patch.object(setup, "_watch_arms", side_effect=watch),
            patch.object(setup.sys, "stdin", io.StringIO(typed or "")),
            patch("select.select", ready),
            contextlib.redirect_stdout(output),
        ):
            arms = setup._identify_arms_in_terminal(
                list(found), saved, interactive=typed is not None
            )
        return arms, output.getvalue()

    def test_moving_the_left_arm(self) -> None:
        arms, output = self.ask(None, "B", ArmAdapters())
        self.assertEqual(arms, ArmAdapters("B", "A"))
        self.assertIn("Move the LEFT arm", output)
        # No terminal to skip from, so the wait is bounded.
        self.assertIsNotNone(self.timeout)

    def test_switching_to_the_right_arm(self) -> None:
        arms, output = self.ask("r\n", "B", ArmAdapters())
        self.assertEqual(arms, ArmAdapters("A", "B"))
        self.assertIn("Move the RIGHT arm", output)
        self.assertIsNone(self.timeout)

    def test_one_arm_says_first_what_is_missing(self) -> None:
        arms, output = self.ask("r\n", "A", ArmAdapters(), found=("A",))
        self.assertEqual(arms, ArmAdapters(None, "A"))
        missing = output.index("The other arm or its CAN adapter is missing")
        self.assertLess(missing, output.index("Move the RIGHT arm"))
        for check in ("plugged into", "CAN cables", "power", "E-stop"):
            self.assertIn(check, output)
        # The missing arm may be the left one.
        self.assertNotIn("LEFT", output)

    def test_one_arm_without_a_terminal_does_not_wait(self) -> None:
        self.timeout = "not called"
        saved = ArmAdapters("A", "B")
        arms, output = self.ask(None, "A", saved, found=("A",))
        self.assertEqual((arms, self.timeout), (saved, "not called"))
        self.assertIn("is missing", output)
        self.assertNotIn("Move the", output)

    def test_skipping_keeps_what_was_saved(self) -> None:
        saved = ArmAdapters("A", "B")
        arms, output = self.ask("s\n", "B", saved)
        self.assertEqual(arms, saved)
        self.assertIn("Keeping the saved", output)
        arms, output = self.ask("s\n", "B", ArmAdapters())
        self.assertEqual(arms, ArmAdapters())
        self.assertIn("not identified", output)


class ScriptsTest(unittest.TestCase):
    def run_script(self, text: str, adapters: dict[str, str]) -> tuple[list[str], ...]:
        """Run a generated script against a fake sysfs with stubbed tools."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            net, stubs = root / "net", root / "bin"
            net.mkdir()
            stubs.mkdir()
            for index, (name, port) in enumerate(adapters.items()):
                usb = root / "usb" / port
                interface = usb / f"{port}:1.0"
                (interface / "net" / name).mkdir(parents=True)
                (usb / "busnum").write_text("1")
                (usb / "devnum").write_text(str(index + 4))
                (usb / "product").write_text("canable gs_usb")
                (net / name).mkdir()
                (net / name / "device").symlink_to(interface)
            log = root / "log"
            log.write_text("")
            (stubs / "ip").write_text(
                f'#!/bin/bash\necho "ip $*" >> {log}\n'
                f'if [ "$2" = show ]; then [ -e "{net}/$3" ]; fi\n'
            )
            (stubs / "usbreset").write_text(f'#!/bin/bash\necho "reset $*" >> {log}\n')
            for tool in ("flock", "sleep"):
                (stubs / tool).write_text("#!/bin/bash\n")
            for stub in stubs.iterdir():
                stub.chmod(0o755)
            bringup = root / "startup.sh"
            bringup.write_text("")
            lock = root / "lock"
            lock.write_text("")
            text = text.replace("/sys/class/net/", f"{net}/")
            for path, fake in (
                (setup._GLOBAL_LOCK_FILE, lock),
                (setup._AXOL_PROFILE.lock_file, lock),
                (setup._AXOL_PROFILE.cron_script, bringup),
            ):
                text = text.replace(str(path), str(fake))
            script = root / "script.sh"
            script.write_text(text)
            subprocess.run(
                ["bash", str(script)],
                check=True,
                capture_output=True,
                env={"PATH": f"{stubs}:/usr/bin:/bin"},
            )
            lines = log.read_text().splitlines()
        return (
            [line for line in lines if line.startswith("reset")],
            [line for line in lines if line.startswith("ip link set")],
        )

    def test_both_arm_adapters_are_usb_reset(self) -> None:
        # Each adapter holds its own arm's stale commands after an E-stop.
        text = setup._reset_script_text()
        resets, _ = self.run_script(text, {CAN_LEFT: "1-1", CAN_RIGHT: "1-2"})
        self.assertEqual(resets, ["reset 001/004", "reset 001/005"])
        resets, _ = self.run_script(text, {CAN_RIGHT: "1-2"})
        self.assertEqual(resets, ["reset 001/004"])
        self.assertEqual(self.run_script(text, {}), ([], []))

    def test_a_lone_arm_adapter_still_comes_up(self) -> None:
        text = setup._cron_script_text()
        _, links = self.run_script(text, {CAN_RIGHT: "1-2"})
        self.assertEqual(links[-1], f"ip link set {CAN_RIGHT} up")
        self.assertFalse([line for line in links if CAN_LEFT in line])

    def test_half_a_hub_is_still_skipped(self) -> None:
        # Both channels of a hub sit below one USB interface.
        text = setup._cron_script_text()
        _, links = self.run_script(text, {CAN_LEFT: "1-1", "can7": "1-1"})
        self.assertEqual(links, [])


class SerialFirmwareTest(unittest.TestCase):
    def test_a_serial_firmware_canable_does_not_demand_another_driver(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            usb = Path(directory)
            for port, interface_class in (("1-1", "02"), ("1-2", "ff")):
                (usb / port).mkdir()
                (usb / port / "idVendor").write_text("16d0\n")
                (usb / port / "idProduct").write_text("117e\n")
                (usb / port / "serial").write_text(f"S{port}\n")
                (usb / f"{port}:1.0").mkdir()
                (usb / f"{port}:1.0" / "bInterfaceClass").write_text(interface_class)
            with patch.object(driver, "_USB_DEVICES", usb):
                self.assertEqual(driver.serial_firmware_adapters(), ["S1-1"])
                self.assertEqual(
                    [device[0] for device in driver._attached_driver_devices()], ["1-2"]
                )
                self.assertIn(driver._CANABLE2_ALIAS, driver._required_aliases())
                (usb / "1-2" / "idProduct").write_text("0000\n")
                self.assertEqual(driver._required_aliases(), {driver._HUB_ALIAS})


class IdentifyArmsApiTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings = SettingsStore(Path(directory.name) / "settings.json")
        self.settings.update(
            values={"robot.left_channel": "can_arm_l", "robot.right_channel": "can0"}
        )
        self.runner = _Runner()
        self.robot = _Robot()
        app = _test_app(_Manager(), self.runner, self.robot, settings=self.settings)
        self.state = _state(
            candidates=(("1-1", "A"), ("1-2", "B")), validation=(("usb", "1-1", "A"),)
        )
        for patcher in (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module, "_attached_hub_state", side_effect=lambda: self.state
            ),
            patch.object(
                setup,
                "setup_detected_hubs",
                side_effect=lambda: setup.HeadlessHubSetupResult(
                    "identify_arms",
                    0,
                    validation_identity=self.state.validation_identity,
                ),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def finished(self) -> dict:
        for _ in range(200):
            state = (await self.client.get("/api/can/identify-arms")).json()
            if state["phase"] not in ("starting", "waiting", "saving"):
                return state
            await asyncio.sleep(0.01)
        self.fail("identification did not finish")

    async def test_moving_an_arm_configures_the_host(self) -> None:
        discovered = await self.client.post("/api/can/discover")
        self.assertEqual(discovered.json()["discovery"]["status"], "identify_arms")
        refused = await self.client.post(
            "/api/robot/connect", json={"profile": "axol", "automatic": True}
        )
        self.assertEqual(refused.status_code, 409)

        moved = threading.Event()

        def identify(session: ArmIdentification) -> setup.HeadlessHubSetupResult:
            session.begin_waiting(2)
            moved.wait(5)
            session.settle()
            self.state = _state(profiles={"axol"}, validation=(("claim", "arm_l"),))
            return setup.HeadlessHubSetupResult(
                "configured", 2, validation_identity=self.state.validation_identity
            )

        with patch.object(setup, "identify_arms", side_effect=identify):
            await self.client.post("/api/can/identify-arms")
            await asyncio.sleep(0.05)
            # A second start only switches the arm the operator moves, and the
            # inventory answers without waiting for the operator.
            switched = await self.client.post("/api/can/identify-arms?arm=right")
            self.assertEqual(switched.json()["arm"], "right")
            inventory = await self.client.get("/api/can/interfaces")
            self.assertEqual(inventory.json()["discovery"]["status"], "identify_arms")
            moved.set()
            self.assertEqual((await self.finished())["phase"], "done")

        self.assertEqual(self.settings.can_channels(), (CAN_LEFT, CAN_RIGHT))
        inventory = await self.client.get("/api/can/interfaces")
        self.assertEqual(inventory.json()["discovery"]["status"], "configured")

    async def test_cancel_error_and_abandoned_waits_free_the_hardware(self) -> None:
        def wait(session: ArmIdentification) -> None:
            session.begin_waiting(2)
            deadline = time.monotonic() + 5
            while not session.cancelled and time.monotonic() < deadline:
                time.sleep(0.005)

        with patch.object(setup, "identify_arms", side_effect=wait):
            await self.client.post("/api/can/identify-arms")
            await self.client.delete("/api/can/identify-arms")
            self.assertEqual((await self.finished())["phase"], "cancelled")

            with patch.object(app_module, "_ARM_IDENTIFICATION_ABANDONED_SECONDS", -1):
                await self.client.post("/api/can/identify-arms")
                self.assertEqual((await self.finished())["phase"], "cancelled")

        with patch.object(
            setup, "identify_arms", side_effect=ArmMotionError("Turn on Axol's power.")
        ):
            await self.client.post("/api/can/identify-arms")
            state = await self.finished()
        self.assertEqual(
            (state["phase"], state["message"]), ("error", "Turn on Axol's power.")
        )
        self.assertEqual(self.settings.can_channels(), ("can_arm_l", "can0"))

        self.runner = None
        inventory = await asyncio.wait_for(self.client.get("/api/can/interfaces"), 2)
        self.assertEqual(inventory.status_code, 200)

    async def test_not_while_an_operation_runs_or_without_root(self) -> None:
        identify = AsyncMock()
        with (
            patch.object(setup, "identify_arms", identify),
            patch.object(self.runner, "is_running", return_value=True),
        ):
            busy = await self.client.post("/api/can/identify-arms")
        self.assertEqual(busy.status_code, 409)
        with patch.object(app_module.os, "geteuid", return_value=1000):
            forbidden = await self.client.post("/api/can/identify-arms")
        self.assertEqual(forbidden.status_code, 403)
        identify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
