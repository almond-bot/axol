"""CAN cables that moved between saved adapters are found before anything runs."""

from __future__ import annotations

import asyncio
import contextlib
import io
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from almond_axol.cli.can import setup, wiring
from almond_axol.cli.can.setup import ArmAdapters
from almond_axol.constants import CAN_BASE, CAN_CHEST, CAN_LEFT, CAN_RIGHT
from almond_axol.serve import app as app_module
from almond_axol.serve.runner import OperationRunner
from almond_axol.serve.settings import SettingsStore
from tests import test_can_discovery
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401
from tests.test_can_discovery import _adapter
from tests.test_serve_session_reservation import (
    _Jelly,
    _Manager,
    _Robot,
    _Runner,
    _test_app,
)

ARM = (0x241, bytes([0x9A, 0, 0, 0, 0, 0, 0, 0]))
WHEEL = (0x12, bytes([2, 0, 0x33, 60, 0, 0, 0, 0]))
LIFT = (0x421, bytes(8))


class _FakeBus:
    """A bus that answers the first frame with whatever is plugged into it."""

    replies: dict[str, list[tuple[int, bytes]]] = {}
    opened: list[str] = []

    def __init__(self, channel: str, **_kwargs: object) -> None:
        self.channel = channel
        self._sent = 0

    def _add_listener(self, listener) -> None:  # noqa: ANN001
        self._listener = listener

    async def __aenter__(self) -> _FakeBus:
        self.opened.append(self.channel)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        pass

    async def _send(self, _can_id: int, _data: bytes) -> bool:
        self._sent += 1
        if self._sent == 1:
            for can_id, data in self.replies.get(self.channel, []):
                self._listener(SimpleNamespace(arbitration_id=can_id, data=data))
        return True


class WiringCheckTest(unittest.TestCase):
    def check(
        self,
        replies: dict[str, list[tuple[int, bytes]]],
        *,
        arms: ArmAdapters = ArmAdapters("A", "B"),
        base: str | None = "C",
        chest: str | None = None,
        owned: tuple[str, ...] = (),
        hub: bool = False,
        down: tuple[str, ...] = (),
    ) -> list[str]:
        _FakeBus.replies, _FakeBus.opened = replies, []
        names = {
            CAN_LEFT: arms.left,
            CAN_RIGHT: arms.right,
            CAN_BASE: base,
            CAN_CHEST: chest,
        }
        live = [
            SimpleNamespace(name=name, key=key, resolved=True)
            for name, key in names.items()
            if key
        ]
        with (
            patch("almond_axol.motor.CanBus", _FakeBus),
            patch.object(wiring, "_WINDOW_S", 0.01),
            patch.object(setup, "_configured_arm_adapters", return_value=arms),
            patch.object(setup, "_rules_serial_for", side_effect=names.get),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_hub_attached", return_value=hub),
            patch.object(setup, "_scan_bus_channels", return_value=live),
            patch.object(setup, "iface_up", side_effect=lambda name: name not in down),
        ):
            return wiring.misplaced_interfaces(owned)

    def test_every_device_in_its_place(self) -> None:
        replies = {CAN_LEFT: [ARM], CAN_RIGHT: [ARM], CAN_BASE: [WHEEL, LIFT]}
        self.assertEqual(self.check(replies), [])

    def test_an_arm_and_jelly_that_changed_places(self) -> None:
        replies = {CAN_LEFT: [ARM], CAN_RIGHT: [WHEEL], CAN_BASE: [ARM]}
        self.assertEqual(self.check(replies), [CAN_RIGHT, CAN_BASE])
        self.assertEqual(
            self.check({CAN_CHEST: [ARM]}, base=None, chest="C"), [CAN_CHEST]
        )
        self.assertEqual(self.check({CAN_LEFT: [LIFT]}), [CAN_LEFT])

    def test_silence_is_no_evidence(self) -> None:
        self.assertEqual(self.check({}), [])
        self.assertEqual(self.check({CAN_RIGHT: [(0x300, bytes(8))]}), [])

    def test_buses_in_use_down_or_behind_a_hub_are_not_asked(self) -> None:
        moved = {CAN_RIGHT: [WHEEL], CAN_BASE: [ARM]}
        self.assertEqual(self.check(moved, owned=(CAN_RIGHT, CAN_BASE)), [])
        self.assertEqual(_FakeBus.opened, [CAN_LEFT])
        self.assertEqual(self.check(moved, down=(CAN_RIGHT, CAN_BASE)), [])
        self.assertEqual(self.check(moved, hub=True), [])
        self.assertEqual(_FakeBus.opened, [])
        # The Jelly port of a rev 2 hub belongs to the hub.
        self.check(moved, arms=ArmAdapters(), base="HUB#3")
        self.assertEqual(_FakeBus.opened, [])


class MovedCablesDiscoveryTest(unittest.TestCase):
    """What discovery makes of saved adapters that answer as something else."""

    def discover(self, saved: ArmAdapters, singles, **kwargs):  # noqa: ANN001, ANN003, ANN202
        with patch.object(setup, "_configured_arm_adapters", return_value=saved):
            return test_can_discovery.HeadlessHubResolverTest()._run(
                {}, single_adapters=singles, **kwargs
            )

    def test_right_arm_and_jelly_swapped(self) -> None:
        # Saved: A = left arm, B = right arm, C = Jelly.
        result, calls = self.discover(
            ArmAdapters("A", "B"), {"A": "arm", "B": "wheels", "C": "arm"}, wheels="C"
        )
        self.assertEqual(result.status, "identify_arms")
        # A still answers as an arm, but its saved side is no longer trusted.
        calls["apply"].assert_called_once_with(None, "B", None, arms=ArmAdapters())

    def test_the_same_swap_with_the_left_adapter_unplugged(self) -> None:
        result, calls = self.discover(
            ArmAdapters("A", "B"), {"B": "shared", "C": "arm"}, wheels="C"
        )
        self.assertEqual(result.status, "identify_arms")
        calls["apply"].assert_called_once_with(None, "B", None, arms=ArmAdapters())

    def test_both_arms_in_place_but_jelly_moved(self) -> None:
        result, calls = self.discover(
            ArmAdapters("A", "B"),
            {"A": "arm", "B": "arm", "C": "chest", "D": "wheels"},
            wheels="C",
            chest="D",
        )
        self.assertEqual(result.status, "identify_arms")
        calls["apply"].assert_called_once_with(None, "D", "C", arms=ArmAdapters())

    def test_an_arm_on_jellys_adapter_with_jelly_off(self) -> None:
        result, calls = self.discover(
            ArmAdapters("A", "B"), {"A": "arm", "B": None, "C": "arm"}, wheels="C"
        )
        self.assertEqual(result.status, "identify_arms")
        # No role is left, so the arm names are taken away as well.
        calls["apply"].assert_not_called()
        calls["rename"].assert_called_once_with(None, None, None, arms=ArmAdapters())

    def test_silence_and_the_lift_on_the_wheel_bus_keep_the_sides(self) -> None:
        saved = ArmAdapters("A", "B")
        for singles, chest in (
            ({"A": "arm", "B": "arm", "C": None}, None),
            ({"A": "arm", "B": "arm", "C": "shared"}, "D"),
        ):
            with self.subTest(singles=singles):
                result, calls = self.discover(saved, singles, wheels="C", chest=chest)
                self.assertNotEqual(result.status, "identify_arms")
                for call in calls["apply"].call_args_list:
                    self.assertEqual(call.kwargs.get("arms"), saved)

    def test_silent_saved_adapters_stay_ready(self) -> None:
        result, calls = self.discover(ArmAdapters(), {"C": None}, wheels="C")
        self.assertEqual(result.status, "ready")
        result, _ = self.discover(ArmAdapters("A", "B"), {"A": None})
        self.assertEqual(result.status, "ready")
        calls["apply"].assert_not_called()

    def test_a_leftover_silent_adapter_is_named(self) -> None:
        result, _ = self.discover(
            ArmAdapters("A", "B"),
            {"A": "arm", "B": "arm", "SPARE": None},
            candidates_after=("SPARE",),
            profiles_after={"axol"},
        )
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.silent_adapters, ("SPARE",))


class SavedAdapterEpochTest(unittest.TestCase):
    """A saved separate adapter is checked once per plug-in and per start."""

    def snapshot(
        self, attached: dict[str, tuple[str, str]], saved: ArmAdapters
    ) -> setup.AttachedHubState:
        with (
            patch.object(
                setup,
                "_attached_supported_usb_devices",
                return_value=tuple((port, key) for key, (port, _) in attached.items()),
            ),
            patch.object(
                setup,
                "_configured_profile_usb_serials",
                return_value={"axol": None, "mantis": None},
            ),
            patch.object(setup, "_configured_arm_adapters", return_value=saved),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: "C" if name == CAN_BASE else None,
            ),
            patch.object(
                setup,
                "_scan_adapters",
                return_value={
                    key: _adapter(key, port.partition("@")[0], (name,), (0,))
                    for key, (port, name) in attached.items()
                },
            ),
        ):
            return setup.attached_hub_state()

    def test_one_arm_adapter_unplugged_still_needs_a_check(self) -> None:
        state = self.snapshot(
            {"B": ("1-2@dev4", CAN_RIGHT), "C": ("1-3@dev5", CAN_BASE)},
            ArmAdapters("A", "B"),
        )
        self.assertEqual(state.candidate_count, 0)
        self.assertEqual(state.configured_profiles, frozenset())
        self.assertTrue(state.separate_arms)

        cache = app_module._CanDiscoveryCache()
        cache.observe(state)
        self.assertEqual(cache.status, "needed")
        cache.finish(state, status="ready", message=None)
        cache.observe(state)
        self.assertEqual(cache.status, "ready")

        replugged = self.snapshot(
            {"B": ("1-2@dev9", CAN_RIGHT), "C": ("1-3@dev5", CAN_BASE)},
            ArmAdapters("A", "B"),
        )
        cache.observe(replugged)
        self.assertEqual(cache.status, "needed")

    def test_jelly_alone_offers_no_arm_identification(self) -> None:
        state = self.snapshot({"C": ("1-3@dev5", CAN_BASE)}, ArmAdapters())
        self.assertFalse(state.separate_arms)
        self.assertTrue(state.validation_identity)


class EnsureSetupTest(unittest.TestCase):
    def test_moved_cables_are_saved_without_sides(self) -> None:
        def find(_hub, _mantis, *, interactive, arms_found):  # noqa: ANN001, ANN202
            arms_found.extend(["A", "C"])
            return setup.SingleBusRoles("B", None, False)

        with (
            patch.object(setup.ethernet, "bridged_interfaces", return_value=set()),
            patch.object(setup.driver, "ensure_driver"),
            patch.object(
                setup, "_attached_configured_hub_serials", return_value={"axol": None}
            ),
            patch.object(setup, "_resolve_hub_serial", return_value=None),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_find_single_serials", side_effect=find),
            patch.object(
                setup, "_configured_arm_adapters", return_value=ArmAdapters("A", "B")
            ),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: "C" if name == CAN_BASE else None,
            ),
            patch.object(setup, "_apply_setup") as apply_setup,
            self.assertRaisesRegex(RuntimeError, "left"),
        ):
            setup._ensure_setup_locked(
                hub_serial=None, wheels_serial=None, chest_serial=None
            )
        apply_setup.assert_called_once_with(None, "B", None, arms=ArmAdapters())


class _ApiCase(unittest.IsolatedAsyncioTestCase):
    """The serve API with one searched, settled set of adapters."""

    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        settings = SettingsStore(Path(directory.name) / "settings.json")
        self.robot = _Robot(state="disconnected", channels=(CAN_LEFT, CAN_RIGHT))
        self.jelly = _Jelly()
        self.runner = _Runner()
        app = _test_app(
            _Manager(), self.runner, self.robot, settings=settings, jelly=self.jelly
        )
        self.state = self.hub_state(("claim", "arm_l", "A"), separate_arms=True)
        self.outcome = "configured"
        self.misplaced = Mock(return_value=[])
        self.discover = Mock(side_effect=self.discovery)
        for patcher in (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module, "_attached_hub_state", side_effect=lambda: self.state
            ),
            patch.object(app_module, "_misplaced_interfaces", self.misplaced),
            patch.object(setup, "setup_detected_hubs", self.discover),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)
        await self.client.post("/api/can/discover")
        self.discover.reset_mock()

    @staticmethod
    def hub_state(claim: tuple[str, ...], *, separate_arms: bool):  # noqa: ANN205
        return setup.AttachedHubState(
            configured_profiles=frozenset({"axol"}),
            candidate_identities=(),
            validation_identity=(claim,),
            separate_arms=separate_arms,
        )

    def discovery(self) -> setup.HeadlessHubSetupResult:
        if self.outcome == "identify_arms":
            self.state = self.hub_state(("claim", "arm_l", ""), separate_arms=False)
        return setup.HeadlessHubSetupResult(
            self.outcome, 0, validation_identity=self.state.validation_identity
        )

    async def settled(self) -> dict:
        for _ in range(200):
            body = (await self.client.get("/api/can/interfaces")).json()
            if body["discovery"]["status"] not in ("needed", "running"):
                return body
            await asyncio.sleep(0.01)
        self.fail("discovery did not finish")


class MovedCablesApiTest(_ApiCase):
    """The real case: connecting is refused, then the arms are asked for."""

    async def test_robot_connect_is_refused_and_the_arms_are_asked_for(self) -> None:
        self.misplaced.return_value = [CAN_RIGHT, CAN_BASE]
        self.outcome = "identify_arms"
        refused = await self.client.post(
            "/api/robot/connect", json={"profile": "axol", "automatic": True}
        )
        self.assertEqual(refused.status_code, 409)
        self.assertIn("CAN cable was moved", refused.json()["error"])
        self.assertEqual(self.robot.connects, 0)

        body = await self.settled()
        self.assertEqual(body["discovery"]["status"], "identify_arms")
        self.assertTrue(body["canIdentifyArms"])
        self.discover.assert_called_once_with()

    async def test_a_healthy_connect_checks_once_and_goes_on(self) -> None:
        response = await self.client.post(
            "/api/robot/connect", json={"profile": "axol", "automatic": True}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.robot.connects, 1)
        self.misplaced.assert_called_once_with(set())
        self.discover.assert_not_called()

    async def test_a_failing_check_does_not_block(self) -> None:
        self.misplaced.side_effect = OSError("no such device")
        response = await self.client.post(
            "/api/robot/connect", json={"profile": "axol"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.robot.connects, 1)

    async def test_jelly_connect_never_asks_a_bus_the_robot_holds(self) -> None:
        self.robot._state = "connected"
        await self.client.post("/api/jelly/wheels/connect", json={"automatic": True})
        self.misplaced.assert_called_once_with({CAN_LEFT, CAN_RIGHT})
        self.assertEqual(self.jelly.connects, ["wheels"])

        self.misplaced.return_value = [CAN_BASE]
        refused = await self.client.post(
            "/api/jelly/lift/connect", json={"automatic": True}
        )
        self.assertEqual(refused.status_code, 409)
        self.assertEqual(self.jelly.connects, ["wheels"])
        await self.settled()

    async def start_teleop(self) -> httpx.Response:
        self.robot._state, self.robot._last_ping = "connected", time.time()
        return await self.client.post(
            "/api/op/start", json={"op": "teleop", "args": {}}
        )

    async def test_an_operation_stopped_by_the_check_is_refused(self) -> None:
        session = SimpleNamespace(status="error", error=wiring.CABLES_MOVED)
        with patch.object(self.runner, "start", return_value=session):
            refused = await self.start_teleop()
        self.assertEqual(refused.status_code, 409, refused.text)
        self.assertEqual(refused.json()["error"], wiring.CABLES_MOVED)
        await self.settled()
        self.discover.assert_called_once_with()

    async def test_motors_missing_because_a_cable_moved(self) -> None:
        fault = {"arm": "right", "joint": "ELBOW", "problem": "unreachable"}
        with patch.object(self.robot, "motor_faults", return_value=[fault]):
            plain = await self.start_teleop()
            self.assertIn("unreachable", plain.json()["error"])
            self.discover.assert_not_called()
            self.misplaced.return_value = [CAN_RIGHT]
            moved = await self.start_teleop()
        self.assertEqual(moved.json()["error"], wiring.CABLES_MOVED)
        self.assertEqual(self.robot.releases, self.robot.reacquires)
        self.assertEqual(self.runner.starts, 0)
        await self.settled()
        self.discover.assert_called_once_with()

    async def test_without_root_the_operator_is_sent_to_can_setup(self) -> None:
        self.misplaced.return_value = [CAN_RIGHT]
        with patch.object(app_module.os, "geteuid", return_value=1000):
            refused = await self.client.post(
                "/api/robot/connect", json={"profile": "axol"}
            )
            body = (await self.client.get("/api/can/interfaces")).json()
        self.assertEqual(refused.json()["error"], wiring.CABLES_MOVED_RUN_SETUP)
        self.assertFalse(body["canIdentifyArms"])
        self.discover.assert_not_called()

    async def test_the_button_is_offered_only_for_separate_arms(self) -> None:
        body = (await self.client.get("/api/can/interfaces")).json()
        self.assertTrue(body["canIdentifyArms"])
        self.state = self.hub_state(("claim", "axol", "HUB"), separate_arms=False)
        body = (await self.client.get("/api/can/interfaces")).json()
        self.assertFalse(body["canIdentifyArms"])

    async def test_identifying_with_a_connected_link_or_a_running_operation(
        self,
    ) -> None:
        self.robot._state = "connected"
        disconnects = self.robot.disconnects
        with patch.object(setup, "identify_arms", return_value=None) as identify:
            started = await self.client.post("/api/can/identify-arms")
            self.assertEqual(started.status_code, 200)
            for _ in range(200):
                state = (await self.client.get("/api/can/identify-arms")).json()
                if state["phase"] == "timeout":
                    break
                await asyncio.sleep(0.01)
            identify.assert_called_once()
            self.assertEqual(self.robot.disconnects, disconnects + 1)

            self.runner.running = True
            busy = await self.client.post("/api/can/identify-arms")
        self.assertEqual(busy.status_code, 409)
        self.assertIn("Stop the running operation", busy.json()["error"])
        self.assertFalse(busy.json()["retryable"])


class SilentAdapterPayloadTest(unittest.TestCase):
    def test_only_the_end_of_the_serial_leaves_the_host(self) -> None:
        state = test_can_discovery._state(validation=(("usb", "1-1", "FAKE00001234"),))
        cache = app_module._CanDiscoveryCache()
        cache.finish(
            state, status="partial", message=None, silent_adapters=("FAKE00001234",)
        )
        self.assertEqual(cache.payload()["silentAdapters"], ["1234"])
        cache.finish(state, status="configured", message=None)
        self.assertNotIn("silentAdapters", cache.payload())


class RunnerWiringTest(unittest.TestCase):
    def start(self, misplaced: Mock, args: dict, config: SimpleNamespace):  # noqa: ANN202
        self.robot = _Robot()
        self.jelly = _Jelly({"wheels": "connected", "lift": "connected"})
        runner = OperationRunner(
            robot_link=self.robot,
            jelly_link=self.jelly,
            misplaced_interfaces=misplaced,
        )
        with (
            patch.object(runner, "_build_config", return_value=config),
            patch.object(runner, "_attach_cameras_to_teleop"),
            patch.object(runner, "_run_thread") as work,
            patch.object(runner, "_run_async"),
        ):
            session = runner.start("teleop", args)
            if runner._thread is not None:
                runner._thread.join(5)
        return session, work

    def test_a_run_does_not_start_on_moved_cables(self) -> None:
        session, work = self.start(
            Mock(return_value=[CAN_RIGHT]), {}, SimpleNamespace(sim=False)
        )
        self.assertEqual(session.status, "error")
        self.assertEqual(session.error, wiring.CABLES_MOVED)
        work.assert_not_called()
        # Both links take their buses back.
        self.assertEqual((self.robot.releases, self.robot.reacquires), (1, 1))
        self.assertEqual((self.jelly.releases, self.jelly.reacquires), (1, 1))

    def test_a_simulated_run_is_not_checked(self) -> None:
        misplaced = Mock(return_value=[CAN_RIGHT])
        session, _ = self.start(misplaced, {"sim": True}, SimpleNamespace(sim=True))
        self.assertNotEqual(session.status, "error", session.error)
        misplaced.assert_not_called()


class StoppedSetupTest(unittest.TestCase):
    def test_ctrl_c_ends_with_one_line(self) -> None:
        for during in ("probe", "wait"):
            output = io.StringIO()
            with self.subTest(during=during), contextlib.redirect_stdout(output):
                with (
                    patch.object(
                        setup,
                        "_global_setup_lock",
                        return_value=contextlib.nullcontext(),
                    ),
                    patch.object(setup, "_watch_arms", side_effect=KeyboardInterrupt),
                    patch.object(
                        setup,
                        "_run_locked",
                        side_effect=KeyboardInterrupt
                        if during == "probe"
                        else lambda _args: setup._identify_arms_in_terminal(
                            ["A", "B"], ArmAdapters(), interactive=False
                        ),
                    ),
                    patch.object(setup, "_apply_setup") as apply_setup,
                    self.assertRaises(SystemExit) as stopped,
                ):
                    setup.run()
                self.assertEqual(stopped.exception.code, 130)
                apply_setup.assert_not_called()
            lines = output.getvalue().strip().splitlines()
            self.assertTrue(lines[-1].startswith("Stopped"), lines)


if __name__ == "__main__":
    unittest.main()


class SilentArmsKeepJellyTest(_ApiCase):
    """Arms without power must not cost Jelly the link it already has."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.outcome = "unidentified"
        self.state = self.hub_state(("claim", "arm_l", "A2"), separate_arms=True)
        await self.client.post("/api/can/discover")
        self.discover.reset_mock()
        presence = patch.object(
            app_module,
            "device_presence",
            side_effect=lambda device: {
                "channel": self.jelly.channels[device],
                "present": True,
                "up": True,
            },
        )
        presence.start()
        self.addCleanup(presence.stop)

    def discovery(self) -> setup.HeadlessHubSetupResult:
        if self.outcome == "unidentified":
            return setup.HeadlessHubSetupResult(
                "unidentified", 0, validation_identity=self.state.validation_identity
            )
        return super().discovery()

    async def connect(self, device: str) -> None:
        response = await self.client.post(f"/api/jelly/{device}/connect")
        self.assertEqual(response.status_code, 200, response.text)

    async def test_wheels_and_lift_stay_connected_together(self) -> None:
        self.jelly.answering = {"wheels", "lift"}
        await self.connect("wheels")
        await self.connect("lift")
        self.assertEqual(
            self.jelly.states, {"wheels": "connected", "lift": "connected"}
        )
        self.discover.assert_not_called()

    async def test_the_lift_survives_wheels_without_motor_power(self) -> None:
        self.jelly.answering = {"lift"}
        await self.connect("lift")
        await self.connect("wheels")
        self.assertEqual(self.jelly.states["lift"], "connected")
        self.discover.assert_not_called()

    async def test_the_arms_stay_blocked(self) -> None:
        self.jelly.answering = {"wheels", "lift"}
        await self.connect("wheels")
        response = await self.client.post("/api/robot/connect")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.robot.connects, 0)

    async def test_a_silent_jelly_is_still_searched_for(self) -> None:
        await self.connect("wheels")
        self.discover.assert_called_once_with()

    async def test_the_other_bus_says_nothing_about_this_one(self) -> None:
        self.jelly.channels["lift"] = CAN_CHEST
        self.jelly.states["wheels"] = "connected"
        self.jelly.answering = {"wheels"}
        await self.connect("lift")
        self.discover.assert_called_once_with()

    async def test_an_unassigned_adapter_may_carry_the_silent_device(self) -> None:
        self.state = replace(self.state, candidate_identities=(("usb-9", "NEW"),))
        await self.client.post("/api/can/discover")
        self.discover.reset_mock()
        self.jelly.states["wheels"] = "connected"
        self.jelly.answering = {"wheels"}
        await self.connect("lift")
        self.discover.assert_called_once_with()

    async def test_new_hardware_is_always_searched(self) -> None:
        self.jelly.answering = {"wheels", "lift"}
        self.state = self.hub_state(("claim", "arm_l", "A3"), separate_arms=True)
        await self.connect("wheels")
        self.discover.assert_called_once_with()
