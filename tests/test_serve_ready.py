"""The keep-ready supervisor: when it brings Teleop up, and when it stands aside."""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import os
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

from almond_axol.cli import serve as serve_cli
from almond_axol.serve import app as app_module
from almond_axol.serve import ready
from almond_axol.serve.manager import Session
from almond_axol.serve.ready import ReadyHooks, ReadyKeeper, streaming_camera_spec
from almond_axol.serve.runner import OperationRunner
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401
from tests.test_serve_session_reservation import (
    _hub_state,
    _Jelly,
    _Manager,
    _Robot,
    _Runner,
    _Settings,
    _test_app,
    _Updater,
)

_INSTALL_SCRIPT = (
    Path(__file__).resolve().parents[1] / "web" / "app" / "public" / "install"
).read_text()


class _World:
    """A fake server: the state the keeper reads and the steps it drives."""

    def __init__(self) -> None:
        self.now = 0.0
        self.running = False
        self.phase: str | None = None
        self.session = False
        self.updating = False
        self.lockout = False
        self.profile = "axol"
        # The reason each step fails with, or None when it works.
        self.discover_reason: str | None = None
        self.connect_reason: str | None = None
        self.start_reason: str | None = None
        self.jelly_error: Exception | None = None
        self.calls: list[str] = []
        # Runs between the keeper's steps, as another request would.
        self.during_start: Any = None

    def clock(self) -> float:
        return self.now

    async def discover(self) -> str | None:
        self.calls.append("discover")
        return self.discover_reason

    async def connect_robot(self) -> str | None:
        self.calls.append("connect_robot")
        return self.connect_reason

    async def connect_jelly(self) -> None:
        self.calls.append("connect_jelly")
        if self.jelly_error is not None:
            raise self.jelly_error

    async def start_teleop(self) -> str | None:
        self.calls.append("start_teleop")
        if self.during_start is not None:
            self.during_start()
        if self.start_reason is not None:
            return self.start_reason
        self.running = True
        self.phase = "ready"
        return None

    async def stop(self) -> None:
        self.calls.append("stop")
        self.running = False
        self.phase = None

    def end_run(self) -> None:
        """The operation ends without a Stop (an error, motor power lost)."""
        self.running = False
        self.phase = None

    def hooks(self) -> ReadyHooks:
        return ReadyHooks(
            operation_running=lambda: self.running or self.lockout,
            teleop_phase=lambda: self.phase,  # type: ignore[arg-type,return-value]
            session_active=lambda: self.session,
            updating=lambda: self.updating,
            lockout=lambda: self.lockout,
            hardware_profile=lambda: self.profile,
            discover=self.discover,
            connect_robot=self.connect_robot,
            connect_jelly=self.connect_jelly,
            start_teleop=self.start_teleop,
            stop=self.stop,
        )

    def keeper(self, *, enabled: bool = True) -> ReadyKeeper:
        return ReadyKeeper(self.hooks(), enabled=enabled, clock=self.clock)


_FULL_BRING_UP = ["discover", "connect_robot", "connect_jelly", "start_teleop"]


class ReadyKeeperDecisionTest(unittest.IsolatedAsyncioTestCase):
    async def test_starts_teleop_when_nothing_blocks_it(self) -> None:
        world = _World()
        keeper = world.keeper()
        self.assertEqual(keeper.status()["state"], "starting")

        await keeper.tick()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertEqual(
            keeper.status(),
            {"enabled": True, "paused": False, "state": "ready", "message": None},
        )

    async def test_a_disabled_keeper_never_touches_the_hardware(self) -> None:
        world = _World()
        keeper = world.keeper(enabled=False)

        await keeper.tick()
        keeper.start()

        self.assertEqual(world.calls, [])
        self.assertIsNone(keeper._task)
        self.assertEqual(
            keeper.status(),
            {"enabled": False, "paused": False, "state": "off", "message": None},
        )

    async def test_does_nothing_while_an_operation_runs(self) -> None:
        world = _World()
        world.running = True
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(world.calls, [])
        status = keeper.status()
        self.assertEqual(status["state"], "waiting")
        self.assertEqual(status["message"], ready.MSG_OTHER_OPERATION)

    async def test_reports_a_teleop_that_is_still_starting(self) -> None:
        world = _World()
        world.running = True
        world.phase = "starting"
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(keeper.status()["state"], "starting")
        world.phase = "stopping"
        self.assertEqual(keeper.status()["message"], ready.MSG_STOPPING)

    async def test_skips_while_something_else_owns_the_hardware(self) -> None:
        cases = {
            "session": ready.MSG_SESSION,
            "updating": ready.MSG_UPDATING,
            "lockout": ready.MSG_LOCKOUT,
        }
        for attribute, message in cases.items():
            with self.subTest(attribute):
                world = _World()
                setattr(world, attribute, True)
                keeper = world.keeper()

                await keeper.tick()

                self.assertEqual(world.calls, [])
                status = keeper.status()
                self.assertEqual(status["state"], "waiting")
                self.assertEqual(status["message"], message)

                setattr(world, attribute, False)
                await keeper.tick()
                self.assertEqual(world.calls, _FULL_BRING_UP)

    async def test_skips_while_mantis_is_the_active_device(self) -> None:
        world = _World()
        world.profile = "mantis"
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status()["message"], ready.MSG_MANTIS)

    async def test_stop_pauses_and_start_resumes(self) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.calls.clear()

        # The operator's Stop: the run ends, and the keeper leaves it ended.
        keeper.pause()
        world.end_run()
        world.now += 600.0
        await keeper.tick()
        await keeper.tick()

        self.assertEqual(world.calls, [])
        self.assertEqual(
            keeper.status(),
            {"enabled": True, "paused": True, "state": "paused", "message": None},
        )

        keeper.resume()
        await keeper.tick()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_backs_off_after_a_failed_attempt(self) -> None:
        world = _World()
        world.connect_reason = "Axol isn't answering. Turn on its power."
        keeper = world.keeper()

        attempts: list[float] = []
        for _ in range(200):
            before = len(world.calls)
            await keeper.tick()
            if len(world.calls) > before:
                attempts.append(world.now)
            world.now += 1.0

        gaps = [b - a for a, b in zip(attempts, attempts[1:])]
        self.assertEqual(gaps[:4], [5.0, 10.0, 20.0, 30.0])
        self.assertTrue(all(gap == 30.0 for gap in gaps[3:]))
        self.assertNotIn("start_teleop", world.calls)
        status = keeper.status()
        self.assertEqual(status["state"], "waiting")
        self.assertEqual(status["message"], world.connect_reason)

    async def test_a_failed_start_is_retried_and_then_clears_its_message(self) -> None:
        world = _World()
        world.start_reason = "Motor fault: left elbow (stall). Fix it before starting."
        keeper = world.keeper()

        await keeper.tick()
        self.assertEqual(keeper.status()["message"], world.start_reason)

        world.start_reason = None
        world.now += 4.0
        await keeper.tick()
        self.assertEqual(world.calls.count("start_teleop"), 1)
        world.now += 1.0
        await keeper.tick()

        self.assertEqual(world.calls.count("start_teleop"), 2)
        self.assertEqual(
            keeper.status(),
            {"enabled": True, "paused": False, "state": "ready", "message": None},
        )

    async def test_a_run_that_ends_by_itself_is_started_again(self) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.now += 300.0
        await keeper.tick()
        world.calls.clear()

        world.end_run()
        await keeper.tick()

        # Not a pause, but not an instant restart either.
        self.assertEqual(world.calls, [])
        status = keeper.status()
        self.assertFalse(status["paused"])
        self.assertEqual(status["state"], "waiting")
        self.assertEqual(status["message"], ready.MSG_RUN_ENDED)

        world.now += 5.0
        await keeper.tick()
        self.assertEqual(world.calls, _FULL_BRING_UP)

    async def test_runs_that_keep_ending_early_wait_longer(self) -> None:
        world = _World()
        keeper = world.keeper()
        waits: list[float] = []
        for _ in range(4):
            started = world.calls.count("start_teleop")
            waited = 0.0
            while world.calls.count("start_teleop") == started:
                await keeper.tick()
                if world.calls.count("start_teleop") == started:
                    world.now += 1.0
                    waited += 1.0
            waits.append(waited)
            world.now += 1.0
            world.end_run()

        self.assertEqual(waits, [0.0, 5.0, 10.0, 20.0])

    async def test_a_silent_jelly_does_not_keep_teleop_from_starting(self) -> None:
        world = _World()
        world.jelly_error = RuntimeError("lift did not answer")
        keeper = world.keeper()

        with self.assertLogs(ready._logger, level="WARNING"):
            await keeper.tick()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_a_stop_during_the_start_wins(self) -> None:
        world = _World()
        keeper = world.keeper()
        world.during_start = keeper.pause

        await keeper.tick()

        self.assertEqual(world.calls, [*_FULL_BRING_UP, "stop"])
        self.assertFalse(world.running)
        self.assertEqual(keeper.status()["state"], "paused")

    async def test_stands_aside_when_an_update_begins_mid_attempt(self) -> None:
        world = _World()
        original = world.connect_robot
        updates = iter([True])

        async def connect_then_update() -> str | None:
            reason = await original()
            # An update begins while the first attempt is connecting.
            world.updating = next(updates, world.updating)
            return reason

        keeper = ReadyKeeper(
            dataclasses.replace(world.hooks(), connect_robot=connect_then_update),
            clock=world.clock,
            enabled=True,
        )

        await keeper.tick()

        self.assertEqual(world.calls, ["discover", "connect_robot"])
        self.assertEqual(keeper.status()["message"], ready.MSG_UPDATING)
        # Standing aside is not a failure: no delay once the update is over.
        world.updating = False
        await keeper.tick()
        self.assertEqual(world.calls[-1], "start_teleop")

    async def test_prepare_runs_the_bring_up_without_starting(self) -> None:
        world = _World()
        # Off or on, the steps are the same: an operator's Start asks for them.
        keeper = world.keeper(enabled=False)

        self.assertIsNone(await keeper.prepare())
        self.assertEqual(world.calls, ["discover", "connect_robot", "connect_jelly"])
        self.assertFalse(world.running)

        world.calls.clear()
        world.connect_reason = "Axol isn't plugged in. Check its USB cable."
        self.assertEqual(await keeper.prepare(), world.connect_reason)
        self.assertEqual(world.calls, ["discover", "connect_robot"])

    async def test_an_attempt_waits_for_an_operators_start(self) -> None:
        world = _World()
        keeper = world.keeper()

        # An operator's Start holds the lock across its bring-up and start.
        await keeper.lock.acquire()
        tick = asyncio.create_task(keeper.tick())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status()["state"], "starting")
        world.running = True
        world.phase = "ready"
        keeper.lock.release()
        await tick

        # The operator's run is up: nothing to connect or start a second time.
        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_never_raises(self) -> None:
        world = _World()

        async def broken() -> str | None:
            raise RuntimeError("udev went away")

        def broken_read() -> bool:
            raise OSError("settings unreadable")

        for name, replacement in (
            ("discover", broken),
            ("session_active", broken_read),
        ):
            with self.subTest(name):
                keeper = ReadyKeeper(
                    dataclasses.replace(world.hooks(), **{name: replacement}),
                    enabled=True,
                    clock=world.clock,
                )
                with self.assertLogs(ready._logger, level="ERROR"):
                    await keeper.tick()
                    status = keeper.status()

                self.assertEqual(status["state"], "waiting")
                self.assertEqual(status["message"], ready.MSG_UNEXPECTED)
                self.assertFalse(world.running)

    async def test_the_loop_runs_until_closed(self) -> None:
        world = _World()
        keeper = ReadyKeeper(
            world.hooks(), enabled=True, clock=world.clock, tick_s=0.001
        )

        keeper.start()
        keeper.start()  # a second start must not add a second loop
        for _ in range(200):
            if world.running:
                break
            await asyncio.sleep(0.001)
        await keeper.close()
        await keeper.close()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertIsNone(keeper._task)


class StreamingCameraSpecTest(unittest.TestCase):
    def test_streaming_is_forced_on_for_every_assigned_camera(self) -> None:
        saved = {
            "serials": {"overhead": 41234567, "left_arm": "51234567", "right_arm": ""},
            "stream_resolution": "off",
            "record_resolution": "HD1200",
            "stream": {"overhead": False, "left_arm": "left", "right_arm": False},
            "record": {"overhead": "both"},
        }
        before = copy.deepcopy(saved)

        spec = streaming_camera_spec(saved)

        assert spec is not None
        self.assertEqual(saved, before)  # the saved spec is left as it was
        self.assertEqual(spec["stream_resolution"], ready.DEFAULT_STREAM_RESOLUTION)
        # A switched-off camera streams, an eye choice is kept, and a slot
        # with no camera stays as saved.
        self.assertEqual(
            spec["stream"], {"overhead": True, "left_arm": "left", "right_arm": False}
        )
        self.assertEqual(spec["record_resolution"], "HD1200")
        self.assertEqual(spec["record"], {"overhead": "both"})

    def test_a_saved_streaming_resolution_is_kept(self) -> None:
        spec = streaming_camera_spec(
            {"serials": {"overhead": 1}, "stream_resolution": "HD1200"}
        )
        assert spec is not None
        self.assertEqual(spec["stream_resolution"], "HD1200")
        self.assertEqual(spec["stream"], {})

    def test_the_older_resolution_key_still_names_the_stream(self) -> None:
        spec = streaming_camera_spec(
            {"serials": {"overhead": 1}, "resolution": "HD1080"}
        )
        assert spec is not None
        self.assertEqual(spec["stream_resolution"], "HD1080")

    def test_no_saved_spec_stays_empty(self) -> None:
        self.assertIsNone(streaming_camera_spec(None))
        self.assertEqual(streaming_camera_spec({}), {})

    def test_the_runner_streams_every_camera_of_the_derived_spec(self) -> None:
        saved = {
            "serials": {"overhead": 41234567, "left_arm": 51234567},
            "stream_resolution": "off",
            "stream": {"left_arm": False},
        }
        runner = OperationRunner()
        cfg = type("Cfg", (), {"cameras": None, "resolution": None})()
        session = Session("teleop", {})

        with patch("almond_axol.serve.runner.stereo_serials", return_value=set()):
            # As saved, nothing streams.
            runner._attach_cameras_to_teleop(
                cfg, runner._camera_spec_for_profile(saved, mantis=False), session
            )
            self.assertIsNone(cfg.cameras)

            runner._attach_cameras_to_teleop(
                cfg,
                runner._camera_spec_for_profile(
                    streaming_camera_spec(saved), mantis=False
                ),
                session,
            )

        self.assertEqual(cfg.cameras, {"overhead": 41234567, "left_arm": 51234567})
        self.assertEqual(cfg.resolution, ready.DEFAULT_STREAM_RESOLUTION)


class _OpRunner(_Runner):
    """The API test runner, plus the calls the status and stop routes make."""

    def __init__(self) -> None:
        super().__init__()
        self.stops = 0
        self.started: list[tuple[str, dict[str, Any], Any]] = []

    def start(self, command: str, args: dict[str, Any], **kwargs: Any) -> Session:
        if self.running:
            # As the real runner refuses a second operation.
            raise RuntimeError("an operation is already running")
        self.started.append((command, dict(args), kwargs.get("cameras")))
        return super().start(command, args, **kwargs)

    def hardware_cleanup_lockout(self) -> bool:
        return False

    def policy_state(self) -> None:
        return None

    def arms_need_stop_choice(self) -> bool:
        return False

    def stop(self, _arms: str | None = None) -> Session | None:
        self.stops += 1
        if self.session is not None and self.running:
            self.running = False
            self.session.status = "exited"
        return self.session


class _KeepReadyUpdater(_Updater):
    updating = False


class _CameraSettings(_Settings):
    def __init__(self, cameras: dict[str, Any] | None = None) -> None:
        super().__init__()
        self._cameras = cameras

    def cameras(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._cameras)


class _FaultedRobot(_Robot):
    """A connected link whose motors report these faults."""

    def __init__(self, faults: list[dict[str, Any]], reachable: int) -> None:
        super().__init__()
        self.faults = faults
        self.reachable = reachable

    def status(self) -> dict[str, Any]:
        return {
            **super().status(),
            "faults": self.faults,
            "reachableCount": self.reachable,
        }

    def motor_faults(self) -> list[dict[str, Any]]:
        return self.faults


def _keep_ready_app(
    runner: _OpRunner,
    *,
    robot: _Robot | None = None,
    settings: _Settings | None = None,
    updater: _Updater | None = None,
    keep_ready: bool = True,
) -> Any:
    def create(*args: Any, **kwargs: Any) -> Any:
        return _real_create_app(*args, keep_ready=keep_ready, **kwargs)

    _real_create_app = app_module.create_app
    with (
        patch.object(app_module, "create_app", side_effect=create),
        # The startup hook would start the real Bluetooth battery poll.
        patch.object(app_module, "BatteryLink"),
    ):
        return _test_app(
            _Manager(),
            runner,
            robot=robot,
            settings=settings or _CameraSettings(),
            updater=updater or _KeepReadyUpdater(lambda: True),
            jelly=_Jelly(),
        )


def _keeper_loop_hook(app: Any) -> Any:
    """The startup hook that starts the keeper's loop."""
    return app.router.on_startup[-1]


class KeepReadyApiTest(unittest.IsolatedAsyncioTestCase):
    def _client(self, app: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    def _hardware(self) -> Any:
        """Axol's hub attached and already identified; no Jelly."""
        return patch.multiple(
            app_module,
            _list_can_interfaces=lambda: [
                {"name": "can-left", "up": True},
                {"name": "can-right", "up": True},
            ],
            _attached_hub_state=lambda: _hub_state({"axol"}),
            device_presence=lambda device: {
                "channel": "can_alm_axol_b",
                "present": False,
                "up": False,
            },
        )

    async def test_keeper_is_off_by_default(self) -> None:
        runner = _OpRunner()
        app = _test_app(_Manager(), runner)

        async with self._client(app) as client:
            body = (await client.get("/api/op/status")).json()

        self.assertEqual(
            body["keepReady"],
            {"enabled": False, "paused": False, "state": "off", "message": None},
        )
        # Every key the page already reads is still there.
        self.assertEqual(
            {"running", "session", "policy", "lockout", "keepReady"}, set(body)
        )
        self.assertEqual(runner.starts, 0)

    async def test_status_reports_the_keeper_and_stop_pauses_it(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner)

        async with self._client(app) as client:
            first = (await client.get("/api/op/status")).json()["keepReady"]
            # Nothing is running, and Stop still means "stay stopped".
            stopped = await client.post("/api/op/stop")
            paused = (await client.get("/api/op/status")).json()["keepReady"]
            started = await client.post(
                "/api/op/start", json={"op": "teleop", "args": {"sim": True}}
            )
            resumed = (await client.get("/api/op/status")).json()["keepReady"]

        self.assertEqual(
            first,
            {"enabled": True, "paused": False, "state": "starting", "message": None},
        )
        self.assertEqual(stopped.status_code, 404)
        self.assertEqual(
            paused,
            {"enabled": True, "paused": True, "state": "paused", "message": None},
        )
        self.assertEqual(started.status_code, 200)
        # A sim run is not Axol standing ready.
        self.assertEqual(
            resumed,
            {
                "enabled": True,
                "paused": False,
                "state": "waiting",
                "message": ready.MSG_OTHER_OPERATION,
            },
        )

    async def test_a_stop_that_only_asks_does_not_pause(self) -> None:
        runner = _OpRunner()
        runner.arms_need_stop_choice = lambda: True  # type: ignore[method-assign]
        app = _keep_ready_app(runner)

        async with self._client(app) as client:
            asked = await client.post("/api/op/stop", json={"arms": "ask"})
            status = (await client.get("/api/op/status")).json()["keepReady"]

        self.assertEqual(asked.json(), {"needsChoice": True})
        self.assertFalse(status["paused"])
        self.assertEqual(runner.stops, 0)

    async def test_the_keeper_connects_axol_and_starts_teleop(self) -> None:
        cameras = {
            "serials": {"overhead": 41234567},
            "stream_resolution": "off",
            "stream": {"overhead": False},
        }
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot, settings=_CameraSettings(cameras))

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                status = (await client.get("/api/op/status")).json()

        # The saved spec is passed to no one: the start derives the run's own.
        self.assertEqual(robot.connects, 1)
        self.assertEqual(len(runner.started), 1)
        command, args, sent_cameras = runner.started[0]
        self.assertEqual(command, "teleop")
        self.assertIs(args["sim"], False)
        self.assertEqual(sent_cameras["stream"], {"overhead": True})
        self.assertEqual(
            sent_cameras["stream_resolution"], ready.DEFAULT_STREAM_RESOLUTION
        )
        self.assertEqual(
            status["keepReady"],
            {"enabled": True, "paused": False, "state": "ready", "message": None},
        )

    async def test_the_keeper_respects_a_manual_disconnect(self) -> None:
        runner = _OpRunner()
        robot = _Robot()
        app = _keep_ready_app(runner, robot=robot)

        with self._hardware():
            async with self._client(app) as client:
                disconnected = await client.post("/api/robot/disconnect")
                await app.state.keep_ready.tick()
                status = (await client.get("/api/op/status")).json()["keepReady"]

        self.assertEqual(disconnected.status_code, 200)
        self.assertEqual(robot.connects, 0)
        self.assertEqual(runner.starts, 0)
        self.assertEqual(status["state"], "waiting")
        self.assertEqual(
            status["message"], "Axol was disconnected by hand. Connect it again."
        )

    async def test_the_keeper_waits_for_axol_to_be_plugged_in(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot)

        with (
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=_hub_state()),
        ):
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                status = (await client.get("/api/op/status")).json()["keepReady"]

        self.assertEqual(robot.connects, 0)
        self.assertEqual(runner.starts, 0)
        self.assertEqual(
            status["message"], "Axol isn't plugged in. Check its USB cable."
        )

    async def test_the_keeper_does_not_start_over_a_motor_fault(self) -> None:
        silent = {"arm": "left", "joint": "ELBOW", "problem": "unreachable"}
        hot = {"arm": "right", "joint": "WRIST_1", "problem": "over temperature"}
        cases = (
            ([silent], 0, "Axol isn't answering. Turn on its power."),
            (
                [silent],
                7,
                "Some of Axol's motors aren't answering. Check their power.",
            ),
            (
                [hot],
                15,
                "Motor fault: right wrist_1 (over temperature). "
                "Fix it before starting.",
            ),
        )
        for faults, reachable, message in cases:
            with self.subTest(message):
                runner = _OpRunner()
                app = _keep_ready_app(runner, robot=_FaultedRobot(faults, reachable))

                with self._hardware():
                    await app.state.keep_ready.tick()
                    async with self._client(app) as client:
                        status = (await client.get("/api/op/status")).json()

                self.assertEqual(runner.starts, 0)
                self.assertEqual(status["keepReady"]["state"], "waiting")
                self.assertEqual(status["keepReady"]["message"], message)

    async def test_the_keeper_does_not_start_during_an_update(self) -> None:
        runner = _OpRunner()
        updater = _KeepReadyUpdater(lambda: True)
        updater.updating = True
        app = _keep_ready_app(runner, updater=updater)

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                status = (await client.get("/api/op/status")).json()["keepReady"]

        self.assertEqual(runner.starts, 0)
        self.assertEqual(status["message"], ready.MSG_UPDATING)

    async def test_the_loop_starts_with_the_server_and_ends_first(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner)
        keeper = app.state.keep_ready

        with self._hardware():
            await _keeper_loop_hook(app)()
            task = keeper._task
            self.assertIsNotNone(task)
            for _ in range(500):
                if runner.starts:
                    break
                await asyncio.sleep(0.005)
            await app.router.on_shutdown[-1]()

        self.assertEqual(runner.starts, 1)
        self.assertTrue(task.done())


class PrepareStartApiTest(unittest.IsolatedAsyncioTestCase):
    """``prepare`` on ``POST /api/op/start``, with the keeper off."""

    _TELEOP = {"op": "teleop", "args": {}, "prepare": True}

    def _client(self, app: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    _hardware = KeepReadyApiTest._hardware

    async def test_prepare_connects_axol_then_starts(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot, keep_ready=False)

        with self._hardware():
            async with self._client(app) as client:
                response = await client.post("/api/op/start", json=self._TELEOP)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["command"], "teleop")
        self.assertEqual(robot.connects, 1)
        self.assertEqual(runner.starts, 1)

    async def test_without_prepare_a_closed_link_refuses_the_start(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot, keep_ready=False)

        with self._hardware():
            async with self._client(app) as client:
                response = await client.post(
                    "/api/op/start", json={"op": "teleop", "args": {}}
                )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(robot.connects, 0)
        self.assertEqual(runner.starts, 0)

    async def test_a_failed_prepare_answers_why_and_starts_nothing(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot, keep_ready=False)

        with (
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=_hub_state()),
        ):
            async with self._client(app) as client:
                response = await client.post("/api/op/start", json=self._TELEOP)

        self.assertEqual(response.status_code, 409)
        self.assertEqual(
            response.json(), {"error": "Axol isn't plugged in. Check its USB cable."}
        )
        self.assertEqual(robot.connects, 0)
        self.assertEqual(runner.starts, 0)

    async def test_prepare_does_not_start_over_a_motor_fault(self) -> None:
        hot = {"arm": "right", "joint": "WRIST_1", "problem": "over temperature"}
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_FaultedRobot([hot], 15), keep_ready=False)

        with self._hardware():
            async with self._client(app) as client:
                response = await client.post("/api/op/start", json=self._TELEOP)

        self.assertEqual(response.status_code, 409)
        self.assertIn("Motor fault", response.json()["error"])
        self.assertEqual(runner.starts, 0)

    async def test_prepare_is_ignored_for_a_sim_run(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot, keep_ready=False)

        # No hardware at all: a prepare would answer 409.
        with (
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=_hub_state()),
        ):
            async with self._client(app) as client:
                response = await client.post(
                    "/api/op/start",
                    json={"op": "teleop", "args": {"sim": True}, "prepare": True},
                )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(robot.connects, 0)
        self.assertEqual(runner.starts, 1)

    async def test_prepare_answers_the_teleop_that_is_already_running(self) -> None:
        runner = _OpRunner()
        robot = _Robot()
        app = _keep_ready_app(runner, robot=robot, keep_ready=False)

        with self._hardware():
            async with self._client(app) as client:
                first = await client.post("/api/op/start", json=self._TELEOP)
                again = await client.post("/api/op/start", json=self._TELEOP)
                other = await client.post(
                    "/api/op/start", json={"op": "gravity-comp", "prepare": True}
                )

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["id"], first.json()["id"])
        self.assertEqual(runner.starts, 1)
        # Another operation still gets the usual refusal.
        self.assertEqual(other.status_code, 409)

    async def test_a_start_waits_for_the_keepers_attempt_and_takes_its_run(
        self,
    ) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot)
        keeper = app.state.keep_ready
        gate = asyncio.Event()
        connect = robot.connect

        def slow_connect() -> dict[str, Any]:
            # The keeper is mid-attempt here when the operator presses Start.
            asyncio.run_coroutine_threadsafe(_set(gate), loop).result(1.0)
            release.wait(timeout=5.0)
            return connect()

        async def _set(event: asyncio.Event) -> None:
            event.set()

        loop = asyncio.get_running_loop()
        release = threading.Event()
        robot.connect = slow_connect  # type: ignore[method-assign]

        with self._hardware():
            async with self._client(app) as client:
                attempt = asyncio.create_task(keeper.tick())
                await asyncio.wait_for(gate.wait(), 5.0)
                pressed = asyncio.create_task(
                    client.post("/api/op/start", json=self._TELEOP)
                )
                await asyncio.sleep(0.05)
                self.assertFalse(pressed.done())
                release.set()
                await attempt
                response = await pressed

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(robot.connects, 1)
        self.assertEqual(runner.starts, 1)
        self.assertEqual(response.json()["id"], runner.session.id)


class TeleopCameraSpecApiTest(unittest.IsolatedAsyncioTestCase):
    """Teleop started without a camera spec streams every assigned camera."""

    _SAVED = {
        "serials": {"overhead": 41234567, "left_arm": 51234567},
        "stream_resolution": "off",
        "record_resolution": "HD1200",
        "stream": {"left_arm": False},
    }

    async def _start(self, body: dict[str, Any]) -> tuple[Any, _OpRunner]:
        runner = _OpRunner()
        app = _keep_ready_app(
            runner, settings=_CameraSettings(self._SAVED), keep_ready=False
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.post("/api/op/start", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response, runner

    async def test_a_teleop_start_without_cameras_streams_them_all(self) -> None:
        _, runner = await self._start({"op": "teleop", "args": {"sim": True}})

        _command, _args, cameras = runner.started[0]
        self.assertEqual(cameras["stream_resolution"], ready.DEFAULT_STREAM_RESOLUTION)
        self.assertEqual(cameras["stream"], {"left_arm": True})
        self.assertEqual(cameras["record_resolution"], "HD1200")

    async def test_a_camera_spec_in_the_request_is_left_alone(self) -> None:
        sent = {"serials": {"overhead": 41234567}, "stream_resolution": "off"}

        _, runner = await self._start(
            {"op": "teleop", "args": {"sim": True}, "cameras": sent}
        )

        self.assertEqual(runner.started[0][2], sent)

    async def test_other_operations_keep_the_saved_spec_as_it_is(self) -> None:
        _, runner = await self._start({"op": "gravity-comp", "args": {"sim": True}})

        # The runner falls back to the saved spec by itself.
        self.assertIsNone(runner.started[0][2])


class KeepReadyCliTest(unittest.TestCase):
    def _parse(self, *argv: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        serve_cli.add_parser(parser.add_subparsers(dest="command", required=True))
        return parser.parse_args(["serve", *argv])

    def test_flag_defaults_to_deciding_by_how_serve_was_started(self) -> None:
        self.assertIsNone(self._parse().keep_ready)
        self.assertIs(self._parse("--keep-ready").keep_ready, True)
        self.assertIs(self._parse("--no-keep-ready").keep_ready, False)

    def test_a_hand_run_serve_is_not_the_service(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(serve_cli._runs_as_service())

    def test_systemd_starting_this_process_is_the_service(self) -> None:
        env = {"INVOCATION_ID": "0123abcd", "SYSTEMD_EXEC_PID": str(os.getpid())}
        with patch.dict(os.environ, env, clear=True):
            self.assertTrue(serve_cli._runs_as_service())
        # An older systemd names no process: the invocation id decides.
        with patch.dict(os.environ, {"INVOCATION_ID": "0123abcd"}, clear=True):
            self.assertTrue(serve_cli._runs_as_service())

    def test_a_shell_inside_another_service_is_not_the_service(self) -> None:
        env = {"INVOCATION_ID": "0123abcd", "SYSTEMD_EXEC_PID": "1"}
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(serve_cli._runs_as_service())

    def test_installed_unit_asks_for_keep_ready(self) -> None:
        self.assertIn("ExecStart=${BIN_DIR}/axol serve${SERVE_ARGS}", _INSTALL_SCRIPT)
        self.assertIn('*--keep-ready*) SERVE_ARGS=" --keep-ready" ;;', _INSTALL_SCRIPT)
        self.assertIn("Description=Axol (axol serve)", _INSTALL_SCRIPT)
        self.assertNotIn("control panel (axol serve)", _INSTALL_SCRIPT)


if __name__ == "__main__":
    unittest.main()
