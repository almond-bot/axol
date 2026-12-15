"""The keep-ready supervisor: it connects the hardware and never starts Teleop."""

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
        self.session = False
        self.updating = False
        self.lockout = False
        self.profile = "axol"
        # The reason each step fails with, or None when it works.
        self.discover_reason: str | None = None
        self.connect_reason: str | None = None
        self.jelly_error: Exception | None = None
        self.calls: list[str] = []
        # Runs between the keeper's steps, as another request would.
        self.during_connect: Any = None

    def clock(self) -> float:
        return self.now

    async def discover(self) -> str | None:
        self.calls.append("discover")
        return self.discover_reason

    async def connect_robot(self) -> str | None:
        self.calls.append("connect_robot")
        if self.during_connect is not None:
            self.during_connect()
        return self.connect_reason

    async def connect_jelly(self) -> None:
        self.calls.append("connect_jelly")
        if self.jelly_error is not None:
            raise self.jelly_error

    def hooks(self) -> ReadyHooks:
        return ReadyHooks(
            operation_running=lambda: self.running or self.lockout,
            session_active=lambda: self.session,
            updating=lambda: self.updating,
            lockout=lambda: self.lockout,
            hardware_profile=lambda: self.profile,
            discover=self.discover,
            connect_robot=self.connect_robot,
            connect_jelly=self.connect_jelly,
        )

    def keeper(self, *, enabled: bool = True) -> ReadyKeeper:
        return ReadyKeeper(self.hooks(), enabled=enabled, clock=self.clock)


_CONNECT = ["discover", "connect_robot", "connect_jelly"]


class ReadyKeeperDecisionTest(unittest.IsolatedAsyncioTestCase):
    async def test_connects_the_hardware_when_nothing_blocks_it(self) -> None:
        world = _World()
        keeper = world.keeper()
        self.assertEqual(keeper.status()["state"], "connecting")

        await keeper.tick()

        self.assertEqual(world.calls, _CONNECT)
        self.assertEqual(
            keeper.status(), {"enabled": True, "state": "ready", "message": None}
        )

    def test_the_keeper_has_no_way_to_start_an_operation(self) -> None:
        # The motors come on from the page's Motors switch, never from here.
        names = {field.name for field in dataclasses.fields(ReadyHooks)}

        self.assertEqual(
            names,
            {
                "operation_running",
                "session_active",
                "updating",
                "lockout",
                "hardware_profile",
                "discover",
                "connect_robot",
                "connect_jelly",
            },
        )

    async def test_a_disabled_keeper_never_touches_the_hardware(self) -> None:
        world = _World()
        keeper = world.keeper(enabled=False)

        await keeper.tick()
        keeper.start()

        self.assertEqual(world.calls, [])
        self.assertIsNone(keeper._task)
        self.assertEqual(
            keeper.status(), {"enabled": False, "state": "off", "message": None}
        )

    async def test_does_nothing_while_an_operation_runs(self) -> None:
        world = _World()
        world.running = True
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(world.calls, [])
        # The operation has the hardware, so it was connected.
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_checks_again_only_after_a_while(self) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.calls.clear()

        world.now = ready.CHECK_S - 0.1
        await keeper.tick()
        self.assertEqual(world.calls, [])

        world.now = ready.CHECK_S
        await keeper.tick()
        self.assertEqual(world.calls, _CONNECT)

    async def test_connects_again_as_soon_as_an_operation_ends(self) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.calls.clear()

        world.running = True
        await keeper.tick()
        world.running = False
        # No waiting out the check interval: the run just handed the links back.
        await keeper.tick()

        self.assertEqual(world.calls, _CONNECT)

    async def test_skips_while_something_else_owns_the_hardware(self) -> None:
        cases = (
            ("session", ready.MSG_SESSION),
            ("updating", ready.MSG_UPDATING),
            ("lockout", ready.MSG_LOCKOUT),
        )
        for attribute, message in cases:
            with self.subTest(attribute):
                world = _World()
                setattr(world, attribute, True)
                keeper = world.keeper()

                await keeper.tick()

                self.assertEqual(world.calls, [])
                self.assertEqual(
                    keeper.status(),
                    {"enabled": True, "state": "waiting", "message": message},
                )

                setattr(world, attribute, False)
                await keeper.tick()
                self.assertEqual(world.calls, _CONNECT)

    async def test_skips_while_mantis_is_the_active_device(self) -> None:
        world = _World()
        world.profile = "mantis"
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status()["message"], ready.MSG_MANTIS)

    async def test_backs_off_after_a_failed_attempt(self) -> None:
        world = _World()
        world.connect_reason = "Axol isn't answering. Turn on its power."
        keeper = world.keeper()

        await keeper.tick()
        self.assertEqual(world.calls, ["discover", "connect_robot"])
        self.assertEqual(
            keeper.status(),
            {
                "enabled": True,
                "state": "waiting",
                "message": "Axol isn't answering. Turn on its power.",
            },
        )

        # Not again until the delay has passed, and the delay grows.
        waits = []
        for _ in range(5):
            world.calls.clear()
            start = world.now
            while not world.calls:
                world.now += 0.5
                await keeper.tick()
            waits.append(world.now - start)

        self.assertEqual(waits[0], ready.RETRY_MIN_S)
        self.assertEqual(waits[1], ready.RETRY_MIN_S * 2)
        self.assertEqual(waits[-1], ready.RETRY_MAX_S)

    async def test_a_failure_clears_once_the_hardware_connects(self) -> None:
        world = _World()
        world.discover_reason = "Axol isn't plugged in. Check its USB cable."
        keeper = world.keeper()
        await keeper.tick()
        self.assertEqual(world.calls, ["discover"])

        world.discover_reason = None
        world.now = ready.RETRY_MIN_S
        await keeper.tick()

        self.assertEqual(
            keeper.status(), {"enabled": True, "state": "ready", "message": None}
        )
        # And the next failure starts from the short delay again.
        self.assertEqual(keeper._failures, 0)

    async def test_a_silent_jelly_does_not_count_as_a_failure(self) -> None:
        world = _World()
        world.jelly_error = RuntimeError("no wheels")
        keeper = world.keeper()

        with self.assertLogs(ready._logger, level="WARNING"):
            await keeper.tick()

        self.assertEqual(world.calls, _CONNECT)
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_stands_aside_when_an_update_begins_mid_attempt(self) -> None:
        world = _World()
        keeper = world.keeper()

        def begin_update() -> None:
            world.updating = True

        world.during_connect = begin_update
        await keeper.tick()

        # Jelly is not opened once the update has the robot.
        self.assertEqual(world.calls, ["discover", "connect_robot"])
        self.assertEqual(keeper.status()["message"], ready.MSG_UPDATING)

        # Standing aside is not a failure: no delay once the update is done.
        world.updating = False
        world.during_connect = None
        world.calls.clear()
        await keeper.tick()
        self.assertEqual(world.calls, _CONNECT)

    async def test_stands_aside_when_an_operation_starts_mid_attempt(self) -> None:
        world = _World()
        keeper = world.keeper()

        def start_operation() -> None:
            world.running = True

        world.during_connect = start_operation
        await keeper.tick()

        self.assertEqual(world.calls, ["discover", "connect_robot"])
        self.assertEqual(keeper._failures, 0)

    async def test_prepare_runs_the_connect_steps_for_a_start(self) -> None:
        world = _World()
        # Also with the keeper off: a hand-run server's Start connects first.
        keeper = world.keeper(enabled=False)

        self.assertIsNone(await keeper.prepare())
        self.assertEqual(world.calls, _CONNECT)

        world.calls.clear()
        world.connect_reason = "Axol isn't answering. Turn on its power."
        self.assertEqual(
            await keeper.prepare(), "Axol isn't answering. Turn on its power."
        )
        self.assertEqual(world.calls, ["discover", "connect_robot"])

    async def test_an_attempt_waits_for_an_operators_start(self) -> None:
        world = _World()
        keeper = world.keeper()

        async with keeper.lock:
            attempt = asyncio.create_task(keeper.tick())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            # The Start holds the lock: the keeper has not touched anything.
            self.assertEqual(world.calls, [])
            self.assertEqual(keeper.status()["state"], "connecting")
            # The Start's own operation comes up before it lets go.
            world.running = True
        await attempt

        self.assertEqual(world.calls, [])

    async def test_never_raises(self) -> None:
        world = _World()
        keeper = world.keeper()

        async def boom() -> str | None:
            raise RuntimeError("bus fell off")

        keeper._hooks = dataclasses.replace(world.hooks(), discover=boom)

        with self.assertLogs(ready._logger, level="ERROR"):
            await keeper.tick()

        self.assertEqual(
            keeper.status(),
            {"enabled": True, "state": "waiting", "message": ready.MSG_UNEXPECTED},
        )
        # It keeps trying after the delay.
        keeper._hooks = world.hooks()
        world.now = ready.RETRY_MIN_S
        await keeper.tick()
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_a_failing_status_read_still_answers(self) -> None:
        world = _World()
        keeper = world.keeper()

        def boom() -> bool:
            raise RuntimeError("no runner")

        keeper._hooks = dataclasses.replace(world.hooks(), lockout=boom)

        with self.assertLogs(ready._logger, level="ERROR"):
            status = keeper.status()

        self.assertEqual(status["state"], "waiting")
        self.assertEqual(status["message"], ready.MSG_UNEXPECTED)

    async def test_the_loop_runs_until_closed(self) -> None:
        world = _World()
        keeper = ReadyKeeper(world.hooks(), enabled=True, tick_s=0.001)

        keeper.start()
        task = keeper._task
        keeper.start()  # a second start changes nothing
        self.assertIs(keeper._task, task)
        for _ in range(200):
            if world.calls:
                break
            await asyncio.sleep(0.002)
        await keeper.close()
        await keeper.close()

        self.assertEqual(world.calls[:3], _CONNECT)
        assert task is not None
        self.assertTrue(task.done())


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
            body["keepReady"], {"enabled": False, "state": "off", "message": None}
        )
        # Every key the page already reads is still there.
        self.assertEqual(
            {"running", "session", "policy", "lockout", "keepReady"}, set(body)
        )
        self.assertEqual(runner.starts, 0)

    async def test_the_keeper_connects_axol_and_starts_nothing(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot)

        with self._hardware():
            async with self._client(app) as client:
                before = (await client.get("/api/op/status")).json()
                await app.state.keep_ready.tick()
                after = (await client.get("/api/op/status")).json()

        self.assertEqual(
            before["keepReady"],
            {"enabled": True, "state": "connecting", "message": None},
        )
        self.assertEqual(robot.connects, 1)
        # The motors stay off: no operation was started.
        self.assertEqual(runner.starts, 0)
        self.assertFalse(after["running"])
        self.assertEqual(
            after["keepReady"], {"enabled": True, "state": "ready", "message": None}
        )

    async def test_a_stop_leaves_the_keeper_connecting(self) -> None:
        runner = _OpRunner()
        robot = _Robot()
        app = _keep_ready_app(runner, robot=robot)

        with self._hardware():
            async with self._client(app) as client:
                started = await client.post(
                    "/api/op/start", json={"op": "teleop", "args": {}, "prepare": True}
                )
                running = (await client.get("/api/op/status")).json()
                stopped = await client.post("/api/op/stop", json={"arms": "rest"})
                await app.state.keep_ready.tick()
                await app.state.keep_ready.tick()
                idle = (await client.get("/api/op/status")).json()

        self.assertEqual(started.status_code, 200, started.text)
        self.assertEqual(running["keepReady"]["state"], "ready")
        self.assertEqual(stopped.status_code, 200, stopped.text)
        # Nothing brings Teleop back: one start, the operator's.
        self.assertEqual(runner.starts, 1)
        self.assertFalse(idle["running"])
        self.assertEqual(
            idle["keepReady"], {"enabled": True, "state": "ready", "message": None}
        )

    async def test_a_run_that_ends_by_itself_is_not_started_again(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())

        with self._hardware():
            async with self._client(app) as client:
                await client.post(
                    "/api/op/start", json={"op": "teleop", "args": {}, "prepare": True}
                )
                # Motor power lost, an error: the run ends without a Stop.
                runner.running = False
                assert runner.session is not None
                runner.session.status = "exited"
                for _ in range(3):
                    await app.state.keep_ready.tick()
                status = (await client.get("/api/op/status")).json()

        self.assertEqual(runner.starts, 1)
        self.assertFalse(status["running"])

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

    async def test_the_keeper_reports_motors_that_do_not_answer(self) -> None:
        silent = {"arm": "left", "joint": "ELBOW", "problem": "unreachable"}
        cases = (
            ([silent], 0, "Axol isn't answering. Turn on its power."),
            (
                [silent],
                7,
                "Some of Axol's motors aren't answering. Check their power.",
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

    async def test_the_keeper_leaves_the_robot_alone_during_an_update(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        updater = _KeepReadyUpdater(lambda: True)
        updater.updating = True
        app = _keep_ready_app(runner, robot=robot, updater=updater)

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                status = (await client.get("/api/op/status")).json()["keepReady"]

        self.assertEqual(robot.connects, 0)
        self.assertEqual(runner.starts, 0)
        self.assertEqual(status["message"], ready.MSG_UPDATING)

    async def test_the_loop_starts_with_the_server_and_ends_first(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot)
        keeper = app.state.keep_ready

        with self._hardware():
            await _keeper_loop_hook(app)()
            task = keeper._task
            self.assertIsNotNone(task)
            for _ in range(500):
                if robot.connects:
                    break
                await asyncio.sleep(0.005)
            await app.router.on_shutdown[-1]()

        self.assertEqual(robot.connects, 1)
        self.assertEqual(runner.starts, 0)
        self.assertTrue(task.done())


class PrepareStartApiTest(unittest.IsolatedAsyncioTestCase):
    """``prepare`` on ``POST /api/op/start``: what the Motors switch sends."""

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

    async def test_a_start_waits_for_the_keepers_attempt(self) -> None:
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot)
        keeper = app.state.keep_ready
        gate = asyncio.Event()
        connect = robot.connect

        def slow_connect() -> dict[str, Any]:
            # The keeper is mid-attempt here when the operator turns Motors on.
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
        # The keeper connected Axol once, and the Start is the only start.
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
