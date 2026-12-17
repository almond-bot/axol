"""The keep-ready supervisor: it keeps Teleop running with the arm motors off,
and stands aside when something else needs the robot."""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import os
import tempfile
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

    async def start_teleop(self) -> str | None:
        self.calls.append("start_teleop")
        if self.start_reason is not None:
            return self.start_reason
        self.running = True
        self.phase = "ready"
        return None

    def end_run(self) -> None:
        """The operation ends (a Stop, an error, motor power lost)."""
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
        )

    def keeper(self, *, enabled: bool = True) -> ReadyKeeper:
        return ReadyKeeper(self.hooks(), enabled=enabled, clock=self.clock)


_FULL_BRING_UP = ["discover", "connect_robot", "connect_jelly", "start_teleop"]


def _status(state: str, message: str | None = None, enabled: bool = True) -> dict:
    return {"enabled": enabled, "state": state, "message": message}


async def _tick_until_start(world: _World, keeper: ReadyKeeper) -> float:
    """Tick a second at a time until Teleop starts; how long that took."""
    started = world.calls.count("start_teleop")
    waited = 0.0
    for _ in range(200):
        await keeper.tick()
        if world.calls.count("start_teleop") > started:
            return waited
        world.now += 1.0
        waited += 1.0
    raise AssertionError("Teleop never started")


class ReadyKeeperDecisionTest(unittest.IsolatedAsyncioTestCase):
    async def test_starts_teleop_when_nothing_blocks_it(self) -> None:
        world = _World()
        keeper = world.keeper()
        self.assertEqual(keeper.status(), _status("starting"))

        await keeper.tick()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertEqual(keeper.status(), _status("ready"))

    def test_teleop_starts_on_the_robot_with_the_arm_motors_off(self) -> None:
        self.assertEqual(
            ready.TELEOP_ARGS, {"sim": False, "teleop.start_motors": False}
        )
        names = {field.name for field in dataclasses.fields(ReadyHooks)}
        # The keeper starts Teleop and never stops it: other actions do that.
        self.assertIn("start_teleop", names)
        self.assertNotIn("stop", names)

    async def test_a_disabled_keeper_never_touches_the_hardware(self) -> None:
        world = _World()
        keeper = world.keeper(enabled=False)

        await keeper.tick()
        keeper.start()

        self.assertEqual(world.calls, [])
        self.assertIsNone(keeper._task)
        self.assertEqual(keeper.status(), _status("off", enabled=False))

    async def test_does_nothing_while_another_operation_runs(self) -> None:
        world = _World()
        world.running = True
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status(), _status("waiting", ready.MSG_OTHER_OPERATION))

    async def test_reports_a_teleop_that_is_starting_or_stopping(self) -> None:
        world = _World()
        world.running = True
        world.phase = "starting"
        keeper = world.keeper()

        await keeper.tick()

        self.assertEqual(keeper.status(), _status("starting"))
        world.phase = "stopping"
        self.assertEqual(keeper.status(), _status("waiting", ready.MSG_STOPPING))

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
                self.assertEqual(keeper.status(), _status("waiting", message))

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

    async def test_a_pause_keeps_teleop_stopped_until_resumed(self) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.calls.clear()

        # An operator's Stop Teleop: while the run winds down, it reports live.
        keeper.pause()
        self.assertTrue(keeper.paused)
        self.assertEqual(keeper.status(), _status("ready"))
        world.end_run()
        for _ in range(5):
            world.now += 600.0
            await keeper.tick()

        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status(), _status("paused", ready.MSG_PAUSED))

        keeper.resume()
        self.assertFalse(keeper.paused)
        await keeper.tick()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertEqual(keeper.status(), _status("ready"))

    async def test_a_resume_clears_the_retry_delay(self) -> None:
        world = _World()
        world.connect_reason = "Axol isn't answering. Turn on its power."
        keeper = world.keeper()
        await keeper.tick()
        self.assertEqual(keeper._failures, 1)
        keeper.pause()
        keeper.resume()

        self.assertEqual(keeper._failures, 0)
        self.assertEqual(keeper.status(), _status("starting"))

    async def test_a_stop_for_another_task_starts_teleop_again_later(self) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.now += 300.0
        await keeper.tick()

        keeper.note_stop()
        world.end_run()
        waited = await _tick_until_start(world, keeper)

        # Not a failure: no message, and the restart waits RESTART_S.
        self.assertEqual(waited, ready.RESTART_S)
        self.assertEqual(keeper._failures, 0)
        self.assertEqual(keeper.status(), _status("ready"))

    async def test_hold_off_delays_the_next_start(self) -> None:
        world = _World()
        keeper = world.keeper()

        keeper.hold_off(15.0)
        waited = await _tick_until_start(world, keeper)

        self.assertEqual(waited, 15.0)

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
        self.assertTrue(all(gap == ready.RETRY_MAX_S for gap in gaps[3:]))
        self.assertNotIn("start_teleop", world.calls)
        self.assertEqual(keeper.status(), _status("waiting", world.connect_reason))

    async def test_a_failed_start_is_retried_and_then_clears_its_message(self) -> None:
        world = _World()
        world.start_reason = "Motor fault: left elbow (stall). Fix it before starting."
        keeper = world.keeper()

        await keeper.tick()
        self.assertEqual(keeper.status(), _status("waiting", world.start_reason))

        world.start_reason = None
        world.now += 4.0
        await keeper.tick()
        self.assertEqual(world.calls.count("start_teleop"), 1)
        world.now += 1.0
        await keeper.tick()

        self.assertEqual(world.calls.count("start_teleop"), 2)
        self.assertEqual(keeper.status(), _status("ready"))

    async def test_a_run_that_ends_by_itself_after_working_starts_again_soon(
        self,
    ) -> None:
        world = _World()
        keeper = world.keeper()
        await keeper.tick()
        world.now += ready.STABLE_RUN_S
        await keeper.tick()
        world.calls.clear()

        world.end_run()
        await keeper.tick()

        # Not a pause, and no failure to report.
        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status(), _status("starting"))
        waited = await _tick_until_start(world, keeper)
        self.assertEqual(waited, ready.RETRY_MIN_S)
        self.assertEqual(world.calls, _FULL_BRING_UP)

    async def test_runs_that_keep_ending_early_wait_longer(self) -> None:
        world = _World()
        keeper = world.keeper()
        waits: list[float] = []
        for _ in range(4):
            waits.append(await _tick_until_start(world, keeper))
            world.now += 1.0
            world.end_run()

        self.assertEqual(waits, [0.0, 5.0, 10.0, 20.0])
        await keeper.tick()
        self.assertEqual(keeper.status(), _status("waiting", ready.MSG_RUN_ENDED))

    async def test_a_silent_jelly_does_not_keep_teleop_from_starting(self) -> None:
        world = _World()
        world.jelly_error = RuntimeError("lift did not answer")
        keeper = world.keeper()

        with self.assertLogs(ready._logger, level="WARNING"):
            await keeper.tick()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_stands_aside_when_an_update_begins_mid_attempt(self) -> None:
        world = _World()
        keeper = world.keeper()

        def begin_update() -> None:
            world.updating = True

        world.during_connect = begin_update
        await keeper.tick()

        self.assertEqual(world.calls, ["discover", "connect_robot"])
        self.assertEqual(keeper.status(), _status("waiting", ready.MSG_UPDATING))
        # Standing aside is not a failure: no delay once the update is over.
        world.updating = False
        world.during_connect = None
        world.calls.clear()
        await keeper.tick()
        self.assertEqual(world.calls, _FULL_BRING_UP)

    async def test_stands_aside_when_a_hold_off_lands_mid_attempt(self) -> None:
        world = _World()
        keeper = world.keeper()
        world.during_connect = lambda: keeper.hold_off(15.0)

        await keeper.tick()

        # The links connect, but Teleop waits for whoever asked.
        self.assertEqual(world.calls, ["discover", "connect_robot", "connect_jelly"])
        self.assertEqual(keeper._failures, 0)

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
        self.assertEqual(keeper.status()["state"], "connecting")
        world.running = True
        world.phase = "ready"
        keeper.lock.release()
        await tick

        # The operator's run is up: nothing to connect or start a second time.
        self.assertEqual(world.calls, [])
        self.assertEqual(keeper.status(), _status("ready"))

    async def test_never_raises(self) -> None:
        world = _World()
        keeper = world.keeper()

        async def boom() -> str | None:
            raise RuntimeError("bus fell off")

        keeper._hooks = dataclasses.replace(world.hooks(), discover=boom)

        with self.assertLogs(ready._logger, level="ERROR"):
            await keeper.tick()

        self.assertEqual(keeper.status(), _status("waiting", ready.MSG_UNEXPECTED))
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

        self.assertEqual(status, _status("waiting", ready.MSG_UNEXPECTED))

    async def test_the_loop_runs_until_closed(self) -> None:
        world = _World()
        keeper = ReadyKeeper(
            world.hooks(), enabled=True, clock=world.clock, tick_s=0.001
        )

        keeper.start()
        task = keeper._task
        keeper.start()  # a second start must not add a second loop
        self.assertIs(keeper._task, task)
        for _ in range(200):
            if world.running:
                break
            await asyncio.sleep(0.002)
        await keeper.close()
        await keeper.close()

        self.assertEqual(world.calls, _FULL_BRING_UP)
        assert task is not None
        self.assertTrue(task.done())


class StreamingCameraSpecTest(unittest.TestCase):
    def test_streaming_off_gets_a_resolution_and_opt_outs_stay(self) -> None:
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
        # Every per-camera choice is kept: a camera the operator opted out of
        # stays out.
        self.assertEqual(
            spec["stream"], {"overhead": False, "left_arm": "left", "right_arm": False}
        )
        self.assertEqual(spec["record_resolution"], "HD1200")
        self.assertEqual(spec["record"], {"overhead": "both"})

    def test_a_saved_streaming_resolution_is_kept(self) -> None:
        spec = streaming_camera_spec(
            {"serials": {"overhead": 1}, "stream_resolution": "HD1200"}
        )
        assert spec is not None
        self.assertEqual(spec["stream_resolution"], "HD1200")
        self.assertNotIn("stream", spec)

    def test_the_older_resolution_key_still_names_the_stream(self) -> None:
        spec = streaming_camera_spec(
            {"serials": {"overhead": 1}, "resolution": "HD1080"}
        )
        assert spec is not None
        self.assertEqual(spec["stream_resolution"], "HD1080")

    def test_no_saved_spec_stays_empty(self) -> None:
        self.assertIsNone(streaming_camera_spec(None))
        self.assertEqual(streaming_camera_spec({}), {})

    def test_the_runner_streams_the_cameras_not_opted_out(self) -> None:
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

        self.assertEqual(cfg.cameras, {"overhead": 41234567})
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


class _StartSettings(_CameraSettings):
    """Saved values an operator can change between starts."""

    def __init__(self) -> None:
        super().__init__()
        self.values: dict[str, Any] = {}

    def snapshot(self) -> dict[str, Any]:
        snapshot = super().snapshot()
        snapshot["values"] = {**snapshot["values"], **self.values}
        return snapshot

    def merged_args(self, command: str, args: dict[str, Any]) -> dict[str, Any]:
        return {**super().merged_args(command, {}), **self.values, **args}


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


class _FakeMotorsSession:
    """The running Teleop's page target, as far as the Motors route uses it."""

    def __init__(self, *, on: bool) -> None:
        self.on = on
        self.error: str | None = None
        self.requests: list[bool] = []

    def motors_state(self) -> dict[str, Any]:
        return {
            "on": self.on,
            "changing": None,
            "error": self.error,
            "switchable": True,
        }

    def set_motors(self, on: bool, timeout: float = 120.0) -> dict[str, Any]:
        del timeout
        self.requests.append(on)
        if self.error is None:
            self.on = on
        return self.motors_state()


def _active(session: Any) -> Any:
    """Make ``session`` the page's running command target."""
    return patch("almond_axol.jog.session.active_session", return_value=session)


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

        self.assertEqual(body["keepReady"], _status("off", enabled=False))
        # Every key the page reads is there; no Teleop runs, so no motors.
        self.assertEqual(
            {"running", "session", "policy", "lockout", "keepReady", "motors"},
            set(body),
        )
        self.assertIsNone(body["motors"])
        self.assertEqual(runner.starts, 0)

    async def test_the_keeper_starts_teleop_with_the_arm_motors_off(self) -> None:
        cameras = {
            "serials": {"overhead": 41234567},
            "stream_resolution": "off",
            "stream": {"overhead": False},
        }
        runner = _OpRunner()
        robot = _Robot(state="disconnected")
        app = _keep_ready_app(runner, robot=robot, settings=_CameraSettings(cameras))

        with self._hardware():
            async with self._client(app) as client:
                before = (await client.get("/api/op/status")).json()
                await app.state.keep_ready.tick()
                after = (await client.get("/api/op/status")).json()

        self.assertEqual(before["keepReady"], _status("starting"))
        self.assertEqual(robot.connects, 1)
        self.assertEqual(len(runner.started), 1)
        command, args, sent_cameras = runner.started[0]
        self.assertEqual(command, "teleop")
        self.assertIs(args["sim"], False)
        self.assertIs(args["teleop.start_motors"], False)
        # Streaming switched off as a whole gets a resolution; the opt-out
        # of a camera stays.
        self.assertEqual(sent_cameras["stream"], {"overhead": False})
        self.assertEqual(
            sent_cameras["stream_resolution"], ready.DEFAULT_STREAM_RESOLUTION
        )
        self.assertTrue(after["running"])
        self.assertEqual(after["keepReady"], _status("ready"))

    async def test_stopping_teleop_pauses_the_keeper_and_a_start_resumes_it(
        self,
    ) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())
        keeper = app.state.keep_ready

        with self._hardware():
            async with self._client(app) as client:
                await keeper.tick()
                stopped = await client.post("/api/op/stop", json={"arms": "rest"})
                for _ in range(3):
                    await keeper.tick()
                paused = (await client.get("/api/op/status")).json()
                started = await client.post(
                    "/api/op/start",
                    json={
                        "op": "teleop",
                        "args": {"teleop.start_motors": False},
                        "prepare": True,
                    },
                )
                resumed = (await client.get("/api/op/status")).json()

        self.assertEqual(stopped.status_code, 200, stopped.text)
        self.assertFalse(paused["running"])
        self.assertEqual(paused["keepReady"], _status("paused", ready.MSG_PAUSED))
        # The keeper started Teleop once; the second start is the operator's.
        self.assertEqual(started.status_code, 200, started.text)
        self.assertEqual(runner.starts, 2)
        self.assertFalse(keeper.paused)
        self.assertEqual(resumed["keepReady"], _status("ready"))

    async def test_a_stop_that_only_asks_does_not_pause(self) -> None:
        runner = _OpRunner()
        runner.arms_need_stop_choice = lambda: True  # type: ignore[method-assign]
        app = _keep_ready_app(runner, robot=_Robot())

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                asked = await client.post("/api/op/stop", json={"arms": "ask"})

        self.assertEqual(asked.json(), {"needsChoice": True})
        self.assertFalse(app.state.keep_ready.paused)
        self.assertEqual(runner.stops, 0)

    async def test_a_start_answers_the_teleop_the_keeper_started(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                again = await client.post(
                    "/api/op/start",
                    json={
                        "op": "teleop",
                        "args": {"teleop.start_motors": False},
                        "prepare": True,
                    },
                )

        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["id"], runner.session.id)
        self.assertEqual(runner.starts, 1)
        self.assertEqual(runner.stops, 0)

    async def test_a_start_with_the_motors_on_turns_them_on_in_it(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())
        motors = _FakeMotorsSession(on=False)

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                with _active(motors):
                    again = await client.post(
                        "/api/op/start",
                        json={"op": "teleop", "args": {}, "prepare": True},
                    )

        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["id"], runner.session.id)
        self.assertEqual(motors.requests, [True])
        self.assertEqual(runner.starts, 1)
        self.assertEqual(runner.stops, 0)

    async def test_a_start_that_asks_for_another_run_replaces_the_idle_one(
        self,
    ) -> None:
        cases = (
            ("sim", {"op": "teleop", "args": {"sim": True}}),
            (
                "arms off",
                {"op": "teleop", "args": {"teleop.arms": False}, "prepare": True},
            ),
            (
                "cameras",
                {
                    "op": "teleop",
                    "args": {"teleop.start_motors": False},
                    "cameras": {"serials": {"overhead": 1}},
                    "prepare": True,
                },
            ),
        )
        for name, body in cases:
            with self.subTest(name):
                runner = _OpRunner()
                app = _keep_ready_app(runner, robot=_Robot())

                with self._hardware():
                    await app.state.keep_ready.tick()
                    async with self._client(app) as client:
                        with _active(_FakeMotorsSession(on=False)):
                            response = await client.post("/api/op/start", json=body)

                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(runner.stops, 1)
                self.assertEqual(runner.starts, 2)
                command, args, cameras = runner.started[1]
                self.assertEqual(command, "teleop")
                for key, value in body["args"].items():
                    self.assertEqual(args[key], value)
                if "cameras" in body:
                    self.assertEqual(cameras, body["cameras"])

    async def test_a_start_that_differs_never_stops_motors_that_are_on(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                with _active(_FakeMotorsSession(on=True)):
                    response = await client.post(
                        "/api/op/start", json={"op": "teleop", "args": {"sim": True}}
                    )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(runner.stops, 0)
        self.assertEqual(runner.starts, 1)

    async def test_a_changed_setting_makes_a_start_restart_the_idle_teleop(
        self,
    ) -> None:
        settings = _StartSettings()
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot(), settings=settings)
        body = {"op": "teleop", "args": {"teleop.start_motors": False}, "prepare": True}

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                with _active(_FakeMotorsSession(on=False)):
                    same = await client.post("/api/op/start", json=body)
                    settings.values["axol.gripper"] = "parallel"
                    changed = await client.post("/api/op/start", json=body)

        self.assertEqual(same.status_code, 200, same.text)
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertEqual(runner.starts, 2)
        self.assertEqual(runner.stops, 1)

    async def test_the_keeper_restarts_its_idle_teleop_after_a_setting_changes(
        self,
    ) -> None:
        settings = _StartSettings()
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot(), settings=settings)
        keeper = app.state.keep_ready

        with self._hardware():
            await keeper.tick()
            with _active(_FakeMotorsSession(on=False)):
                await keeper.tick()
                self.assertEqual(runner.stops, 0)
                settings.values["kinematics.backend"] = "mink"
                await keeper.tick()
            self.assertEqual(runner.stops, 1)
            # Stopped on purpose: the next look starts it again, no failure.
            await keeper.tick()

        self.assertEqual(runner.starts, 2)
        self.assertEqual(keeper.status()["state"], "ready")

    async def test_the_keeper_never_restarts_teleop_with_its_motors_on(self) -> None:
        settings = _StartSettings()
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot(), settings=settings)
        keeper = app.state.keep_ready

        with self._hardware():
            await keeper.tick()
            settings.values["kinematics.backend"] = "mink"
            # On: the Motors switch, or motors found holding the arms.
            with _active(_FakeMotorsSession(on=True)):
                for _ in range(3):
                    await keeper.tick()

        self.assertEqual(runner.stops, 0)
        self.assertEqual(runner.starts, 1)

    async def test_stopping_the_session_by_id_pauses_the_keeper(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())
        keeper = app.state.keep_ready

        with self._hardware():
            await keeper.tick()
            async with self._client(app) as client:
                stopped = await client.post(f"/api/sessions/{runner.session.id}/stop")
                for _ in range(3):
                    await keeper.tick()

        self.assertEqual(stopped.status_code, 200, stopped.text)
        self.assertTrue(keeper.paused)
        self.assertEqual(runner.stops, 1)
        self.assertEqual(runner.starts, 1)

    async def test_another_operation_stops_the_idle_teleop_first(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())
        keeper = app.state.keep_ready

        with self._hardware():
            await keeper.tick()
            async with self._client(app) as client:
                response = await client.post(
                    "/api/op/start", json={"op": "gravity-comp", "args": {}}
                )
                status = (await client.get("/api/op/status")).json()

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(runner.stops, 1)
        self.assertEqual(
            [start[0] for start in runner.started], ["teleop", "gravity-comp"]
        )
        # Not a pause: Teleop comes back once the other operation ends.
        self.assertFalse(keeper.paused)
        self.assertEqual(
            status["keepReady"], _status("waiting", ready.MSG_OTHER_OPERATION)
        )

    async def test_a_teleop_with_its_motors_on_is_not_stopped(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot())

        with self._hardware():
            await app.state.keep_ready.tick()
            async with self._client(app) as client:
                with _active(_FakeMotorsSession(on=True)):
                    response = await client.post(
                        "/api/op/start", json={"op": "gravity-comp", "args": {}}
                    )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(runner.stops, 0)

    async def test_a_teleop_starting_with_its_motors_on_is_not_stopped(self) -> None:
        # Teleop started from the page, still starting: no motors state yet.
        runner = _OpRunner()
        app = _keep_ready_app(runner, robot=_Robot(), keep_ready=False)

        with self._hardware():
            async with self._client(app) as client:
                first = await client.post(
                    "/api/op/start", json={"op": "teleop", "args": {}, "prepare": True}
                )
                other = await client.post(
                    "/api/op/start", json={"op": "gravity-comp", "args": {}}
                )

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(other.status_code, 409)
        self.assertEqual(runner.stops, 0)

    async def test_status_reports_the_running_teleops_motors(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, keep_ready=False)
        session = _FakeMotorsSession(on=False)

        async with self._client(app) as client:
            with _active(session):
                body = (await client.get("/api/op/status")).json()

        self.assertEqual(body["motors"], session.motors_state())

    async def test_the_motors_route_needs_a_running_teleop(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, keep_ready=False)

        async with self._client(app) as client:
            with _active(None):
                response = await client.post("/api/teleop/motors", json={"on": True})

        self.assertEqual(response.status_code, 409)
        self.assertIn("error", response.json())

    async def test_the_motors_route_turns_the_motors_on_and_off(self) -> None:
        runner = _OpRunner()
        app = _keep_ready_app(runner, keep_ready=False)
        session = _FakeMotorsSession(on=False)

        async with self._client(app) as client:
            with _active(session):
                on = await client.post("/api/teleop/motors", json={"on": True})
                off = await client.post("/api/teleop/motors", json={"on": False})
                session.error = "The arms stopped before they reached rest."
                refused = await client.post("/api/teleop/motors", json={"on": False})

        self.assertEqual(session.requests, [True, False, False])
        self.assertEqual(on.status_code, 200, on.text)
        self.assertTrue(on.json()["motors"]["on"])
        self.assertEqual(off.status_code, 200, off.text)
        self.assertFalse(off.json()["motors"]["on"])
        self.assertEqual(refused.status_code, 409)
        self.assertEqual(refused.json()["error"], session.error)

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
        self.assertEqual(
            status,
            _status("waiting", "Axol was disconnected by hand. Connect it again."),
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
            ([hot], 15, None),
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
                if message is None:
                    self.assertIn("Motor fault", status["keepReady"]["message"])
                else:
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
                if runner.starts:
                    break
                await asyncio.sleep(0.005)
            await app.router.on_shutdown[-1]()

        self.assertEqual(robot.connects, 1)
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

        motors = _FakeMotorsSession(on=False)
        with self._hardware(), _active(motors):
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
        # The keeper connected Axol once and started Teleop with the motors
        # off; the Start asked for them on, so it turned them on in it.
        self.assertEqual(robot.connects, 1)
        self.assertEqual(runner.starts, 1)
        self.assertEqual(response.json()["id"], runner.session.id)
        self.assertEqual(motors.requests, [True])


class TeleopCameraSpecApiTest(unittest.IsolatedAsyncioTestCase):
    """Teleop started without a camera spec streams the saved cameras."""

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

    async def test_a_teleop_start_without_cameras_keeps_the_opt_outs(self) -> None:
        _, runner = await self._start({"op": "teleop", "args": {"sim": True}})

        _command, _args, cameras = runner.started[0]
        self.assertEqual(cameras["stream_resolution"], ready.DEFAULT_STREAM_RESOLUTION)
        self.assertEqual(cameras["stream"], {"left_arm": False})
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

    def test_the_installed_unit_leaves_keep_ready_to_the_setting(self) -> None:
        self.assertIn("ExecStart=${BIN_DIR}/axol serve${SERVE_ARGS}", _INSTALL_SCRIPT)
        self.assertIn('SERVE_ARGS=""', _INSTALL_SCRIPT)
        self.assertNotIn('SERVE_ARGS=" --keep-ready"', _INSTALL_SCRIPT)
        self.assertIn("Description=Axol (axol serve)", _INSTALL_SCRIPT)
        self.assertNotIn("control panel (axol serve)", _INSTALL_SCRIPT)


class KeepReadySettingTest(unittest.TestCase):
    def test_auto_keeps_teleop_ready_on_jelly_v2_only(self) -> None:
        from almond_axol.serve.settings import keep_teleop_ready

        self.assertTrue(keep_teleop_ready({"jelly.design": "v2"}))
        # Jelly v2's earlier name.
        self.assertTrue(keep_teleop_ready({"jelly.design": "parcel"}))
        self.assertFalse(keep_teleop_ready({"jelly.design": "v1"}))
        # No Jelly type saved: Jelly v1, the default, or no Jelly at all.
        self.assertFalse(keep_teleop_ready({}))
        self.assertFalse(keep_teleop_ready({"jelly.design": "nonsense"}))

    def test_on_and_off_win_over_the_robot(self) -> None:
        from almond_axol.serve.settings import keep_teleop_ready

        self.assertTrue(keep_teleop_ready({"system.keep_teleop_ready": "on"}))
        self.assertFalse(
            keep_teleop_ready({"system.keep_teleop_ready": "off", "jelly.design": "v2"})
        )

    def test_the_service_reads_the_saved_setting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"jelly": {"design": "v2"}}))
            with patch("almond_axol.serve.settings.SETTINGS_PATH", path):
                self.assertTrue(serve_cli._keep_ready_setting())
            path.write_text(json.dumps({"jelly": {"design": "v1"}}))
            with patch("almond_axol.serve.settings.SETTINGS_PATH", path):
                self.assertFalse(serve_cli._keep_ready_setting())


if __name__ == "__main__":
    unittest.main()
