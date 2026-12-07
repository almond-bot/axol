"""Tests for how the agent reaches the real robot (:mod:`almond_axol.agent.live`).

The agent needs no operation running: :meth:`LiveRobot.connect` starts
Teleop through the control panel's robot control, waits for the arms and
stops it again when no chat needs the robot. A fake control stands in for
the operation runner, and a fake Teleop command target for the arbiter.
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any
from unittest import mock

from almond_axol.agent import live as live_module
from almond_axol.agent.live import IDLE, STARTING, LiveRobot
from almond_axol.agent.robot import RobotError, Stopped
from tests.agent_fakes import wait_for


class FakeTeleop:
    """Teleop's command target, as far as connecting goes."""

    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.cancelled = 0

    def state(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "mode": "hardware",
            "hasArms": True,
            "base": None,
            "lift": None,
            "owner": None,
        }

    def cancel(self) -> bool:
        self.cancelled += 1
        return True

    def release(self, source: str = "page") -> None:
        pass


class FakeControl:
    """The control panel's robot control: one operation at a time."""

    def __init__(
        self,
        *,
        ready_after: float = 0.05,
        fail: str | None = None,
        dies: str | None = None,
    ) -> None:
        self.ready_after = ready_after
        self.fail = fail
        self.dies = dies
        self.op: dict[str, Any] | None = None
        self.teleop: FakeTeleop | None = None
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.results: dict[str, dict[str, Any]] = {}

    def session(self) -> FakeTeleop | None:
        return self.teleop

    def current(self) -> dict[str, Any] | None:
        return self.op

    def result(self, op_id: str) -> dict[str, Any] | None:
        return self.results.get(op_id)

    def start(self) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError(self.fail)
        op_id = f"op{len(self.started) + 1}"
        self.started.append(op_id)
        self.op = {"id": op_id, "op": "teleop", "label": "Teleop", "status": "starting"}

        def come_up() -> None:
            time.sleep(self.ready_after)
            if self.op is None or self.op["id"] != op_id:
                return
            if self.dies:
                self.op = None
                self.results[op_id] = {"status": "error", "error": self.dies}
                return
            self.teleop = FakeTeleop()

        threading.Thread(target=come_up, daemon=True).start()
        return {"id": op_id, "status": "starting"}

    def stop(self, op_id: str) -> None:
        self.stopped.append(op_id)
        if self.op is not None and self.op["id"] == op_id:
            self.op = None
            self.teleop = None


def _robot(control: FakeControl, **kwargs: Any) -> LiveRobot:
    return LiveRobot(session_getter=control.session, control=control, **kwargs)


class ConnectTest(unittest.TestCase):
    def test_connect_starts_teleop_and_waits_for_the_arms(self) -> None:
        control = FakeControl()
        robot = _robot(control)
        self.assertEqual(
            robot.status(), {"connected": False, "starting": False, "message": IDLE}
        )
        notes: list[str] = []
        robot.connect(notify=notes.append)
        self.assertEqual(control.started, ["op1"])
        self.assertEqual(notes, [STARTING])
        self.assertTrue(robot.ready())
        status = robot.status()
        self.assertTrue(status["connected"])
        self.assertTrue(status["startedByAgent"])

        # Connecting again uses what runs.
        robot.connect(notify=notes.append)
        self.assertEqual(control.started, ["op1"])
        self.assertEqual(notes, [STARTING])

        robot.release()
        self.assertEqual(control.stopped, ["op1"])
        self.assertFalse(robot.status()["connected"])
        robot.release()
        self.assertEqual(control.stopped, ["op1"])

    def test_a_teleop_someone_else_started_is_used_and_left_running(self) -> None:
        control = FakeControl()
        control.op = {
            "id": "panel",
            "op": "teleop",
            "label": "Teleop",
            "status": "running",
        }
        control.teleop = FakeTeleop()
        robot = _robot(control)
        robot.connect()
        self.assertEqual(control.started, [])
        self.assertFalse(robot.status()["startedByAgent"])
        robot.release()
        self.assertEqual(control.stopped, [])

    def test_a_starting_teleop_is_waited_for(self) -> None:
        control = FakeControl()
        control.op = {
            "id": "panel",
            "op": "teleop",
            "label": "Teleop",
            "status": "starting",
        }
        teleop = FakeTeleop(ready=False)
        control.teleop = teleop
        robot = _robot(control)
        self.assertTrue(robot.status()["starting"])
        threading.Timer(0.1, lambda: setattr(teleop, "ready", True)).start()
        robot.connect()
        self.assertEqual(control.started, [])
        self.assertTrue(robot.status()["connected"])

    def test_another_operation_holding_the_robot_is_named(self) -> None:
        control = FakeControl()
        control.op = {
            "id": "g",
            "op": "gravity-comp",
            "label": "Gravity compensation",
            "status": "running",
        }
        robot = _robot(control)
        text = (
            "Gravity compensation is running on the robot. Stop it on the control "
            "panel, then try again."
        )
        with self.assertRaises(RobotError) as caught:
            robot.connect()
        self.assertEqual(str(caught.exception), text)
        self.assertEqual(control.started, [])
        status = robot.status()
        self.assertEqual(status["busy"], "Gravity compensation")
        self.assertEqual(status["message"], text)

    def test_a_failed_start_is_reported(self) -> None:
        control = FakeControl(fail="Left arm not found on can_alm_axol_l.")
        robot = _robot(control)
        with self.assertRaises(RobotError) as caught:
            robot.connect()
        text = "The robot did not start: Left arm not found on can_alm_axol_l."
        self.assertEqual(str(caught.exception), text)
        self.assertEqual(robot.status()["error"], text)

    def test_teleop_ending_while_it_starts_is_reported(self) -> None:
        control = FakeControl(dies="The IK solver failed to start.")
        robot = _robot(control)
        with self.assertRaises(RobotError) as caught:
            robot.connect()
        self.assertEqual(
            str(caught.exception),
            "The robot did not start: The IK solver failed to start.",
        )

    def test_stop_while_starting(self) -> None:
        control = FakeControl(ready_after=30.0)
        robot = _robot(control)
        cancel = threading.Event()
        threading.Timer(0.1, cancel.set).start()
        with self.assertRaises(Stopped):
            robot.connect(cancel=cancel)
        # The start stays the agent's to stop.
        robot.release()
        self.assertEqual(control.stopped, ["op1"])

    def test_commands_after_the_robot_stopped_say_how_to_go_on(self) -> None:
        control = FakeControl()
        robot = _robot(control)
        with self.assertRaises(RobotError) as caught:
            robot.joints("left")
        self.assertEqual(
            str(caught.exception),
            "The robot stopped. Send the request again to start it.",
        )

    def test_without_a_control_the_operator_starts_teleop(self) -> None:
        robot = LiveRobot(session_getter=lambda: None)
        with self.assertRaises(RobotError) as caught:
            robot.connect()
        self.assertIn("Start Teleop on the control panel", str(caught.exception))


class IdleReleaseTest(unittest.TestCase):
    def setUp(self) -> None:
        patch = mock.patch.object(live_module, "IDLE_CHECK_S", 0.02)
        patch.start()
        self.addCleanup(patch.stop)

    def test_teleop_the_agent_started_stops_when_unused(self) -> None:
        control = FakeControl()
        busy = {"chat": True}
        robot = _robot(control, in_use=lambda: busy["chat"], idle_release_s=0.1)
        robot.connect()
        time.sleep(0.3)
        self.assertEqual(control.stopped, [], "stopped while a chat used it")
        busy["chat"] = False
        wait_for(lambda: control.stopped == ["op1"], "the idle stop")
        self.assertFalse(robot.status()["connected"])

    def test_teleop_stopped_on_the_panel_is_forgotten(self) -> None:
        control = FakeControl()
        robot = _robot(control, idle_release_s=60.0)
        robot.connect()
        control.op = None
        control.teleop = None
        wait_for(lambda: not robot.status()["connected"], "the panel's stop")
        time.sleep(0.1)
        robot.release()
        self.assertEqual(control.stopped, [])


if __name__ == "__main__":
    unittest.main()


class ControlPanelTest(unittest.TestCase):
    """The control panel's robot control, through the real app: a Robot chat
    asks the panel's Start for Teleop, and gets its refusal back."""

    def test_a_robot_chat_starts_teleop_through_the_panel(self) -> None:
        import tempfile
        from pathlib import Path

        from fastapi.testclient import TestClient

        from almond_axol.serve import app as app_module

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict("os.environ", {"ALMOND_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        static = Path(tmp.name) / "dist"
        static.mkdir()
        (static / "index.html").write_text("<html>app</html>")
        with TestClient(app_module.create_app(static_dir=static)) as client:
            robot = client.get("/api/agent/status").json()["robot"]
            self.assertEqual(robot["message"], IDLE)
            chat = client.post("/api/agent/sessions", json={"mode": "robot"}).json()
            url = f"/api/agent/sessions/{chat['id']}"
            sent = client.post(f"{url}/messages", json={"text": "Wave"})
            self.assertEqual(sent.status_code, 200, sent.text)
            wait_for(
                lambda: client.get(url).json()["state"]["status"] == "idle",
                "the turn to end",
                timeout=60.0,
            )
            notices = [
                i for i in client.get(url).json()["items"] if i["kind"] == "notice"
            ]
            # No robot here: the panel's Start refuses, and the chat says why.
            self.assertEqual(notices[0]["text"], STARTING)
            self.assertEqual(notices[-1]["level"], "error")
            self.assertTrue(
                notices[-1]["text"].startswith("The robot did not start: "),
                notices[-1]["text"],
            )
            self.assertNotIn("still starting", notices[-1]["text"])
            self.assertFalse(client.get("/api/op/status").json()["running"])
            robot = client.get("/api/agent/status").json()["robot"]
            self.assertEqual(robot["error"], notices[-1]["text"])
