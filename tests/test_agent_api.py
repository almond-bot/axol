"""The Agent page's HTTP and WebSocket API (``almond_axol.serve.agent_api``).

A bare FastAPI app gets the agent's routes, with an
:class:`~almond_axol.agent.manager.AgentManager` that has the scripted
:class:`~tests.agent_fakes.FakeClient` in place of the Claude API and a fake
robot in place of the simulator. ``ALMOND_HOME`` points at a temporary folder.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import anthropic
import anyio
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from almond_axol.agent import store, worlds
from almond_axol.agent.live import NO_HARDWARE, LiveRobot
from almond_axol.agent.manager import AgentManager
from almond_axol.agent.session import AgentSession
from almond_axol.agent.tools import ToolContext, ToolOutput
from almond_axol.serve.agent_api import register_agent_routes
from tests.agent_fakes import FakeClient, FakeRobot, wait_for

WAIT_S = 5.0
ENV_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
FAKE_KEY = "sk-ant-test-0123456789abcd"

SKILL = '''"""Wave the left arm.

Args:
    times: how many waves.
"""


def run(robot, times=1):
    return {"waved": times}
'''


class NoteArgs(BaseModel):
    note: str = ""


def ws_receive(ws: Any, timeout: float = WAIT_S) -> dict[str, Any]:
    """``ws.receive_json()`` that fails after ``timeout`` instead of hanging."""

    async def receive() -> Any:
        with anyio.fail_after(timeout):
            return await ws._send_rx.receive()  # noqa: SLF001 - the test session's queue

    message = ws.portal.call(receive)
    ws._raise_on_close(message)  # noqa: SLF001
    return json.loads(message["text"])


def ws_until_idle(ws: Any, limit: int = 500) -> list[dict[str, Any]]:
    """Events up to and including the next ``idle`` state."""
    events = []
    for _ in range(limit):
        event = ws_receive(ws)
        events.append(event)
        if event["op"] == "state" and event["state"]["status"] == "idle":
            return events
    raise AssertionError(f"no idle state in {limit} events: {events[-5:]}")


class AgentApiTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"ALMOND_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        for name in ENV_KEYS:
            os.environ.pop(name, None)

        self.fake = FakeClient([])
        self.robot = FakeRobot()
        self.calls: list[tuple[str, str]] = []
        self.services: dict[str, Any] = {}
        app = FastAPI()
        self.holder = register_agent_routes(app, self.services)
        self.addCleanup(self.holder.close)
        manager = AgentManager(self.services, load_plugins=False)
        manager.client = lambda: self.fake
        manager.robot_for = self.robot_for
        self.holder.manager = manager
        self.manager = manager
        self._add_tools(manager)
        self.loose_sessions: list[AgentSession] = []

        self.http = TestClient(app)
        self.http.__enter__()
        self.addCleanup(self.http.__exit__, None, None, None)
        self.addCleanup(self._stop_sessions)

    def robot_for(self, mode: str) -> FakeRobot:
        self.robot.mode = mode
        return self.robot

    def _add_tools(self, manager: AgentManager) -> None:
        calls = self.calls

        @manager.registry.tool("bench_nudge", group="arms", effect="act")
        def bench_nudge(ctx: ToolContext, args: NoteArgs) -> str:
            """Move an arm a little."""
            calls.append(("bench_nudge", args.note))
            return "Nudged."

        @manager.registry.tool("bench_photo", group="perception", effect="read")
        def bench_photo(ctx: ToolContext, args: NoteArgs) -> ToolOutput:
            """Take a picture."""
            calls.append(("bench_photo", args.note))
            return ToolOutput.text("A picture.").add_image(b"\xff\xd8\xff\xe0fake-jpeg")

    def _stop_sessions(self) -> None:
        sessions = list(self.manager._sessions.values()) + self.loose_sessions  # noqa: SLF001
        deadline = time.monotonic() + WAIT_S
        for session in sessions:
            while session.running and time.monotonic() < deadline:
                session.stop()
                time.sleep(0.02)
            self.assertFalse(session.running, f"session {session.id} did not stop")

    # -- helpers --------------------------------------------------------------------

    def create(self, mode: str = "sim") -> str:
        response = self.http.post("/api/agent/sessions", json={"mode": mode})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["id"]

    def session(self, sid: str) -> AgentSession:
        return self.manager.get(sid)

    def send(self, sid: str, text: str) -> httpx.Response:
        return self.http.post(
            f"/api/agent/sessions/{sid}/messages", json={"text": text}
        )

    def wait_idle(self, sid: str) -> None:
        session = self.session(sid)
        wait_for(
            lambda: not session.running and session.status == "idle",
            "the turn to end",
            WAIT_S,
        )

    def wait_waiting(self, sid: str) -> str:
        session = self.session(sid)
        wait_for(lambda: session.status == "waiting", "an approval request", WAIT_S)
        return session.state()["waitingFor"]

    def items(self, sid: str) -> list[dict[str, Any]]:
        response = self.http.get(f"/api/agent/sessions/{sid}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["items"]

    def assert_error(self, response: httpx.Response, status: int, text: str) -> None:
        self.assertEqual(response.status_code, status, response.text)
        self.assertIn(text, response.json()["error"])

    # -- status, config and key --------------------------------------------------------

    def test_status(self) -> None:
        response = self.http.get("/api/agent/status")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        for key in (
            "config",
            "models",
            "efforts",
            "key",
            "sim",
            "robot",
            "running",
            "pluginErrors",
            "time",
        ):
            self.assertIn(key, body)
        self.assertEqual(body["config"]["model"], "claude-opus-5-5")
        self.assertEqual(body["config"]["sim"]["world"], "tabletop")
        self.assertIn("claude-sonnet-5-5", body["models"])
        self.assertEqual(body["efforts"], ["low", "medium", "high", "xhigh", "max"])
        self.assertEqual(
            body["key"],
            {"saved": False, "environment": False, "source": None, "hint": None},
        )
        self.assertEqual(body["sim"]["running"], False)
        self.assertEqual(body["sim"]["starting"], False)
        self.assertFalse(body["robot"]["on"])
        self.assertEqual(body["robot"]["message"], NO_HARDWARE)
        self.assertIsNone(body["running"])
        self.assertEqual(body["pluginErrors"], [])

    def test_config(self) -> None:
        response = self.http.put(
            "/api/agent/config", json={"effort": "low", "model": "claude-sonnet-5-5"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            (response.json()["effort"], response.json()["model"]),
            ("low", "claude-sonnet-5-5"),
        )
        saved = store.read_json("", "config")
        self.assertEqual(
            (saved["effort"], saved["model"]), ("low", "claude-sonnet-5-5")
        )
        # New chats start from the config.
        sid = self.create()
        state = self.http.get(f"/api/agent/sessions/{sid}").json()["state"]
        self.assertEqual(
            (state["model"], state["effort"]), ("claude-sonnet-5-5", "low")
        )

        response = self.http.put("/api/agent/config", json={"sim": {"world": "office"}})
        self.assertEqual(response.json()["sim"]["world"], "office")
        self.assertEqual(response.json()["sim"]["model"], "mobile")

        self.assert_error(
            self.http.put("/api/agent/config", json={"model": "gpt-4"}),
            400,
            "Model is one of",
        )
        self.assert_error(
            self.http.put("/api/agent/config", json={"effort": "turbo"}),
            400,
            "Effort is one of",
        )
        response = self.http.put(
            "/api/agent/config", json={"sim": {"model": ["not", "text"]}}
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(
            self.http.get("/api/agent/status").json()["config"]["effort"], "low"
        )

    def test_key(self) -> None:
        key_file = self.home / "agent" / "api_key"
        self.assert_error(
            self.http.put("/api/agent/key", json={"key": "short"}),
            400,
            "That doesn't look like a Claude API key.",
        )
        self.assertFalse(key_file.exists())

        response = self.http.put("/api/agent/key", json={"key": f" {FAKE_KEY} "})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(),
            {"saved": True, "environment": False, "source": "saved", "hint": "...abcd"},
        )
        self.assertNotIn(FAKE_KEY, response.text)
        self.assertEqual(key_file.read_text(), FAKE_KEY)
        status = self.http.get("/api/agent/status")
        self.assertEqual(status.json()["key"]["source"], "saved")
        self.assertNotIn(FAKE_KEY, status.text)

        with mock.patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "sk-ant-env-not-a-real-key"}
        ):
            response = self.http.put("/api/agent/key", json={"key": None})
            self.assertEqual(
                response.json(),
                {
                    "saved": False,
                    "environment": True,
                    "source": "environment",
                    "hint": None,
                },
            )
        self.assertFalse(key_file.exists())
        response = self.http.put("/api/agent/key", json={})
        self.assertEqual(response.json()["source"], None)

    def test_key_test(self) -> None:
        response = self.http.post("/api/agent/key/test")
        self.assertEqual(
            response.json(),
            {"ok": True, "message": "Connected. Fake claude-opus-5-5 is available."},
        )
        self.assertEqual(self.fake.model_lookups, ["claude-opus-5-5"])

        request = httpx.Request("GET", "https://api.anthropic.invalid/v1/models")
        self.fake.model_error = anthropic.AuthenticationError(
            "invalid x-api-key",
            response=httpx.Response(401, request=request),
            body=None,
        )
        response = self.http.post("/api/agent/key/test")
        self.assertEqual(response.json()["ok"], False)
        self.assertEqual(
            response.json()["message"],
            "The Claude API did not accept the key. Add a valid API key in the agent's settings.",
        )

    def test_tools(self) -> None:
        body = self.http.get("/api/agent/tools").json()
        tools = {t["name"]: t for t in body["tools"]}
        for name in (
            "robot_info",
            "python_run",
            "settings_set",
            "parcel_list",
            "bench_nudge",
        ):
            self.assertIn(name, tools)
        self.assertEqual(tools["python_run"]["effect"], "code")
        self.assertTrue(tools["settings_set"]["external"])
        self.assertEqual(tools["parcel_track"]["source"], "parcels")
        self.assertEqual(tools["bench_nudge"]["inputSchema"]["type"], "object")
        self.assertEqual(body["pluginErrors"], [])

    # -- chats ---------------------------------------------------------------------------

    def test_chats_create_list_get_patch_delete(self) -> None:
        first = self.create("sim")
        response = self.http.post("/api/agent/sessions", json={})
        self.assertEqual(response.json()["mode"], "sim")
        second = response.json()["id"]
        robot = self.create("robot")
        self.assert_error(
            self.http.post("/api/agent/sessions", json={"mode": "moon"}),
            400,
            "Mode is sim or robot.",
        )

        listed = self.http.get("/api/agent/sessions").json()
        self.assertEqual({s["id"] for s in listed}, {first, second, robot})
        for summary in listed:
            self.assertEqual(summary["status"], "idle")
            self.assertEqual(summary["turns"], 0)

        body = self.http.get(f"/api/agent/sessions/{robot}").json()
        self.assertEqual(body["items"], [])
        self.assertEqual(body["state"]["mode"], "robot")
        self.assertEqual(body["state"]["approvals"], "ask")

        response = self.http.patch(
            f"/api/agent/sessions/{robot}",
            json={"title": "Shelf test", "effort": "max", "approvals": "auto"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            (
                response.json()["title"],
                response.json()["effort"],
                response.json()["approvals"],
            ),
            ("Shelf test", "max", "auto"),
        )
        self.assert_error(
            self.http.patch(f"/api/agent/sessions/{robot}", json={"effort": "turbo"}),
            409,
            "Effort is one of",
        )
        self.assert_error(
            self.http.patch("/api/agent/sessions/sMissing", json={"title": "x"}),
            404,
            "No saved session",
        )

        self.assertEqual(
            self.http.delete(f"/api/agent/sessions/{first}").json(), {"deleted": True}
        )
        self.assertEqual(
            self.http.delete(f"/api/agent/sessions/{first}").json(), {"deleted": False}
        )
        self.assert_error(
            self.http.get(f"/api/agent/sessions/{first}"),
            404,
            f"No saved session named '{first}'",
        )
        self.assertEqual(
            {s["id"] for s in self.http.get("/api/agent/sessions").json()},
            {second, robot},
        )

    def test_bad_chat_ids(self) -> None:
        self.assert_error(
            self.http.get("/api/agent/sessions/sMissing"),
            404,
            "No saved session named 'sMissing'",
        )
        self.assert_error(
            self.http.get("/api/agent/sessions/9bad"), 404, "Invalid chat id"
        )
        self.assert_error(
            self.http.delete("/api/agent/sessions/9bad"), 404, "Invalid chat id"
        )
        self.assert_error(self.send("sMissing", "hi"), 404, "No saved session")
        self.assert_error(
            self.http.post("/api/agent/sessions/sMissing/stop"), 404, "No saved session"
        )
        self.assert_error(
            self.http.post(
                "/api/agent/sessions/sMissing/approval",
                json={"toolId": "t", "approved": True},
            ),
            404,
            "No saved session",
        )

    def test_a_restarted_server_loads_saved_chats(self) -> None:
        sid = self.create()
        self.fake.turns = [[("text", "Hello.")]]
        self.assertEqual(self.send(sid, "Hi").status_code, 200)
        self.wait_idle(sid)
        self.loose_sessions.append(self.session(sid))

        # A new manager, as after a server restart.
        fresh = AgentManager(self.services, load_plugins=False)
        fresh.client = lambda: self.fake
        fresh.robot_for = self.robot_for
        self.holder.manager = fresh
        self.manager = fresh
        body = self.http.get(f"/api/agent/sessions/{sid}").json()
        self.assertEqual([i["kind"] for i in body["items"]], ["user", "text"])
        self.assertEqual(body["state"]["title"], "Hi")
        self.assertEqual(
            [
                (s["id"], s["turns"])
                for s in self.http.get("/api/agent/sessions").json()
            ],
            [(sid, 1)],
        )

    # -- sending and live updates ------------------------------------------------------------

    def test_message_streams_events_over_the_websocket(self) -> None:
        sid = self.create()
        self.fake.turns = [
            [
                ("thinking", "Take a picture first."),
                ("tool", "bench_photo", {"note": "table"}),
            ],
            [("text", "The table is clear.")],
        ]
        with self.http.websocket_connect(f"/api/agent/sessions/{sid}/ws") as ws:
            snapshot = ws_receive(ws)
            self.assertEqual(snapshot["op"], "snapshot")
            self.assertEqual(snapshot["state"]["id"], sid)
            self.assertEqual(snapshot["items"], [])

            response = self.send(sid, "Is the table clear?")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn(response.json()["status"], ("running", "idle"))
            events = ws_until_idle(ws)

        ops = {e["op"] for e in events}
        self.assertEqual(ops, {"item", "delta", "state"})
        self.assertEqual(events[0]["op"], "item")
        self.assertEqual(events[0]["item"]["kind"], "user")
        self.assertEqual(events[0]["item"]["text"], "Is the table clear?")
        statuses = [e["state"]["status"] for e in events if e["op"] == "state"]
        self.assertEqual((statuses[0], statuses[-1]), ("running", "idle"))
        streamed = "".join(
            e["text"] for e in events if e["op"] == "delta" and e["field"] == "text"
        )
        self.assertIn("The table is clear.", streamed)
        tool_events = [
            e["item"]
            for e in events
            if e["op"] == "item" and e["item"]["kind"] == "tool"
        ]
        self.assertEqual(tool_events[-1]["status"], "done")
        self.assertEqual(self.calls, [("bench_photo", "table")])

        items = self.items(sid)
        self.assertEqual(
            [i["kind"] for i in items], ["user", "thinking", "tool", "text"]
        )
        image = items[2]["images"][0]
        self.assertEqual(image, f"{sid}-1")
        response = self.http.get(f"/api/agent/images/{image}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.content, b"\xff\xd8\xff\xe0fake-jpeg")

        listed = self.http.get("/api/agent/sessions").json()
        self.assertEqual(
            (listed[0]["title"], listed[0]["turns"]), ("Is the table clear?", 1)
        )

    def test_websocket_for_an_unknown_chat(self) -> None:
        with self.http.websocket_connect("/api/agent/sessions/sMissing/ws") as ws:
            event = ws_receive(ws)
        self.assertEqual(event["op"], "error")
        self.assertIn("No saved session named 'sMissing'", event["error"])

    def test_send_errors(self) -> None:
        sid = self.create("robot")
        self.assert_error(self.send(sid, "   "), 409, "Type a message first.")
        self.assertEqual(
            self.http.post(
                f"/api/agent/sessions/{sid}/messages", json={"text": "x" * 20_001}
            ).status_code,
            422,
        )

        self.fake.turns = [[("tool", "bench_nudge", {})], [("text", "ok")]]
        self.assertEqual(self.send(sid, "Nudge").status_code, 200)
        self.wait_waiting(sid)
        self.assert_error(
            self.send(sid, "Another thing"), 409, "The agent is still working."
        )
        other = self.create("sim")
        self.assert_error(
            self.send(other, "Hello"), 409, "Another chat is running. Stop it first."
        )
        self.assert_error(
            self.http.patch(f"/api/agent/sessions/{sid}", json={"mode": "sim"}),
            409,
            "Stop the agent",
        )
        self.assertEqual(self.http.get("/api/agent/status").json()["running"], sid)

    def test_turn_errors_reach_the_page_as_notices(self) -> None:
        sid = self.create()
        request = httpx.Request("POST", "https://api.anthropic.invalid/v1/messages")
        self.fake.errors = [
            anthropic.APIStatusError(
                "Overloaded", response=httpx.Response(529, request=request), body=None
            )
        ]
        with self.assertLogs("almond_axol.agent.session", "ERROR"):
            self.assertEqual(self.send(sid, "Hi").status_code, 200)
            self.wait_idle(sid)
        notice = self.items(sid)[-1]
        self.assertEqual((notice["kind"], notice["level"]), ("notice", "error"))
        self.assertEqual(
            notice["text"], "The Claude API returned an error (529): Overloaded"
        )

    # -- approvals and stop ------------------------------------------------------------------

    def test_approve_through_the_api(self) -> None:
        sid = self.create("robot")
        self.fake.turns = [
            [("tool", "bench_nudge", {"note": "left"})],
            [("text", "Moved.")],
        ]
        self.send(sid, "Nudge the left arm")
        tool_id = self.wait_waiting(sid)
        state = self.http.get(f"/api/agent/sessions/{sid}").json()["state"]
        self.assertEqual((state["status"], state["waitingFor"]), ("waiting", tool_id))
        self.assertEqual(self.calls, [])

        self.assert_error(
            self.http.post(
                f"/api/agent/sessions/{sid}/approval",
                json={"toolId": "toolu_other", "approved": True},
            ),
            409,
            "That action is no longer waiting for approval.",
        )
        response = self.http.post(
            f"/api/agent/sessions/{sid}/approval",
            json={"toolId": tool_id, "approved": True, "always": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["allowedTools"], ["bench_nudge"])
        self.wait_idle(sid)
        self.assertEqual(self.calls, [("bench_nudge", "left")])
        tool = next(i for i in self.items(sid) if i["kind"] == "tool")
        self.assertEqual(tool["status"], "done")

    def test_decline_through_the_api(self) -> None:
        sid = self.create("robot")
        self.fake.turns = [[("tool", "bench_nudge", {})], [("text", "Okay.")]]
        self.send(sid, "Nudge")
        tool_id = self.wait_waiting(sid)
        response = self.http.post(
            f"/api/agent/sessions/{sid}/approval",
            json={
                "toolId": tool_id,
                "approved": False,
                "note": "Wait for me to clear the table.",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.wait_idle(sid)
        self.assertEqual(self.calls, [])
        tool = next(i for i in self.items(sid) if i["kind"] == "tool")
        self.assertEqual(tool["status"], "declined")
        result = self.fake.requests[-1]["messages"][-1]["content"][0]
        self.assertEqual(
            result["content"][0]["text"],
            "The operator declined this action. They said: Wait for me to clear the table.",
        )

    def test_stop_a_chat(self) -> None:
        sid = self.create("robot")
        self.fake.turns = [[("tool", "bench_nudge", {})], [("text", "never")]]
        self.send(sid, "Nudge")
        self.wait_waiting(sid)
        response = self.http.post(f"/api/agent/sessions/{sid}/stop")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["status"], ("stopping", "idle"))
        self.wait_idle(sid)
        items = self.items(sid)
        self.assertEqual(items[-1]["text"], "Stopped.")
        self.assertEqual(
            next(i for i in items if i["kind"] == "tool")["output"],
            "Not run: the operator pressed Stop.",
        )
        self.assertGreaterEqual(self.robot.stop_calls, 1)
        self.assertEqual(self.calls, [])

    def test_stop_everything(self) -> None:
        sid = self.create("robot")
        self.fake.turns = [[("tool", "bench_nudge", {})], [("text", "never")]]
        self.send(sid, "Nudge")
        self.wait_waiting(sid)
        self.assertEqual(self.http.post("/api/agent/stop").json(), {"stopped": True})
        self.wait_idle(sid)
        self.assertIsNone(self.http.get("/api/agent/status").json()["running"])
        self.assertEqual(self.calls, [])
        # With nothing running it is still fine, and it never starts the simulator.
        self.assertEqual(self.http.post("/api/agent/stop").json(), {"stopped": True})
        self.assertIsNone(self.manager.sim(start=False))

    def test_turn_off_robot(self) -> None:
        response = self.http.post("/api/agent/robot/off")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["on"])

        class Driver:
            state = "on"
            error = None
            session = None
            cameras = None

            def busy_reason(self) -> None:
                return None

            def stop(self) -> str:
                self.state = "off"
                self.error = "The motors may still be on. Power-cycle the robot."
                return self.error

        self.manager._live = LiveRobot(driver=Driver())  # noqa: SLF001
        self.assert_error(
            self.http.post("/api/agent/robot/off"),
            409,
            "The motors may still be on. Power-cycle the robot.",
        )

    def test_deleting_a_running_chat_keeps_it_deleted(self) -> None:
        """A chat deleted while its turn runs stays deleted after the turn
        ends (the ending turn doesn't save it again)."""
        sid = self.create("robot")
        self.fake.turns = [[("tool", "bench_nudge", {})], [("text", "never")]]
        self.send(sid, "Nudge")
        self.wait_waiting(sid)
        session = self.session(sid)
        self.loose_sessions.append(session)
        self.assertEqual(
            self.http.delete(f"/api/agent/sessions/{sid}").json(), {"deleted": True}
        )
        wait_for(lambda: not session.running, "the deleted chat's turn to end", WAIT_S)
        self.assertEqual(self.http.get("/api/agent/sessions").json(), [])

    # -- skills ---------------------------------------------------------------------------------

    def test_skills(self) -> None:
        listed = {s["name"]: s for s in self.http.get("/api/agent/skills").json()}
        self.assertTrue(listed["pick_and_place_color"]["builtin"])
        self.assertNotIn("(invalid", listed["pick_and_place_color"]["summary"])
        code = self.http.get("/api/agent/skills/pick_and_place_color").json()["code"]
        self.assertIn("def run(robot", code)
        self.assert_error(
            self.http.get("/api/agent/skills/wave"), 404, "No skill named 'wave'"
        )

        response = self.http.put("/api/agent/skills/wave", json={"code": SKILL})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(),
            {"name": "wave", "summary": "Wave the left arm.", "replaced": False},
        )
        self.assertTrue((self.home / "agent" / "skills" / "wave.py").is_file())
        listed = {s["name"]: s for s in self.http.get("/api/agent/skills").json()}
        self.assertFalse(listed["wave"]["builtin"])
        self.assertEqual(
            self.http.get("/api/agent/skills/wave").json(),
            {"name": "wave", "code": SKILL},
        )
        self.assertTrue(
            self.http.put("/api/agent/skills/wave", json={"code": SKILL}).json()[
                "replaced"
            ]
        )

        self.assert_error(
            self.http.put(
                "/api/agent/skills/bad", json={"code": "def run(robot):\n    pass\n"}
            ),
            400,
            "Start the skill with a docstring",
        )
        self.assert_error(
            self.http.put("/api/agent/skills/bad", json={"code": "def run(:"}),
            400,
            "SyntaxError",
        )
        self.assert_error(
            self.http.put(
                "/api/agent/skills/bad",
                json={"code": '"""Doc."""\n\ndef go(robot):\n    pass\n'},
            ),
            400,
            "A skill must define run(robot, **kwargs).",
        )
        self.assert_error(
            self.http.put("/api/agent/skills/bad-name", json={"code": SKILL}),
            400,
            "A skill name uses letters",
        )

        self.assertEqual(
            self.http.delete("/api/agent/skills/wave").json(), {"deleted": True}
        )
        self.assertEqual(
            self.http.delete("/api/agent/skills/wave").json(), {"deleted": False}
        )
        self.assertFalse((self.home / "agent" / "skills" / "wave.py").exists())
        self.assert_error(
            self.http.delete("/api/agent/skills/9bad"), 404, "Invalid skill name"
        )

    def test_starter_skills_cannot_be_deleted(self) -> None:
        response = self.http.delete("/api/agent/skills/pick_and_place_color")
        self.assert_error(
            response,
            400,
            "pick_and_place_color is a starter skill. It can't be deleted.",
        )

        # A saved copy replaces the starter; deleting the copy brings it back.
        response = self.http.put(
            "/api/agent/skills/pick_and_place_color", json={"code": SKILL}
        )
        self.assertTrue(response.json()["replaced"])
        listed = {s["name"]: s for s in self.http.get("/api/agent/skills").json()}
        self.assertFalse(listed["pick_and_place_color"]["builtin"])
        self.assertEqual(
            self.http.delete("/api/agent/skills/pick_and_place_color").json(),
            {"deleted": True},
        )
        listed = {s["name"]: s for s in self.http.get("/api/agent/skills").json()}
        self.assertTrue(listed["pick_and_place_color"]["builtin"])
        self.assertNotEqual(
            self.http.get("/api/agent/skills/pick_and_place_color").json()["code"],
            SKILL,
        )

    # -- memory, worlds, maps ---------------------------------------------------------------------

    def test_memory(self) -> None:
        self.assertEqual(self.http.get("/api/agent/memory").json(), [])
        sid = self.create()
        command = {
            "command": "create",
            "path": "/memories/site.md",
            "file_text": "The tray is on the right.",
        }
        self.fake.turns = [[("tool", "memory", command)], [("text", "Noted.")]]
        self.send(sid, "Remember where the tray is")
        self.wait_idle(sid)

        [entry] = self.http.get("/api/agent/memory").json()
        self.assertEqual(entry["path"], "/memories/site.md")
        self.assertEqual(entry["size"], len("The tray is on the right."))
        response = self.http.get(
            "/api/agent/memory/file", params={"path": "/memories/site.md"}
        )
        self.assertEqual(
            response.json(),
            {"path": "/memories/site.md", "text": "The tray is on the right."},
        )
        self.assertTrue((self.home / "agent" / "memory" / "site.md").is_file())

        self.assert_error(
            self.http.get("/api/agent/memory/file", params={"path": "/etc/passwd"}),
            404,
            "Paths start with /memories.",
        )
        self.assert_error(
            self.http.get(
                "/api/agent/memory/file", params={"path": "/memories/../../api_key"}
            ),
            404,
            "That path leaves the memory directory.",
        )
        self.assert_error(
            self.http.delete("/api/agent/memory/file", params={"path": "/memories"}),
            404,
            "The memory directory itself can't be deleted.",
        )
        self.assertEqual(
            self.http.delete(
                "/api/agent/memory/file", params={"path": "/memories/site.md"}
            ).json(),
            {"deleted": True},
        )
        self.assertEqual(self.http.get("/api/agent/memory").json(), [])
        self.assert_error(
            self.http.delete(
                "/api/agent/memory/file", params={"path": "/memories/site.md"}
            ),
            404,
            "does not exist",
        )
        self.assertEqual(
            self.http.get(
                "/api/agent/memory/file", params={"path": "/memories/site.md"}
            ).status_code,
            404,
        )

    def test_worlds_and_maps(self) -> None:
        listed = {w["name"]: w for w in self.http.get("/api/agent/worlds").json()}
        self.assertEqual(set(listed), {"tabletop", "teleop", "office", "empty"})
        self.assertTrue(all(w["source"] == "builtin" for w in listed.values()))

        spec = worlds.load_world("empty")
        spec.description = "A test room."
        self.assertEqual(worlds.save_world(spec, "test_room"), "test_room")
        listed = {w["name"]: w for w in self.http.get("/api/agent/worlds").json()}
        self.assertEqual(
            (listed["test_room"]["source"], listed["test_room"]["description"]),
            ("custom", "A test room."),
        )

        self.assert_error(
            self.http.delete("/api/agent/worlds/tabletop"),
            400,
            "is a built-in world and can't be deleted.",
        )
        self.assertEqual(
            self.http.delete("/api/agent/worlds/test_room").json(), {"deleted": True}
        )
        self.assertEqual(
            self.http.delete("/api/agent/worlds/test_room").json(), {"deleted": False}
        )
        self.assert_error(
            self.http.delete("/api/agent/worlds/9bad"), 400, "Invalid name"
        )

        self.assertEqual(self.http.get("/api/agent/maps").json(), {"maps": []})
        self.assert_error(
            self.http.post("/api/agent/worlds/from-map", json={"map": "kitchen"}),
            400,
            "No map at",
        )

    def test_error_text_keeps_a_leading_quoted_name(self) -> None:
        """An error message that starts with a quoted name keeps its quotes."""
        response = self.http.delete("/api/agent/worlds/tabletop")
        self.assertEqual(
            response.json(),
            {"error": "'tabletop' is a built-in world and can't be deleted."},
        )

    def test_sim_routes_do_not_start_the_simulator(self) -> None:
        self.assert_error(
            self.http.post("/api/agent/sim/rest"), 409, "The simulator is not running."
        )
        self.assert_error(
            self.http.get("/api/agent/sim/camera/overhead"),
            409,
            "The simulator is not running.",
        )
        self.assertIsNone(self.manager.sim(start=False))

    def test_images_route_rejects_unknown_names(self) -> None:
        self.assert_error(
            self.http.get("/api/agent/images/s0-1"), 404, "No such image."
        )
        self.assert_error(self.http.get("/api/agent/images/9bad"), 404, "Invalid image")

    # -- connectors and parcels ---------------------------------------------------------------

    def test_connectors(self) -> None:
        body = self.http.get("/api/agent/connectors").json()
        self.assertEqual(body["connectors"], [])
        self.assertEqual(body["parcels"]["providerUrl"], "")

        connector = {
            "kind": "http",
            "name": "Shop API",
            "settings": {
                "baseUrl": "https://shop.invalid/api",
                "headers": {"Authorization": "Bearer secret-token-1234"},
            },
        }
        response = self.http.put("/api/agent/connectors/shop", json=connector)
        self.assertEqual(response.status_code, 200, response.text)
        [saved] = response.json()["connectors"]
        self.assertEqual(
            (saved["id"], saved["kind"], saved["name"]), ("shop", "http", "Shop API")
        )
        self.assertNotIn("secret-token", response.text)
        self.assertTrue(saved["settings"]["headers"]["Authorization"].endswith("1234"))
        names = {t["name"] for t in self.http.get("/api/agent/tools").json()["tools"]}
        self.assertTrue({"web_get", "web_send", "parcel_list"} <= names)

        # Sending the masked value back keeps the stored secret.
        connector["settings"]["headers"] = saved["settings"]["headers"]
        connector["name"] = "Shop"
        self.http.put("/api/agent/connectors/shop", json=connector)
        stored = store.read_json("", "connectors")["connectors"][0]
        self.assertEqual(
            stored["settings"]["headers"]["Authorization"], "Bearer secret-token-1234"
        )
        self.assertEqual(stored["name"], "Shop")

        self.assert_error(
            self.http.put("/api/agent/connectors/Bad-Id", json=connector),
            400,
            "The id uses lowercase letters",
        )
        self.assert_error(
            self.http.put(
                "/api/agent/connectors/shop2",
                json={"kind": "http", "settings": {"baseUrl": "ftp://x"}},
            ),
            400,
            "Enter the service's base URL",
        )
        self.assertEqual(
            self.http.put(
                "/api/agent/connectors/fax", json={"kind": "fax"}
            ).status_code,
            400,
        )
        self.assert_error(
            self.http.post("/api/agent/connectors/nope/test"), 404, "No such connector."
        )

        self.assertEqual(
            self.http.delete("/api/agent/connectors/shop").json()["connectors"], []
        )
        names = {t["name"] for t in self.http.get("/api/agent/tools").json()["tools"]}
        self.assertNotIn("web_get", names)

    def test_parcels(self) -> None:
        response = self.http.put(
            "/api/agent/parcels/settings",
            json={
                "providerUrl": "https://track.invalid/{tracking}",
                "providerHeaders": {"X-Key": "abcdef123456"},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        parcels = response.json()["parcels"]
        self.assertEqual(parcels["providerUrl"], "https://track.invalid/{tracking}")
        self.assertNotIn("abcdef123456", response.text)
        self.assertEqual(self.http.get("/api/agent/parcels").json(), [])

        hub = self.manager.services["connectors"]
        added = hub.parcels.add(
            "1Z999AA10123456784", None, "Gripper fingers", "expected", ""
        )
        listed = self.http.get("/api/agent/parcels").json()
        self.assertEqual([p["description"] for p in listed], ["Gripper fingers"])
        self.assertEqual(
            self.http.delete(f"/api/agent/parcels/{added['id']}").json(),
            {"deleted": True},
        )
        self.assertEqual(self.http.get("/api/agent/parcels").json(), [])
        self.assertEqual(self.http.delete("/api/agent/parcels/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main()
