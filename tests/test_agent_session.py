"""The agent's chat loop (``almond_axol.agent.session``) and its manager.

Every test drives a real :class:`AgentSession` on its worker thread, with the
scripted :class:`~tests.agent_fakes.FakeClient` in place of the Claude API, a
small tool registry and a fake robot, so nothing starts the simulator or
reaches the network. ``ALMOND_HOME`` points at a temporary folder.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import anthropic
import httpx
from pydantic import BaseModel

from almond_axol.agent import session as session_module
from almond_axol.agent import store
from almond_axol.agent.prompt import SYSTEM_PROMPT
from almond_axol.agent.robot import RobotError
from almond_axol.agent.session import (
    BETAS,
    DEFAULT_MODEL,
    KIND,
    MAX_TOKENS,
    MEMORY_TOOL,
    AgentSession,
    SessionBusy,
    new_id,
)
from almond_axol.agent.tools import ToolContext, ToolOutput, ToolRegistry
from tests.agent_fakes import FakeClient, FakeRobot, wait_for

WAIT_S = 5.0
ENV_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def wait_idle(session: AgentSession) -> None:
    wait_for(
        lambda: not session.running and session.status == "idle",
        "the turn to end",
        WAIT_S,
    )


def wait_waiting(session: AgentSession) -> str:
    wait_for(lambda: session.status == "waiting", "an approval request", WAIT_S)
    tool_id = session.state()["waitingFor"]
    assert tool_id is not None
    return tool_id


def shut_down(session: AgentSession) -> None:
    """Stop a session and wait (bounded) for its worker thread to end."""
    deadline = time.monotonic() + WAIT_S
    while session.running and time.monotonic() < deadline:
        session.stop()
        time.sleep(0.02)
    if session.running:
        raise AssertionError(f"session {session.id} did not stop")


class TextArgs(BaseModel):
    text: str = ""


class ToolBench:
    """A small registry whose tools record their calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.slow_started = threading.Event()
        self.hold_started = threading.Event()
        self.hold_release = threading.Event()
        self.registry = ToolRegistry()
        reg = self.registry

        def record(name: str, ctx: ToolContext, args: TextArgs) -> str:
            self.calls.append((name, args.text, ctx.mode))
            return f"{name} {args.text}".strip()

        @reg.tool("probe", group="system", effect="read")
        def probe(ctx: ToolContext, args: TextArgs) -> str:
            """Read a value."""
            return record("probe", ctx, args)

        @reg.tool("nudge", group="arms", effect="act")
        def nudge(ctx: ToolContext, args: TextArgs) -> str:
            """Move an arm a little."""
            return record("nudge", ctx, args)

        @reg.tool("halt", group="system", effect="act", always_allowed=True)
        def halt(ctx: ToolContext, args: TextArgs) -> str:
            """Stop everything."""
            return record("halt", ctx, args)

        @reg.tool("run_code", group="code", effect="code")
        def run_code(ctx: ToolContext, args: TextArgs) -> str:
            """Run some code."""
            return record("run_code", ctx, args)

        @reg.tool("remote_read", group="connectors", effect="read", external=True)
        def remote_read(ctx: ToolContext, args: TextArgs) -> str:
            """Read from a connected service."""
            return record("remote_read", ctx, args)

        @reg.tool("parcel_peek", group="parcels", effect="read", external=True)
        def parcel_peek(ctx: ToolContext, args: TextArgs) -> str:
            """Look up a parcel with the carrier."""
            return record("parcel_peek", ctx, args)

        @reg.tool("remote_act", group="connectors", effect="act", external=True)
        def remote_act(ctx: ToolContext, args: TextArgs) -> str:
            """Start a job on a connected printer."""
            return record("remote_act", ctx, args)

        @reg.tool("settings_peek", group="settings", effect="read", external=True)
        def settings_peek(ctx: ToolContext, args: TextArgs) -> str:
            """Read a setting."""
            return record("settings_peek", ctx, args)

        @reg.tool("slow", group="system", effect="read")
        def slow(ctx: ToolContext, args: TextArgs) -> str:
            """Wait for a while."""
            self.slow_started.set()
            ctx.sleep(WAIT_S)
            return record("slow", ctx, args)

        @reg.tool("hold", group="system", effect="read")
        def hold(ctx: ToolContext, args: TextArgs) -> str:
            """Hold until the test lets go (it ignores Stop)."""
            self.hold_started.set()
            self.hold_release.wait(WAIT_S)
            return record("hold", ctx, args)

        @reg.tool("snapshot", group="perception", effect="read")
        def snapshot(ctx: ToolContext, args: TextArgs) -> ToolOutput:
            """Take a picture."""
            record("snapshot", ctx, args)
            return ToolOutput.text("A picture.").add_image(b"\xff\xd8\xff\xe0fake-jpeg")

    def names(self, tool: str) -> list[str]:
        return [c[1] for c in self.calls if c[0] == tool]


class AgentTestCase(unittest.TestCase):
    """Isolates ALMOND_HOME and the Anthropic environment for each test."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"ALMOND_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        for name in ENV_KEYS:
            os.environ.pop(name, None)
        self.bench = ToolBench()
        self.robot = FakeRobot()
        self.robot_error: BaseException | None = None
        self.robot_requests: list[str] = []
        self.fake = FakeClient([])

    def robot_for(self, mode: str) -> FakeRobot:
        self.robot_requests.append(mode)
        if self.robot_error is not None:
            raise self.robot_error
        return self.robot

    def make_session(
        self,
        turns: list[list[tuple]] = (),  # type: ignore[assignment]
        *,
        mode: str = "sim",
        lock: threading.Lock | None = None,
        session_id: str | None = None,
    ) -> tuple[AgentSession, list[dict[str, Any]]]:
        self.fake.turns.extend(turns)
        session = AgentSession(
            session_id or new_id(),
            registry=self.bench.registry,
            robots=self.robot_for,
            client=lambda: self.fake,
            mode=mode,
            turn_lock=lock,
        )
        # Copies: the session keeps changing the item dicts it emitted.
        events: list[dict[str, Any]] = []
        session.subscribe(lambda event: events.append(copy.deepcopy(event)))
        self.addCleanup(shut_down, session)
        return session, events

    def run_turn(self, session: AgentSession, text: str) -> None:
        session.send(text)
        wait_idle(session)

    @staticmethod
    def tool_items(
        session: AgentSession, name: str | None = None
    ) -> list[dict[str, Any]]:
        return [
            i
            for i in session.items
            if i["kind"] == "tool" and (name is None or i["name"] == name)
        ]

    @staticmethod
    def notices(session: AgentSession) -> list[dict[str, Any]]:
        return [i for i in session.items if i["kind"] == "notice"]

    @staticmethod
    def tool_results(request: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for message in request["messages"]:
            if message["role"] == "user" and isinstance(message["content"], list):
                out.extend(
                    b for b in message["content"] if b.get("type") == "tool_result"
                )
        return out

    @staticmethod
    def result_text(result: dict[str, Any]) -> str:
        return "\n".join(
            b["text"] for b in result["content"] if b.get("type") == "text"
        )


class PlainTurnTest(AgentTestCase):
    def test_text_turn_streams_items_and_saves_history(self) -> None:
        session, events = self.make_session(
            [
                [
                    ("thinking", "The operator says hello."),
                    ("text", "Hello. Both arms are at rest."),
                ]
            ]
        )
        self.run_turn(session, "  Hi robot\nAre you there?  ")

        self.assertEqual(
            [i["kind"] for i in session.items], ["user", "thinking", "text"]
        )
        self.assertEqual(session.items[0]["text"], "Hi robot\nAre you there?")
        self.assertEqual(session.items[1]["text"], "The operator says hello.")
        self.assertEqual(session.items[2]["text"], "Hello. Both arms are at rest.")
        self.assertEqual(session.title, "Hi robot")
        self.assertEqual(session.summary()["turns"], 1)
        self.assertEqual(session.usage["input"], 100)
        self.assertEqual(session.usage["output"], 20)

        # Page events: the user's item first, then running ... idle.
        self.assertEqual(events[0]["op"], "item")
        self.assertEqual(events[0]["item"]["kind"], "user")
        statuses = [e["state"]["status"] for e in events if e["op"] == "state"]
        self.assertEqual(statuses[0], "running")
        self.assertEqual(statuses[-1], "idle")
        self.assertNotIn("waiting", statuses)
        deltas = {e["text"] for e in events if e["op"] == "delta"}
        self.assertIn("Hello. Both arms are at rest.", deltas)
        self.assertIn("The operator says hello.", deltas)

        # History: the operator's text, a mode note, the reply.
        self.assertEqual(
            [m["role"] for m in session.messages], ["user", "system", "assistant"]
        )
        self.assertEqual(
            session.messages[0]["content"],
            [{"type": "text", "text": "Hi robot\nAre you there?"}],
        )
        note = session.messages[1]["content"]
        self.assertIn("Mode: sim.", note)
        self.assertIn("model mobile", note)
        self.assertIn("cameras overhead", note)
        self.assertEqual(
            [b["type"] for b in session.messages[2]["content"]], ["thinking", "text"]
        )

        # Saved below ALMOND_HOME.
        path = self.home / "agent" / "sessions" / f"{session.id}.json"
        self.assertTrue(path.is_file())
        saved = store.read_json(KIND, session.id)
        self.assertEqual(saved["messages"], session.messages)
        self.assertEqual(saved["items"], session.items)
        self.assertEqual(self.robot_requests, ["sim"])

    def test_request_parameters(self) -> None:
        session, _events = self.make_session([[("text", "Hi.")]])
        self.run_turn(session, "Hello")

        self.assertEqual(len(self.fake.requests), 1)
        req = self.fake.requests[0]
        self.assertEqual(req["model"], DEFAULT_MODEL)
        self.assertEqual(req["max_tokens"], MAX_TOKENS)
        self.assertEqual(req["system"], SYSTEM_PROMPT)
        self.assertEqual(req["thinking"]["type"], "adaptive")
        self.assertEqual(req["thinking"]["display"], "summarized")
        self.assertEqual(req["output_config"], {"effort": "high"})
        self.assertEqual(req["cache_control"], {"type": "ephemeral"})
        self.assertEqual(
            req["context_management"], {"edits": [{"type": "clear_tool_uses_20250919"}]}
        )
        self.assertEqual(req["betas"], BETAS)
        self.assertEqual(req["fallbacks"], "default")

        names = [t["name"] for t in req["tools"]]
        self.assertEqual(
            names, [t.name for t in self.bench.registry.tools()] + ["memory"]
        )
        self.assertEqual(req["tools"][-1], MEMORY_TOOL)
        for tool in req["tools"][:-1]:
            with self.subTest(tool=tool["name"]):
                self.assertTrue(tool["eager_input_streaming"])
                self.assertTrue(tool["description"])
                self.assertEqual(tool["input_schema"]["type"], "object")
        self.assertEqual([m["role"] for m in req["messages"]], ["user", "system"])

    def test_model_and_effort_changes_reach_the_next_request(self) -> None:
        session, events = self.make_session([[("text", "One.")], [("text", "Two.")]])
        self.run_turn(session, "First")
        session.configure(
            model="claude-sonnet-5-5", effort="max", title="  Table check  "
        )
        self.assertEqual(events[-1]["op"], "state")
        self.assertEqual(events[-1]["state"]["model"], "claude-sonnet-5-5")
        self.run_turn(session, "Second")

        self.assertEqual(self.fake.requests[1]["model"], "claude-sonnet-5-5")
        self.assertEqual(self.fake.requests[1]["output_config"], {"effort": "max"})
        self.assertEqual(session.title, "Table check")
        saved = store.read_json(KIND, session.id)
        self.assertEqual(
            (saved["model"], saved["effort"]), ("claude-sonnet-5-5", "max")
        )

    def test_configure_rejects_bad_values(self) -> None:
        session, _events = self.make_session()
        cases = [
            ({"mode": "moon"}, "Mode is sim or robot."),
            ({"model": "gpt-4"}, "Model is one of"),
            ({"effort": "turbo"}, "Effort is one of"),
            ({"approvals": "never"}, "Approvals are ask or auto."),
        ]
        for values, text in cases:
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, text):
                session.configure(**values)
        self.assertEqual(
            (session.mode, session.model, session.effort),
            ("sim", DEFAULT_MODEL, "high"),
        )

    def test_mode_note_is_sent_once_per_mode(self) -> None:
        session, _events = self.make_session(
            [[("text", "a")], [("text", "b")], [("text", "c")]]
        )
        self.run_turn(session, "one")
        self.run_turn(session, "two")
        self.assertEqual(sum(m["role"] == "system" for m in session.messages), 1)

        self.robot.mode = "robot"
        session.configure(mode="robot")
        self.run_turn(session, "three")
        notes = [m["content"] for m in session.messages if m["role"] == "system"]
        self.assertEqual(len(notes), 2)
        self.assertIn("Mode: robot.", notes[1])
        self.assertIn("You are driving the real robot.", notes[1])
        self.assertEqual(self.robot_requests, ["sim", "sim", "robot"])

    def test_a_failing_listener_does_not_stop_the_turn(self) -> None:
        session, _events = self.make_session([[("text", "Still here.")]])

        def broken(_event: dict[str, Any]) -> None:
            raise RuntimeError("page went away")

        session.subscribe(broken)
        self.run_turn(session, "Hello")
        self.assertEqual(session.items[-1]["text"], "Still here.")

    def test_unsubscribed_listener_gets_no_more_events(self) -> None:
        session, _events = self.make_session([[("text", "Hi.")]])
        late: list[dict[str, Any]] = []
        unsubscribe = session.subscribe(late.append)
        unsubscribe()
        unsubscribe()  # twice is fine
        self.run_turn(session, "Hello")
        self.assertEqual(late, [])


class ToolTurnTest(AgentTestCase):
    def test_tool_runs_and_its_result_goes_back_to_claude(self) -> None:
        session, events = self.make_session(
            [
                [("text", "Checking."), ("tool", "probe", {"text": "table"})],
                [("text", "The table is clear.")],
            ]
        )
        self.run_turn(session, "Is the table clear?")

        self.assertEqual(self.bench.calls, [("probe", "table", "sim")])
        [item] = self.tool_items(session, "probe")
        self.assertEqual(item["status"], "done")
        self.assertEqual(item["input"], {"text": "table"})
        self.assertEqual(item["output"], "probe table")
        self.assertEqual((item["group"], item["effect"]), ("system", "read"))
        self.assertNotIn("inputText", item)
        self.assertIn("duration", item)
        # The tool item streamed its input, then went pending -> running -> done.
        statuses = [
            e["item"]["status"]
            for e in events
            if e["op"] == "item" and e["item"]["id"] == item["id"]
        ]
        self.assertEqual(statuses[0], "pending")
        self.assertIn("running", statuses)
        self.assertEqual(statuses[-1], "done")
        self.assertTrue(
            any(e["op"] == "delta" and e["field"] == "inputText" for e in events)
        )

        self.assertEqual(len(self.fake.requests), 2)
        [result] = self.tool_results(self.fake.requests[1])
        self.assertEqual(result["tool_use_id"], item["id"])
        self.assertEqual(self.result_text(result), "probe table")
        self.assertNotIn("is_error", result)
        roles = [m["role"] for m in session.messages]
        self.assertEqual(roles, ["user", "system", "assistant", "user", "assistant"])
        self.assertEqual(session.messages[2]["content"][1]["type"], "tool_use")
        self.assertEqual(session.items[-1]["text"], "The table is clear.")

    def test_tool_errors_come_back_as_error_results(self) -> None:
        session, _events = self.make_session(
            [
                [("tool", "no_such_tool", {}), ("tool", "probe", {"text": 5})],
                [("text", "Both failed.")],
            ]
        )
        self.run_turn(session, "Try things")

        unknown, bad = self.tool_items(session)
        self.assertEqual(
            (unknown["name"], unknown["group"], unknown["status"]),
            ("no_such_tool", "other", "error"),
        )
        self.assertIn("There is no tool named 'no_such_tool'", unknown["output"])
        self.assertEqual(bad["status"], "error")
        self.assertIn("Invalid input for probe", bad["output"])
        self.assertEqual(self.bench.calls, [])
        results = self.tool_results(self.fake.requests[1])
        self.assertEqual([r.get("is_error") for r in results], [True, True])

    def test_memory_tool_writes_below_almond_home(self) -> None:
        command = {
            "command": "create",
            "path": "/memories/site.md",
            "file_text": "The tray is on the right.",
        }
        session, _events = self.make_session(
            [[("tool", "memory", command)], [("text", "Noted.")]]
        )
        self.run_turn(session, "Remember where the tray is")

        [item] = self.tool_items(session, "memory")
        self.assertEqual((item["group"], item["status"]), ("memory", "done"))
        self.assertEqual(item["output"], "Saved /memories/site.md.")
        path = self.home / "agent" / "memory" / "site.md"
        self.assertEqual(path.read_text(), "The tray is on the right.")

    def test_bad_memory_command_is_an_error_result(self) -> None:
        command = {"command": "create", "path": "/etc/passwd", "file_text": "x"}
        session, _events = self.make_session(
            [[("tool", "memory", command)], [("text", "Sorry.")]]
        )
        self.run_turn(session, "Write somewhere odd")
        [item] = self.tool_items(session, "memory")
        self.assertEqual(item["status"], "error")
        self.assertIn("Paths start with /memories.", item["output"])

    def test_tool_images_are_saved_for_the_page(self) -> None:
        session, _events = self.make_session(
            [[("tool", "snapshot", {})], [("text", "I see it.")]]
        )
        self.run_turn(session, "Take a picture")

        [item] = self.tool_items(session, "snapshot")
        self.assertEqual(item["images"], [f"{session.id}-1"])
        image = self.home / "agent" / "images" / f"{session.id}-1.jpg"
        self.assertEqual(image.read_bytes(), b"\xff\xd8\xff\xe0fake-jpeg")
        [result] = self.tool_results(self.fake.requests[1])
        self.assertEqual([b["type"] for b in result["content"]], ["text", "image"])

    def test_sim_events_are_added_to_the_result(self) -> None:
        self.robot.sim_events = ["The red block fell off the table."]
        session, _events = self.make_session(
            [[("tool", "probe", {})], [("text", "Oops.")]]
        )
        self.run_turn(session, "Look")
        [result] = self.tool_results(self.fake.requests[1])
        self.assertIn(
            "Sim events: The red block fell off the table.", self.result_text(result)
        )

    def test_pause_turn_asks_again(self) -> None:
        session, _events = self.make_session(
            [[("text", "Part one.")], [("text", "Part two.")]]
        )
        self.fake.stop_reason_override = ["pause_turn"]
        self.run_turn(session, "Go")
        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(
            [i["text"] for i in session.items if i["kind"] == "text"],
            ["Part one.", "Part two."],
        )

    def test_too_many_rounds_ends_with_a_notice(self) -> None:
        session, _events = self.make_session(
            [[("tool", "probe", {"text": str(n)})] for n in range(5)]
        )
        with mock.patch.object(session_module, "MAX_ROUNDS", 3):
            self.run_turn(session, "Loop")
        self.assertEqual(len(self.fake.requests), 3)
        self.assertEqual(self.bench.names("probe"), ["0", "1", "2"])
        notice = self.notices(session)[-1]
        self.assertEqual(notice["level"], "warn")
        self.assertIn("The agent took 3 steps without finishing.", notice["text"])

    def test_unparseable_tool_input_is_retried(self) -> None:
        session, _events = self.make_session([[("text", "Got it.")]])
        self.fake.errors = [ValueError("Unable to parse tool parameter JSON")]
        self.run_turn(session, "Go")
        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(self.notices(session), [])
        self.assertEqual(session.items[-1]["text"], "Got it.")

    def test_repeated_unparseable_input_gives_up(self) -> None:
        session, _events = self.make_session([[("text", "never")]])
        self.fake.errors = [ValueError("bad json")] * 3
        with self.assertLogs("almond_axol.agent.session", "WARNING"):
            self.run_turn(session, "Go")
        self.assertEqual(len(self.fake.requests), 3)
        notice = self.notices(session)[-1]
        self.assertEqual(notice["level"], "error")
        self.assertEqual(
            notice["text"], "The agent stopped on an error: ValueError: bad json"
        )


class ApprovalTest(AgentTestCase):
    def test_robot_mode_waits_for_approval_then_runs(self) -> None:
        session, events = self.make_session(
            [[("tool", "nudge", {"text": "left"})], [("text", "Moved.")]], mode="robot"
        )
        session.send("Nudge the left arm")
        tool_id = wait_waiting(session)

        [item] = self.tool_items(session, "nudge")
        self.assertEqual(item["id"], tool_id)
        self.assertEqual(item["status"], "approval")
        self.assertEqual(self.bench.calls, [])
        self.assertEqual(len(self.fake.requests), 1)

        session.answer(tool_id, True)
        wait_idle(session)
        self.assertEqual(self.bench.calls, [("nudge", "left", "robot")])
        self.assertEqual(self.tool_items(session, "nudge")[0]["status"], "done")
        statuses = [e["state"]["status"] for e in events if e["op"] == "state"]
        self.assertEqual(statuses, ["running", "waiting", "running", "idle"])
        self.assertIsNone(session.state()["waitingFor"])
        self.assertEqual(session.allowed_tools, set())

    def test_decline_with_note_tells_claude_and_skips_the_tool(self) -> None:
        session, _events = self.make_session(
            [[("tool", "nudge", {"text": "left"})], [("text", "Okay, I left it.")]],
            mode="robot",
        )
        session.send("Nudge the left arm")
        tool_id = wait_waiting(session)
        session.answer(
            tool_id, False, note="  Too close to the table edge.  ", always=True
        )
        wait_idle(session)

        self.assertEqual(self.bench.calls, [])
        [item] = self.tool_items(session, "nudge")
        self.assertEqual(item["status"], "declined")
        self.assertEqual(
            item["data"], {"declined": True, "note": "Too close to the table edge."}
        )
        [result] = self.tool_results(self.fake.requests[1])
        self.assertTrue(result["is_error"])
        self.assertEqual(
            self.result_text(result),
            "The operator declined this action. They said: Too close to the table edge.",
        )
        # always only counts for an approval.
        self.assertEqual(session.allowed_tools, set())

    def test_decline_without_note(self) -> None:
        session, _events = self.make_session(
            [[("tool", "nudge", {})], [("text", "Okay.")]], mode="robot"
        )
        session.send("Nudge")
        session.answer(wait_waiting(session), False)
        wait_idle(session)
        [result] = self.tool_results(self.fake.requests[1])
        self.assertEqual(self.result_text(result), "The operator declined this action.")

    def test_always_allows_the_tool_for_the_rest_of_the_chat(self) -> None:
        session, events = self.make_session(
            [
                [("tool", "nudge", {"text": "1"})],
                [("tool", "nudge", {"text": "2"})],
                [("text", "Done twice.")],
            ],
            mode="robot",
        )
        session.send("Nudge twice")
        session.answer(wait_waiting(session), True, always=True)
        wait_idle(session)

        self.assertEqual(self.bench.names("nudge"), ["1", "2"])
        statuses = [e["state"]["status"] for e in events if e["op"] == "state"]
        self.assertEqual(statuses.count("waiting"), 1)
        self.assertEqual(session.state()["allowedTools"], ["nudge"])

        # Back to sim clears what was allowed.
        session.configure(mode="sim")
        self.assertEqual(session.allowed_tools, set())

    def test_auto_approvals_skip_asking(self) -> None:
        session, events = self.make_session(
            [[("tool", "nudge", {"text": "x"})], [("text", "Done.")]], mode="robot"
        )
        session.configure(approvals="auto")
        self.run_turn(session, "Nudge")
        self.assertEqual(self.bench.names("nudge"), ["x"])
        self.assertNotIn(
            "waiting", [e["state"]["status"] for e in events if e["op"] == "state"]
        )

        # Switching to sim puts approvals back to ask.
        session.configure(mode="sim")
        self.assertEqual(session.approvals, "ask")

    def test_sim_mode_runs_act_and_code_tools_without_asking(self) -> None:
        session, _events = self.make_session(
            [
                [("tool", "nudge", {"text": "a"}), ("tool", "run_code", {"text": "b"})],
                [("text", "Done.")],
            ]
        )
        self.run_turn(session, "Go")
        self.assertEqual([c[0] for c in self.bench.calls], ["nudge", "run_code"])

    def test_external_act_tool_asks_in_sim(self) -> None:
        session, _events = self.make_session(
            [[("tool", "remote_act", {"text": "print"})], [("text", "Started.")]]
        )
        session.send("Start the print")
        tool_id = wait_waiting(session)
        self.assertEqual(self.bench.calls, [])
        session.answer(tool_id, True)
        wait_idle(session)
        self.assertEqual(self.bench.names("remote_act"), ["print"])

    def test_always_allowed_tool_never_asks(self) -> None:
        session, events = self.make_session(
            [[("tool", "halt", {})], [("text", "Stopped.")]], mode="robot"
        )
        self.run_turn(session, "Halt")
        self.assertEqual([c[0] for c in self.bench.calls], ["halt"])
        self.assertNotIn(
            "waiting", [e["state"]["status"] for e in events if e["op"] == "state"]
        )

    def test_answer_for_a_call_that_is_not_waiting(self) -> None:
        session, _events = self.make_session()
        with self.assertRaisesRegex(ValueError, "no longer waiting for approval"):
            session.answer("toolu_nothing", True)

        session, _events = self.make_session(
            [[("tool", "nudge", {})], [("text", "ok")]], mode="robot"
        )
        session.send("Nudge")
        tool_id = wait_waiting(session)
        with self.assertRaisesRegex(ValueError, "no longer waiting for approval"):
            session.answer("toolu_other", True)
        session.answer(tool_id, True)
        wait_idle(session)


class OutsideInputTest(AgentTestCase):
    def test_outside_text_makes_code_ask_in_sim(self) -> None:
        for tool in ("remote_read", "parcel_peek"):
            with self.subTest(tool=tool):
                self.bench.calls.clear()
                session, _events = self.make_session(
                    [
                        [("tool", "run_code", {"text": "before"})],
                        [("text", "Ran it.")],
                        [("tool", tool, {"text": "news"})],
                        [("tool", "run_code", {"text": "after"})],
                        [("text", "Ran it again.")],
                    ]
                )
                # Before any outside text, code runs in sim without asking.
                self.run_turn(session, "Run the code")
                self.assertFalse(session.outside_input)
                self.assertEqual(self.bench.names("run_code"), ["before"])

                session.send("Read the service, then run the code")
                tool_id = wait_waiting(session)
                self.assertTrue(session.outside_input)
                self.assertEqual(self.bench.names(tool), ["news"])
                self.assertEqual(self.bench.names("run_code"), ["before"])
                self.assertEqual(
                    self.tool_items(session, "run_code")[-1]["id"], tool_id
                )
                session.answer(tool_id, True)
                wait_idle(session)
                self.assertEqual(self.bench.names("run_code"), ["before", "after"])
                self.assertTrue(store.read_json(KIND, session.id)["outsideInput"])

    def test_other_external_tools_do_not_count_as_outside_text(self) -> None:
        session, _events = self.make_session(
            [
                [("tool", "settings_peek", {}), ("tool", "probe", {})],
                [("tool", "run_code", {})],
                [("text", "ok")],
            ]
        )
        self.run_turn(session, "Go")
        self.assertFalse(session.outside_input)
        self.assertEqual(
            [c[0] for c in self.bench.calls], ["settings_peek", "probe", "run_code"]
        )

    def test_outside_input_survives_save_and_load(self) -> None:
        session, _events = self.make_session(
            [[("tool", "remote_read", {})], [("text", "Read it.")]]
        )
        self.run_turn(session, "Read the service")
        self.assertTrue(session.outside_input)

        reloaded, _events = self.make_session(
            [[("tool", "run_code", {"text": "later"})], [("text", "ok")]],
            session_id=session.id,
        )
        reloaded.load_from(store.read_json(KIND, session.id))
        self.assertTrue(reloaded.outside_input)
        reloaded.send("Run the code")
        tool_id = wait_waiting(reloaded)
        reloaded.answer(tool_id, False, note="Not after reading the web.")
        wait_idle(reloaded)
        self.assertEqual(self.bench.names("run_code"), [])


class StopTest(AgentTestCase):
    def test_stop_while_a_tool_runs(self) -> None:
        session, _events = self.make_session(
            [[("tool", "slow", {"text": "x"})], [("text", "never sent")]]
        )
        session.send("Wait a while")
        self.assertTrue(self.bench.slow_started.wait(WAIT_S))
        session.stop()
        wait_idle(session)

        self.assertEqual(self.robot.stop_calls, 1)
        self.assertFalse(self.robot.cancel.is_set())
        self.assertEqual(len(self.fake.requests), 1)
        [item] = self.tool_items(session, "slow")
        self.assertEqual(item["status"], "error")
        self.assertEqual(item["output"], "Stopped by the operator.")
        self.assertEqual(self.notices(session)[-1]["text"], "Stopped.")

        # The next message joins the stopped call's result in one user turn.
        self.fake.turns = [[("text", "Going on.")]]
        self.run_turn(session, "Carry on")
        last = self.fake.requests[-1]["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertEqual([b["type"] for b in last["content"]], ["tool_result", "text"])
        self.assertEqual(last["content"][1]["text"], "Carry on")
        self.assertEqual(session.items[-1]["text"], "Going on.")

    def test_stop_shows_stopping_until_the_turn_ends(self) -> None:
        session, events = self.make_session(
            [[("tool", "hold", {})], [("text", "never sent")]]
        )
        session.send("Hold")
        self.assertTrue(self.bench.hold_started.wait(WAIT_S))
        session.stop()
        self.assertEqual(session.status, "stopping")
        self.assertTrue(session.running)
        self.bench.hold_release.set()
        wait_idle(session)

        statuses = [e["state"]["status"] for e in events if e["op"] == "state"]
        self.assertEqual(statuses, ["running", "stopping", "idle"])
        # A tool that finishes after Stop keeps its result; nothing else runs.
        self.assertEqual(self.tool_items(session, "hold")[0]["status"], "done")
        self.assertEqual(len(self.fake.requests), 1)
        self.assertEqual(self.notices(session)[-1]["text"], "Stopped.")

    def test_stop_while_waiting_for_approval(self) -> None:
        session, _events = self.make_session(
            [[("tool", "nudge", {})], [("text", "never")]], mode="robot"
        )
        session.send("Nudge")
        wait_waiting(session)
        session.stop()
        wait_idle(session)

        self.assertEqual(self.bench.calls, [])
        [item] = self.tool_items(session, "nudge")
        self.assertEqual(item["status"], "error")
        self.assertEqual(item["output"], "Not run: the operator pressed Stop.")
        self.assertEqual(self.notices(session)[-1]["text"], "Stopped.")
        self.assertEqual(len(self.fake.requests), 1)
        self.assertIsNone(session.state()["waitingFor"])

    def test_stop_partway_through_a_reply(self) -> None:
        session, _events = self.make_session(
            [[("text", "I'll look at"), ("tool", "probe", {"text": "x"})]]
        )

        def press_stop(position: int, _event: Any) -> None:
            if position == 4:  # the tool input's first delta
                session.stop()

        self.fake.on_event = press_stop
        self.run_turn(session, "Look")

        self.assertEqual(self.bench.calls, [])
        text = next(i for i in session.items if i["kind"] == "text")
        self.assertTrue(text["stopped"])
        [tool] = self.tool_items(session, "probe")
        self.assertEqual(
            (tool["status"], tool["output"]), ("skipped", "Not run: stopped.")
        )
        self.assertEqual(self.notices(session)[-1]["text"], "Stopped.")
        self.assertNotIn("assistant", [m["role"] for m in session.messages])

    def test_stop_when_idle_is_harmless(self) -> None:
        session, events = self.make_session([[("text", "Hello.")]])
        session.stop()
        self.assertEqual(session.status, "idle")
        self.assertEqual([e for e in events if e["op"] == "state"], [])
        self.run_turn(session, "Hi")
        self.assertEqual(session.items[-1]["text"], "Hello.")

    def test_stop_skips_the_rest_of_the_reply_without_asking_again(self) -> None:
        """After Stop, the other calls in the same reply are skipped, not
        sent for approval."""
        session, _events = self.make_session(
            [
                [("tool", "nudge", {"text": "1"}), ("tool", "nudge", {"text": "2"})],
                [("text", "never")],
            ],
            mode="robot",
        )
        session.send("Nudge twice")
        first = wait_waiting(session)
        session.stop()
        wait_for(
            lambda: not session.running
            or session.state()["waitingFor"] not in (None, first),
            "the turn to end or ask again",
        )
        self.assertFalse(session.running, "Stop led to a second approval request")
        self.assertEqual(self.bench.calls, [])


class StopReasonTest(AgentTestCase):
    def test_refusal_adds_a_notice(self) -> None:
        session, _events = self.make_session([[("text", "I can't help with that.")]])
        self.fake.stop_reason_override = ["refusal"]
        self.run_turn(session, "Do something odd")
        notice = self.notices(session)[-1]
        self.assertEqual(notice["level"], "warn")
        self.assertEqual(
            notice["text"],
            "The model declined this request. Rephrase it, or start a new chat.",
        )
        self.assertEqual(session.status, "idle")
        self.assertEqual(session.messages[-1]["role"], "assistant")

    def test_refusal_closes_tool_calls_without_running_them(self) -> None:
        session, _events = self.make_session([[("tool", "probe", {"text": "x"})]])
        self.fake.stop_reason_override = ["refusal"]
        self.run_turn(session, "Do something odd")
        self.assertEqual(self.bench.calls, [])
        [item] = self.tool_items(session, "probe")
        self.assertEqual(
            (item["status"], item["output"]),
            ("skipped", "Not run: the reply was declined."),
        )
        last = session.messages[-1]
        self.assertEqual(last["role"], "user")
        self.assertEqual(last["content"][0]["tool_use_id"], item["id"])
        self.assertTrue(last["content"][0]["is_error"])
        self.assertEqual(len(self.fake.requests), 1)

    def test_max_tokens_without_tools_adds_a_notice(self) -> None:
        session, _events = self.make_session([[("text", "A very long ans")]])
        self.fake.stop_reason_override = ["max_tokens"]
        self.run_turn(session, "Write a lot")
        notice = self.notices(session)[-1]
        self.assertEqual(
            (notice["level"], notice["text"]),
            ("warn", "The reply hit its length limit."),
        )
        self.assertEqual(len(self.fake.requests), 1)

    def test_max_tokens_with_a_tool_call_skips_it_and_goes_on(self) -> None:
        session, _events = self.make_session(
            [[("tool", "probe", {"text": "cut"})], [("text", "Shorter now.")]]
        )
        self.fake.stop_reason_override = ["max_tokens"]
        self.run_turn(session, "Write a big skill")
        self.assertEqual(self.bench.calls, [])
        [item] = self.tool_items(session, "probe")
        self.assertEqual(item["status"], "skipped")
        self.assertIn("length limit", item["output"])
        self.assertEqual(len(self.fake.requests), 2)
        [result] = self.tool_results(self.fake.requests[1])
        self.assertTrue(result["is_error"])
        self.assertEqual(session.items[-1]["text"], "Shorter now.")

    def test_fallback_reply_adds_a_notice(self) -> None:
        session, _events = self.make_session([[("text", "Here you go.")]])
        self.fake.fallback_models = ["claude-sonnet-5-5"]
        self.run_turn(session, "Hello")
        notice = self.notices(session)[-1]
        self.assertEqual(notice["level"], "info")
        self.assertEqual(
            notice["text"],
            "This reply came from claude-sonnet-5-5 after claude-opus-5-5 declined it.",
        )


class ErrorTest(AgentTestCase):
    def test_client_errors_become_readable_notices(self) -> None:
        request = httpx.Request("POST", "https://api.anthropic.invalid/v1/messages")

        def response(code: int) -> httpx.Response:
            return httpx.Response(code, request=request)

        cases = [
            (
                anthropic.APIStatusError(
                    "Overloaded", response=response(529), body=None
                ),
                "The Claude API returned an error (529): Overloaded",
            ),
            (
                anthropic.AuthenticationError(
                    "invalid x-api-key", response=response(401), body=None
                ),
                "The Claude API did not accept the key. Add a valid API key in the agent's settings.",
            ),
            (
                anthropic.PermissionDeniedError(
                    "no access", response=response(403), body=None
                ),
                "This API key can't use the chosen model. Pick another model in the agent's settings.",
            ),
            (
                anthropic.RateLimitError(
                    "slow down", response=response(429), body=None
                ),
                "The Claude API is rate limiting this key. Wait a minute, then send your message again.",
            ),
            (
                anthropic.APIConnectionError(request=request),
                "Could not reach the Claude API. Check the robot's internet connection, then try again.",
            ),
            (
                TypeError(
                    "Could not resolve authentication method. Expected either api_key or auth_token to be set."
                ),
                "No Claude API key is set. Add one in the agent's settings.",
            ),
            (
                RuntimeError("socket closed"),
                "The agent stopped on an error: RuntimeError: socket closed",
            ),
        ]
        session, _events = self.make_session()
        for exc, expected in cases:
            with self.subTest(error=type(exc).__name__):
                self.fake.errors = [exc]
                with self.assertLogs("almond_axol.agent.session", "ERROR"):
                    self.run_turn(session, "Look at the table")
                notice = session.items[-1]
                self.assertEqual(notice["kind"], "notice")
                self.assertEqual(notice["level"], "error")
                self.assertEqual(notice["text"], expected)
                self.assertEqual(session.status, "idle")
                self.assertIsNone(session.state()["waitingFor"])
        # The turn lock was released every time: a normal turn still works.
        self.fake.turns = [[("text", "Working again.")]]
        self.run_turn(session, "Try again")
        self.assertEqual(session.items[-1]["text"], "Working again.")

    def test_robot_that_cannot_start_ends_the_turn(self) -> None:
        session, _events = self.make_session([[("text", "Hello.")]])
        self.robot_error = RuntimeError("The simulator failed to start: no display")
        self.run_turn(session, "Hi")
        notice = self.notices(session)[-1]
        self.assertEqual(
            (notice["level"], notice["text"]),
            ("error", "The simulator failed to start: no display"),
        )
        self.assertEqual(self.fake.requests, [])

        self.robot_error = None
        self.run_turn(session, "Hi again")
        self.assertEqual(session.items[-1]["text"], "Hello.")


class BusyTest(AgentTestCase):
    def test_send_while_running_is_refused(self) -> None:
        session, _events = self.make_session(
            [[("tool", "nudge", {})], [("text", "ok")]], mode="robot"
        )
        session.send("Nudge")
        tool_id = wait_waiting(session)
        items = len(session.items)
        with self.assertRaisesRegex(
            SessionBusy, "The agent is still working. Wait for it or press Stop."
        ):
            session.send("Another thing")
        with self.assertRaisesRegex(SessionBusy, "Stop the agent before you switch"):
            session.configure(mode="sim")
        session.configure(effort="low")  # allowed while running
        self.assertEqual(len(session.items), items)
        session.answer(tool_id, True)
        wait_idle(session)

    def test_only_one_chat_runs_at_a_time(self) -> None:
        lock = threading.Lock()
        first, _events = self.make_session(
            [[("tool", "nudge", {})], [("text", "ok")]], mode="robot", lock=lock
        )
        second, _events = self.make_session(lock=lock)
        first.send("Nudge")
        tool_id = wait_waiting(first)
        with self.assertRaisesRegex(
            SessionBusy, "Another chat is running. Stop it first."
        ):
            second.send("Hello")
        self.assertEqual(second.items, [])
        self.assertEqual(second.status, "idle")

        first.answer(tool_id, True)
        wait_idle(first)
        self.fake.turns = [[("text", "My turn.")]]
        self.run_turn(second, "Hello")
        self.assertEqual(second.items[-1]["text"], "My turn.")

    def test_empty_message_is_refused(self) -> None:
        session, _events = self.make_session()
        with self.assertRaisesRegex(ValueError, "Type a message first."):
            session.send("  \n ")
        self.assertEqual(session.items, [])


class PersistenceTest(AgentTestCase):
    def test_save_and_load_reproduce_the_chat(self) -> None:
        session, _events = self.make_session(
            [
                [("text", "Looking."), ("tool", "snapshot", {})],
                [("text", "I see it.")],
                [("text", "Again.")],
            ]
        )
        self.run_turn(session, "Take a picture")
        session.configure(model="claude-haiku-5-5", effort="low", title="Picture test")
        json.dumps(session.to_json())  # JSON-able

        saved = store.read_json(KIND, session.id)
        self.assertEqual(saved["version"], 1)
        loaded, _events = self.make_session(session_id=session.id)
        loaded.load_from(saved)
        for attr in (
            "title",
            "mode",
            "model",
            "effort",
            "created",
            "updated",
            "usage",
            "items",
            "messages",
        ):
            with self.subTest(attr=attr):
                self.assertEqual(getattr(loaded, attr), getattr(session, attr))
        self.assertEqual(loaded._noted_mode, "sim")  # noqa: SLF001
        self.assertEqual(loaded._img_count, 1)  # noqa: SLF001

        # The loaded chat goes on without a second mode note, and its next
        # picture gets a new name.
        self.fake.turns = [[("tool", "snapshot", {})], [("text", "Again.")]]
        self.run_turn(loaded, "Another picture")
        request = self.fake.requests[-1]
        self.assertEqual(sum(m["role"] == "system" for m in request["messages"]), 1)
        self.assertEqual(request["model"], "claude-haiku-5-5")
        self.assertEqual(
            self.tool_items(loaded, "snapshot")[-1]["images"], [f"{session.id}-2"]
        )

    def test_load_marks_cut_off_tool_calls_skipped_and_fixes_bad_values(self) -> None:
        session, _events = self.make_session()
        data = {
            "title": "Old chat",
            "mode": "moon",
            "model": "gpt-4",
            "effort": "turbo",
            "items": [
                {"id": "a", "kind": "tool", "status": "pending"},
                {"id": "b", "kind": "tool", "status": "running"},
                {"id": "c", "kind": "tool", "status": "approval"},
                {"id": "d", "kind": "tool", "status": "done"},
                {"id": "e", "kind": "text", "text": "hi"},
            ],
        }
        session.load_from(data)
        self.assertEqual(
            [i.get("status") for i in session.items],
            ["skipped", "skipped", "skipped", "done", None],
        )
        self.assertEqual(
            (session.title, session.mode, session.model, session.effort),
            ("Old chat", "sim", DEFAULT_MODEL, "high"),
        )
        self.assertFalse(session.outside_input)

    def test_state_and_summary(self) -> None:
        session, _events = self.make_session([[("text", "Hi.")]])
        self.run_turn(session, "Hello there")
        state = session.state()
        for key in (
            "id",
            "title",
            "mode",
            "model",
            "effort",
            "approvals",
            "status",
            "error",
            "waitingFor",
            "usage",
            "allowedTools",
            "created",
            "updated",
        ):
            self.assertIn(key, state)
        summary = session.summary()
        self.assertEqual(
            (summary["id"], summary["title"], summary["turns"]),
            (session.id, "Hello there", 1),
        )


class ManagerTest(AgentTestCase):
    def setUp(self) -> None:
        super().setUp()
        from almond_axol.agent.manager import AgentManager

        self.manager_cls = AgentManager
        self.manager = self.make_manager()

    def make_manager(self) -> Any:
        manager = self.manager_cls(load_plugins=False)
        manager.client = lambda: self.fake
        self.addCleanup(manager.close)
        return manager

    def test_create_get_list_delete(self) -> None:
        manager = self.manager
        a = manager.create("sim")
        b = manager.create("robot")
        self.assertIs(manager.get(a.id), a)
        self.assertEqual(b.mode, "robot")
        self.assertEqual({s["id"] for s in manager.list()}, {a.id, b.id})
        with self.assertRaisesRegex(ValueError, "Mode is sim or robot."):
            manager.create("moon")
        self.assertEqual(len(manager.list()), 2)
        with self.assertRaises(store.StoreError):
            manager.get("sMissing")
        with self.assertRaisesRegex(store.StoreError, "Invalid chat id"):
            manager.get("../etc")

        self.assertTrue(manager.delete(a.id))
        self.assertFalse(manager.delete(a.id))
        self.assertEqual([s["id"] for s in manager.list()], [b.id])

    def test_new_chats_take_the_saved_config(self) -> None:
        self.manager.update_config({"model": "claude-sonnet-5-5", "effort": "low"})
        with self.assertRaisesRegex(ValueError, "Effort is one of"):
            self.manager.update_config({"effort": "turbo"})
        fresh = self.make_manager()
        self.assertEqual(
            (fresh.config.model, fresh.config.effort), ("claude-sonnet-5-5", "low")
        )
        session = fresh.create()
        self.assertEqual((session.model, session.effort), ("claude-sonnet-5-5", "low"))

    def test_a_new_manager_loads_saved_chats(self) -> None:
        self.manager.robot_for = self.robot_for
        session = self.manager.create("sim")
        self.addCleanup(shut_down, session)
        self.fake.turns = [[("tool", "nudge", {})]]
        self.fake.on_event = (
            lambda position, _e: session.stop() if position == 1 else None
        )
        self.run_turn(session, "Nudge")

        restarted = self.make_manager()
        listed = restarted.list()
        self.assertEqual(
            [(s["id"], s["turns"], s["status"]) for s in listed],
            [(session.id, 1, "idle")],
        )
        loaded = restarted.get(session.id)
        self.assertIsNot(loaded, session)
        self.assertEqual(loaded.items, session.items)
        self.assertEqual(loaded.title, "Nudge")

    def test_key_status_and_client(self) -> None:
        from almond_axol.agent.manager import AgentManager

        manager = AgentManager(
            load_plugins=False
        )  # the real client(), never called over the network
        self.addCleanup(manager.close)
        self.assertEqual(
            manager.key_status(),
            {"saved": False, "environment": False, "source": None, "hint": None},
        )
        with self.assertRaisesRegex(ValueError, "doesn't look like a Claude API key"):
            manager.set_key("short")
        with self.assertRaisesRegex(ValueError, "doesn't look like a Claude API key"):
            manager.set_key("sk-ant-test with spaces in it")

        key = "sk-ant-test-0123456789abcd"
        status = manager.set_key(f"  {key}  ")
        self.assertEqual(
            status,
            {"saved": True, "environment": False, "source": "saved", "hint": "...abcd"},
        )
        self.assertEqual((self.home / "agent" / "api_key").read_text(), key)
        client = manager.client()
        self.assertIsInstance(client, anthropic.Anthropic)
        self.assertEqual(client.api_key, key)
        self.assertIs(manager.client(), client)

        manager.set_key("sk-ant-test-9999999999wxyz")
        self.assertIsNot(manager.client(), client)
        self.assertEqual(manager.client().api_key, "sk-ant-test-9999999999wxyz")

        with mock.patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "sk-ant-env-0000000000"}
        ):
            self.assertEqual(manager.set_key(None)["source"], "environment")
        self.assertFalse((self.home / "agent" / "api_key").exists())

    def test_robot_mode_needs_nothing_running_first(self) -> None:
        from almond_axol.agent.live import NO_HARDWARE

        session = self.manager.create("robot")
        self.addCleanup(shut_down, session)
        self.fake.turns = [[("text", "Ready.")]]
        self.run_turn(session, "Are you there?")
        self.assertEqual(self.notices(session), [])
        self.assertEqual(len(self.fake.requests), 1)
        status = self.manager.status()["robot"]
        self.assertFalse(status["on"])
        # Without the control panel there is no robot to turn on.
        self.assertEqual(status["message"], NO_HARDWARE)
        with self.assertRaises(RobotError):
            self.manager.robot_for("robot").require_connection()

    def test_robot_enable_turns_the_robot_on_and_it_turns_off_after(self) -> None:
        from almond_axol.agent.hardware import RobotDriver
        from almond_axol.agent.live import TURNING_ON, LiveRobot
        from almond_axol.jog.backends import SimBackend
        from almond_axol.jog.session import JogSession
        from tests.test_agent_live import FakeHardware
        from tests.test_jog import _FakePlanner

        hardware = FakeHardware()
        manager = self.manager
        manager._live = LiveRobot(  # noqa: SLF001 - a robot without hardware
            driver=RobotDriver(
                hardware,
                session_factory=lambda cfg: JogSession(
                    SimBackend("mobile"), _FakePlanner, rate=200.0
                ),
                cameras_factory=None,
                realtime=False,
            ),
            in_use=manager._robot_in_use,  # noqa: SLF001
        )
        self.addCleanup(manager._live.release)  # noqa: SLF001
        session = manager.create("robot")
        self.addCleanup(shut_down, session)
        session.configure(approvals="auto")
        self.fake.turns = [[("tool", "robot_enable", {})], [("text", "On.")]]
        self.run_turn(session, "Turn on")
        item = self.tool_items(session, "robot_enable")[0]
        self.assertEqual(item["status"], "done", item)
        self.assertIn(TURNING_ON, item["progress"])
        self.assertEqual(hardware.claims, 1)
        self.assertTrue(manager.status()["robot"]["on"])

        # A chat in Robot mode keeps it on; switching it to sim turns it off.
        manager.release_robot_if_unused()
        self.assertTrue(manager.status()["robot"]["on"])
        session.configure(mode="sim")
        manager.release_robot_if_unused()
        self.assertFalse(manager.status()["robot"]["on"])
        self.assertEqual(hardware.released, [False])

    def test_stop_all_stops_the_running_chat(self) -> None:
        self.manager.robot_for = self.robot_for
        self.manager.registry.tool("bench_nudge", group="arms", effect="act")(
            _bench_nudge
        )
        session = self.manager.create("robot")
        self.addCleanup(shut_down, session)
        self.fake.turns = [[("tool", "bench_nudge", {})], [("text", "never")]]
        session.send("Nudge")
        wait_waiting(session)
        self.assertIs(self.manager.running(), session)
        self.assertEqual(self.manager.status()["running"], session.id)
        self.manager.stop_all()
        wait_idle(session)
        self.assertIsNone(self.manager.running())
        self.assertEqual(
            self.tool_items(session, "bench_nudge")[0]["output"],
            "Not run: the operator pressed Stop.",
        )


def _bench_nudge(ctx: ToolContext, args: TextArgs) -> str:
    """Move an arm a little."""
    return "nudged"


if __name__ == "__main__":
    unittest.main()
