"""The robot agent's memory: notes, the attempt log, skills, what a new
conversation starts with, the panel's routes and the agent's tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from almond_axol.agent import memory as memory_module
from almond_axol.agent.chat import (
    MEMORY_TOOLS,
    SYSTEM_PROMPT,
    AgentChat,
    AgentKeys,
    AgentSettings,
    server_tools,
    tool_label,
)
from almond_axol.agent.memory import AgentMemory, MemoryProblem, slug
from almond_axol.agent.robot import RobotTools


class _Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def _memory(tmp_path: Path) -> AgentMemory:
    return AgentMemory(tmp_path / "agent", clock=_Clock())


# -- notes ---------------------------------------------------------------------------


def test_notes_are_kept_found_by_topic_and_deleted(tmp_path: Path) -> None:
    m = _memory(tmp_path)
    a = m.remember("black box", "Open on top: pinch one wall, line up first.")
    b = m.remember("HQ desk", "The desk edge is 20 cm in front of the torso.")
    c = m.remember("glasses", "Close across the folded arms.", author="operator")
    assert [a["id"], b["id"], c["id"]] == [1, 2, 3]
    assert c["author"] == "operator" and a["author"] == "agent"
    assert [n["topic"] for n in m.recall()] == ["black box", "glasses", "HQ desk"]
    assert [n["id"] for n in m.recall("box")] == [1]
    assert [n["id"] for n in m.recall("folded arms")] == [3]
    assert m.recall("pliers") == []
    # The agent deletes only its own notes.
    with pytest.raises(MemoryProblem, match="operator"):
        m.forget(3, author="agent")
    assert m.forget(1, author="agent") is True
    assert m.forget(1) is False
    assert m.forget(3) is True
    assert [n["id"] for n in m.notes()] == [2]
    # A new id never reuses a deleted one past the newest.
    assert m.remember("x", "y")["id"] == 3


def test_notes_refuse_empty_and_long_text(tmp_path: Path) -> None:
    m = _memory(tmp_path)
    with pytest.raises(MemoryProblem, match="topic"):
        m.remember("  ", "text")
    with pytest.raises(MemoryProblem, match="empty"):
        m.remember("box", " ")
    with pytest.raises(MemoryProblem, match="500"):
        m.remember("box", "x" * 501)
    with pytest.raises(MemoryProblem, match="60"):
        m.remember("t" * 61, "x")
    assert m.notes() == []


def test_the_oldest_agent_note_goes_past_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory_module, "MAX_NOTES", 3)
    m = _memory(tmp_path)
    m.remember("a", "from the operator", author="operator")
    m.remember("b", "one")
    m.remember("c", "two")
    m.remember("d", "three")
    assert [n["text"] for n in m.notes()] == ["from the operator", "two", "three"]


def test_a_broken_notes_file_reads_as_empty(tmp_path: Path) -> None:
    m = _memory(tmp_path)
    m.notes_path.parent.mkdir(parents=True)
    m.notes_path.write_text("{not json")
    assert m.notes() == [] and m.recall("x") == []
    m.notes_path.write_text(
        json.dumps({"notes": [{"id": "x"}, 3, {"id": 2, "topic": "t", "text": "ok"}]})
    )
    assert [n["id"] for n in m.notes()] == [2]
    assert m.prompt_section().count("note 2") == 1


# -- attempts --------------------------------------------------------------------------


def test_past_attempts_finds_earlier_tries_by_task_and_result(tmp_path: Path) -> None:
    m = _memory(tmp_path)
    m.log_attempt(
        turn="1",
        task="pick up the black box",
        tool="line_up",
        args={"camera": "overhead", "x1": 937},
        result="The object is 12.2 cm across there, but the gripper opens only 9.5 cm.",
        failed=True,
    )
    m.log_attempt(
        turn="1",
        task="pick up the black box",
        tool="pick",
        args={"camera": "overhead", "x1": 919},
        result='{"holding": false}',
        failed=False,
    )
    m.log_end(
        turn="1",
        task="pick up the black box",
        reply="Both tries missed.",
        stopped=False,
    )
    m.log_attempt(
        turn="2", task="go to the kitchen", tool="navigate", args={"waypoint": "kitchen"},
        result='{"arrived": "kitchen"}', failed=False,
    )  # fmt: skip

    text = m.past_attempts("black box")
    assert text.startswith('Task "pick up the black box"')
    assert "- line_up" in text and "FAILED The object is 12.2 cm" in text
    assert "- pick" in text and "ended: Both tries missed." in text
    assert "kitchen" not in text
    # Words of a result find the task too.
    assert "black box" in m.past_attempts("gripper opens")
    # No query: the newest task first.
    latest = m.past_attempts()
    assert latest.index("go to the kitchen") < latest.index("black box")
    assert m.past_attempts("pliers") == "No earlier attempts match that."
    # The reply that asks is left out.
    assert "kitchen" not in m.past_attempts(skip_turn="2")
    # The limit counts tool calls.
    assert m.past_attempts("black box", limit=1).count("\n  - ") == 1


def test_the_attempt_log_keeps_the_newest_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory_module, "ATTEMPTS_KEPT", 5)
    monkeypatch.setattr(memory_module, "ATTEMPTS_TRIM_BYTES", 600)
    m = _memory(tmp_path)
    for i in range(20):
        m.log_attempt(
            turn=str(i),
            task=f"task {i}",
            tool="look",
            args={},
            result="ok",
            failed=False,
        )
    lines = m.attempts()
    assert len(lines) <= 5
    assert lines[-1]["task"] == "task 19"
    # A broken line is skipped, not fatal.
    with m.attempts_path.open("a") as f:
        f.write("{broken\n")
    assert m.attempts()[-1]["task"] == "task 19"


def test_logging_never_raises(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("")
    m = AgentMemory(blocked)  # a file where the folder should be
    m.log_attempt(turn="1", task="t", tool="look", args={}, result="", failed=False)
    m.log_end(turn="1", task="t", reply="", stopped=False)
    assert m.attempts() == [] and m.notes() == [] and m.skills() == []
    assert m.prompt_section() == ""


# -- skills ------------------------------------------------------------------------------


def test_a_skill_goes_from_draft_to_approved_and_a_new_draft_waits(
    tmp_path: Path,
) -> None:
    m = _memory(tmp_path)
    s = m.save_skill(
        "Put glasses in the case",
        "When the operator asks to put the glasses away.",
        "1. line_up on the folded arms.\n2. pick.\n3. place in the case.",
    )
    assert s.slug == "put-glasses-in-the-case" and s.status == "draft"
    assert (m.skills_dir / s.slug / "DRAFT.md").exists()
    assert not (m.skills_dir / s.slug / "SKILL.md").exists()
    text = m.use_skill("put glasses in the case")
    assert "draft" in text and "tell the operator" in text and "line_up" in text

    approved = m.approve_skill(s.slug)
    assert approved.status == "approved" and approved.draft is None
    assert "status: approved" in (m.skills_dir / s.slug / "SKILL.md").read_text()
    assert "draft" not in m.use_skill("Put glasses in the case").splitlines()[0]

    # A new draft waits beside the approved one, which the agent keeps using.
    revised = m.save_skill(
        "Put glasses in the case", "Putting the glasses away.", "1. A better way."
    )
    assert revised.status == "revised"
    assert revised.approved and "line_up" in revised.approved
    assert revised.draft == "1. A better way."
    used = m.use_skill("put glasses in the case")
    assert "line_up" in used and "A better way" not in used and "newer draft" in used
    assert m.approve_skill(s.slug).approved == "1. A better way."
    with pytest.raises(MemoryProblem, match="no draft"):
        m.approve_skill(s.slug)

    assert m.delete_skill(s.slug) is True
    assert m.skills() == [] and m.delete_skill(s.slug) is False
    with pytest.raises(MemoryProblem, match="No skill"):
        m.use_skill("put glasses in the case")
    with pytest.raises(MemoryProblem, match="no skill"):
        m.approve_skill("nothing here")


def test_skills_refuse_what_is_missing_or_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _memory(tmp_path)
    with pytest.raises(MemoryProblem, match="name"):
        m.save_skill("!!", "d", "s")
    with pytest.raises(MemoryProblem, match="when to use"):
        m.save_skill("a", "", "s")
    with pytest.raises(MemoryProblem, match="steps"):
        m.save_skill("a", "d", "  ")
    with pytest.raises(MemoryProblem, match="8000"):
        m.save_skill("a", "d", "x" * 8001)
    monkeypatch.setattr(memory_module, "MAX_SKILLS", 2)
    m.save_skill("one", "d", "s")
    m.save_skill("two", "d", "s")
    with pytest.raises(MemoryProblem, match="delete some"):
        m.save_skill("three", "d", "s")
    # A new draft of a skill that is there still saves.
    assert m.save_skill("two", "d2", "s2").draft == "s2"
    assert slug("  Put   Glasses / In Case ") == "put-glasses-in-case"


# -- what a new conversation starts with --------------------------------------------------


def test_the_prompt_section_lists_notes_and_skills_the_same_way_each_time(
    tmp_path: Path,
) -> None:
    m = _memory(tmp_path)
    assert m.prompt_section() == ""
    m.remember("glasses", "Close across the folded arms.", author="operator")
    m.remember("black box", "Line up first.")
    m.save_skill("tidy desk", "Clearing the desk.", "1. Look.")
    m.save_skill("put glasses away", "Putting glasses in the case.", "1. Pick.")
    m.approve_skill("put glasses away")
    section = m.prompt_section()
    assert section == m.prompt_section()
    assert "Notes you kept from earlier tasks" in section
    assert section.index("[black box]") < section.index("[glasses]")
    assert "(from the operator)" in section
    approved = section.split("Skills the operator approved")[1]
    assert "- put glasses away: Putting glasses in the case." in approved
    assert "tidy desk" in section.split("Draft skills")[1]


def test_the_prompt_section_carries_the_newest_notes_up_to_a_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory_module, "PROMPT_NOTES", 2)
    m = _memory(tmp_path)
    for i in range(4):
        m.remember(f"topic {i}", f"note {i}")
    section = m.prompt_section()
    assert "[topic 3]" in section and "[topic 2]" in section
    assert "[topic 0]" not in section and "2 more: call recall" in section


# -- the chat: tools, the attempt log and the instructions --------------------------------


def _chat(tmp_path: Path, **kw: Any) -> AgentChat:
    keys = AgentKeys(tmp_path / "agent.json", env={})
    keys.save("sk-ant-api03-testkey000000000000")
    return AgentChat(
        RobotTools(lambda: None, None),
        keys=keys,
        settings=AgentSettings(tmp_path / "agent-settings.json"),
        reachable=lambda: True,
        workdir=tmp_path / "work",
        **kw,
    )


def _call(chat: AgentChat, name: str, args: dict[str, Any]) -> dict[str, Any]:
    tool = next(t for t in server_tools(chat) if t.name == name)
    return asyncio.run(tool.handler(args))


def _text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


def test_the_memory_tools_keep_and_read_notes_and_skills(tmp_path: Path) -> None:
    chat = _chat(tmp_path)
    names = {t.name for t in server_tools(chat)}
    assert MEMORY_TOOLS <= names
    assert json.loads(
        _text(_call(chat, "remember", {"topic": "black box", "note": "Line up first."}))
    ) == {
        "saved": 1,
        "topic": "black box",
    }
    assert "note 1 [black box] Line up first." in _text(
        _call(chat, "recall", {"topic": "box"})
    )
    assert _text(_call(chat, "recall", {"topic": "pliers"})) == "No notes about that."
    bad = _call(chat, "remember", {"topic": "", "note": "x"})
    assert bad["is_error"] and "topic" in _text(bad)

    saved = json.loads(
        _text(
            _call(
                chat,
                "save_skill",
                {
                    "name": "Box pick",
                    "description": "Picking the box.",
                    "steps": "1. Line up.",
                },
            )
        )
    )
    assert saved["status"] == "draft" and "Memory view" in saved["next"]
    assert "- Box pick (draft): Picking the box." in _text(
        _call(chat, "list_skills", {})
    )
    assert "Line up." in _text(_call(chat, "use_skill", {"name": "box pick"}))
    assert _call(chat, "use_skill", {"name": "nothing"})["is_error"]

    chat.memory.remember("glasses", "Operator note.", author="operator")
    refused = _call(chat, "forget", {"note_id": 2})
    assert refused["is_error"] and "operator" in _text(refused)
    assert json.loads(_text(_call(chat, "forget", {"note_id": 1}))) == {"deleted": True}
    assert _text(_call(chat, "past_attempts", {})) == "No earlier attempts yet."
    assert (
        tool_label("remember", {"topic": "black box"})
        == "Keeping a note about black box"
    )
    assert tool_label("use_skill", {"name": "Box pick"}) == "Reading the skill Box pick"
    assert tool_label("past_attempts", {}) == "Checking earlier attempts"


def test_a_new_conversation_starts_with_the_notes_and_skills(tmp_path: Path) -> None:
    chat = _chat(tmp_path)
    assert chat._options().system_prompt == SYSTEM_PROMPT  # noqa: SLF001
    chat.memory.remember("black box", "Line up first.")
    prompt = chat._options().system_prompt  # noqa: SLF001
    assert prompt.startswith(SYSTEM_PROMPT)
    assert "[black box] Line up first." in prompt
    assert "remember" in SYSTEM_PROMPT and "save_skill" in SYSTEM_PROMPT


def test_each_tool_call_and_how_the_reply_ended_go_in_the_attempt_log(
    tmp_path: Path,
) -> None:
    from claude_agent_sdk import (
        AssistantMessage,
        ResultMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    turn = [
        AssistantMessage(
            content=[
                ToolUseBlock("t1", "mcp__axol__pick", {"camera": "overhead", "x1": 1}),
                ToolUseBlock(
                    "t2", "mcp__axol__remember", {"topic": "box", "note": "n"}
                ),
            ],
            model="claude-opus-5-5",
        ),
        UserMessage(
            content=[
                ToolResultBlock(
                    "t1", [{"type": "text", "text": "The jaws closed empty."}], True
                ),
                ToolResultBlock("t2", [{"type": "text", "text": "{}"}], None),
            ]
        ),
        AssistantMessage(
            content=[TextBlock("I missed the box.")], model="claude-opus-5-5"
        ),
        ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
        ),  # fmt: skip
    ]

    class Client:
        async def query(self, text: str) -> None:
            pass

        async def receive_response(self) -> Any:
            for message in turn:
                yield message

        async def disconnect(self) -> None:
            pass

    async def factory(options: Any) -> Client:
        return Client()

    chat = _chat(tmp_path, client_factory=factory)

    async def main() -> None:
        await chat.send("pick up the black box")
        for _ in range(200):
            if not chat.status()["busy"]:
                return
            await asyncio.sleep(0.01)

    asyncio.run(main())
    lines = chat.memory.attempts()
    # The memory tools stay out of the log.
    assert [ln.get("tool") for ln in lines] == ["pick", None]
    assert lines[0]["task"] == "pick up the black box"
    assert lines[0]["failed"] is True and "closed empty" in lines[0]["result"]
    assert json.loads(lines[0]["args"]) == {"camera": "overhead", "x1": 1}
    assert lines[1]["end"] == "I missed the box." and lines[1]["stopped"] is False
    assert lines[0]["turn"] == lines[1]["turn"]


# -- the panel ------------------------------------------------------------------------------


def test_the_panel_reads_notes_and_skills_and_the_operator_changes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.serve import app as app_module

    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    with TestClient(app_module.create_app()) as client:
        empty = {"notes": [], "skills": [], "poses": [], "scripts": []}
        assert client.get("/api/agent/memory").json() == empty
        added = client.put(
            "/api/agent/notes", json={"topic": "glasses", "text": "Fold them."}
        )
        assert added.status_code == 200
        assert added.json()["author"] == "operator"
        bad = client.put("/api/agent/notes", json={"topic": "", "text": "x"})
        assert bad.status_code == 422 and "topic" in bad.json()["error"]

        memory = AgentMemory(tmp_path / "agent")
        routine = {
            "inputs": {},
            "steps": [{"tool": "go_to_pose", "args": {"name": "over the table"}}],
        }
        memory.save_skill(
            "Box pick", "Picking the box.", "1. Line up.", routine=routine
        )
        memory.save_pose(
            "Over the table",
            {"arms": {"left": [0.0] * 7, "right": [0.0] * 7}, "grip": {}, "lift": 0.2},
        )
        got = client.get("/api/agent/memory").json()
        assert [n["text"] for n in got["notes"]] == ["Fold them."]
        assert got["skills"][0]["slug"] == "box-pick"
        assert got["skills"][0]["status"] == "draft"
        assert got["skills"][0]["draft"] == "1. Line up."
        # A skill's routine and its runs, and the poses by name (not their joints).
        assert got["skills"][0]["draftRoutine"] == routine
        assert got["skills"][0]["routine"] is None and got["skills"][0]["runs"] == 0
        (pose,) = got["poses"]
        assert pose["name"] == "Over the table" and pose["author"] == "agent"
        assert set(pose) == {"name", "saved", "author"}

        ok = client.post("/api/agent/skills/box-pick/approve")
        assert ok.status_code == 200 and ok.json()["status"] == "approved"
        assert client.post("/api/agent/skills/box-pick/approve").status_code == 404
        assert client.post("/api/agent/skills/nothing/approve").status_code == 404

        note_id = added.json()["id"]
        assert client.delete(f"/api/agent/notes/{note_id}").status_code == 200
        assert client.delete(f"/api/agent/notes/{note_id}").status_code == 404
        assert client.delete("/api/agent/skills/box-pick").status_code == 200
        assert client.delete("/api/agent/skills/box-pick").status_code == 404
        assert client.delete("/api/agent/poses/over the table").status_code == 200
        assert client.delete("/api/agent/poses/over the table").status_code == 404
        assert client.get("/api/agent/memory").json() == empty


def test_notes_about_a_tool_that_failed_hold_for_the_software_they_were_made_on(
    tmp_path: Path,
) -> None:
    memory = AgentMemory(tmp_path)
    now = ["1.0 (aaaa)"]
    memory.version = lambda: now[0]
    memory.learn(
        "mug",
        "pick_item was refused: nothing looks like it.",
        key="refused:pick_item:x",
    )
    memory.remember("mug", "servo_to stops on the contact guard before it lines up.")
    memory.remember("mug", "The mug's handle faces the window. Pick it by the rim.")
    memory.remember("mug", "pick fails on the mug's rim.", author="operator")
    before = memory.brief("bring me the mug")
    assert "refused" in before and "software changed" not in before
    # After an update: what the tools kept is left out, the agent's own says
    # so, and what isn't about a failure, or is the operator's, stays.
    now[0] = "1.1 (bbbb)"
    for text in (memory.brief("bring me the mug"), memory.prompt_section()):
        assert "was refused" not in text
        line = next(ln for ln in text.splitlines() if "contact guard" in ln)
        assert "software changed since" in line
        for kept in ("by the rim", "fails on the mug's rim"):
            line = next(ln for ln in text.splitlines() if kept in ln)
            assert "software changed" not in line
    # The operator still sees and deletes all of them.
    assert len(memory.notes()) == 4
    # Notes from before notes had a version count as another one's. Without
    # knowing the version now, none does.
    old = memory.notes()[0]
    old.pop("version")
    assert memory.outdated(old)
    memory.version = lambda: None
    assert not memory.outdated(old)
