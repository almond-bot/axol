"""The agent's saved conversations (:mod:`almond_axol.agent.transcript`): the
events and images of a run on an OpenAI model and of one on Claude, images
saved once, a recorder that fails without breaking the reply, old
conversations pruned, the routes that list and serve them, and the script
that prints one as a timeline.

The chats run against the fakes of ``tests/test_agent.py`` and
``tests/test_agent_openai.py``; no request goes to a provider.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import itertools
import json
import logging
import stat
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    tool,
)

from almond_axol.agent.chat import AgentChat, server_tools
from almond_axol.agent.transcript import (
    ID_PATTERN,
    IMAGES,
    TRANSCRIPT,
    TranscriptRecorder,
    conversation_folder,
    image_path,
    list_transcripts,
    prune,
    read_events,
)
from tests.test_agent import _chat, _FakeClient, _settle
from tests.test_agent_openai import (
    _ask,
    _call,
    _OpenAI,
    _openai_chat,
    _Responses,
    _say,
)
from tests.test_agent_tools import _setup

JPEG = b"\xff\xd8\xff\xe0" + b"first image" * 40
OTHER_JPEG = b"\xff\xd8\xff\xe0" + b"second image" * 40
PNG = b"\x89PNG\r\n\x1a\n" + b"a drawing" * 40
ABOUT = {"version": "0.2.55", "commit": "f8bff0ab", "robot_model": "jelly_v2"}
USAGE = {
    "input_tokens": 100,
    "input_tokens_details": {"cached_tokens": 40},
    "output_tokens": 20,
    "output_tokens_details": {"reasoning_tokens": 8},
    "total_tokens": 120,
}
SUMMARY = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [{"type": "summary_text", "text": "The table is in the overhead view."}],
    "encrypted_content": "e",
}


class _Counted(_Responses):
    """Responses that report their token usage, as OpenAI's do."""

    async def create(self, **request: Any) -> Any:
        response = await super().create(**request)
        return SimpleNamespace(output=response.output, usage=USAGE)


def _counted(outputs: list[Any]) -> _OpenAI:
    api = _OpenAI([])
    api.responses = _Counted(outputs)
    return api


def _folders(chat_or_root: Any) -> list[Path]:
    root = getattr(chat_or_root, "transcript", None)
    root = root.root if root is not None else Path(chat_or_root)
    return sorted(p for p in root.iterdir() if ID_PATTERN.fullmatch(p.name))


def _saved(chat: AgentChat) -> tuple[Path, list[dict[str, Any]]]:
    """The one conversation ``chat`` saved: its folder and events."""
    assert chat.transcript.flush()
    (folder,) = _folders(chat)
    return folder, read_events(folder)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _image_block(data: bytes, mime: str = "image/jpeg") -> dict[str, Any]:
    return {
        "type": "image",
        "data": base64.b64encode(data).decode("ascii"),
        "mimeType": mime,
    }


def _text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _fake_tool(name: str, results: list[dict[str, Any]]) -> Any:
    @tool(name, "A test tool.", {"type": "object", "properties": {}})
    async def run(args: dict[str, Any]) -> dict[str, Any]:
        return results.pop(0)

    return run


def _result(**fields: Any) -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=2,
        session_id="s",
        **fields,
    )


# -- a run on each provider ---------------------------------------------------------


def test_an_openai_run_is_saved_with_what_the_model_saw_and_said(
    tmp_path: Path,
) -> None:
    tools, _ = _setup()
    api = _counted(
        [
            [SUMMARY, _call("look", {"camera": "overhead"})],
            [_say("I see the table and the red box.")],
        ]
    )
    chat = _openai_chat(tmp_path, tools, api)
    chat.transcript.about = lambda: ABOUT
    _ask(chat, "what's on the table?")
    folder, events = _saved(chat)

    assert [e["type"] for e in events] == [
        "user",
        "session",
        "reasoning",
        "tool_call",
        "usage",
        "tool_result",
        "assistant",
        "usage",
        "end",
    ]
    user, session, reasoning, call, usage, result, said, _, end = events
    # Every event has a UTC time and the turn of attempts.jsonl.
    turn = chat.memory.attempts()[0]["turn"]
    assert {e["turn"] for e in events} == {turn}
    for event in events:
        assert event["at"].endswith("Z")
        datetime.fromisoformat(event["at"])
    assert user["text"] == "what's on the table?"
    prompt = api.responses.requests[0]["instructions"]
    assert session == {
        **session,
        "conversation": folder.name,
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "effort": "medium",
        "version": "0.2.55",
        "commit": "f8bff0ab",
        "robot_model": "jelly_v2",
        "resumed": False,
        "system_prompt": prompt,
        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    assert "You control Axol" in session["system_prompt"]
    assert reasoning["text"] == "The table is in the overhead view."
    assert call == {**call, "id": "call_1", "name": "look"}
    assert call["args"] == {"camera": "overhead"}
    assert usage["model"] == "gpt-6.2-sol"
    assert usage["usage"] == {
        "input_tokens": 100,
        "cached_input_tokens": 40,
        "output_tokens": 20,
        "reasoning_tokens": 8,
        "total_tokens": 120,
    }
    # The result has the tool's whole text and the image the model was shown.
    assert result["id"] == "call_1" and result["name"] == "look"
    assert "640 x 400" in result["text"] and result["failed"] is False
    assert isinstance(result["duration_ms"], int) and result["duration_ms"] >= 0
    (image,) = result["images"]
    shown = (folder / image["file"]).read_bytes()
    assert image["file"].startswith(f"{IMAGES}/") and image["file"].endswith(".jpg")
    assert shown[:3] == b"\xff\xd8\xff" and image["bytes"] == len(shown)
    assert image["sha256"] == hashlib.sha256(shown).hexdigest()
    sent = api.responses.requests[1]["input"][-1]["output"][0]["image_url"]
    assert base64.b64decode(sent.split(",", 1)[1]) == shown
    assert said["text"] == "I see the table and the red box."
    assert end["status"] == "done" and end["requests"] == 2
    assert end["usage"]["input_tokens"] == 200 and end["usage"]["total_tokens"] == 240
    assert isinstance(end["duration_ms"], int)
    # Only the service's user reads them.
    assert _mode(folder) == 0o700 and _mode(folder / IMAGES) == 0o700
    assert _mode(folder / TRANSCRIPT) == 0o600
    assert _mode(folder / image["file"]) == 0o600

    # The next message goes on in the same conversation. A new effort makes
    # a new client: its session says so and doesn't copy the prompt again.
    chat.settings.save(effort="high")
    api.responses.outputs.append([_say("Yes.")])
    _ask(chat, "is it still there?")
    folder, events = _saved(chat)
    sessions = [e for e in events if e["type"] == "session"]
    assert [s["effort"] for s in sessions] == ["medium", "high"]
    assert sessions[1]["resumed"] is True and "system_prompt" not in sessions[1]
    assert sessions[1]["system_prompt_sha256"] == sessions[0]["system_prompt_sha256"]
    assert len({e["turn"] for e in events}) == 2

    # New chat starts another folder, with the prompt in it again.
    asyncio.run(chat.reset())
    api.responses.outputs.append([_say("Hello.")])
    _ask(chat, "hi")
    assert chat.transcript.flush()
    (second,) = [p for p in _folders(chat) if p != folder]
    assert read_events(folder) == events
    again = read_events(second)
    assert [e["type"] for e in again] == [
        "user",
        "session",
        "assistant",
        "usage",
        "end",
    ]
    assert again[1]["system_prompt"] == prompt and again[1]["resumed"] is False
    asyncio.run(chat.close())


def test_a_claude_run_is_saved_the_same_way(tmp_path: Path) -> None:
    tools, _ = _setup()

    async def run_look() -> UserMessage:
        # The Agent SDK's MCP server calls the tool's handler, and the client
        # may hand the result back without its image.
        handlers = {t.name: t.handler for t in server_tools(chat)}
        out = await handlers["look"]({"camera": "overhead"})
        return UserMessage(content=[ToolResultBlock("t1", out["content"][1:], None)])

    turn = [
        AssistantMessage(
            content=[
                ThinkingBlock("The cup should be on the table.", "sig"),
                TextBlock("I'll look at the table."),
                ToolUseBlock("t1", "mcp__axol__look", {"camera": "overhead"}),
            ],
            model="claude-opus-5-5",
            usage={"input_tokens": 900, "output_tokens": 30},
            message_id="msg_1",
        ),
        run_look,
        # One request's blocks can come as two messages: its usage counts once.
        AssistantMessage(
            content=[ThinkingBlock("", "sig")],
            model="claude-opus-5-5",
            usage={"input_tokens": 950, "output_tokens": 12},
            message_id="msg_2",
        ),
        AssistantMessage(
            content=[TextBlock("I see the table.")],
            model="claude-opus-5-5",
            usage={"input_tokens": 950, "output_tokens": 12},
            message_id="msg_2",
        ),
        _result(
            usage={"input_tokens": 1850, "output_tokens": 42},
            total_cost_usd=0.0123,
        ),
    ]

    async def factory(options: Any) -> _FakeClient:
        return _FakeClient(chat, [turn])

    chat = _chat(tmp_path, tools, client_factory=factory)
    chat.transcript.about = lambda: ABOUT

    async def main() -> None:
        await chat.send("What's on the table?")
        await _settle(chat)

    asyncio.run(main())
    folder, events = _saved(chat)
    assert [e["type"] for e in events] == [
        "user",
        "session",
        "reasoning",
        "assistant",
        "tool_call",
        "usage",
        "tool_result",
        "usage",
        "assistant",
        "end",
    ]
    session = events[1]
    assert session["provider"] == "anthropic" and session["model"] == "claude-opus-5-5"
    assert session["effort"] == "high" and session["robot_model"] == "jelly_v2"
    assert "You control Axol" in session["system_prompt"]
    # A thinking block with no summary in it leaves no event.
    assert [e["text"] for e in events if e["type"] == "reasoning"] == [
        "The cup should be on the table."
    ]
    call, result = events[4], events[6]
    assert call["name"] == "look" and call["id"] == "t1"
    assert result["id"] == "t1" and "640 x 400" in result["text"]
    (image,) = result["images"]
    assert (folder / image["file"]).read_bytes()[:3] == b"\xff\xd8\xff"
    end = events[-1]
    assert end["status"] == "done" and end["cost_usd"] == 0.0123
    assert end["usage"] == {"input_tokens": 1850, "output_tokens": 42}
    assert {e["turn"] for e in events} == {chat.memory.attempts()[0]["turn"]}
    asyncio.run(chat.close())


def test_a_stopped_reply_and_one_that_fails_say_how_they_ended(
    tmp_path: Path,
) -> None:
    api = _counted([[_say("never")]])
    api.responses.block = asyncio.Event()
    chat = _openai_chat(tmp_path, _setup()[0], api)

    async def stopped() -> None:
        await chat.send("pick up the cup")
        for _ in range(100):
            if api.responses.requests:
                break
            await asyncio.sleep(0.01)
        await chat.stop()
        await _settle(chat)

    asyncio.run(stopped())
    _, events = _saved(chat)
    assert [e["type"] for e in events] == ["user", "session", "note", "end"]
    assert events[2]["text"] == "Stopped." and events[3]["status"] == "stopped"

    # Without internet the reply ends with the error the operator read.
    chat._reachable = lambda: False  # noqa: SLF001
    _ask(chat, "try again")
    _, events = _saved(chat)
    assert [e["type"] for e in events[4:]] == ["user", "error", "end"]
    assert "can't reach OpenAI" in events[5]["text"]
    assert events[6]["status"] == "error"

    # A provider's refusal keeps its code next to the chat's words.
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    refused = openai.RateLimitError(
        "no", response=httpx.Response(429, request=request), body=None
    )
    chat._reachable = lambda: True  # noqa: SLF001
    api.responses.block = None
    api.responses.outputs[:] = [refused]
    _ask(chat, "and again")
    _, events = _saved(chat)
    last = events[7:]
    assert [e["type"] for e in last] == ["user", "session", "error", "error", "end"]
    assert last[2]["code"] == "rate_limit" and "rate limited" in last[3]["text"]
    assert last[4]["status"] == "error"
    asyncio.run(chat.close())


def test_openai_goes_on_without_a_summary_it_refuses(tmp_path: Path) -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    refused = openai.BadRequestError(
        "Your organization must be verified to generate reasoning summaries.",
        response=httpx.Response(400, request=request),
        body={"param": "reasoning.summary"},
    )
    api = _OpenAI([refused, [_say("Hello.")], [_say("Yes.")]])
    chat = _openai_chat(tmp_path, _setup()[0], api)
    items = _ask(chat, "hi")
    assert [i["kind"] for i in items] == ["user", "assistant"]
    items = _ask(chat, "still there?")
    assert items[-1]["text"] == "Yes."
    asked = [r["reasoning"] for r in api.responses.requests]
    assert asked == [
        {"effort": "medium", "summary": "auto"},
        {"effort": "medium"},
        {"effort": "medium"},
    ]
    _, events = _saved(chat)
    assert "reasoning" not in [e["type"] for e in events]
    assert [e["status"] for e in events if e["type"] == "end"] == ["done", "done"]
    asyncio.run(chat.close())


# -- the recorder by itself ---------------------------------------------------------


def test_an_image_is_saved_once_however_often_it_is_shown(tmp_path: Path) -> None:
    recorder = TranscriptRecorder(tmp_path / "transcripts")
    results = [
        {"content": [_image_block(JPEG), _text_block("The table.")]},
        {"content": [_image_block(JPEG), _text_block("The table again.")]},
        {
            "content": [
                _image_block(OTHER_JPEG),
                _image_block(PNG, "image/png"),
                _text_block("The table, moved."),
                _text_block("And a drawing."),
            ],
            "is_error": True,
        },
    ]
    (look,) = recorder.wrap([_fake_tool("look", results)])

    async def main() -> None:
        recorder.user("1.000", "look three times")
        for n in range(3):
            block = ToolUseBlock(f"t{n}", "mcp__axol__look", {"n": n})
            recorder.message(AssistantMessage(content=[block], model="m"))
            out = await look.handler({"n": n})
            # The client's own message of the result adds nothing.
            content = [b for b in out["content"] if b["type"] == "text"]
            recorder.message(
                UserMessage(content=[ToolResultBlock(f"t{n}", content, None)])
            )
        recorder.end(stopped=False)

    asyncio.run(main())
    assert recorder.flush()
    (folder,) = _folders(tmp_path / "transcripts")
    events = read_events(folder)
    assert [e["type"] for e in events] == ["user"] + [
        "tool_call",
        "tool_result",
    ] * 3 + ["end"]
    results_saved = [e for e in events if e["type"] == "tool_result"]
    assert [r["id"] for r in results_saved] == ["t0", "t1", "t2"]
    first, second, third = (r["images"] for r in results_saved)
    assert first == second and len(third) == 2
    assert third[0]["file"] != first[0]["file"] and third[1]["file"].endswith(".png")
    assert third[1]["mime"] == "image/png"
    assert results_saved[2]["failed"] is True
    assert results_saved[2]["text"] == "The table, moved.\nAnd a drawing."
    files = sorted(p.name for p in (folder / IMAGES).iterdir())
    assert len(files) == 3
    assert (folder / first[0]["file"]).read_bytes() == JPEG
    recorder.close()


def test_a_result_finds_its_call_whichever_arrives_first(tmp_path: Path) -> None:
    recorder = TranscriptRecorder(tmp_path / "transcripts")
    results = [
        {"content": [_text_block("outside a reply")]},
        {"content": [_image_block(JPEG), _text_block("left")]},
        {"content": [_text_block("right")]},
        {"content": [_text_block("never asked for")]},
    ]
    (look,) = recorder.wrap([_fake_tool("look", results)])
    api_image = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(PNG).decode("ascii"),
        },
    }

    async def main() -> None:
        # Outside a reply a tool's result isn't the conversation's.
        await look.handler({})
        recorder.user("2.000", "look left and right")
        # Claude's tools can finish before the message of their calls is read.
        await look.handler({"camera": "left"})
        await look.handler({"camera": "right"})
        calls = [
            ToolUseBlock("b", "mcp__axol__look", {"camera": "right"}),
            ToolUseBlock("a", "mcp__axol__look", {"camera": "left"}),
            ToolUseBlock("c", "mcp__axol__see_map", {}),
        ]
        recorder.message(AssistantMessage(content=calls, model="m"))
        # A result no handler made (the Agent SDK's own) is read from the
        # message, with an image in the API's form.
        blocks = [
            ToolResultBlock("c", [_text_block("The map."), api_image], True),
            ToolResultBlock("a", "left", None),
            ToolResultBlock("zz", "no such call", None),
        ]
        recorder.message(UserMessage(content=blocks))
        await look.handler({"camera": "behind"})
        recorder.end(stopped=True)

    asyncio.run(main())
    assert recorder.flush()
    (folder,) = _folders(tmp_path / "transcripts")
    events = read_events(folder)
    assert [(e["type"], e.get("id")) for e in events] == [
        ("user", None),
        ("tool_call", "b"),
        ("tool_result", "b"),
        ("tool_call", "a"),
        ("tool_result", "a"),
        ("tool_call", "c"),
        ("tool_result", "c"),
        ("tool_result", "zz"),
        ("tool_result", None),
        ("end", None),
    ]
    by_id = {e.get("id"): e for e in events if e["type"] == "tool_result"}
    assert by_id["b"]["text"] == "right" and by_id["a"]["text"] == "left"
    assert len(by_id["a"]["images"]) == 1 and by_id["b"]["images"] == []
    assert by_id["c"]["name"] == "see_map" and by_id["c"]["failed"] is True
    assert by_id["c"]["images"][0]["mime"] == "image/png"
    assert (folder / by_id["c"]["images"][0]["file"]).read_bytes() == PNG
    assert by_id["zz"]["name"] is None and by_id["zz"]["duration_ms"] is None
    assert by_id[None]["text"] == "never asked for"
    assert events[-1]["status"] == "stopped"
    recorder.close()


def test_a_reply_that_stops_early_keeps_the_usage_its_requests_reported(
    tmp_path: Path,
) -> None:
    recorder = TranscriptRecorder(tmp_path / "transcripts")
    recorder.note("error", "Add an OpenAI API key to start.")  # no conversation yet
    recorder.user("3.000", "go")
    for n in (1, 2):
        recorder.message(
            AssistantMessage(
                content=[TextBlock(f"step {n}")],
                model="gpt-6.2-sol",
                usage={"input_tokens": 10 * n, "output_tokens": n},
            )
        )
    recorder.cancelled()
    recorder.end(stopped=False)
    recorder.note("note", "Between replies.")
    assert recorder.flush()
    (folder,) = _folders(tmp_path / "transcripts")
    events = read_events(folder)
    assert [e["type"] for e in events] == [
        "user",
        "assistant",
        "usage",
        "assistant",
        "usage",
        "end",
        "note",
    ]
    assert events[5]["status"] == "cancelled"
    assert events[5]["usage"] == {"input_tokens": 30, "output_tokens": 3}
    assert events[6]["turn"] is None
    recorder.close()


# -- a recorder that fails -------------------------------------------------------------


def test_a_recorder_that_cannot_write_does_not_break_the_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tools, _ = _setup()
    api = _counted(
        [
            [_call("look", {"camera": "overhead"})],
            [_say("I see the table and the red box.")],
        ]
    )
    chat = _openai_chat(tmp_path, tools, api)
    # A file where the transcripts' folder goes: nothing can be written.
    (tmp_path / "work").mkdir(exist_ok=True)
    (tmp_path / "work" / "transcripts").write_text("in the way")
    with caplog.at_level(logging.WARNING, logger="almond_axol.agent.transcript"):
        items = _ask(chat, "what's on the table?")
        assert chat.transcript.flush()
    assert [(i["kind"], i.get("status")) for i in items] == [
        ("user", None),
        ("tool", "done"),
        ("assistant", None),
    ]
    assert items[1].get("image") and chat.memory.attempts()[0]["tool"] == "look"
    assert chat.transcript.dropped > 0
    assert "the transcript failed" in caplog.text
    # It writes again when it can, from the next event on.
    (tmp_path / "work" / "transcripts").unlink()
    api.responses.outputs.append([_say("Yes.")])
    _ask(chat, "is it still there?")
    _, events = _saved(chat)
    assert [e["type"] for e in events] == ["user", "assistant", "usage", "end"]
    asyncio.run(chat.close())


def test_a_recorder_that_raises_does_not_break_the_reply(tmp_path: Path) -> None:
    tools, _ = _setup()
    api = _OpenAI(
        [
            [_call("look", {"camera": "overhead"})],
            [_say("I see the table and the red box.")],
        ]
    )
    chat = _openai_chat(tmp_path, tools, api)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the queue is broken")

    chat.transcript._queue.put_nowait = broken  # type: ignore[method-assign]  # noqa: SLF001
    chat.transcript.about = broken
    items = _ask(chat, "what's on the table?")
    assert [(i["kind"], i.get("status")) for i in items] == [
        ("user", None),
        ("tool", "done"),
        ("assistant", None),
    ]
    assert chat.transcript.dropped > 0
    assert chat.transcript.flush() is False
    # One event that can't be written costs that event only.
    recorder = TranscriptRecorder(tmp_path / "transcripts", about=broken)
    recorder.user("4.000", "go")
    recorder.session(provider="openai", model="m", effort="low", system_prompt="p")
    recorder.message(object())
    recorder.message(AssistantMessage(content=[TextBlock("fine")], model="m"))
    bad = {"content": [{"type": "image", "data": "!not base64!", "mimeType": "x"}]}
    recorder.message(
        AssistantMessage(content=[ToolUseBlock("t", "mcp__axol__see", {})], model="m")
    )
    recorder.message(UserMessage(content=[ToolResultBlock("t", bad["content"], None)]))
    recorder.end(stopped=False)
    assert recorder.flush()
    (folder,) = _folders(tmp_path / "transcripts")
    events = read_events(folder)
    kinds = [e["type"] for e in events]
    assert kinds == ["user", "session", "assistant", "tool_call", "tool_result", "end"]
    assert events[1]["version"] is None
    assert events[4]["images"] == [{"file": None, "mime": "x", "error": "not saved"}]
    recorder.close()
    asyncio.run(chat.close())


# -- retention --------------------------------------------------------------------------


def _conversation(recorder: TranscriptRecorder, turn: str, image: bytes) -> str:
    """One short conversation with ``image`` in it; its name."""
    (see,) = recorder.wrap([_fake_tool("see", [{"content": [_image_block(image)]}])])
    recorder.new_conversation()
    recorder.user(turn, f"task {turn}")
    recorder.message(
        AssistantMessage(content=[ToolUseBlock("t", "mcp__axol__see", {})], model="m")
    )
    asyncio.run(see.handler({}))
    recorder.end(stopped=False)
    assert recorder.flush()
    assert recorder.conversation is not None
    return recorder.conversation


def test_the_oldest_conversations_are_deleted_past_the_limits(tmp_path: Path) -> None:
    root = tmp_path / "transcripts"
    ticks = itertools.count(1_797_000_000, 7)
    by_count = TranscriptRecorder(
        root, max_conversations=2, clock=lambda: float(next(ticks))
    )
    names = [_conversation(by_count, f"{n}.000", JPEG) for n in range(4)]
    assert names == sorted(names)
    assert [p.name for p in _folders(root)] == names[2:]
    by_count.close()

    # By size: the oldest go until the rest fits, never the one being written.
    big = b"\xff\xd8\xff" + bytes(60_000)
    by_size = TranscriptRecorder(
        root, max_bytes=100_000, clock=lambda: float(next(ticks))
    )
    fifth = _conversation(by_size, "5.000", big)
    assert [p.name for p in _folders(root)] == [*names[2:], fifth]
    sixth = _conversation(by_size, "6.000", big + b"x")
    assert [p.name for p in _folders(root)] == [sixth]
    seventh = _conversation(by_size, "7.000", big * 3)
    assert [p.name for p in _folders(root)] == [seventh]
    by_size.close()

    # Only conversations are deleted: other files and folders stay.
    (root / "notes.txt").write_text("keep")
    (root / "not-a-conversation").mkdir()
    assert prune(root, max_conversations=0) == [seventh]
    assert sorted(p.name for p in root.iterdir()) == ["not-a-conversation", "notes.txt"]


# -- the routes ---------------------------------------------------------------------------


def test_the_server_lists_a_conversation_and_serves_its_events_and_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.serve import app as app_module

    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    root = tmp_path / "agent" / "transcripts"
    secret = tmp_path / "agent.json"
    secret.write_text('{"apiKey": "sk-ant-secret"}')
    with TestClient(app_module.create_app()) as client:
        assert client.get("/api/agent/transcripts").json() == {"transcripts": []}

        recorder = TranscriptRecorder(root)
        recorder.user("8.000", "Pick up   the red box")
        recorder.session(
            provider="openai", model="gpt-6.2-sol", effort="medium", system_prompt="p"
        )
        name = _conversation_in(recorder)
        recorder.close()

        (listed,) = client.get("/api/agent/transcripts").json()["transcripts"]
        assert listed == {
            **listed,
            "id": name,
            "provider": "openai",
            "model": "gpt-6.2-sol",
            "effort": "medium",
            "task": "Pick up the red box",
            "counts": {
                "events": 5,
                "messages": 1,
                "toolCalls": 1,
                "failed": 0,
                "images": 1,
            },
        }
        assert listed["started"].endswith("Z") and listed["bytes"] > len(JPEG)

        got = client.get(f"/api/agent/transcripts/{name}")
        assert got.status_code == 200 and got.json()["id"] == name
        events = got.json()["events"]
        assert events == read_events(root / name)
        image = next(e for e in events if e["type"] == "tool_result")["images"][0]
        shown = client.get(f"/api/agent/transcripts/{name}/{image['file']}")
        assert shown.status_code == 200 and shown.content == JPEG
        assert shown.headers["content-type"] == "image/jpeg"

        # Nothing outside the conversation's images folder is served.
        image_name = image["file"].split("/")[1]
        link = "0" * 24 + ".jpg"
        (root / name / IMAGES / link).symlink_to(secret)
        (root / name / IMAGES / "notes.txt").write_text("not an image")
        outside = [
            f"{name}/images/{link}",
            f"{name}/images/notes.txt",
            f"{name}/images/transcript.jsonl",
            f"{name}/images/..%2Ftranscript.jsonl",
            f"{name}/images/%2e%2e%2f%2e%2e%2f%2e%2e%2fagent.json",
            f"{name}/images/..%5C..%5Cagent.json",
            f"..%2F..%2Fagent.json/images/{image_name}",
            f"%2e%2e/images/{image_name}",
            f"20260101T000000Z-abcdef/images/{image_name}",
        ]
        for path in outside:
            refused = client.get(f"/api/agent/transcripts/{path}")
            assert refused.status_code == 404, path
            assert b"sk-ant-secret" not in refused.content
        for bad in ("20260101T000000Z-abcdef", "nothing", "%2e%2e"):
            assert client.get(f"/api/agent/transcripts/{bad}").status_code == 404

    # The same checks, without the server.
    assert image_path(root, name, image_name) == root / name / IMAGES / image_name
    for bad_name in (link, "../transcript.jsonl", "", "notes.txt", image_name + "/"):
        assert image_path(root, name, bad_name) is None
    for bad_id in ("..", "../..", "", name + "/..", "x" * 23):
        assert image_path(root, bad_id, image_name) is None
        assert conversation_folder(root, bad_id) is None
    (root / "20260101T000000Z-abcdef").symlink_to(root / name)
    assert conversation_folder(root, "20260101T000000Z-abcdef") is None
    assert [t["id"] for t in list_transcripts(root)] == [name]


def _conversation_in(recorder: TranscriptRecorder) -> str:
    """Finish the conversation ``recorder`` started with one tool call that
    shows :data:`JPEG`; its name."""
    (see,) = recorder.wrap([_fake_tool("see", [{"content": [_image_block(JPEG)]}])])
    recorder.message(
        AssistantMessage(content=[ToolUseBlock("t", "mcp__axol__see", {})], model="m")
    )
    asyncio.run(see.handler({}))
    recorder.end(stopped=False)
    assert recorder.flush()
    assert recorder.conversation is not None
    return recorder.conversation


# -- the script ---------------------------------------------------------------------------


def _script() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "explain_agent_run.py"
    spec = importlib.util.spec_from_file_location("explain_agent_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_prints_a_run_as_a_timeline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tools, _ = _setup()
    api = _counted(
        [
            [SUMMARY, _call("look", {"camera": "overhead"})],
            [_call("align", {"arm": "left", "x1": 1, "y1": 1, "x2": 2, "y2": 2}, "c2")],
            [_say("I see the table. " + "It is a long story. " * 20)],
        ]
    )
    chat = _openai_chat(tmp_path, tools, api)
    chat.transcript.about = lambda: ABOUT
    _ask(chat, "what's on the table?")
    folder, events = _saved(chat)
    asyncio.run(chat.close())
    image = next(e for e in events if e["type"] == "tool_result")["images"][0]["file"]
    script = _script()

    script.main([str(folder)])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == f"{folder.name}: 1 messages, 2 tool calls (1 failed)"
    timeline = lines[3:]
    assert len(timeline) == len(events)
    who = [line.split()[1] for line in timeline]
    assert who[:5] == ["operator", "session", "reasoning", "call", "usage"]
    assert "what's on the table?" in timeline[0]
    assert "openai gpt-6.2-sol, effort medium, axol 0.2.55 (f8bff0ab)" in timeline[1]
    assert "robot jelly_v2" in timeline[1]
    assert timeline[3].endswith("look camera=overhead")
    result = next(line for line in timeline if " result " in line)
    assert "look ok in" in result and "640 x 400" in result and f"[{image}]" in result
    assert any("align FAILED in" in line for line in timeline)
    said = next(line for line in timeline if " agent " in line)
    assert said.endswith("...") and len(said) < 200
    assert "done after" in timeline[-1] and "300 in" in timeline[-1]
    assert events[0]["at"][11:19] == timeline[0][:8]

    # All of a long text, one reply only, and by name under --root.
    turn = events[0]["turn"]
    script.main([folder.name, "--root", str(folder.parent), "--full", "--turn", turn])
    full = capsys.readouterr().out
    assert ("It is a long story. " * 20).strip() in full
    script.main([str(folder / TRANSCRIPT), "--turn", "none"])
    assert len(capsys.readouterr().out.splitlines()) == 3
    # With no folder it lists what is saved.
    script.main(["--root", str(folder.parent)])
    listed = capsys.readouterr().out
    assert listed.startswith(folder.name) and "what's on the table?" in listed
    with pytest.raises(SystemExit, match="no transcript"):
        script.main([str(tmp_path / "nothing")])
    assert (
        json.loads((folder / TRANSCRIPT).read_text().splitlines()[0])["type"] == "user"
    )


def test_a_message_sent_while_busy_is_a_note_and_the_memory_brief_is_kept(
    tmp_path: Path,
) -> None:
    from almond_axol.agent.transcript import (
        TranscriptRecorder,
        conversation_folder,
        read_events,
    )

    recorder = TranscriptRecorder(tmp_path / "transcripts")
    recorder.user("1.000", "put the screws in the box")
    recorder.note("memory", "Notes that match: the box is 13 x 10 x 6 cm.")
    # Said to the operator while the reply runs: not that reply's failure.
    recorder.note("note", "Wait for the current task to finish, or press Stop.")
    recorder.end(stopped=False)
    assert recorder.flush()
    folder = conversation_folder(tmp_path / "transcripts", recorder.conversation)
    assert folder is not None
    events = read_events(folder)
    kinds = [event["type"] for event in events]
    assert "memory" in kinds and "error" not in kinds
    assert events[-1]["type"] == "end" and events[-1]["status"] == "done"
    recorder.close()
