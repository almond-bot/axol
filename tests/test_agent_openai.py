"""The robot agent on OpenAI models: the keys for each provider, the
Responses tool loop (:mod:`almond_axol.agent.openai_client`) behind the same
chat, its images, errors and Stop. A fake ``AsyncOpenAI`` stands in for the
API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from almond_axol.agent import chat as chat_module
from almond_axol.agent.chat import (
    MODELS,
    PROVIDER_MODEL,
    PROVIDERS,
    AgentChat,
    AgentKeys,
    AgentSettings,
    provider_of,
    server_tools,
)
from almond_axol.agent.openai_client import (
    OpenAIAgentClient,
    OpenAIOptions,
    function_output,
)
from tests.test_agent import _settle
from tests.test_agent_tools import _setup

OPENAI_KEY = "sk-proj-testkey00000000000000000000"
CLAUDE_KEY = "sk-ant-api03-testkey000000000000"


class _Responses:
    """``client.responses``: hands out the scripted responses in turn and
    keeps each request."""

    def __init__(self, outputs: list[Any]) -> None:
        self.outputs = outputs
        self.requests: list[dict[str, Any]] = []
        self.block: asyncio.Event | None = None

    async def create(self, **request: Any) -> Any:
        # Copy the input as it was sent: the client appends to it later.
        self.requests.append(
            {**request, "input": json.loads(json.dumps(request["input"]))}
        )
        if self.block is not None:
            await self.block.wait()
        out = self.outputs.pop(0)
        if isinstance(out, BaseException):
            raise out
        return SimpleNamespace(output=out)


class _OpenAI:
    def __init__(self, outputs: list[Any]) -> None:
        self.responses = _Responses(outputs)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def _call(name: str, args: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(args),
        "status": "completed",
    }


def _say(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "e"}


def _openai_chat(
    tmp_path: Path, tools: Any, api: _OpenAI, model: str = "gpt-6.2-sol"
) -> AgentChat:
    keys = AgentKeys(tmp_path / "agent.json", env={})
    keys.save(OPENAI_KEY)
    settings = AgentSettings(tmp_path / "agent-settings.json")
    settings.save(model=model, effort="medium")

    async def factory(options: Any) -> Any:
        assert isinstance(options, OpenAIOptions)
        options.client_factory = lambda key: api
        client = OpenAIAgentClient(options)
        await client.connect()
        return client

    return AgentChat(
        tools,
        keys=keys,
        settings=settings,
        workdir=tmp_path / "work",
        reachable=lambda: True,
        client_factory=factory,
    )


def _ask(chat: AgentChat, text: str) -> list[dict[str, Any]]:
    async def main() -> list[dict[str, Any]]:
        await chat.send(text)
        await _settle(chat)
        return list(chat._items)  # noqa: SLF001

    return asyncio.run(main())


# -- keys and models ------------------------------------------------------------------


def test_each_provider_keeps_its_own_key(tmp_path: Path) -> None:
    keys = AgentKeys(tmp_path / "agent.json", env={})
    assert keys.save(CLAUDE_KEY) == "anthropic"
    assert keys.save(OPENAI_KEY) == "openai"
    assert keys.key("anthropic") == CLAUDE_KEY and keys.key("openai") == OPENAI_KEY
    assert keys.status("openai") == {
        "configured": True,
        "source": "saved",
        "hint": "…0000",
        "provider": "openai",
    }
    keys.forget("openai")
    assert keys.key("openai") is None and keys.key("anthropic") == CLAUDE_KEY
    with pytest.raises(ValueError, match="That is an Anthropic API key"):
        keys.save(CLAUDE_KEY, provider="openai")
    with pytest.raises(ValueError, match="That is an OpenAI API key"):
        keys.save(OPENAI_KEY, provider="anthropic")
    with pytest.raises(ValueError, match="isn't an OpenAI API key"):
        keys.save("not a key at all, long enough", provider="openai")
    with pytest.raises(ValueError, match="isn't an Anthropic API key"):
        keys.save("not a key at all, long enough")
    env = AgentKeys(tmp_path / "none.json", env={"OPENAI_API_KEY": OPENAI_KEY})
    assert env.status("openai")["source"] == "environment"
    assert env.status("anthropic")["configured"] is False


def test_the_chat_follows_the_keys_the_robot_has(tmp_path: Path) -> None:
    """Saving only an OpenAI key, or removing the Anthropic one, means: use
    OpenAI. The status tells the page about both keys."""
    keys = AgentKeys(tmp_path / "agent.json", env={})
    settings = AgentSettings(tmp_path / "agent-settings.json")
    chat = AgentChat(object(), keys=keys, settings=settings, workdir=tmp_path / "work")
    assert chat.provider() == "anthropic"
    both = chat.status()["keys"]
    assert set(both) == {"anthropic", "openai"}
    assert not both["anthropic"]["configured"] and not both["openai"]["configured"]

    status = chat.take_key(OPENAI_KEY)
    assert status["provider"] == "openai" and status["configured"] is True
    assert settings.get()["model"] == "gpt-6.2-sol"
    assert chat.status()["key"]["provider"] == "openai"
    # The Claude key as well: the chosen model has a key, so it stays.
    status = chat.take_key(CLAUDE_KEY, "anthropic")
    assert status["provider"] == "openai"
    assert settings.get()["model"] == "gpt-6.2-sol"
    both = chat.status()["keys"]
    assert both["anthropic"]["hint"] == f"…{CLAUDE_KEY[-4:]}"
    assert both["openai"] == {
        "configured": True,
        "source": "saved",
        "hint": f"…{OPENAI_KEY[-4:]}",
        "provider": "openai",
    }
    # Removing the other provider's key changes nothing else.
    status = chat.drop_key("anthropic")
    assert status["provider"] == "openai" and status["configured"] is True
    assert keys.key("anthropic") is None and keys.key("openai") == OPENAI_KEY
    # Removing the chosen model's key moves to a model that has one ...
    chat.take_key(CLAUDE_KEY)
    status = chat.drop_key()
    assert keys.key("openai") is None
    assert status["provider"] == "anthropic" and status["configured"] is True
    assert settings.get()["model"] == "claude-opus-5-5"
    # ... and stays put when there is none.
    status = chat.drop_key("anthropic")
    assert status == {
        "configured": False,
        "source": None,
        "hint": None,
        "provider": "anthropic",
    }
    assert settings.get()["model"] == "claude-opus-5-5"
    # A key in the wrong box, or one that isn't a key, changes nothing.
    with pytest.raises(ValueError, match="That is an OpenAI API key"):
        chat.take_key(OPENAI_KEY, "anthropic")
    with pytest.raises(ValueError):
        chat.take_key("hello")
    assert keys.key("openai") is None
    assert settings.get()["model"] == "claude-opus-5-5"


def test_the_openai_models_are_offered_with_their_provider(tmp_path: Path) -> None:
    models = AgentSettings.choices()["models"]
    openai_models = [m["id"] for m in models if m["provider"] == "openai"]
    assert openai_models == [
        "gpt-6.3-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
    ]
    assert provider_of("gpt-6-luna") == "openai"
    assert provider_of("claude-opus-5-5") == "anthropic"
    # The model the chat moves to for each provider is one it offers.
    assert set(PROVIDER_MODEL) == set(PROVIDERS)
    for provider, model in PROVIDER_MODEL.items():
        assert model in dict(MODELS) and provider_of(model) == provider
    # The page asks for the key of the chosen model's provider.
    api = _OpenAI([])
    chat = _openai_chat(tmp_path, _setup()[0], api)
    assert chat.status()["key"]["provider"] == "openai"
    chat.keys.forget("openai")
    items = _ask(chat, "pick up the cup")
    assert items[-1] == {**items[-1], "kind": "error"}
    assert items[-1]["text"] == "Add an OpenAI API key to start."


# -- the tool loop ---------------------------------------------------------------------


def test_an_openai_model_runs_the_robot_tools_and_sees_their_images(
    tmp_path: Path,
) -> None:
    tools, _ = _setup()
    api = _OpenAI(
        [
            [REASONING, _call("look", {"camera": "overhead"})],
            [_say("I see the table and the red box.")],
        ]
    )
    chat = _openai_chat(tmp_path, tools, api)
    items = _ask(chat, "what's on the table?")
    kinds = [(i["kind"], i.get("name")) for i in items]
    assert kinds == [("user", None), ("tool", "look"), ("assistant", None)]
    tool = items[1]
    assert tool["status"] == "done" and tool["label"].startswith("Looking")
    assert tool.get("image"), "the look's image shows on the page"
    assert items[2]["text"] == "I see the table and the red box."

    first, second = api.responses.requests
    assert first["model"] == "gpt-6.2-sol"
    # The summary is for the conversation's transcript.
    assert first["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert first["parallel_tool_calls"] is False and first["store"] is False
    assert "reasoning.encrypted_content" in first["include"]
    names = [t["name"] for t in first["tools"]]
    assert names == [t.name for t in server_tools(chat)]
    assert "You control Axol" in first["instructions"]
    assert first["input"] == [{"role": "user", "content": "what's on the table?"}]
    # The second request replays the reasoning and the call, then the
    # look's result with its image.
    replay = second["input"]
    assert [i.get("type", "user") for i in replay] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    output = replay[-1]["output"]
    assert replay[-1]["call_id"] == "call_1"
    assert [p["type"] for p in output] == ["input_image", "input_text"]
    assert output[0]["image_url"].startswith("data:image/jpeg;base64,/9j/")
    # The next message carries the whole conversation; New chat clears it.
    api.responses.outputs.append([_say("Yes.")])
    _ask(chat, "is it still there?")
    third = api.responses.requests[-1]["input"]
    assert len(third) == 6 and third[-1] == {
        "role": "user",
        "content": "is it still there?",
    }
    asyncio.run(chat.reset())
    api.responses.outputs.append([_say("Hello.")])
    _ask(chat, "hi")
    assert api.responses.requests[-1]["input"] == [{"role": "user", "content": "hi"}]


def test_a_failed_tool_goes_back_to_the_model_as_an_error(tmp_path: Path) -> None:
    tools, _ = _setup()
    api = _OpenAI(
        [
            [_call("align", {"arm": "left", "x1": 1, "y1": 1, "x2": 2, "y2": 2})],
            [_call("no_such_tool", {}, call_id="call_2")],
            [_say("I need to line up first.")],
        ]
    )
    chat = _openai_chat(tmp_path, tools, api)
    items = _ask(chat, "align")
    assert [i.get("status") for i in items if i["kind"] == "tool"] == [
        "failed",
        "failed",
    ]
    outputs = [
        i["output"]
        for i in api.responses.requests[-1]["input"]
        if i.get("type") == "function_call_output"
    ]
    assert outputs[0].startswith("Error: ") and "isn't lined up" in outputs[0]
    assert outputs[1] == "Error: There is no tool no_such_tool."


def test_openai_errors_read_as_the_chats_own(tmp_path: Path) -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")

    def error(cls: type, status: int, code: str | None = None) -> Exception:
        body = {"code": code} if code else None
        return cls("no", response=httpx.Response(status, request=request), body=body)

    cases = [
        (error(openai.AuthenticationError, 401), "The API key was refused"),
        (
            error(openai.RateLimitError, 429, "insufficient_quota"),
            "platform.openai.com",
        ),
        (error(openai.RateLimitError, 429), "OpenAI is rate limited"),
        (error(openai.NotFoundError, 404), "can't use the model you chose"),
    ]
    for exc, text in cases:
        chat = _openai_chat(tmp_path, _setup()[0], _OpenAI([exc]))
        items = _ask(chat, "hi")
        assert items[-1]["kind"] == "error" and text in items[-1]["text"], items[-1]
    # Without internet it names OpenAI.
    chat = _openai_chat(tmp_path, _setup()[0], _OpenAI([]))
    chat._reachable = lambda: False  # noqa: SLF001
    items = _ask(chat, "hi")
    assert items[-1]["text"] == (
        "The robot can't reach OpenAI. Check the robot's internet connection."
    )


def test_stop_ends_an_openai_reply_while_it_waits(tmp_path: Path) -> None:
    api = _OpenAI([[_say("never")]])
    api.responses.block = asyncio.Event()
    chat = _openai_chat(tmp_path, _setup()[0], api)

    async def main() -> list[dict[str, Any]]:
        await chat.send("pick up the cup")
        for _ in range(100):
            if api.responses.requests:
                break
            await asyncio.sleep(0.01)
        await chat.stop()
        await _settle(chat)
        return list(chat._items)  # noqa: SLF001

    items = asyncio.run(main())
    assert [i["kind"] for i in items] == ["user", "note"]
    assert items[-1]["text"] == "Stopped."


def test_the_default_connect_makes_an_openai_client_for_an_openai_model(
    tmp_path: Path,
) -> None:
    api = _OpenAI([])
    options = OpenAIOptions(
        model="gpt-6-luna",
        effort="low",
        system_prompt="",
        tools=[],
        api_key=OPENAI_KEY,
        client_factory=lambda key: api,
    )
    client = asyncio.run(chat_module._connect(options))  # noqa: SLF001
    assert isinstance(client, OpenAIAgentClient)
    asyncio.run(client.disconnect())
    assert api.closed
    assert function_output({"content": [], "is_error": True}).startswith("Error")
