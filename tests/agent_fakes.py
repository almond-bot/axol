"""A scripted stand-in for the Anthropic client, for the agent tests.

``FakeClient(turns)`` answers each ``client.beta.messages.stream(...)`` call
with the next scripted turn: a list of blocks, each ``("text", str)``,
``("thinking", str)`` or ``("tool", name, input_dict)``. It streams them as
the SDK does (start, deltas, stop events) and records every request.

Optional knobs, all lists consumed one entry per ``stream()`` call:

- ``stop_reason_override``: the reply's stop reason (``refusal``,
  ``max_tokens``, ``pause_turn``...) instead of ``end_turn``/``tool_use``.
- ``errors``: an exception the call raises instead of answering (``None``
  lets that call through). A raised call does not use up a scripted turn.
- ``fallback_models``: the reply comes from this model after a server-side
  fallback (its usage carries a ``fallback_message`` iteration).

``on_event(position, event)`` is called just before the session reads each
streamed event (to press Stop partway through a reply, say).
``client.models.retrieve(model_id)`` answers the agent's key test; set
``model_error`` to make it raise.

Also here: :class:`FakeRobot`, just enough of a robot for the session loop,
and :func:`wait_for`, a bounded wait for the session's worker thread.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from anthropic.types.beta import (
    BetaFallbackMessageIterationUsage,
    BetaInputJSONDelta,
    BetaMessage,
    BetaRawContentBlockDeltaEvent,
    BetaRawContentBlockStartEvent,
    BetaRawContentBlockStopEvent,
    BetaTextBlock,
    BetaTextDelta,
    BetaThinkingBlock,
    BetaThinkingDelta,
    BetaToolUseBlock,
    BetaUsage,
)

EventHook = Callable[[int, Any], None]


class _Stream:
    def __init__(
        self, message: BetaMessage, events: list[Any], on_event: EventHook | None = None
    ) -> None:
        self._message = message
        self._events = events
        self._on_event = on_event

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def __iter__(self):  # noqa: ANN204
        if self._on_event is None:
            return iter(self._events)
        return self._hooked()

    def _hooked(self):  # noqa: ANN202
        for position, event in enumerate(self._events):
            if self._on_event is not None:
                self._on_event(position, event)
            yield event

    def get_final_message(self) -> BetaMessage:
        return self._message


class _Messages:
    def __init__(self, client: FakeClient) -> None:
        self._client = client

    def stream(self, **kwargs: Any) -> _Stream:
        client = self._client
        client.requests.append(json.loads(json.dumps(kwargs, default=str)))
        if client.errors:
            error = client.errors.pop(0)
            if error is not None:
                raise error
        if not client.turns:
            turn: list[tuple] = [("text", "Done.")]
        else:
            turn = client.turns.pop(0)
        stop_reason = (
            client.stop_reason_override.pop(0) if client.stop_reason_override else None
        )
        fallback = client.fallback_models.pop(0) if client.fallback_models else None
        return _build(turn, stop_reason, fallback=fallback, on_event=client.on_event)


class _Beta:
    def __init__(self, client: FakeClient) -> None:
        self.messages = _Messages(client)


class _Models:
    def __init__(self, client: FakeClient) -> None:
        self._client = client

    def retrieve(self, model_id: str, **_kwargs: Any) -> Any:
        self._client.model_lookups.append(model_id)
        if self._client.model_error is not None:
            raise self._client.model_error
        return SimpleNamespace(id=model_id, display_name=f"Fake {model_id}")


class FakeClient:
    def __init__(self, turns: list[list[tuple]]) -> None:
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []
        self.stop_reason_override: list[str] = []
        self.errors: list[BaseException | None] = []
        self.fallback_models: list[str | None] = []
        self.on_event: EventHook | None = None
        self.model_error: BaseException | None = None
        self.model_lookups: list[str] = []
        self.beta = _Beta(self)
        self.models = _Models(self)


def _build(
    turn: list[tuple],
    stop_reason: str | None,
    *,
    fallback: str | None = None,
    on_event: EventHook | None = None,
) -> _Stream:
    blocks: list[Any] = []
    events: list[Any] = []
    for index, spec in enumerate(turn):
        kind = spec[0]
        if kind == "text":
            block = BetaTextBlock(type="text", text=spec[1])
            events.append(
                BetaRawContentBlockStartEvent(
                    type="content_block_start",
                    index=index,
                    content_block=BetaTextBlock(type="text", text=""),
                )
            )
            events.append(
                BetaRawContentBlockDeltaEvent(
                    type="content_block_delta",
                    index=index,
                    delta=BetaTextDelta(type="text_delta", text=spec[1]),
                )
            )
        elif kind == "thinking":
            block = BetaThinkingBlock(
                type="thinking", thinking=spec[1], signature="sig"
            )
            events.append(
                BetaRawContentBlockStartEvent(
                    type="content_block_start",
                    index=index,
                    content_block=BetaThinkingBlock(
                        type="thinking", thinking="", signature=""
                    ),
                )
            )
            events.append(
                BetaRawContentBlockDeltaEvent(
                    type="content_block_delta",
                    index=index,
                    delta=BetaThinkingDelta(type="thinking_delta", thinking=spec[1]),
                )
            )
        else:
            tool_id = "toolu_" + uuid.uuid4().hex[:12]
            block = BetaToolUseBlock(
                type="tool_use", id=tool_id, name=spec[1], input=spec[2]
            )
            events.append(
                BetaRawContentBlockStartEvent(
                    type="content_block_start",
                    index=index,
                    content_block=BetaToolUseBlock(
                        type="tool_use", id=tool_id, name=spec[1], input={}
                    ),
                )
            )
            events.append(
                BetaRawContentBlockDeltaEvent(
                    type="content_block_delta",
                    index=index,
                    delta=BetaInputJSONDelta(
                        type="input_json_delta", partial_json=json.dumps(spec[2])
                    ),
                )
            )
        events.append(
            BetaRawContentBlockStopEvent(type="content_block_stop", index=index)
        )
        blocks.append(block)
    has_tool = any(b.type == "tool_use" for b in blocks)
    usage = BetaUsage(input_tokens=100, output_tokens=20)
    if fallback is not None:
        usage = BetaUsage(
            input_tokens=100,
            output_tokens=20,
            iterations=[
                BetaFallbackMessageIterationUsage(
                    type="fallback_message",
                    model=fallback,
                    input_tokens=100,
                    output_tokens=20,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=0,
                )
            ],
        )
    message = BetaMessage(
        id="msg_" + uuid.uuid4().hex[:10],
        type="message",
        role="assistant",
        model=fallback or "claude-opus-5-5",
        content=blocks,
        stop_reason=stop_reason or ("tool_use" if has_tool else "end_turn"),
        stop_sequence=None,
        usage=usage,
    )
    return _Stream(message, events, on_event)


class FakeRobot:
    """Just enough of a Robot for the session loop: ``cancel``, ``info()``,
    ``stop()`` and the sim's ``drain_events()``."""

    def __init__(self, mode: str = "sim") -> None:
        self.mode = mode
        self.cancel = threading.Event()
        self.stop_calls = 0
        self.sim_events: list[str] = []

    def info(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model": "mobile",
            "base": True,
            "lift": True,
            "cameras": ["overhead"],
        }

    def stop(self) -> None:
        self.stop_calls += 1

    def drain_events(self) -> list[str]:
        out, self.sim_events = self.sim_events, []
        return out


def wait_for(predicate: Callable[[], bool], what: str, timeout: float = 5.0) -> None:
    """Poll ``predicate`` until it holds; fail after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out after {timeout:g} s waiting for {what}")
