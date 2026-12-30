"""The robot agent on OpenAI models, through the Responses API.

:class:`OpenAIAgentClient` stands in for the Claude Agent SDK's client in
:class:`~almond_axol.agent.chat.AgentChat`: the same ``connect``, ``query``,
``receive_response``, ``interrupt`` and ``disconnect``, and it yields the
SDK's own message types (``AssistantMessage`` with text and tool-use blocks,
``UserMessage`` with tool results, ``ResultMessage`` at the end). So the
chat's items, Stop, the waiting note and the attempt log work the same for
either provider.

The Agent SDK runs the tool loop for Claude; here this module runs it: each
request carries the conversation so far, the robot's tools as functions
(the same :class:`~claude_agent_sdk.SdkMcpTool` handlers the MCP server
calls), and the operator's effort as the reasoning effort. A tool's images
go back in its function output, so the model sees what it looked at.

Responses aren't stored on OpenAI's side (``store=False``): the
conversation lives in :attr:`OpenAIOptions.history`, which the chat keeps
across clients (a new model or effort) and clears on **New chat**. The
reasoning items come back encrypted and are replayed in order with the
rest, as OpenAI's reasoning guide asks.

For the conversation's transcript (:mod:`.transcript`) each request asks for
a reasoning summary, which comes back as a ``ThinkingBlock`` before the
model's text, and each ``AssistantMessage`` and the ``ResultMessage`` carry
the token usage OpenAI reports. An account that may not have summaries gets
the same request again without one (:func:`summary_refused`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

_logger = logging.getLogger(__name__)

API_HOST = "api.openai.com"


@dataclass
class OpenAIOptions:
    """What one OpenAI client runs with (the counterpart of
    ``ClaudeAgentOptions``)."""

    model: str
    effort: str
    system_prompt: str
    tools: list[Any]
    """The robot's tools (``SdkMcpTool``: name, description, input_schema,
    handler)."""
    api_key: str
    max_turns: int = 80
    history: list[dict[str, Any]] = field(default_factory=list)
    """The conversation as Responses input items, shared with the chat."""
    session: str = field(default_factory=lambda: uuid.uuid4().hex)
    """Names the conversation for OpenAI's prompt cache."""
    client_factory: Callable[[str], Any] | None = None
    """Makes the ``AsyncOpenAI`` client from the key (tests pass a fake)."""
    reasoning_summary: bool = True
    """Ask for a summary of the model's reasoning with each response. Turned
    off for the rest of the client when OpenAI refuses it."""


def function_tools(tools: list[Any]) -> list[dict[str, Any]]:
    """The robot's tools as Responses function tools."""
    return [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
            # Optional arguments are left out, not null: not strict.
            "strict": False,
        }
        for t in tools
    ]


def function_output(result: dict[str, Any]) -> list[dict[str, Any]] | str:
    """A tool's MCP result (``{"content": [...], "is_error"?}``) as a
    function call's output: its text and images."""
    parts: list[dict[str, Any]] = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = str(block.get("text", ""))
            if result.get("is_error"):
                text = f"Error: {text}"
            parts.append({"type": "input_text", "text": text})
        elif block.get("type") == "image" and block.get("data"):
            mime = block.get("mimeType") or "image/jpeg"
            parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{mime};base64,{block['data']}",
                    # Full size: the model answers in this image's pixels.
                    "detail": "high",
                }
            )
    if not parts:
        return "Error: the tool returned nothing." if result.get("is_error") else ""
    if len(parts) == 1 and parts[0]["type"] == "input_text":
        return parts[0]["text"]
    return parts


def error_kind(exc: BaseException) -> str | None:
    """The chat's name for an OpenAI API error (as the Agent SDK names
    Claude's), or None for one it has no name for."""
    import openai  # noqa: PLC0415

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "authentication_failed"
    if isinstance(exc, openai.RateLimitError):
        code = getattr(exc, "code", None) or ""
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            code = code or str(body.get("code") or "")
        return "billing_error" if code == "insufficient_quota" else "rate_limit"
    if isinstance(exc, (openai.InternalServerError, openai.APITimeoutError)):
        return "server_error"
    if isinstance(exc, openai.NotFoundError):
        return "model_not_found"
    return None


def summary_refused(exc: BaseException) -> bool:
    """Whether OpenAI refused the request for its reasoning summary (an
    organization that isn't verified for them, or a model without them)."""
    import openai  # noqa: PLC0415

    if not isinstance(exc, openai.BadRequestError):
        return False
    # "... must be verified to generate reasoning summaries", or the
    # parameter it names (reasoning.summary).
    said = f"{exc} {getattr(exc, 'param', None)} {getattr(exc, 'body', None)}"
    return "summar" in said.lower()


def usage_of(response: Any) -> dict[str, int] | None:
    """The token counts OpenAI reports for one response, or None."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    if not isinstance(usage, dict):
        usage = usage.model_dump(exclude_none=True)
    out: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        if isinstance(usage.get(key), int):
            out[key] = usage[key]
    for key, details, inner in (
        ("cached_input_tokens", "input_tokens_details", "cached_tokens"),
        ("reasoning_tokens", "output_tokens_details", "reasoning_tokens"),
    ):
        value = (usage.get(details) or {}).get(inner)
        if isinstance(value, int):
            out[key] = value
    return out or None


def _item(output: Any) -> dict[str, Any]:
    """An output item as an input item to replay."""
    if isinstance(output, dict):
        return output
    return output.model_dump(exclude_none=True, by_alias=True)


def _texts(item: dict[str, Any]) -> list[str]:
    return [
        str(c.get("text", "")).strip()
        for c in item.get("content") or []
        if isinstance(c, dict) and c.get("type") == "output_text"
    ]


def _summaries(item: dict[str, Any]) -> list[str]:
    """The summary texts of a reasoning item (none unless OpenAI wrote one)."""
    return [
        str(part.get("text", "")).strip()
        for part in item.get("summary") or []
        if isinstance(part, dict) and part.get("type") == "summary_text"
    ]


class OpenAIAgentClient:
    """A Claude Agent SDK client's interface over OpenAI's Responses API."""

    def __init__(self, options: OpenAIOptions) -> None:
        self.options = options
        self._client: Any = None
        self._handlers = {t.name: t.handler for t in options.tools}
        self._tools = function_tools(options.tools)
        self._interrupted = False
        self._request: asyncio.Task[Any] | None = None

    async def connect(self) -> None:
        if self.options.client_factory is not None:
            self._client = self.options.client_factory(self.options.api_key)
            return
        from openai import AsyncOpenAI  # noqa: PLC0415

        self._client = AsyncOpenAI(api_key=self.options.api_key, max_retries=2)

    async def disconnect(self) -> None:
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if close is not None:
            result = close()
            if asyncio.iscoroutine(result):
                await result

    async def interrupt(self) -> None:
        """End the reply: cancel the request in flight, run no more tools."""
        self._interrupted = True
        request = self._request
        if request is not None and not request.done():
            request.cancel()

    async def query(self, text: str) -> None:
        self._interrupted = False
        self.options.history.append({"role": "user", "content": text})

    async def receive_response(self) -> AsyncIterator[Any]:
        from claude_agent_sdk import (  # noqa: PLC0415
            AssistantMessage,
            ResultMessage,
            TextBlock,
            ThinkingBlock,
            ToolResultBlock,
            ToolUseBlock,
            UserMessage,
        )

        opts = self.options
        started = time.monotonic()
        api_ms = 0
        said = ""
        used: dict[str, int] = {}

        def result(subtype: str, *, error: bool, turns: int) -> Any:
            return ResultMessage(
                subtype=subtype,
                duration_ms=int((time.monotonic() - started) * 1000),
                duration_api_ms=api_ms,
                is_error=error,
                num_turns=turns,
                session_id=opts.session,
                usage=dict(used) or None,
                result=said or None,
            )

        for turn in range(1, opts.max_turns + 1):
            if self._interrupted:
                return
            sent = time.monotonic()
            while True:
                reasoning = {"effort": opts.effort}
                if opts.reasoning_summary:
                    reasoning["summary"] = "auto"
                self._request = asyncio.ensure_future(
                    self._client.responses.create(
                        model=opts.model,
                        instructions=opts.system_prompt,
                        input=opts.history,
                        tools=self._tools,
                        reasoning=reasoning,
                        # One robot action at a time, in order.
                        parallel_tool_calls=False,
                        store=False,
                        include=["reasoning.encrypted_content"],
                        prompt_cache_key=opts.session,
                    )
                )
                try:
                    response = await self._request
                except asyncio.CancelledError:
                    if self._interrupted:
                        return
                    raise
                except Exception as exc:
                    if opts.reasoning_summary and summary_refused(exc):
                        # The summary is only for the transcript: go on
                        # without it.
                        _logger.info(
                            "agent: OpenAI gives no reasoning summary: %s", exc
                        )
                        opts.reasoning_summary = False
                        if self._interrupted:
                            return
                        continue
                    kind = error_kind(exc)
                    if kind is None:
                        raise
                    _logger.warning("agent: OpenAI refused the request: %s", exc)
                    yield AssistantMessage(content=[], model=opts.model, error=kind)
                    return
                finally:
                    self._request = None
                break
            api_ms += int((time.monotonic() - sent) * 1000)
            usage = usage_of(response)
            for key, value in (usage or {}).items():
                used[key] = used.get(key, 0) + value

            blocks: list[Any] = []
            calls: list[dict[str, Any]] = []
            for output in response.output or []:
                item = _item(output)
                opts.history.append(item)
                kind = item.get("type")
                if kind == "reasoning":
                    for text in _summaries(item):
                        if text:
                            blocks.append(ThinkingBlock(thinking=text, signature=""))
                elif kind == "message":
                    for text in _texts(item):
                        if text:
                            blocks.append(TextBlock(text=text))
                            said = text
                elif kind == "function_call":
                    try:
                        args = json.loads(item.get("arguments") or "{}")
                    except ValueError:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    calls.append({**item, "parsed": args})
                    blocks.append(
                        ToolUseBlock(id=item["call_id"], name=item["name"], input=args)
                    )
            if blocks:
                yield AssistantMessage(content=blocks, model=opts.model, usage=usage)
            if not calls:
                yield result("success", error=False, turns=turn)
                return
            for call in calls:
                if self._interrupted:
                    # The model must see an output for every call it made.
                    out: dict[str, Any] = {
                        "content": [
                            {"type": "text", "text": "Stopped by the operator."}
                        ],
                        "is_error": True,
                    }
                else:
                    out = await self._run(call["name"], call["parsed"])
                opts.history.append(
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": function_output(out),
                    }
                )
                yield UserMessage(
                    content=[
                        ToolResultBlock(
                            tool_use_id=call["call_id"],
                            content=out.get("content"),
                            is_error=bool(out.get("is_error")),
                        )
                    ]
                )
            if self._interrupted:
                return
        yield result("error_max_turns", error=True, turns=opts.max_turns)

    async def _run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            return {
                "content": [{"type": "text", "text": f"There is no tool {name}."}],
                "is_error": True,
            }
        try:
            out = await handler(args)
        except Exception as exc:  # noqa: BLE001 - the model reads it
            _logger.exception("agent: %s failed", name)
            return {
                "content": [{"type": "text", "text": f"{name} failed: {exc}"}],
                "is_error": True,
            }
        return out if isinstance(out, dict) else {"content": []}
