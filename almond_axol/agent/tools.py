"""The agent's tool registry.

A tool is a Python function with a typed input (a pydantic model), a group
(``arms``, ``cameras``...) and an *effect* that says what it can change:

==========  ===============================================================
``read``    Observes only (state, camera frames, lidar, settings).
``sim``     Changes the simulation only (the world, the sim robot's pose).
``act``     Moves the robot.
``data``    Changes the agent's own records (the parcel log, notes).
``config``  Changes saved settings or files (skills, worlds).
``code``    Runs agent-written Python, which can do any of the above.
==========  ===============================================================

On the real robot, ``act``, ``config`` and ``code`` tools wait for the
operator's approval unless the session runs with approvals off. In sim
nothing waits, except tools marked ``external``: they reach things outside
the robot (a printer, a web service), so their ``act``, ``config`` and
``code`` calls wait for approval in sim too.

Tools are declared with :meth:`ToolRegistry.tool`::

    class MoveArgs(BaseModel):
        arm: Literal["left", "right"]
        x: float

    @registry.tool("arm_nudge", group="arms", effect="act")
    def arm_nudge(ctx: ToolContext, args: MoveArgs) -> str:
        '''Nudge an arm forward.'''
        ...

The docstring is the description the model reads, and the input model's
JSON schema (field descriptions included) is the tool's ``input_schema``.
A handler returns a :class:`ToolOutput`, a string, a JSON-able value or None.
"""

from __future__ import annotations

import base64
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_type_hints

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from .robot import Robot

_logger = logging.getLogger(__name__)

Effect = Literal["read", "sim", "act", "data", "config", "code"]
EFFECTS: tuple[str, ...] = ("read", "sim", "act", "data", "config", "code")
Mode = Literal["sim", "robot"]
MODES: frozenset[str] = frozenset({"sim", "robot"})
# Effects that wait for the operator on the real robot.
GATED_EFFECTS: frozenset[str] = frozenset({"act", "config", "code"})
TOOL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
# Longest text a tool may hand the model; longer output is cut with a note.
MAX_TEXT_CHARS = 30_000


class ToolError(Exception):
    """A failure the model should read and act on (bad target, no camera...)."""


class ToolCancelled(ToolError):
    """The operator stopped the agent while the tool ran."""

    def __init__(self, message: str = "Stopped by the operator.") -> None:
        super().__init__(message)


class ToolInputError(ToolError):
    """The model's input does not match the tool's schema."""


@dataclass
class ToolOutput:
    """What a tool hands back.

    ``content`` is a list of Claude content blocks (text and images) for the
    model. ``data`` is an optional JSON summary for the Agent page (never sent
    to the model). ``is_error`` marks a failed call.
    """

    content: list[dict[str, Any]] = field(default_factory=list)
    data: Any = None
    is_error: bool = False

    @classmethod
    def text(cls, text: str, data: Any = None) -> ToolOutput:
        return cls([_text_block(text)], data)

    @classmethod
    def json(cls, value: Any, note: str | None = None) -> ToolOutput:
        body = json.dumps(value, indent=1, default=_json_default)
        text = f"{note}\n{body}" if note else body
        return cls([_text_block(text)], value)

    @classmethod
    def error(cls, message: str) -> ToolOutput:
        return cls([_text_block(message)], {"error": message}, is_error=True)

    def add_text(self, text: str) -> ToolOutput:
        self.content.append(_text_block(text))
        return self

    def add_image(
        self, data: bytes, media_type: str = "image/jpeg", label: str | None = None
    ) -> ToolOutput:
        if label:
            self.content.append(_text_block(label))
        self.content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.standard_b64encode(data).decode("ascii"),
                },
            }
        )
        return self

    def summary(self) -> str:
        """The text parts, joined (for logs and the page)."""
        return "\n".join(b["text"] for b in self.content if b.get("type") == "text")


def _text_block(text: str) -> dict[str, Any]:
    text = str(text)
    if len(text) > MAX_TEXT_CHARS:
        cut = len(text) - MAX_TEXT_CHARS
        text = text[:MAX_TEXT_CHARS] + f"\n... ({cut} more characters cut)"
    return {"type": "text", "text": text or "(empty)"}


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:  # pragma: no cover - numpy is a core dependency
        pass
    if isinstance(value, BaseModel):
        return value.model_dump()
    return str(value)


@dataclass
class ToolContext:
    """What a running tool can reach."""

    robot: Robot | None
    mode: str = "sim"
    cancel: threading.Event = field(default_factory=threading.Event)
    session_id: str | None = None
    registry: ToolRegistry | None = None
    progress: Callable[[str], None] = lambda _line: None
    """Report a line of progress to the page while the tool runs."""
    services: dict[str, Any] = field(default_factory=dict)
    """Shared objects from the host: ``settings`` (the server's
    :class:`~almond_axol.serve.settings.SettingsStore`), ``connectors``..."""

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise ToolCancelled()

    def sleep(self, seconds: float) -> None:
        """Sleep, waking early (and raising) when the operator stops the agent."""
        if self.cancel.wait(max(0.0, seconds)):
            raise ToolCancelled()

    def require_robot(self) -> Robot:
        if self.robot is None:
            raise ToolError("No robot is connected to this session.")
        return self.robot


Handler = Callable[[ToolContext, Any], Any]


@dataclass
class Tool:
    name: str
    description: str
    params: type[BaseModel]
    handler: Handler
    group: str
    effect: str
    modes: frozenset[str] = MODES
    source: str = "builtin"
    """``builtin``, or the plugin or connector that added the tool."""
    always_allowed: bool = False
    """Never waits for approval (Stop, which must always get through)."""
    external: bool = False
    """Reaches outside the robot: waits for approval in sim too."""
    raw_schema: dict[str, Any] | None = None
    """An input schema given as JSON (MCP tools), instead of ``params``'."""

    def __post_init__(self) -> None:
        if not TOOL_NAME_RE.match(self.name):
            raise ValueError(f"invalid tool name {self.name!r}")
        if self.effect not in EFFECTS:
            raise ValueError(f"tool {self.name}: unknown effect {self.effect!r}")
        if not self.modes or not set(self.modes) <= MODES:
            raise ValueError(f"tool {self.name}: modes must be 'sim' and/or 'robot'")
        if not self.description.strip():
            raise ValueError(f"tool {self.name}: needs a description")

    def input_schema(self) -> dict[str, Any]:
        if self.raw_schema is not None:
            return self.raw_schema
        return json_schema(self.params)

    def definition(self, *, eager: bool = True) -> dict[str, Any]:
        """The tool as the Messages API declares it."""
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema(),
        }
        if eager:
            # Streamed requests: inputs (code, worlds) stream as generated.
            # Inputs are validated here before a tool runs.
            out["eager_input_streaming"] = True
        return out

    def needs_approval(self, mode: str) -> bool:
        if self.always_allowed or self.effect not in GATED_EFFECTS:
            return False
        return mode == "robot" or self.external

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "group": self.group,
            "effect": self.effect,
            "modes": sorted(self.modes),
            "source": self.source,
            "external": self.external,
            "inputSchema": self.input_schema(),
        }


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """A pydantic model's JSON schema with ``$ref``s inlined and titles dropped."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = dict(defs[ref.split("/")[-1]])
                extra = {k: v for k, v in node.items() if k != "$ref"}
                target.update(extra)
                return resolve(target)
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k == "title":
                    continue
                if k == "properties" and isinstance(v, dict):
                    # Field names, not schema keywords: a field may be called title.
                    out[k] = {name: resolve(prop) for name, prop in v.items()}
                else:
                    out[k] = resolve(v)
            return out
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    out = resolve(schema)
    out.setdefault("type", "object")
    out.setdefault("properties", {})
    return out


class ToolRegistry:
    """The set of tools one session (or the MCP server) offers."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._lock = threading.Lock()

    def add(self, tool: Tool) -> Tool:
        with self._lock:
            if tool.name in self._tools:
                other = self._tools[tool.name]
                raise ValueError(
                    f"tool {tool.name!r} from {tool.source} clashes with "
                    f"the one from {other.source}"
                )
            self._tools[tool.name] = tool
        return tool

    def remove(self, name: str) -> None:
        with self._lock:
            self._tools.pop(name, None)

    def tool(
        self,
        name: str,
        *,
        group: str,
        effect: str,
        modes: Iterable[str] = MODES,
        source: str = "builtin",
        description: str | None = None,
        always_allowed: bool = False,
        external: bool = False,
    ) -> Callable[[Handler], Handler]:
        """Register the decorated ``handler(ctx, args)`` as a tool.

        The input model comes from the ``args`` annotation; the description
        from ``description`` or the handler's docstring.
        """

        def wrap(handler: Handler) -> Handler:
            params = _params_model(handler)
            text = description or inspect.getdoc(handler) or ""
            self.add(
                Tool(
                    name=name,
                    description=text.strip(),
                    params=params,
                    handler=handler,
                    group=group,
                    effect=effect,
                    modes=frozenset(modes),
                    source=source,
                    always_allowed=always_allowed,
                    external=external,
                )
            )
            return handler

        return wrap

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def tools(self, mode: str | None = None) -> list[Tool]:
        """Tools in registration order (stable, for prompt caching)."""
        return [t for t in self._tools.values() if mode is None or mode in t.modes]

    def definitions(self, mode: str, *, eager: bool = True) -> list[dict[str, Any]]:
        return [t.definition(eager=eager) for t in self.tools(mode)]

    def definitions_all(self, *, eager: bool = True) -> list[dict[str, Any]]:
        """Every tool, whatever the mode: a chat keeps one tool list when it
        switches between sim and the robot (a tool used in the wrong mode
        returns an error)."""
        return [t.definition(eager=eager) for t in self.tools()]

    def validate(self, name: str, raw: Any) -> tuple[Tool, BaseModel]:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolInputError(f"There is no tool named {name!r}.")
        if not isinstance(raw, dict):
            raise ToolInputError(
                json.dumps({"INVALID_JSON": raw}, default=str)
                if isinstance(raw, str)
                else f"{name}: the input must be a JSON object."
            )
        try:
            return tool, tool.params.model_validate(raw)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ToolInputError(f"Invalid input for {name}: {problems}") from None

    def run(self, name: str, raw: Any, ctx: ToolContext) -> ToolOutput:
        """Validate and run a tool. Failures come back as error outputs."""
        started = time.monotonic()
        try:
            tool, args = self.validate(name, raw)
            if ctx.mode not in tool.modes:
                raise ToolError(f"{name} is not available in {ctx.mode} mode.")
            ctx.check_cancel()
            result = tool.handler(ctx, args)
            output = _as_output(result)
        except ToolCancelled as exc:
            output = ToolOutput.error(str(exc))
        except ToolError as exc:
            output = ToolOutput.error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the model reads the failure
            _logger.exception("agent: tool %s failed", name)
            output = ToolOutput.error(f"{name} failed: {type(exc).__name__}: {exc}")
        _logger.debug("agent: %s took %.2fs", name, time.monotonic() - started)
        return output


def _params_model(handler: Handler) -> type[BaseModel]:
    signature = inspect.signature(handler)
    params = list(signature.parameters.values())
    if len(params) != 2:
        raise TypeError(
            f"tool handler {handler.__name__} must take (ctx, args), "
            f"not {len(params)} parameter(s)"
        )
    hints = get_type_hints(handler)
    model = hints.get(params[1].name)
    if not (inspect.isclass(model) and issubclass(model, BaseModel)):
        raise TypeError(
            f"tool handler {handler.__name__}: annotate its second parameter "
            "with a pydantic model"
        )
    return model


def _as_output(result: Any) -> ToolOutput:
    if isinstance(result, ToolOutput):
        return result
    if result is None:
        return ToolOutput.text("Done.")
    if isinstance(result, str):
        return ToolOutput.text(result)
    return ToolOutput.json(result)


class NoArgs(BaseModel):
    """A tool that takes no input."""

    model_config = {"extra": "forbid"}
