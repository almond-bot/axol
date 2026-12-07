"""One chat with the agent: the Claude API loop, approvals, Stop, history.

A session keeps two lists:

- ``messages``: the Messages API history, append-only. Thinking blocks are
  tied to an unchanged history, so nothing in it is edited after it is sent;
  old tool results are cleared on the server (context editing) instead.
- ``items``: what the Agent page draws (the operator's messages, replies,
  thinking summaries, tool calls with their results and pictures, notices).

A turn runs on a worker thread. Listeners get page updates as dicts:

- ``{"op": "item", "item": {...}}`` adds or replaces an item (by ``id``).
- ``{"op": "delta", "id": ..., "text": ...}`` appends streamed text to one.
- ``{"op": "state", "state": {...}}`` the session's state changed.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from . import store
from .memory import MemoryError_, run_memory
from .prompt import SYSTEM_PROMPT, context_note
from .robot import Robot, Stopped
from .tools import ToolContext, ToolOutput, ToolRegistry

_logger = logging.getLogger(__name__)

KIND = "sessions"
DEFAULT_MODEL = "claude-opus-5-5"
MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_TOKENS = 64_000
MAX_ROUNDS = 80
# Tool groups whose output comes from outside services (see outside_input).
OUTSIDE_GROUPS = frozenset({"connectors", "parcels"})
BETAS = [
    "context-management-2025-06-27",
    "server-side-fallback-2026-07-01",
    "thinking-binding-controls-2026-08-01",
]
MEMORY_TOOL = {"type": "memory_20250818", "name": "memory"}

Listener = Callable[[dict[str, Any]], None]
# A function that returns the robot for a mode ("sim" or "robot").
RobotProvider = Callable[[str], Robot]
ClientFactory = Callable[[], Any]


class SessionBusy(RuntimeError):
    pass


def new_id() -> str:
    return "s" + uuid.uuid4().hex[:12]


class AgentSession:
    """One chat (see the module docs)."""

    def __init__(
        self,
        session_id: str,
        *,
        registry: ToolRegistry,
        robots: RobotProvider,
        client: ClientFactory,
        services: dict[str, Any] | None = None,
        turn_lock: threading.Lock | None = None,
        mode: str = "sim",
        model: str = DEFAULT_MODEL,
        effort: str = "high",
        title: str = "New chat",
    ) -> None:
        self.id = session_id
        self.registry = registry
        self._robots = robots
        self._client = client
        self._services = dict(services or {})
        self._turn_lock = turn_lock or threading.Lock()
        self.mode = mode
        self.model = model
        self.effort = effort
        self.title = title
        self.approvals = "ask"  # or "auto" (robot mode only)
        self.created = time.time()
        self.updated = self.created
        self.messages: list[dict[str, Any]] = []
        self.items: list[dict[str, Any]] = []
        self.usage = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        self.allowed_tools: set[str] = set()
        # Set once a tool brings in text from outside (a web service, an MCP
        # server, a printer): from then on, code asks first even in sim, so
        # text from elsewhere can't get code run unseen.
        self.outside_input = False
        self._noted_mode: str | None = None
        self._listeners: list[Listener] = []
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        # True from send() until the turn has ended and the status is idle.
        self._busy = False
        self._run_lock = threading.Lock()
        # Set when the chat is deleted, so a turn that is still ending
        # doesn't save it again.
        self.deleted = False
        self.cancel = threading.Event()
        self._approval: dict[str, Any] | None = None
        self._approval_event = threading.Event()
        self._frames: dict[str, Any] = {}
        self._img_count = 0
        self.status = "idle"  # idle | running | waiting | stopping
        self.error: str | None = None
        # Tools declared to the model: fixed for the session's life.
        self._tool_defs: list[dict[str, Any]] | None = None

    # -- listeners ----------------------------------------------------------------

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def _emit(self, event: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                # Each listener gets its own copy: the session keeps changing
                # its items, and a listener may send the event later.
                listener(_copy_event(event))
            except Exception:  # noqa: BLE001 - a broken page mustn't stop the agent
                _logger.debug("agent: listener failed", exc_info=True)

    def _put_item(self, item: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for i, old in enumerate(self.items):
                if old["id"] == item["id"]:
                    self.items[i] = item
                    break
            else:
                self.items.append(item)
        self._emit({"op": "item", "item": item})
        return item

    def _notice(self, text: str, level: str = "info") -> None:
        self._put_item(
            {
                "id": "n" + uuid.uuid4().hex[:10],
                "kind": "notice",
                "level": level,
                "text": text,
                "at": time.time(),
            }
        )

    def _set_status(self, status: str, error: str | None = None) -> None:
        self.status = status
        self.error = error
        self._emit({"op": "state", "state": self.state()})

    # -- state --------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        approval = self._approval
        return {
            "id": self.id,
            "title": self.title,
            "mode": self.mode,
            "model": self.model,
            "effort": self.effort,
            "approvals": self.approvals,
            "status": self.status,
            "error": self.error,
            "waitingFor": approval["id"] if approval else None,
            "usage": dict(self.usage),
            "allowedTools": sorted(self.allowed_tools),
            "created": self.created,
            "updated": self.updated,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "mode": self.mode,
            "status": self.status,
            "created": self.created,
            "updated": self.updated,
            "turns": sum(1 for i in self.items if i.get("kind") == "user"),
        }

    def configure(
        self,
        *,
        mode: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        approvals: str | None = None,
        title: str | None = None,
    ) -> None:
        if mode is not None:
            if mode not in ("sim", "robot"):
                raise ValueError("Mode is sim or robot.")
            if mode != self.mode and self.running:
                raise SessionBusy(
                    "Stop the agent before you switch between sim and the robot."
                )
            self.mode = mode
            if mode == "sim":
                self.approvals = "ask"
                self.allowed_tools.clear()
        if model is not None:
            if model not in MODELS:
                raise ValueError(f"Model is one of {', '.join(MODELS)}.")
            self.model = model
        if effort is not None:
            if effort not in EFFORTS:
                raise ValueError(f"Effort is one of {', '.join(EFFORTS)}.")
            self.effort = effort
        if approvals is not None:
            if approvals not in ("ask", "auto"):
                raise ValueError("Approvals are ask or auto.")
            self.approvals = approvals
        if title is not None:
            self.title = title.strip()[:80] or self.title
        self.save()
        self._emit({"op": "state", "state": self.state()})

    @property
    def running(self) -> bool:
        return self._busy

    # -- the operator's controls -----------------------------------------------------

    def send(self, text: str) -> None:
        """Start a turn with the operator's message."""
        text = text.strip()
        if not text:
            raise ValueError("Type a message first.")
        with self._run_lock:
            if self._busy:
                raise SessionBusy(
                    "The agent is still working. Wait for it or press Stop."
                )
            if not self._turn_lock.acquire(blocking=False):
                raise SessionBusy("Another chat is running. Stop it first.")
            self._busy = True
        self.cancel.clear()
        if self.title == "New chat":
            self.title = text.splitlines()[0][:60]
        self._put_item(
            {
                "id": "u" + uuid.uuid4().hex[:10],
                "kind": "user",
                "text": text,
                "at": time.time(),
            }
        )
        self._set_status("running")
        self._thread = threading.Thread(
            target=self._turn, args=(text,), name=f"agent-{self.id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the agent and every robot motion."""
        self.cancel.set()
        self._approval_event.set()
        for mode in {self.mode}:
            if mode == "sim" and not self.running:
                continue  # nothing of this chat is moving, and this would start the sim
            try:
                robot = self._robots(mode)
            except Exception:  # noqa: BLE001 - nothing connected to stop
                continue
            robot.cancel.set()
            try:
                robot.stop()
            except Exception:  # noqa: BLE001
                _logger.debug("agent: robot stop failed", exc_info=True)
        if self.running:
            self._set_status("stopping")

    def answer(
        self, tool_id: str, approved: bool, note: str = "", always: bool = False
    ) -> None:
        """The operator's answer to an approval request."""
        approval = self._approval
        if approval is None or approval["id"] != tool_id:
            raise ValueError("That action is no longer waiting for approval.")
        approval["approved"] = bool(approved)
        approval["note"] = note.strip()[:500]
        if approved and always:
            self.allowed_tools.add(approval["name"])
        self._approval_event.set()

    # -- the turn ---------------------------------------------------------------------

    def _turn(self, text: str) -> None:
        robot: Robot | None = None
        try:
            try:
                robot = self._robots(self.mode)
                connect = getattr(robot, "connect", None)
                if connect is not None:
                    # The real robot: start it when nothing is running.
                    connect(cancel=self.cancel, notify=self._notice)
            except Stopped:
                self._notice("Stopped.", "info")
                return
            except Exception as exc:  # noqa: BLE001 - shown to the operator
                self._notice(str(exc) or type(exc).__name__, "error")
                return
            robot.cancel.clear()
            self._append_user(text, robot)
            self._loop(robot)
        except Exception as exc:  # noqa: BLE001 - shown to the operator
            _logger.exception("agent: turn failed")
            self._notice(_api_error_text(exc), "error")
        finally:
            if robot is not None:
                robot.cancel.clear()
            self._approval = None
            self.updated = time.time()
            self.save()
            self._turn_lock.release()
            with self._run_lock:
                self._busy = False
                self.status = "idle"
                self.error = None
            self._emit({"op": "state", "state": self.state()})

    def _append_user(self, text: str, robot: Robot) -> None:
        content: list[dict[str, Any]] = []
        last = self.messages[-1] if self.messages else None
        if last is not None and last["role"] == "user":
            # Tool results left by a stopped turn: the operator's text joins them.
            content = list(last["content"])
            self.messages.pop()
        content.append({"type": "text", "text": text})
        self.messages.append({"role": "user", "content": content})
        if self._noted_mode != self.mode:
            try:
                info = robot.info()
            except Exception:  # noqa: BLE001
                info = None
            self.messages.append(
                {"role": "system", "content": context_note(self.mode, info)}
            )
            self._noted_mode = self.mode
        self.save()

    def _tools(self) -> list[dict[str, Any]]:
        if self._tool_defs is None:
            self._tool_defs = [*self.registry.definitions_all(), MEMORY_TOOL]
        return self._tool_defs

    def _request(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "tools": self._tools(),
            "messages": self.messages,
            "thinking": {
                "type": "adaptive",
                "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            },
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "fallbacks": "default",
            "betas": BETAS,
        }

    def _loop(self, robot: Robot) -> None:
        json_retries = 0
        for _round in range(MAX_ROUNDS):
            if self.cancel.is_set():
                self._notice("Stopped.")
                return
            try:
                response = self._stream()
            except ValueError as exc:
                # Tool input the SDK could not parse: ask again (bounded).
                json_retries += 1
                if json_retries > 2:
                    raise
                _logger.warning("agent: unparseable tool input, retrying: %s", exc)
                continue
            json_retries = 0
            if response is None:  # stopped mid-reply
                self._notice("Stopped.")
                return
            self._add_usage(response)
            content = _history_content(response.content)
            if content:
                self.messages.append({"role": "assistant", "content": content})
            self._report_fallback(response)
            self.save()
            stop = response.stop_reason
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if stop == "refusal":
                self._notice(
                    "The model declined this request. Rephrase it, or start a new chat.",
                    "warn",
                )
                self._close_tool_uses(tool_uses, "Not run: the reply was declined.")
                return
            if stop == "pause_turn":
                continue
            if stop == "max_tokens":
                if tool_uses:
                    self._close_tool_uses(
                        tool_uses,
                        "Not run: the reply hit its length limit before this input was complete. "
                        "Use a shorter input, or split the work into steps.",
                    )
                    continue
                self._notice("The reply hit its length limit.", "warn")
                return
            if not tool_uses:
                return
            results = []
            for block in tool_uses:
                if self.cancel.is_set():
                    # Stop skips the rest of the reply without asking again.
                    results.append(
                        self._skip_tool(block, "Not run: the operator pressed Stop.")
                    )
                else:
                    results.append(self._run_tool(block, robot))
            self.messages.append({"role": "user", "content": results})
            self.save()
        self._notice(
            f"The agent took {MAX_ROUNDS} steps without finishing. Send a message to let it go on.",
            "warn",
        )

    def _close_tool_uses(self, tool_uses: list[Any], text: str) -> None:
        if not tool_uses:
            return
        self.messages.append(
            {"role": "user", "content": [self._skip_tool(b, text) for b in tool_uses]}
        )

    def _skip_tool(self, block: Any, text: str) -> dict[str, Any]:
        """Mark a tool call as not run, and return its tool result."""
        item = self._item(block.id)
        if item is not None:
            item.update(status="skipped", output=text)
            self._put_item(item)
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": text,
            "is_error": True,
        }

    def _item(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self.items:
                if item["id"] == item_id:
                    return dict(item)
        return None

    # -- streaming ----------------------------------------------------------------

    def _stream(self) -> Any | None:
        client = self._client()
        turn = uuid.uuid4().hex[:8]
        ids: dict[int, str] = {}
        kinds: dict[int, str] = {}
        with client.beta.messages.stream(**self._request()) as stream:
            for event in stream:
                if self.cancel.is_set():
                    for index, item_id in ids.items():
                        item = self._item(item_id)
                        if item is not None and kinds[index] in ("text", "thinking"):
                            item["stopped"] = True
                            self._put_item(item)
                        elif item is not None:
                            item.update(status="skipped", output="Not run: stopped.")
                            self._put_item(item)
                    return None
                etype = event.type
                if etype == "content_block_start":
                    block = event.content_block
                    index = event.index
                    kinds[index] = block.type
                    if block.type == "text":
                        ids[index] = f"t{turn}-{index}"
                        self._put_item(
                            {
                                "id": ids[index],
                                "kind": "text",
                                "text": "",
                                "at": time.time(),
                            }
                        )
                    elif block.type == "thinking":
                        ids[index] = f"k{turn}-{index}"
                        self._put_item(
                            {
                                "id": ids[index],
                                "kind": "thinking",
                                "text": "",
                                "at": time.time(),
                            }
                        )
                    elif block.type == "tool_use":
                        ids[index] = block.id
                        tool = self.registry.get(block.name)
                        self._put_item(
                            {
                                "id": block.id,
                                "kind": "tool",
                                "name": block.name,
                                "group": tool.group
                                if tool
                                else ("memory" if block.name == "memory" else "other"),
                                "effect": tool.effect if tool else "read",
                                "input": None,
                                "inputText": "",
                                "status": "pending",
                                "at": time.time(),
                            }
                        )
                elif etype == "content_block_delta":
                    index = event.index
                    item_id = ids.get(index)
                    if item_id is None:
                        continue
                    delta = event.delta
                    if delta.type == "text_delta":
                        self._append_text(item_id, "text", delta.text)
                    elif delta.type == "thinking_delta":
                        self._append_text(item_id, "text", delta.thinking)
                    elif delta.type == "input_json_delta":
                        self._append_text(item_id, "inputText", delta.partial_json)
            message = stream.get_final_message()
        # Final text, thinking and tool inputs.
        for index, block in enumerate(message.content):
            item_id = ids.get(index)
            if item_id is None:
                continue
            item = self._item(item_id)
            if item is None:
                continue
            if block.type == "text":
                item["text"] = block.text
            elif block.type == "thinking":
                item["text"] = block.thinking
            elif block.type == "tool_use":
                item["input"] = block.input
                item.pop("inputText", None)
            self._put_item(item)
        return message

    def _append_text(self, item_id: str, field: str, text: str) -> None:
        if not text:
            return
        with self._lock:
            for item in self.items:
                if item["id"] == item_id:
                    item[field] = (item.get(field) or "") + text
                    break
        self._emit({"op": "delta", "id": item_id, "field": field, "text": text})

    def _add_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.usage["input"] += int(getattr(usage, "input_tokens", 0) or 0)
        self.usage["output"] += int(getattr(usage, "output_tokens", 0) or 0)
        self.usage["cacheRead"] += int(
            getattr(usage, "cache_read_input_tokens", 0) or 0
        )
        self.usage["cacheWrite"] += int(
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        )

    def _report_fallback(self, response: Any) -> None:
        iterations = getattr(getattr(response, "usage", None), "iterations", None) or []
        if any(getattr(it, "type", None) == "fallback_message" for it in iterations):
            self._notice(
                f"This reply came from {response.model} after {self.model} declined it.",
                "info",
            )

    # -- tools ------------------------------------------------------------------------

    def _run_tool(self, block: Any, robot: Robot) -> dict[str, Any]:
        name = block.name
        raw = block.input
        item = self._item(block.id) or {"id": block.id, "kind": "tool", "name": name}
        item["input"] = raw
        started = time.monotonic()
        if name == "memory":
            item["status"] = "running"
            self._put_item(item)
            try:
                text = run_memory(raw if isinstance(raw, dict) else {})
                output = ToolOutput.text(text)
            except (MemoryError_, OSError) as exc:
                output = ToolOutput.error(str(exc))
        else:
            tool = self.registry.get(name)
            if (
                tool is not None
                and self._needs_approval(tool)
                and self.approvals == "ask"
                and name not in self.allowed_tools
            ):
                verdict = self._ask(item, name)
                if verdict is not None:
                    return self._finish_tool(item, verdict, started, block.id)
            item["status"] = "running"
            self._put_item(item)
            ctx = ToolContext(
                robot=robot,
                mode=self.mode,
                cancel=self.cancel,
                session_id=self.id,
                registry=self.registry,
                progress=lambda line, _id=block.id: self._append_text(
                    _id, "progress", line + "\n"
                ),
                services={**self._services, "frames": self._frames, "session": self},
            )
            output = self.registry.run(name, raw, ctx)
            if tool is not None and tool.external and tool.group in OUTSIDE_GROUPS:
                self.outside_input = True
            events = getattr(robot, "drain_events", None)
            if callable(events):
                notes = events()
                if notes:
                    output.add_text("Sim events: " + " ".join(notes))
        return self._finish_tool(item, output, started, block.id)

    def _needs_approval(self, tool: Any) -> bool:
        if tool.needs_approval(self.mode):
            return True
        return self.outside_input and tool.effect == "code" and not tool.always_allowed

    def _ask(self, item: dict[str, Any], name: str) -> ToolOutput | None:
        """Wait for the operator. Returns an output when the call must not run."""
        self._approval = {"id": item["id"], "name": name, "approved": None, "note": ""}
        self._approval_event.clear()
        item["status"] = "approval"
        self._put_item(item)
        self._set_status("waiting")
        while not self._approval_event.wait(0.5):
            pass
        approval, self._approval = self._approval, None
        if self.cancel.is_set():
            self._set_status("stopping")
            return ToolOutput.error("Not run: the operator pressed Stop.")
        self._set_status("running")
        assert approval is not None
        if not approval.get("approved"):
            note = approval.get("note")
            text = "The operator declined this action."
            if note:
                text += f" They said: {note}"
            out = ToolOutput.error(text)
            out.data = {"declined": True, "note": note}
            return out
        return None

    def _finish_tool(
        self, item: dict[str, Any], output: ToolOutput, started: float, tool_id: str
    ) -> dict[str, Any]:
        images = []
        for block in output.content:
            if block.get("type") == "image":
                images.append(self._save_image(block))
        declined = isinstance(output.data, dict) and output.data.get("declined")
        item.update(
            status="declined" if declined else ("error" if output.is_error else "done"),
            output=output.summary(),
            images=images,
            data=_jsonable(output.data),
            duration=round(time.monotonic() - started, 2),
        )
        item.pop("inputText", None)
        self._put_item(item)
        result: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "content": output.content,
        }
        if output.is_error:
            result["is_error"] = True
        return result

    def _save_image(self, block: dict[str, Any]) -> str:
        import base64

        self._img_count += 1
        name = f"{self.id}-{self._img_count}"
        data = base64.standard_b64decode(block["source"]["data"])
        directory = store.ensure_dir("images")
        from ..utils.state_files import secure_atomic_write_bytes

        secure_atomic_write_bytes(directory / f"{name}.jpg", data, mode=0o600)
        return name

    # -- persistence ------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 1,
            "id": self.id,
            "title": self.title,
            "mode": self.mode,
            "model": self.model,
            "effort": self.effort,
            "created": self.created,
            "updated": self.updated,
            "usage": self.usage,
            "notedMode": self._noted_mode,
            "outsideInput": self.outside_input,
            "imgCount": self._img_count,
            "messages": self.messages,
            "items": self.items,
        }

    def save(self) -> None:
        if self.deleted:
            return
        try:
            with self._lock:
                data = self.to_json()
            store.write_json(KIND, self.id, data)
        except (store.StoreError, OSError, TypeError, ValueError):
            _logger.exception("agent: could not save session %s", self.id)

    def load_from(self, data: dict[str, Any]) -> None:
        self.title = str(data.get("title") or self.title)
        self.mode = data.get("mode") if data.get("mode") in ("sim", "robot") else "sim"
        self.model = data.get("model") if data.get("model") in MODELS else DEFAULT_MODEL
        self.effort = data.get("effort") if data.get("effort") in EFFORTS else "high"
        self.created = float(data.get("created") or time.time())
        self.updated = float(data.get("updated") or self.created)
        self.usage.update(data.get("usage") or {})
        self._noted_mode = data.get("notedMode")
        self.outside_input = bool(data.get("outsideInput"))
        self._img_count = int(data.get("imgCount") or 0)
        self.messages = list(data.get("messages") or [])
        self.items = list(data.get("items") or [])
        for item in self.items:
            # A turn cut short by a server restart.
            if item.get("kind") == "tool" and item.get("status") in (
                "pending",
                "running",
                "approval",
            ):
                item["status"] = "skipped"


def _copy_event(event: dict[str, Any]) -> dict[str, Any]:
    out = dict(event)
    for key in ("item", "state"):
        if isinstance(out.get(key), dict):
            out[key] = dict(out[key])
    return out


def _history_content(blocks: list[Any]) -> list[dict[str, Any]]:
    """The assistant turn as it goes back to the API.

    After a fallback partway through a reply, the thinking and tool calls
    before the last ``fallback`` block are left out (the fallback block stays
    where it was), as the API requires.
    """
    dumped = [_dump(b) for b in blocks]
    last_fallback = max(
        (i for i, b in enumerate(dumped) if b.get("type") == "fallback"), default=-1
    )
    out = []
    for i, block in enumerate(dumped):
        if i < last_fallback and block.get("type") in (
            "thinking",
            "redacted_thinking",
            "tool_use",
        ):
            continue
        out.append(block)
    return out


def _dump(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    return block.model_dump(mode="json", exclude_none=True, by_alias=True)


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, default=str))


def _api_error_text(exc: BaseException) -> str:
    try:
        import anthropic
    except ImportError:  # pragma: no cover - a core dependency
        return str(exc)
    if isinstance(exc, anthropic.AuthenticationError):
        return "The Claude API did not accept the key. Add a valid API key in the agent's settings."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "This API key can't use the chosen model. Pick another model in the agent's settings."
    if isinstance(exc, anthropic.RateLimitError):
        return "The Claude API is rate limiting this key. Wait a minute, then send your message again."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check the robot's internet connection, then try again."
    if isinstance(exc, anthropic.APIStatusError):
        message = getattr(exc, "message", "") or str(exc)
        return f"The Claude API returned an error ({exc.status_code}): {message}"
    if isinstance(exc, TypeError) and "api_key" in str(exc).lower():
        return "No Claude API key is set. Add one in the agent's settings."
    text = str(exc)
    if "api_key" in text or "authentication" in text.lower():
        return "No Claude API key is set. Add one in the agent's settings."
    return f"The agent stopped on an error: {type(exc).__name__}: {text}"
