"""The agent's conversations, saved on the robot for either provider.

The attempt log (:mod:`.memory`) keeps one short line per tool call. This
keeps the whole conversation, so an engineer can see afterwards what the
agent saw, said and did: the operator's messages, the model's text and
reasoning summaries, every tool call with its full arguments and result, the
images the tools returned, how each reply ended, and the token usage. It is
written by our own code from the messages both clients hand the chat
(:class:`~.chat.AgentChat`), so a run on an OpenAI model leaves the same
record as one on Claude.

**Layout.** Under ``~/.almond/agent/transcripts/`` (the chat's work folder),
one folder per conversation, named ``<UTC start>-<short id>``::

    20261215T101500Z-3fa9c1/
        transcript.jsonl    one event per line, in the order they happened
        images/             each image once, named by its SHA-256

A conversation starts with the operator's first message after the service
starts or after **New chat**. Folders are ``0700`` and files ``0600``.

**Events.** Every line has ``at`` (UTC, ISO 8601), ``turn`` (the reply's
name in ``attempts.jsonl``, or null outside a reply) and ``type``:

``user``
    The operator's message: ``text``.
``session``
    A client for the conversation (the first one, and one for each change of
    model or effort): ``provider``, ``model``, ``effort``, ``version``,
    ``commit``, ``robot_model``, ``system_prompt_sha256`` and, the first time
    a prompt is used in the conversation, ``system_prompt``.
``assistant``
    The model's words to the operator: ``text``.
``reasoning``
    A reasoning summary the provider returned: ``text``. Never made up here:
    a model that returns none leaves none.
``tool_call``
    ``id``, ``name`` and the full ``args``.
``tool_result``
    ``id``, ``name``, the full ``text``, ``images`` (``file`` relative to the
    conversation folder, ``mime``, ``bytes``, ``sha256``), ``failed`` and
    ``duration_ms``.
``usage``
    One model request's token counts, as the provider reports them: ``model``
    and ``usage``.
``error`` / ``note``
    A line the chat showed the operator (``text``), or a provider's error
    ``code``.
``end``
    How the reply ended: ``status`` (``done``, ``stopped``, ``cancelled`` or
    ``error``), ``duration_ms`` and, when the provider reports them,
    ``api_ms``, ``requests``, ``usage`` and ``cost_usd``.

**Images.** A tool result's images are taken where the tool returns them
(:meth:`TranscriptRecorder.wrap` around each tool's handler), which is what
either client then shows the model. The Claude client may hand back a tool
result without its images, so the result message alone isn't enough.

**Never in the way.** The chat's calls only put a record on a queue. One
writer thread decodes the images, writes and flushes each line, and prunes
old conversations (:data:`MAX_CONVERSATIONS`, :data:`MAX_TOTAL_BYTES`). Every
failure is logged and dropped: a full disk costs the transcript, never the
reply.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

# The most conversations kept, and the most they may take together: the oldest
# go first.
MAX_CONVERSATIONS = 200
MAX_TOTAL_BYTES = 2 * 1024**3
# Records waiting for the writer before new ones are dropped (a stalled disk
# must not fill the memory).
QUEUE_LIMIT = 4000
DIR_MODE = 0o700
FILE_MODE = 0o600
TRANSCRIPT = "transcript.jsonl"
IMAGES = "images"
# Seconds between two logged failures.
FAILURE_LOG_S = 60.0
# The operator's first message in a listing, at most this long.
TASK_CHARS = 300

ID_PATTERN = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{6}")
IMAGE_PATTERN = re.compile(r"[0-9a-f]{24}\.(?:jpg|png|gif|webp|img)")
MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".img": "application/octet-stream",
}


# -- reading ---------------------------------------------------------------------------


def stamp(at: float) -> str:
    """``at`` (epoch seconds) as UTC ISO 8601 with milliseconds."""
    moment = datetime.fromtimestamp(at, UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def read_events(folder: Path) -> list[dict[str, Any]]:
    """A conversation's events, oldest first (broken lines left out)."""
    try:
        text = (Path(folder) / TRANSCRIPT).read_text(errors="replace")
    except OSError:
        return []
    events = []
    for raw in text.splitlines():
        with contextlib.suppress(ValueError):
            event = json.loads(raw)
            if isinstance(event, dict):
                events.append(event)
    return events


def conversation_folder(root: Path, conversation: str) -> Path | None:
    """The folder of conversation ``conversation`` under ``root``, or None
    when the name isn't a conversation's or there is none."""
    if not isinstance(conversation, str) or not ID_PATTERN.fullmatch(conversation):
        return None
    folder = Path(root) / conversation
    if folder.is_symlink() or not folder.is_dir():
        return None
    return folder


def image_path(root: Path, conversation: str, name: str) -> Path | None:
    """The saved image ``name`` of ``conversation``, or None. Only a file
    that is really inside the conversation's ``images`` folder is given."""
    folder = conversation_folder(root, conversation)
    if folder is None or not isinstance(name, str):
        return None
    if not IMAGE_PATTERN.fullmatch(name):
        return None
    images = (folder / IMAGES).resolve()
    target = (images / name).resolve()
    if target.parent != images or not target.is_file():
        return None
    return target


def _folders(root: Path) -> list[Path]:
    """The conversation folders under ``root``, oldest first."""
    try:
        entries = list(Path(root).iterdir())
    except OSError:
        return []
    return sorted(
        (
            p
            for p in entries
            if ID_PATTERN.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
        ),
        key=lambda p: p.name,
    )


def _size(folder: Path) -> int:
    total = 0
    for base, _dirs, files in os.walk(folder):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(base, name)).st_size
    return total


def summary(folder: Path) -> dict[str, Any]:
    """One conversation for a listing: when it started, the model, the
    operator's first message, how much happened and its size on disk."""
    events = read_events(folder)
    session = next((e for e in events if e.get("type") == "session"), {})
    first = next((e for e in events if e.get("type") == "user"), {})
    kinds = [e.get("type") for e in events]
    try:
        images = sum(1 for p in (folder / IMAGES).iterdir() if p.is_file())
    except OSError:
        images = 0
    return {
        "id": folder.name,
        "started": events[0].get("at") if events else None,
        "ended": events[-1].get("at") if events else None,
        "provider": session.get("provider"),
        "model": session.get("model"),
        "effort": session.get("effort"),
        "task": " ".join(str(first.get("text") or "").split())[:TASK_CHARS],
        "counts": {
            "events": len(events),
            "messages": kinds.count("user"),
            "toolCalls": kinds.count("tool_call"),
            "failed": sum(
                1 for e in events if e.get("type") == "tool_result" and e.get("failed")
            ),
            "images": images,
        },
        "bytes": _size(folder),
    }


def list_transcripts(root: Path) -> list[dict[str, Any]]:
    """Every saved conversation, newest first."""
    return [summary(folder) for folder in reversed(_folders(root))]


def prune(
    root: Path,
    *,
    keep: str | None = None,
    max_conversations: int = MAX_CONVERSATIONS,
    max_bytes: int = MAX_TOTAL_BYTES,
) -> list[str]:
    """Delete the oldest conversations until at most ``max_conversations``
    are left and they take at most ``max_bytes``. ``keep`` (the conversation
    being written) is never deleted. The names it deleted."""
    folders = _folders(root)
    sizes = {folder: _size(folder) for folder in folders}
    count, total = len(folders), sum(sizes.values())
    gone = []
    for folder in folders:
        if count <= max_conversations and total <= max_bytes:
            break
        if folder.name == keep:
            continue
        shutil.rmtree(folder, ignore_errors=True)
        count -= 1
        total -= sizes[folder]
        gone.append(folder.name)
    return gone


# -- writing ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value)


def _extension(data: bytes, mime: str) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    for extension, media in MEDIA_TYPES.items():
        if media == mime and extension != ".img":
            return extension
    return ".img"


def _content_parts(content: Any) -> tuple[str, list[tuple[str, str]]]:
    """A tool result's text, and its images as ``(mime, base64)``. Reads the
    tools' own blocks (``data``, ``mimeType``) and the API's (``source``)."""
    if isinstance(content, str):
        return content, []
    texts: list[str] = []
    images: list[tuple[str, str]] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        elif block.get("type") == "image":
            source = block.get("source")
            if isinstance(source, dict) and source.get("data"):
                images.append(
                    (str(source.get("media_type") or "image/jpeg"), source["data"])
                )
            elif block.get("data"):
                images.append(
                    (str(block.get("mimeType") or "image/jpeg"), block["data"])
                )
    return "\n".join(t for t in texts if t).strip(), images


def _sum_usage(usages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The requests' token counts added up (their numbers only)."""
    total: dict[str, Any] = {}
    for usage in usages:
        for key, value in usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[key] = total.get(key, 0) + value
    return total or None


class TranscriptRecorder:
    """Writes the chat's conversations under ``root`` (module docs).

    The chat calls :meth:`user`, :meth:`session`, :meth:`message`,
    :meth:`note`, :meth:`cancelled` and :meth:`end` where it handles each,
    and passes its tools through :meth:`wrap`. None of them blocks or
    raises.

    Args:
        root: The folder that holds one folder per conversation.
        about: The software and the robot for a ``session`` event
            (``version``, ``commit``, ``robot_model``). Called on the writer
            thread; the server sets it.
        max_conversations: The most conversations kept.
        max_bytes: The most the conversations may take together.
        clock: The time (tests pass a fake).
    """

    def __init__(
        self,
        root: Path,
        *,
        about: Callable[[], dict[str, Any]] | None = None,
        max_conversations: int = MAX_CONVERSATIONS,
        max_bytes: int = MAX_TOTAL_BYTES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        self.about = about
        self.max_conversations = max_conversations
        self.max_bytes = max_bytes
        self._clock = clock
        self._queue: queue.Queue[tuple[str, float, str | None, dict[str, Any]]] = (
            queue.Queue(maxsize=QUEUE_LIMIT)
        )
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # The reply in progress, for the records the chat's side makes.
        self._turn: str | None = None
        self.dropped = 0
        """Records lost to a full queue or a failed write."""
        self._failure_logged = -FAILURE_LOG_S
        # Everything below belongs to the writer thread.
        self.conversation: str | None = None
        """The conversation being written (set by the writer thread)."""
        self._folder: Path | None = None
        self._file: Any = None
        self._prompts: set[str] = set()
        self._sessions = 0
        self._reset_turn()

    # -- the chat's side (never blocks, never raises) --------------------------------

    def new_conversation(self) -> None:
        """The next message starts a new conversation (**New chat**)."""
        self._turn = None
        self._put("new")

    def user(self, turn: str, text: str) -> None:
        """The operator's message that starts reply ``turn``."""
        self._turn = turn
        self._put("user", text=text, started=time.monotonic())

    def session(
        self, *, provider: str, model: str, effort: str, system_prompt: str
    ) -> None:
        """A client was made for the conversation."""
        self._put(
            "session",
            provider=provider,
            model=model,
            effort=effort,
            system_prompt=system_prompt,
        )

    def message(self, message: Any) -> None:
        """A message from the client: the model's text, reasoning and tool
        calls, tool results, or the reply's result."""
        self._put("message", message=message, mono=time.monotonic())

    def note(self, kind: str, text: Any) -> None:
        """An ``error`` or ``note`` line the chat showed the operator, or the
        ``memory`` brief it sends the model with the operator's message."""
        self._put("note", kind=kind, text=text)

    def cancelled(self) -> None:
        """The reply's task was cancelled."""
        self._put("cancelled")

    def end(self, *, stopped: bool) -> None:
        """The reply ended (``stopped``: by the operator's Stop)."""
        self._put("end", stopped=bool(stopped), ended=time.monotonic())
        self._turn = None

    def wrap(self, tools: list[Any]) -> list[Any]:
        """``tools`` with each handler's result (its text, images and how
        long it took) recorded as the model's tool result."""
        try:
            return [self._wrapped(tool) for tool in tools]
        except Exception:  # noqa: BLE001 - the tools matter more than the record
            self._failed("wrapping the tools")
            return tools

    def _wrapped(self, tool: Any) -> Any:
        handler = tool.handler
        name = tool.name

        async def recorded(args: Any) -> Any:
            started = time.monotonic()
            out = await handler(args)
            self._put(
                "ran",
                name=name,
                args=args,
                out=out,
                duration_ms=round((time.monotonic() - started) * 1000),
            )
            return out

        return dataclasses.replace(tool, handler=recorded)

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until everything recorded so far is on disk. False when it
        took longer than ``timeout``."""
        done = threading.Event()
        if not self._put("flush", done=done):
            return False
        return done.wait(timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Write what is left and stop the writer thread. A later record
        starts it again."""
        with self._lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return
        self._put("stop")
        thread.join(timeout)

    def _put(self, record: str, /, **data: Any) -> bool:
        try:
            self._queue.put_nowait((record, self._clock(), self._turn, data))
            self._start()
        except queue.Full:
            self.dropped += 1
            self._failed("the queue is full", exc_info=False)
            return False
        except Exception:  # noqa: BLE001 - the transcript never stops the agent
            self.dropped += 1
            self._failed("recording an event")
            return False
        return True

    def _start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._work, name="agent-transcript", daemon=True
            )
            self._thread.start()

    def _failed(self, what: str, *, exc_info: bool = True) -> None:
        """Log a failure, at most once in :data:`FAILURE_LOG_S`."""
        with contextlib.suppress(Exception):
            now = time.monotonic()
            if now - self._failure_logged < FAILURE_LOG_S:
                return
            self._failure_logged = now
            _logger.warning(
                "agent: the transcript failed (%s); %d records lost so far",
                what,
                self.dropped,
                exc_info=exc_info,
            )

    # -- the writer thread ------------------------------------------------------------

    def _work(self) -> None:
        while True:
            kind, at, turn, data = self._queue.get()
            if kind == "stop":
                self._close_file()
                return
            try:
                self._handle(kind, at, turn, data)
            except Exception:  # noqa: BLE001 - the transcript never stops the agent
                self.dropped += 1
                self._failed(f"writing a {kind} record")
                # A new file handle next time: the folder may be gone.
                self._close_file()
            finally:
                if kind == "flush":
                    data["done"].set()

    def _handle(
        self, kind: str, at: float, turn: str | None, data: dict[str, Any]
    ) -> None:
        if kind == "flush":
            return
        if kind == "new":
            self._close_file()
            self.conversation = self._folder = None
            self._prompts = set()
            self._sessions = 0
            self._reset_turn()
            return
        if kind == "user":
            self._reset_turn()
            self._started = data["started"]
            if self._folder is None:
                self._open(at)
            self._write(at, turn, "user", text=str(data["text"]))
            return
        if self._folder is None:
            # Nothing is said outside a conversation worth a folder.
            return
        if kind == "session":
            self._session(at, turn, data)
        elif kind == "message":
            self._message(at, turn, data["message"], data["mono"])
        elif kind == "note":
            # ``memory``: the notes, poses and items the chat appends to the
            # operator's message for the model.
            shown = data["kind"] if data["kind"] in ("error", "memory") else "note"
            if shown == "error" and turn is not None:
                self._errors += 1
            self._write(at, turn, shown, text=str(data["text"] or ""))
        elif kind == "cancelled":
            self._cancelled = True
        elif kind == "ran":
            if turn is not None:
                self._ran_tool(at, turn, data)
        elif kind == "end":
            self._end(at, turn, data)

    def _reset_turn(self) -> None:
        # Calls the model made that have no result yet, by id.
        self._calls: dict[str, dict[str, Any]] = {}
        self._answered: set[str] = set()
        # Results of tools that ran before their call's message arrived.
        self._ran: list[dict[str, Any]] = []
        self._usage_ids: set[str] = set()
        self._usages: list[dict[str, Any]] = []
        self._result: dict[str, Any] = {}
        self._errors = 0
        self._cancelled = False
        self._started: float | None = None

    def _open(self, at: float) -> None:
        name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(at))
        self.conversation = f"{name}-{uuid.uuid4().hex[:6]}"
        self._folder = self.root / self.conversation
        self._make_folders()
        self._prune()

    def _make_folders(self) -> None:
        assert self._folder is not None
        for folder in (self.root, self._folder, self._folder / IMAGES):
            folder.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)
            with contextlib.suppress(OSError):
                folder.chmod(DIR_MODE)

    def _close_file(self) -> None:
        handle, self._file = self._file, None
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()

    def _write(self, at: float, turn: str | None, kind: str, **fields: Any) -> None:
        """Add one event to the conversation's file and flush it."""
        assert self._folder is not None
        if self._file is None:
            self._make_folders()
            fd = os.open(
                self._folder / TRANSCRIPT,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                FILE_MODE,
            )
            self._file = os.fdopen(fd, "a", encoding="utf-8")
        event = {"at": stamp(at), "turn": turn, "type": kind, **fields}
        line = json.dumps(event, ensure_ascii=False, default=_jsonable)
        self._file.write(line + "\n")
        self._file.flush()

    def _prune(self) -> None:
        try:
            gone = prune(
                self.root,
                keep=self.conversation,
                max_conversations=self.max_conversations,
                max_bytes=self.max_bytes,
            )
        except Exception:  # noqa: BLE001 - old folders can wait
            self._failed("deleting old conversations")
            return
        if gone:
            _logger.info("agent: deleted %d old conversations", len(gone))

    def _save_image(self, mime: str, data: str) -> dict[str, Any]:
        """Save one image (base64) once, named by its hash; its reference."""
        assert self._folder is not None
        raw = base64.b64decode(data)
        digest = hashlib.sha256(raw).hexdigest()
        name = digest[:24] + _extension(raw, mime)
        path = self._folder / IMAGES / name
        if not path.exists():
            self._make_folders()
            tmp = path.with_name(f".{name}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.replace(tmp, path)
        return {
            "file": f"{IMAGES}/{name}",
            "mime": MEDIA_TYPES.get(path.suffix, mime),
            "bytes": len(raw),
            "sha256": digest,
        }

    def _save_images(self, images: list[tuple[str, str]]) -> list[dict[str, Any]]:
        saved = []
        for mime, data in images:
            try:
                saved.append(self._save_image(mime, data))
            except Exception:  # noqa: BLE001 - the text is still worth keeping
                self.dropped += 1
                self._failed("saving an image")
                saved.append({"file": None, "mime": mime, "error": "not saved"})
        return saved

    # -- the events --------------------------------------------------------------------

    def _session(self, at: float, turn: str | None, data: dict[str, Any]) -> None:
        about: dict[str, Any] = {}
        if self.about is not None:
            try:
                about = dict(self.about() or {})
            except Exception:  # noqa: BLE001 - the rest is still worth keeping
                self._failed("reading the software version")
        prompt = str(data["system_prompt"] or "")
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        event: dict[str, Any] = {
            "conversation": self.conversation,
            "provider": data["provider"],
            "model": data["model"],
            "effort": data["effort"],
            "version": about.get("version"),
            "commit": about.get("commit"),
            "robot_model": about.get("robot_model"),
            "resumed": self._sessions > 0,
            "system_prompt_sha256": digest,
        }
        if digest not in self._prompts:
            event["system_prompt"] = prompt
        self._write(at, turn, "session", **event)
        self._prompts.add(digest)
        self._sessions += 1

    def _message(self, at: float, turn: str | None, message: Any, mono: float) -> None:
        from claude_agent_sdk import (  # noqa: PLC0415
            AssistantMessage,
            ResultMessage,
            TextBlock,
            ThinkingBlock,
            ToolResultBlock,
            ToolUseBlock,
            UserMessage,
        )

        if isinstance(message, AssistantMessage):
            if message.error:
                self._write(at, turn, "error", code=str(message.error))
            for block in message.content or []:
                if isinstance(block, TextBlock):
                    if block.text.strip():
                        self._write(at, turn, "assistant", text=block.text)
                elif isinstance(block, ThinkingBlock):
                    if (block.thinking or "").strip():
                        self._write(at, turn, "reasoning", text=block.thinking)
                elif isinstance(block, ToolUseBlock):
                    self._tool_call(at, turn, block, mono)
            usage = getattr(message, "usage", None)
            request = getattr(message, "message_id", None)
            if isinstance(usage, dict) and usage and request not in self._usage_ids:
                # Claude sends one message per block of a request, each with
                # the request's usage: count it once.
                if request:
                    self._usage_ids.add(request)
                self._usages.append(usage)
                self._write(at, turn, "usage", model=message.model, usage=usage)
        elif isinstance(message, UserMessage):
            if isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        self._tool_result(at, turn, block, mono)
        elif isinstance(message, ResultMessage):
            self._result = {
                "result": message.subtype,
                "stop_reason": getattr(message, "stop_reason", None),
                "api_ms": message.duration_api_ms,
                "requests": message.num_turns,
                "usage": getattr(message, "usage", None),
                "cost_usd": getattr(message, "total_cost_usd", None),
            }

    def _tool_call(self, at: float, turn: str | None, block: Any, mono: float) -> None:
        name = str(block.name).rsplit("__", 1)[-1]
        args = block.input or {}
        self._write(at, turn, "tool_call", id=block.id, name=name, args=args)
        self._calls[block.id] = {"name": name, "args": args, "mono": mono}
        # The tool may have finished before this message arrived.
        waiting = [ran for ran in self._ran if ran["name"] == name]
        same = [ran for ran in waiting if ran["args"] == args]
        if waiting:
            ran = (same or waiting)[0]
            self._ran.remove(ran)
            self._answer(ran["at"], turn, block.id, ran)

    def _ran_tool(self, at: float, turn: str, data: dict[str, Any]) -> None:
        """A tool's handler returned: its result goes to the call it
        answers, or waits for that call's message."""
        out = data["out"] if isinstance(data["out"], dict) else {}
        text, images = _content_parts(out.get("content"))
        ran = {
            "at": at,
            "name": data["name"],
            "args": data["args"] or {},
            "text": text,
            "images": self._save_images(images),
            "failed": bool(out.get("is_error")),
            "duration_ms": data["duration_ms"],
        }
        open_calls = [
            (call_id, call)
            for call_id, call in self._calls.items()
            if call["name"] == ran["name"]
        ]
        same = [c for c in open_calls if c[1]["args"] == ran["args"]]
        if same or open_calls:
            self._answer(at, turn, (same or open_calls)[0][0], ran)
        else:
            self._ran.append(ran)

    def _answer(
        self, at: float, turn: str | None, call_id: str | None, ran: dict[str, Any]
    ) -> None:
        if call_id is not None:
            self._calls.pop(call_id, None)
            self._answered.add(call_id)
        self._write(
            at,
            turn,
            "tool_result",
            id=call_id,
            name=ran["name"],
            text=ran["text"],
            images=ran["images"],
            failed=ran["failed"],
            duration_ms=ran["duration_ms"],
        )

    def _tool_result(
        self, at: float, turn: str | None, block: Any, mono: float
    ) -> None:
        """A tool result in the client's message. The handler's own record
        (:meth:`_ran_tool`) comes first; this is for a result no handler
        made (an unknown tool, a call the operator stopped)."""
        call_id = block.tool_use_id
        if call_id in self._answered:
            return
        call = self._calls.get(call_id)
        text, images = _content_parts(block.content)
        ran = {
            "name": call["name"] if call else None,
            "text": text,
            "images": self._save_images(images),
            "failed": bool(block.is_error),
            # No handler timed it: the time from the call to its result.
            "duration_ms": round((mono - call["mono"]) * 1000) if call else None,
        }
        self._answer(at, turn, call_id, ran)

    def _end(self, at: float, turn: str | None, data: dict[str, Any]) -> None:
        # A tool that finished but whose call never arrived (the reply was
        # stopped first) is still worth its line.
        for ran in self._ran:
            self._answer(ran["at"], turn, None, ran)
        if data["stopped"]:
            status = "stopped"
        elif self._cancelled:
            status = "cancelled"
        elif self._errors or self._result.get("result") not in (None, "success"):
            status = "error"
        else:
            status = "done"
        event: dict[str, Any] = {"status": status}
        if self._started is not None:
            event["duration_ms"] = round((data["ended"] - self._started) * 1000)
        event.update({k: v for k, v in self._result.items() if v is not None})
        if event.get("usage") is None:
            # No result (a stopped reply): what its requests reported.
            usage = _sum_usage(self._usages)
            if usage is not None:
                event["usage"] = usage
        self._write(at, turn, "end", **event)
        if self._file is not None:
            with contextlib.suppress(OSError):
                os.fsync(self._file.fileno())
        self._reset_turn()
        self._prune()
