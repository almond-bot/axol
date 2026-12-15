"""A saved agent conversation as a timeline an engineer can read.

The Teleop page's agent saves every conversation under
``~/.almond/agent/transcripts/`` (:mod:`almond_axol.agent.transcript`): one
folder with ``transcript.jsonl`` and the images the tools returned. This
prints one line per event: the time (UTC), who spoke, the text, each tool
call with its arguments, each result with how long it took and the image
files it came with, and how each reply ended with its token usage.

Long text is cut to one line; ``--full`` prints all of it. ``--turn`` keeps
one reply (the ``turn`` of ``attempts.jsonl``). With no folder it lists the
saved conversations.

Usage:
    uv run python scripts/explain_agent_run.py [FOLDER] [--full] [--turn TURN] [--root DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from almond_axol.agent.transcript import (
    TRANSCRIPT,
    list_transcripts,
    read_events,
)
from almond_axol.utils.paths import almond_path

# Characters of a text kept on its line without --full.
LINE_CHARS = 160
WHO = {
    "user": "operator",
    "assistant": "agent",
    "reasoning": "reasoning",
    "tool_call": "call",
    "tool_result": "result",
    "session": "session",
    "usage": "usage",
    "error": "error",
    "note": "note",
    "memory": "memory",
    "end": "end",
}


def _clock(at: Any) -> str:
    """``2026-12-15T10:15:00.123Z`` as ``10:15:00``."""
    text = str(at or "")
    return text[11:19] if len(text) >= 19 else "--:--:--"


def _cut(text: Any, full: bool) -> str:
    text = str(text or "")
    if full:
        return text
    line = " ".join(text.split())
    return line if len(line) <= LINE_CHARS else line[: LINE_CHARS - 3] + "..."


def _args(args: Any, full: bool) -> str:
    if not isinstance(args, dict) or not args:
        return ""
    parts = []
    for key, value in args.items():
        shown = value if isinstance(value, str) else json.dumps(value)
        parts.append(f"{key}={shown}")
    return _cut(" ".join(parts), full)


def _seconds(ms: Any) -> str:
    return f"{ms / 1000:.1f} s" if isinstance(ms, (int, float)) else "? s"


def _tokens(usage: Any) -> str:
    if not isinstance(usage, dict):
        return ""
    parts = []
    for key, label in (
        ("input_tokens", "in"),
        ("cached_input_tokens", "cached"),
        ("cache_read_input_tokens", "cached"),
        ("output_tokens", "out"),
        ("reasoning_tokens", "reasoning"),
    ):
        if isinstance(usage.get(key), (int, float)):
            parts.append(f"{usage[key]} {label}")
    return ", ".join(parts)


def describe(event: dict[str, Any], full: bool = False) -> str:
    """One event's text for the timeline (without the time and who)."""
    kind = event.get("type")
    if kind == "session":
        commit = str(event.get("commit") or "")[:8]
        software = f"axol {event.get('version') or '?'}"
        if commit:
            software += f" ({commit})"
        prompt = str(event.get("system_prompt_sha256") or "")[:12]
        return (
            f"{event.get('provider')} {event.get('model')}, effort "
            f"{event.get('effort')}, {software}, robot "
            f"{event.get('robot_model') or '?'}, prompt {prompt}"
            + (" (same conversation)" if event.get("resumed") else "")
        )
    if kind == "tool_call":
        return f"{event.get('name')} {_args(event.get('args'), full)}".rstrip()
    if kind == "tool_result":
        state = "FAILED" if event.get("failed") else "ok"
        head = f"{event.get('name') or '?'} {state} in {_seconds(event.get('duration_ms'))}"
        files = [
            str(image.get("file"))
            for image in event.get("images") or []
            if isinstance(image, dict) and image.get("file")
        ]
        text = _cut(event.get("text"), full)
        return (
            head
            + (f": {text}" if text else "")
            + (f" [{', '.join(files)}]" if files else "")
        )
    if kind == "usage":
        return f"{event.get('model') or ''} {_tokens(event.get('usage'))}".strip()
    if kind == "end":
        parts = [f"{event.get('status')} after {_seconds(event.get('duration_ms'))}"]
        if event.get("requests") is not None:
            parts.append(f"{event['requests']} requests")
        tokens = _tokens(event.get("usage"))
        if tokens:
            parts.append(f"tokens: {tokens}")
        if event.get("cost_usd") is not None:
            parts.append(f"${event['cost_usd']:.4f}")
        return ", ".join(parts)
    if kind == "error" and event.get("code"):
        return f"provider error: {event['code']}"
    return _cut(event.get("text"), full)


def timeline(
    events: list[dict[str, Any]], *, full: bool = False, turn: str | None = None
) -> list[str]:
    """The events as lines: time, who, what."""
    lines = []
    for event in events:
        if turn is not None and event.get("turn") != turn:
            continue
        who = WHO.get(str(event.get("type")), str(event.get("type")))
        lines.append(f"{_clock(event.get('at'))}  {who:<9}  {describe(event, full)}")
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument(
        "folder",
        nargs="?",
        help="a conversation's folder, its transcript.jsonl, or its name under --root",
    )
    p.add_argument("--root", default=str(almond_path("agent", "transcripts")))
    p.add_argument("--full", action="store_true", help="print every text in full")
    p.add_argument("--turn", help="only this reply (the turn of attempts.jsonl)")
    args = p.parse_args(argv)

    root = Path(args.root)
    if args.folder is None:
        found = list_transcripts(root)
        if not found:
            raise SystemExit(f"no conversations in {root}")
        for one in found:
            counts = one["counts"]
            print(
                f"{one['id']}  {one.get('model') or '?':<18} "
                f"{counts['toolCalls']:>4} calls {counts['images']:>4} images "
                f"{one['bytes'] / 1e6:>7.1f} MB  {one['task']}"
            )
        return

    folder = Path(args.folder)
    if folder.name == TRANSCRIPT:
        folder = folder.parent
    if not folder.is_dir() and (root / args.folder).is_dir():
        folder = root / args.folder
    events = read_events(folder)
    if not events:
        raise SystemExit(f"no transcript in {folder}")
    calls = sum(1 for e in events if e.get("type") == "tool_call")
    failed = sum(
        1 for e in events if e.get("type") == "tool_result" and e.get("failed")
    )
    turns = sum(1 for e in events if e.get("type") == "user")
    print(f"{folder.name}: {turns} messages, {calls} tool calls ({failed} failed)")
    print(f"images are in {folder / 'images'}\n")
    for line in timeline(events, full=args.full, turn=args.turn):
        print(line)


if __name__ == "__main__":
    main()
