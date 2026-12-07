"""Backend for Claude's memory tool (``memory_20250818``).

The agent keeps notes across chats in ``~/.almond/agent/memory``: where things
are on this site, what worked, the operator's preferences. The model sees the
directory as ``/memories``. Paths are confined to it.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .store import ensure_dir

ROOT_NAME = "/memories"
MAX_FILE_CHARS = 100_000


class MemoryError_(ValueError):
    pass


def memory_root() -> Path:
    return ensure_dir("memory")


def _resolve(path: str) -> Path:
    if not isinstance(path, str) or not (
        path == ROOT_NAME or path.startswith(ROOT_NAME + "/")
    ):
        raise MemoryError_(f"Paths start with {ROOT_NAME}.")
    root = memory_root().resolve()
    rel = path[len(ROOT_NAME) :].lstrip("/")
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise MemoryError_("That path leaves the memory directory.")
    return target


def _display(p: Path) -> str:
    root = memory_root().resolve()
    rel = p.resolve().relative_to(root)
    return ROOT_NAME if str(rel) == "." else f"{ROOT_NAME}/{rel}"


def run_memory(command: dict[str, Any]) -> str:
    """Carry out one memory tool command; returns the text for the model."""
    cmd = command.get("command")
    try:
        if cmd == "view":
            return _view(
                _resolve(command.get("path", ROOT_NAME)), command.get("view_range")
            )
        if cmd == "create":
            p = _resolve(command["path"])
            text = str(command.get("file_text", ""))
            if len(text) > MAX_FILE_CHARS:
                raise MemoryError_("That file is too long. Keep memory files short.")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            return f"Saved {_display(p)}."
        if cmd == "str_replace":
            p = _resolve(command["path"])
            text = p.read_text(encoding="utf-8")
            old = str(command["old_str"])
            count = text.count(old)
            if count != 1:
                raise MemoryError_(
                    f"old_str appears {count} times in {_display(p)}; it must appear once."
                )
            p.write_text(
                text.replace(old, str(command.get("new_str", "")), 1), encoding="utf-8"
            )
            return f"Edited {_display(p)}."
        if cmd == "insert":
            p = _resolve(command["path"])
            lines = p.read_text(encoding="utf-8").splitlines()
            at = int(command.get("insert_line", 0))
            if not 0 <= at <= len(lines):
                raise MemoryError_(f"insert_line must be 0 to {len(lines)}.")
            lines[at:at] = str(command.get("insert_text", "")).splitlines()
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return f"Inserted into {_display(p)}."
        if cmd == "delete":
            p = _resolve(command["path"])
            if p == memory_root().resolve():
                raise MemoryError_("The memory directory itself can't be deleted.")
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            return f"Deleted {command['path']}."
        if cmd == "rename":
            src = _resolve(command["old_path"])
            dst = _resolve(command["new_path"])
            if dst.exists():
                raise MemoryError_(f"{command['new_path']} already exists.")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            return f"Renamed to {_display(dst)}."
    except FileNotFoundError:
        raise MemoryError_(
            f"{command.get('path') or command.get('old_path')} does not exist."
        ) from None
    except KeyError as exc:
        raise MemoryError_(f"The {cmd} command needs {exc.args[0]}.") from None
    raise MemoryError_(f"Unknown memory command {cmd!r}.")


def _view(p: Path, view_range: Any = None) -> str:
    if p.is_dir():
        rows = []
        for child in sorted(p.rglob("*")):
            if any(part.startswith(".") for part in child.relative_to(p).parts):
                continue
            size = child.stat().st_size if child.is_file() else 0
            rows.append(f"{size:>8}  {_display(child)}{'/' if child.is_dir() else ''}")
        head = f"Directory {_display(p)}:"
        return head + ("\n" + "\n".join(rows) if rows else "\n(empty)")
    lines = p.read_text(encoding="utf-8").splitlines()
    start, end = 1, len(lines)
    if isinstance(view_range, list) and len(view_range) == 2:
        start = max(1, int(view_range[0]))
        end = (
            len(lines)
            if int(view_range[1]) == -1
            else min(len(lines), int(view_range[1]))
        )
    body = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(start, end + 1))
    return f"{_display(p)}:\n{body}" if body else f"{_display(p)} is empty."


def list_files() -> list[dict[str, Any]]:
    """Memory files for the Agent page."""
    root = memory_root()
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out.append(
                {
                    "path": _display(p),
                    "size": p.stat().st_size,
                    "modified": p.stat().st_mtime,
                }
            )
    return out


def read_file(path: str) -> str:
    return _resolve(path).read_text(encoding="utf-8")


def delete_file(path: str) -> None:
    run_memory({"command": "delete", "path": path})
