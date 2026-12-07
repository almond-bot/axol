"""Where the agent keeps its state: sessions, skills, worlds, plugins, key.

Everything lives below ``~/.almond/agent`` (``ALMOND_HOME`` moves it with the
rest of Almond's state). Writes go through the race-safe helpers in
:mod:`almond_axol.utils.state_files`, since the hosted service runs as root
in an operator-owned tree.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..utils.paths import almond_path
from ..utils.state_files import (
    secure_atomic_write_json,
    secure_atomic_write_text,
    secure_ensure_directory,
    secure_list_names,
    secure_read_text,
    secure_unlink,
)

# Names of saved things (skills, worlds, sessions): a letter first, then
# letters, digits, underscores or dashes. They become file names.
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


class StoreError(ValueError):
    """A bad name, or a saved item that is missing or unreadable."""


def agent_dir(*parts: str) -> Path:
    """A path below ``~/.almond/agent``."""
    return almond_path("agent", *parts)


def check_name(name: str, what: str = "name") -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise StoreError(
            f"Invalid {what} {name!r}: use letters, digits, '_' or '-', "
            "starting with a letter (64 characters at most)."
        )
    return name


def ensure_dir(kind: str) -> Path:
    path = agent_dir(kind)
    secure_ensure_directory(agent_dir(), mode=0o700)
    secure_ensure_directory(path, mode=0o700)
    return path


def list_names(kind: str, suffix: str) -> list[str]:
    """Saved item names of one kind (``skills``, ``worlds``...), sorted."""
    path = agent_dir(kind)
    if not path.is_dir():
        return []
    names = []
    for entry in secure_list_names(path):
        if entry.endswith(suffix):
            stem = entry[: -len(suffix)]
            if NAME_RE.match(stem):
                names.append(stem)
    return sorted(names)


def read_text(kind: str, name: str, suffix: str) -> str:
    check_name(name)
    path = agent_dir(kind, name + suffix)
    try:
        return secure_read_text(path)
    except FileNotFoundError:
        raise StoreError(f"No saved {kind[:-1]} named {name!r}.") from None


def write_text(kind: str, name: str, suffix: str, text: str) -> Path:
    check_name(name)
    ensure_dir(kind)
    path = agent_dir(kind, name + suffix)
    secure_atomic_write_text(path, text)
    return path


def read_json(kind: str, name: str) -> Any:
    text = read_text(kind, name, ".json")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise StoreError(f"The saved {kind[:-1]} {name!r} is not valid JSON: {exc}")


def write_json(kind: str, name: str, value: Any) -> Path:
    check_name(name)
    ensure_dir(kind)
    path = agent_dir(kind, name + ".json")
    secure_atomic_write_json(path, value)
    return path


def delete(kind: str, name: str, suffix: str) -> bool:
    check_name(name)
    path = agent_dir(kind, name + suffix)
    if not path.exists():
        return False
    secure_unlink(path)
    return True
