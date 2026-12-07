"""The skill library: robot functions the agent writes, tests and reuses.

A skill is a Python file in ``~/.almond/agent/skills/NAME.py``. Its module
docstring describes it (the first line is the summary) and it defines
``run(robot, **kwargs)``::

    \"\"\"Pick up a block from the table with a top-down grasp.

    Args:
        color: the block's color name.
        arm: "left" or "right".
    \"\"\"

    def run(robot, color="red", arm="left"):
        ...
        return {"picked": True}

Skills call each other through ``skills.NAME(**kwargs)``, and use the same
names as ``python_run`` code (``np``, ``top_down``...). A metadata file next
to each skill (``NAME.json``) counts its runs and records the last result
in sim and on the robot, so the page can show what has been tried where.

Starter skills ship in this package (``starter_skills/``). A saved skill of
the same name replaces one, and deleting that copy brings the starter back.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any

from . import store
from .robot import Robot

KIND = "skills"
STARTER_DIR = Path(__file__).with_name("starter_skills")


class SkillError(ValueError):
    pass


def check_skill_code(code: str) -> str:
    """The skill's summary line. Raises :class:`SkillError` when the code is
    not a valid skill."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SkillError(f"SyntaxError: {exc.msg} (line {exc.lineno})") from None
    runs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if not runs:
        raise SkillError("A skill must define run(robot, **kwargs).")
    args = runs[0].args
    if not args.args or args.args[0].arg != "robot":
        raise SkillError("run()'s first parameter must be robot.")
    doc = ast.get_docstring(tree)
    if not doc:
        raise SkillError("Start the skill with a docstring that says what it does.")
    return doc.strip().splitlines()[0]


def _starter_names() -> list[str]:
    if not STARTER_DIR.is_dir():
        return []
    return sorted(p.stem for p in STARTER_DIR.glob("*.py") if p.stem.isidentifier())


def _saved_names() -> list[str]:
    return store.list_names(KIND, ".py")


def list_skills() -> list[dict[str, Any]]:
    saved = set(_saved_names())
    out = []
    for name in sorted(saved | set(_starter_names())):
        try:
            code = read_skill(name)
            summary = check_skill_code(code)
        except (store.StoreError, SkillError, OSError) as exc:
            summary = f"(invalid: {exc})"
        meta = _meta(name)
        out.append(
            {"name": name, "summary": summary, "builtin": name not in saved, **meta}
        )
    return out


def read_skill(name: str) -> str:
    store.check_name(name, "skill name")
    if name in _saved_names():
        return store.read_text(KIND, name, ".py")
    if name in _starter_names():
        return (STARTER_DIR / f"{name}.py").read_text()
    raise store.StoreError(f"No skill named {name!r}. skill_list shows the skills.")


def save_skill(name: str, code: str, *, session: str | None = None) -> dict[str, Any]:
    store.check_name(name, "skill name")
    if not name.isidentifier():
        raise SkillError(
            "A skill name uses letters, digits and _ (such as pick_block)."
        )
    summary = check_skill_code(code)
    existed = name in _saved_names() or name in _starter_names()
    store.write_text(KIND, name, ".py", code if code.endswith("\n") else code + "\n")
    meta = _meta(name)
    now = time.time()
    meta.setdefault("created", now)
    meta["updated"] = now
    if session:
        meta["session"] = session
    # A changed skill has not been run yet.
    meta.pop("lastRun", None)
    store.write_json(KIND, name, meta)
    return {"name": name, "summary": summary, "replaced": existed}


def delete_skill(name: str) -> bool:
    """Delete a saved skill. A starter skill can't be deleted; deleting a
    saved copy of one brings the starter back."""
    store.check_name(name, "skill name")
    if name not in _saved_names() and name in _starter_names():
        raise SkillError(f"{name} is a starter skill. It can't be deleted.")
    removed = store.delete(KIND, name, ".py")
    store.delete(KIND, name, ".json")
    return removed


def _meta(name: str) -> dict[str, Any]:
    try:
        meta = store.read_json(KIND, name)
        return meta if isinstance(meta, dict) else {}
    except store.StoreError:
        return {}


def record_run(name: str, mode: str, ok: bool, summary: str) -> None:
    try:
        meta = _meta(name)
        runs = meta.setdefault("runs", {})
        runs[mode] = int(runs.get(mode, 0)) + 1
        meta["lastRun"] = {
            "mode": mode,
            "ok": ok,
            "at": time.time(),
            "summary": summary[:300],
        }
        worked = meta.setdefault("worked", {})
        if not isinstance(worked.get(mode, 0), int) or worked.get(mode, 0) > runs[mode]:
            worked[mode] = 0  # an older file kept a time here
        if ok:
            worked[mode] = int(worked.get(mode, 0)) + 1
        store.write_json(KIND, name, meta)
    except (store.StoreError, OSError):
        pass


def load_skill(name: str, namespace: dict[str, Any]) -> Any:
    """The skill's ``run`` function, executed in a copy of ``namespace``."""
    code = read_skill(name)
    check_skill_code(code)
    ns = dict(namespace)
    ns["__name__"] = f"skill_{name}"
    exec(compile(code, f"<skill {name}>", "exec"), ns)  # noqa: S102
    return ns["run"]


class SkillsProxy:
    """``skills.NAME(**kwargs)`` inside agent code: runs a saved skill."""

    def __init__(self, robot: Robot, namespace: dict[str, Any]) -> None:
        self._robot = robot
        self._ns = namespace

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(**kwargs: Any) -> Any:
            fn = load_skill(name, self._ns)
            return fn(self._robot, **kwargs)

        call.__name__ = name
        return call

    def __dir__(self) -> list[str]:
        return [s["name"] for s in list_skills()]
