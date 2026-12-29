"""Scripts: Python the agent writes once and the robot runs with no model in
the loop.

A script is a file ``<name>.py`` in the agent's memory folder
(``scripts/``)::

    \"\"\"Take a labelled box out of the shelf.\"\"\"

    INPUTS = {"label": "the text on the box"}
    DEFAULTS = {"label": "Cafe Jelly Estop"}


    def run(robot, label):
        found = robot.read_text(camera="overhead", text=label)
        robot.check(found.get("match"), f"No {label} label in view.")
        ...
        robot.say("Out of the shelf.")
        return {"done": True}

``robot`` is a :class:`ScriptRobot`. Each of the agent's tools is one of its
methods, called with the tool's arguments by keyword. A call runs through the
tool's own handler, so it is planned, guarded, shown on the page and stopped
by **Stop** as when the agent calls it, and returns the tool's result as a
dict. A tool that fails raises :class:`ScriptStepError`, which ends the run
unless the script catches it. ``robot.say`` adds a line to the chat,
``robot.check`` ends the run with a reason, and ``robot.wait`` pauses.

**Safety.**

- **Approval.** A script runs only once the operator approved it on the
  page. Approval keeps the file's SHA-256, so an edit needs approving again.
- **Static check** (:func:`check_code`) before saving and running:
  - plain Python only;
  - imports only from :data:`ALLOWED_IMPORTS`, as copies with no module and
    no file function in them (:func:`_facade`);
  - no names in :data:`BANNED_NAMES` (no files, no ``eval``);
  - no attribute starting with ``_``, nor any in :data:`BANNED_ATTRS` (no
    file access through numpy, no ``str.format`` reaching attributes).
- **Restricted run:** the script runs with a reduced set of builtins.
- **Cancel and time limit:** a trace function stops it at its next line once
  Stop is pressed or the time limit passes, so a loop without robot calls ends
  too. A script can't catch that: ``except`` has to name an error, and there
  is no ``finally``.

These keep a script to moving the robot through the tools. They are not a wall
against someone out to break in: the approval is.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import functools
import hashlib
import importlib
import json
import math
import re
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

# Modules a script may import (top-level name).
ALLOWED_IMPORTS = frozenset(
    {"math", "numpy", "dataclasses", "itertools", "functools", "statistics"}
)
# Parts of them that are modules too and hold only maths.
ALLOWED_SUBMODULES = frozenset({"numpy.linalg", "numpy.fft", "numpy.random"})
# Names a script may not use: files, the interpreter, introspection.
BANNED_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "memoryview",
        "type",
        "object",
        "super",
        "help",
        "exit",
        "quit",
        "classmethod",
        "staticmethod",
        "property",
        "__builtins__",
    }
)
# Attributes a script may not use, whatever they belong to: numpy's file and
# system parts, and str.format (it reaches attributes by name).
BANNED_ATTRS = frozenset(
    {
        "load",
        "save",
        "savez",
        "savez_compressed",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "DataSource",
        "ctypeslib",
        "ctypes",
        "lib",
        "f2py",
        "distutils",
        "testing",
        "os",
        "sys",
        "format",
        "format_map",
        "fromregex",
        "frombuffer",
        "dump",
        "test",
        "make_dataclass",
    }
)
# Builtins a script gets.
SAFE_BUILTINS = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "pow",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "KeyError",
    "IndexError",
    "TypeError",
    "RuntimeError",
    "ZeroDivisionError",
    "ArithmeticError",
    "LookupError",
    "StopIteration",
    "True",
    "False",
    "None",
)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# How long a run may take (s) unless given, and at most.
TIMEOUT_S = 600.0
TIMEOUT_MAX_S = 3600.0
# The most a script may be (characters).
CODE_MAX = 40_000
# The agent's own script tools: a script doesn't call them.
TOOL_NAMES = ("write_script", "list_scripts", "run_script")


class ScriptProblem(Exception):
    """A script that can't be saved, approved or run, said for the operator."""


class ScriptStepError(Exception):
    """A tool a script called failed. ``tool`` names it; the message is the
    tool's own."""

    def __init__(self, tool: str, message: str) -> None:
        super().__init__(message)
        self.tool = tool


class ScriptStopped(BaseException):
    """The run ended from outside: Stop, or the time limit. A
    :class:`BaseException`, so a script's ``except Exception`` doesn't hold
    it."""


class ScriptCheck(Exception):
    """``robot.check`` ended the run with a reason."""


# -- the static check ---------------------------------------------------------------


def check_code(code: str) -> list[str]:
    """What keeps ``code`` from running as a script (empty: nothing)."""
    if len(code) > CODE_MAX:
        return [f"The script is {len(code)} characters; keep it to {CODE_MAX}."]
    try:
        tree = ast.parse(code, filename="<script>")
    except SyntaxError as exc:
        return [f"Line {exc.lineno}: {exc.msg}."]
    problems: list[str] = []

    def bad(node: ast.AST, text: str) -> None:
        problems.append(f"Line {getattr(node, 'lineno', '?')}: {text}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _facade(alias.name) is None:
                    bad(node, f"import {alias.name} isn't allowed.")
        elif isinstance(node, ast.ImportFrom):
            module = None if node.level else _facade(node.module or "")
            if module is None:
                bad(node, f"from {node.module} import isn't allowed.")
            else:
                for alias in node.names:
                    if alias.name == "*" or not hasattr(module, alias.name):
                        bad(
                            node,
                            f"from {node.module} import {alias.name} isn't allowed.",
                        )
        elif isinstance(node, ast.ExceptHandler) and _catches_stop(node):
            bad(node, "except needs an error's name, such as except Exception.")
        elif isinstance(node, ast.Try | ast.TryStar) and node.finalbody:
            bad(node, "finally isn't allowed: Stop ends a script where it is.")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("__"):
                bad(node, f"{node.id} isn't allowed.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                bad(node, f".{node.attr} isn't allowed (names starting with _).")
            elif node.attr in BANNED_ATTRS:
                bad(node, f".{node.attr} isn't allowed.")
        elif isinstance(
            node, ast.AsyncFunctionDef | ast.Await | ast.AsyncFor | ast.AsyncWith
        ):
            bad(node, "async code isn't allowed.")
        elif isinstance(node, ast.Global | ast.Nonlocal):
            bad(node, "global and nonlocal aren't allowed.")
        elif isinstance(node, ast.ClassDef) and node.decorator_list:
            bad(node, "class decorators aren't allowed.")
    runs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if not runs:
        problems.append("The script needs a function run(robot, ...).")
    elif not runs[0].args.args or runs[0].args.args[0].arg != "robot":
        problems.append("run's first argument is robot.")
    return problems


@functools.cache
def _facade(path: str) -> types.ModuleType | None:
    """What a script gets for the module ``path``: a copy without the names a
    script may not use. Most modules hold the ones they import, so a copy
    holds no module but those in :data:`ALLOWED_SUBMODULES`. None when a
    script may not have it."""
    if path not in ALLOWED_IMPORTS and path not in ALLOWED_SUBMODULES:
        return None
    module = importlib.import_module(path)
    out = types.ModuleType(path)
    for name in dir(module):
        if name.startswith("_") or name in BANNED_ATTRS:
            continue
        value = getattr(module, name, None)
        if isinstance(value, types.ModuleType):
            value = _facade(f"{path}.{name}")
            if value is None:
                continue
        setattr(out, name, value)
    return out


def _catches_stop(node: ast.ExceptHandler) -> bool:
    """Whether an ``except`` could catch :class:`ScriptStopped`. A trace
    function that raised is off from then on, so the script would run past
    Stop."""
    if node.type is None:
        return True
    named = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
    return any(not isinstance(n, ast.Name) or n.id not in SAFE_BUILTINS for n in named)


def _safe_import(
    name: str,
    globals: Any = None,  # noqa: A002 - __import__'s own signature
    locals: Any = None,  # noqa: A002
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    module = None if level else _facade(name)
    if module is None:
        raise ImportError(f"import {name} isn't allowed in a script")
    # As __import__: "import a.b" binds a, "from a.b import c" reads a.b.
    return module if fromlist else _facade(name.split(".")[0])


def _builtins() -> dict[str, Any]:
    out: dict[str, Any] = {
        n: getattr(builtins, n) for n in SAFE_BUILTINS if hasattr(builtins, n)
    }
    out["__import__"] = _safe_import
    return out


def _load(code: str, name: str) -> dict[str, Any]:
    """Run the script's module code; returns its namespace."""
    namespace: dict[str, Any] = {"__builtins__": _builtins(), "__name__": name}
    exec(compile(code, f"<script {name}>", "exec"), namespace)  # noqa: S102 - checked, restricted
    if not callable(namespace.get("run")):
        raise ScriptProblem("The script has no function run(robot, ...).")
    return namespace


def describe(code: str) -> dict[str, Any]:
    """A script's description, inputs and defaults, read without running it."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"description": "", "inputs": {}, "defaults": {}}
    doc = ast.get_docstring(tree) or ""
    out: dict[str, Any] = {"description": doc.strip(), "inputs": {}, "defaults": {}}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("INPUTS", "DEFAULTS"):
                try:
                    value = ast.literal_eval(node.value)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    out[target.id.lower()] = {str(k): v for k, v in value.items()}
    if not out["description"]:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "run":
                out["description"] = (ast.get_docstring(node) or "").strip()
    return out


# -- the store ----------------------------------------------------------------------


def sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


@dataclasses.dataclass
class Script:
    name: str
    code: str
    description: str
    inputs: dict[str, Any]
    defaults: dict[str, Any]
    status: str
    """``draft`` (never approved), ``approved``, or ``changed`` (edited since
    it was approved)."""
    saved: float | None = None
    approved_at: float | None = None
    runs: int = 0
    finished: int = 0
    last: dict[str, Any] | None = None
    problems: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self, *, code: bool = True) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["sha"] = sha256(self.code)
        if not code:
            out.pop("code")
        return out


class ScriptStore:
    """The scripts in ``root``: ``<name>.py`` and its record ``<name>.json``."""

    def __init__(self, root: Path, *, clock: Callable[[], float] = time.time) -> None:
        self.root = Path(root)
        self._clock = clock
        self._lock = threading.Lock()

    def _paths(self, name: str) -> tuple[Path, Path]:
        if not NAME_RE.match(name or ""):
            raise ScriptProblem(
                "A script's name is lower-case letters, digits, - and _ "
                "(64 at most), such as take_box_from_shelf."
            )
        return self.root / f"{name}.py", self.root / f"{name}.json"

    def _record(self, path: Path) -> dict[str, Any]:
        try:
            out = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        return out if isinstance(out, dict) else {}

    def _write_record(self, path: Path, record: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(path)

    def get(self, name: str) -> Script:
        code_path, record_path = self._paths(name)
        try:
            code = code_path.read_text()
        except FileNotFoundError:
            raise ScriptProblem(f"There is no script {name}.") from None
        record = self._record(record_path)
        about = describe(code)
        approved = record.get("approved_sha")
        status = (
            "draft"
            if not approved
            else ("approved" if approved == sha256(code) else "changed")
        )
        return Script(
            name=name,
            code=code,
            description=about["description"] or str(record.get("description") or ""),
            inputs=about["inputs"],
            defaults=about["defaults"],
            status=status,
            saved=record.get("saved"),
            approved_at=record.get("approved_at") if status == "approved" else None,
            runs=int(record.get("runs") or 0),
            finished=int(record.get("finished") or 0),
            last=record.get("last"),
            problems=check_code(code),
        )

    def list(self) -> list[Script]:
        if not self.root.is_dir():
            return []
        out = []
        for path in sorted(self.root.glob("*.py")):
            try:
                out.append(self.get(path.stem))
            except ScriptProblem:
                continue
        return out

    def save(self, name: str, code: str, description: str = "") -> Script:
        """Save ``code`` as a draft (an approved script edited goes back to
        waiting for approval). Raises :class:`ScriptProblem` when the static
        check finds anything."""
        code_path, record_path = self._paths(name)
        problems = check_code(code)
        if problems:
            raise ScriptProblem("The script isn't saved: " + " ".join(problems))
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            record = self._record(record_path)
            record.update(saved=self._clock(), author="agent")
            if description:
                record["description"] = description
            tmp = code_path.with_suffix(".py.tmp")
            tmp.write_text(code)
            tmp.replace(code_path)
            self._write_record(record_path, record)
        return self.get(name)

    def approve(self, name: str, *, sha: str | None = None) -> Script:
        """Approve the script as it is now. ``sha``: approve only if the file
        still has these contents (what the operator read)."""
        script = self.get(name)
        if script.problems:
            raise ScriptProblem(
                "This script can't be approved: " + " ".join(script.problems)
            )
        now = sha256(script.code)
        if sha is not None and sha != now:
            raise ScriptProblem(
                "The script changed since you opened it. Read it again, then approve."
            )
        _code_path, record_path = self._paths(name)
        with self._lock:
            record = self._record(record_path)
            record.update(approved_sha=now, approved_at=self._clock())
            self._write_record(record_path, record)
        return self.get(name)

    def delete(self, name: str) -> bool:
        code_path, record_path = self._paths(name)
        with self._lock:
            gone = code_path.exists()
            code_path.unlink(missing_ok=True)
            record_path.unlink(missing_ok=True)
        return gone

    def log_run(self, name: str, summary: dict[str, Any]) -> None:
        _code_path, record_path = self._paths(name)
        with self._lock:
            record = self._record(record_path)
            record["runs"] = int(record.get("runs") or 0) + 1
            if summary.get("finished"):
                record["finished"] = int(record.get("finished") or 0) + 1
            record["last"] = {
                "at": self._clock(),
                "finished": bool(summary.get("finished")),
                "why": summary.get("why"),
                "calls": summary.get("calls"),
            }
            if record_path.parent.is_dir():
                self._write_record(record_path, record)

    def runnable(self, name: str) -> Script:
        """The script, if it may run now (approved as it is)."""
        script = self.get(name)
        if script.problems:
            raise ScriptProblem("The script can't run: " + " ".join(script.problems))
        if script.status == "draft":
            raise ScriptProblem(
                f"The script {name} isn't approved yet. Ask the operator to read "
                "and approve it on the Memory view."
            )
        if script.status == "changed":
            raise ScriptProblem(
                f"The script {name} changed since it was approved. Ask the "
                "operator to approve it again on the Memory view."
            )
        return script


# -- running ------------------------------------------------------------------------

# A tool call from a script: (tool, args) -> (failed, result, text).
Call = Callable[[str, dict[str, Any]], tuple[bool, Any, str]]


class ScriptRobot:
    """What a script's ``robot`` is: the agent's tools as methods, plus
    :meth:`say`, :meth:`check` and :meth:`wait`."""

    def __init__(
        self,
        call: Call,
        tools: frozenset[str] | set[str],
        *,
        say: Callable[[str], None],
        stopped: Callable[[], str | None],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._call_tool = call
        self._tools = frozenset(tools)
        self._say = say
        self._stopped = stopped
        self._sleep = sleep
        self._calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name not in self._tools:
            raise AttributeError(
                f"robot has no tool {name}. Tools: {', '.join(sorted(self._tools))}."
            )

        def tool(**kwargs: Any) -> Any:
            return self._run(name, kwargs)

        tool.__name__ = name
        return tool

    def _guard(self) -> None:
        why = self._stopped()
        if why:
            raise ScriptStopped(why)

    def _run(self, tool: str, args: dict[str, Any]) -> Any:
        self._guard()
        failed, result, text = self._call_tool(tool, dict(args))
        self._calls.append({"tool": tool, "failed": failed})
        self._guard()
        if failed:
            raise ScriptStepError(tool, text or f"{tool} failed.")
        if isinstance(result, dict) and result.get("paused"):
            raise ScriptStepError(tool, str(result.get("ask") or "Waiting."))
        return result

    def say(self, text: Any) -> None:
        """A line in the chat."""
        self._guard()
        self._say(str(text))

    def check(self, condition: Any, reason: Any = "A check failed.") -> None:
        """End the run with ``reason`` unless ``condition`` holds."""
        if not condition:
            raise ScriptCheck(str(reason))

    def wait(self, seconds: float) -> None:
        """Pause, ending early on Stop."""
        end = time.monotonic() + max(0.0, float(seconds))
        while time.monotonic() < end:
            self._guard()
            self._sleep(min(0.1, end - time.monotonic()))
        self._guard()


def _line_in_script(tb: Any, filename: str) -> int | None:
    line = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == filename:
            line = tb.tb_lineno
        tb = tb.tb_next
    return line


def _brief(value: Any, limit: int = 1500) -> Any:
    try:
        text = json.dumps(value)
    except (TypeError, ValueError):
        return str(value)[:limit]
    return value if len(text) <= limit else text[: limit - 3] + "..."


def run_script(
    script: Script,
    inputs: dict[str, Any] | None,
    call: Call,
    tools: frozenset[str] | set[str],
    *,
    say: Callable[[str], None],
    cancelled: Callable[[], bool],
    timeout_s: float = TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run ``script`` here (blocking; call it on a worker thread). Returns
    its summary: ``finished``, the ``result`` run returned, ``calls``, and
    when it ended early ``why`` with the ``tool`` and script ``line``."""
    timeout_s = min(max(1.0, float(timeout_s)), TIMEOUT_MAX_S)
    given = dict(script.defaults)
    given.update(inputs or {})
    unknown = set(given) - set(script.inputs) if script.inputs else set()
    if unknown:
        raise ScriptProblem(
            f"The script has no input {', '.join(sorted(unknown))}. "
            f"Its inputs: {', '.join(script.inputs) or 'none'}."
        )
    missing = [n for n in script.inputs if n not in given]
    if missing:
        raise ScriptProblem(f"Give the input {', '.join(missing)}.")
    deadline = clock() + timeout_s
    filename = f"<script {script.name}>"

    def stopped() -> str | None:
        if cancelled():
            return "Stopped by the operator."
        if clock() > deadline:
            return f"The script ran past its time limit ({timeout_s:g} s)."
        return None

    robot = ScriptRobot(call, tools, say=say, stopped=stopped)

    def trace(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename != filename:
            return None
        if event == "line":
            why = stopped()
            if why:
                raise ScriptStopped(why)
        return trace

    summary: dict[str, Any] = {"script": script.name, "inputs": given}
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        try:
            namespace = _load(script.code, script.name)
            result = namespace["run"](robot, **given)
        finally:
            sys.settrace(previous)
        summary.update(finished=True, result=_brief(result))
    except ScriptStepError as exc:
        summary.update(
            finished=False,
            tool=exc.tool,
            why=str(exc),
            line=_line_in_script(exc.__traceback__, filename),
        )
    except ScriptCheck as exc:
        summary.update(
            finished=False,
            why=str(exc),
            line=_line_in_script(exc.__traceback__, filename),
        )
    except ScriptStopped as exc:
        summary.update(
            finished=False,
            why=str(exc),
            line=_line_in_script(exc.__traceback__, filename),
        )
    except ScriptProblem as exc:
        summary.update(finished=False, why=str(exc))
    except Exception as exc:  # noqa: BLE001 - the script's own error, reported
        summary.update(
            finished=False,
            why=f"{type(exc).__name__}: {exc}",
            line=_line_in_script(exc.__traceback__, filename),
        )
    summary["calls"] = len(robot._calls)  # noqa: SLF001
    return summary


# -- the agent's side ---------------------------------------------------------------

PROMPT = """\
- Scripts are Python the robot runs again with no model in the loop: \
write_script saves one (a function run(robot, ...) with INPUTS and \
DEFAULTS; robot.<tool>(...) calls any of your tools by keyword and returns \
its result, robot.say, robot.check(condition, reason) and robot.wait(s) help; \
only math, numpy, itertools, functools, statistics and dataclasses import). \
After a task works and is likely to come again, offer to write it as a \
script. Find things with read_text, find_color, detect or survey and go to \
saved poses and waypoints; never put pixels or coordinates you saw once in \
a script. The operator approves a script on the Memory view before \
run_script runs it.
"""

TOOLS: tuple[tuple[str, str, dict[str, Any], list[str]], ...] = (
    (
        "write_script",
        "Save a Python script the robot can run with no model in the loop "
        "(see the prompt for the format). It is checked and saved as a draft "
        "for the operator to approve; saving an approved script again needs "
        "approving again. Returns the check's result.",
        {
            "name": {
                "type": "string",
                "description": "lower-case, digits, - and _ (take_box_from_shelf).",
            },
            "code": {"type": "string", "description": "The whole script."},
            "description": {
                "type": "string",
                "description": "What it does, in a line (or the module docstring).",
            },
        },
        ["name", "code"],
    ),
    (
        "list_scripts",
        "The saved scripts: name, what each does, its inputs, whether the "
        "operator approved it, and how its runs went.",
        {},
        [],
    ),
    (
        "run_script",
        "Run an approved script. Each tool call it makes is shown and guarded "
        "as when you call it. Returns what run returned, or where it stopped "
        "and why (the tool, its error and the script's line).",
        {
            "name": {"type": "string"},
            "inputs": {
                "type": "object",
                "description": "The script's inputs by name.",
                "additionalProperties": True,
            },
            "timeout_s": {
                "type": "number",
                "description": f"Time limit (default {TIMEOUT_S:g} s).",
            },
        },
        ["name"],
    ),
)


def label(name: str, args: dict[str, Any]) -> str | None:
    if name == "write_script":
        return f"Writing the script {args.get('name') or ''}".strip()
    if name == "list_scripts":
        return "Listing the scripts"
    if name == "run_script":
        return f"Running the script {args.get('name') or ''}".strip()
    return None


def store_for(chat: Any) -> ScriptStore:
    """The chat's script store, in its memory folder."""
    store = getattr(chat, "_scripts_store", None)
    if store is None:
        store = ScriptStore(Path(chat.memory.root) / "scripts")
        chat._scripts_store = store  # noqa: SLF001
    return store


def _text(result: Any) -> dict[str, Any]:
    text = result if isinstance(result, str) else json.dumps(result)
    return {"content": [{"type": "text", "text": text}]}


def _error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def _content_text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            str(c.get("text", ""))
            for c in content
            if isinstance(c, dict) and c.get("type") == "text"
        ).strip()
    return str(content or "")


async def _call_one(
    chat: Any,
    script: str,
    tool: str,
    args: dict[str, Any],
    handler: Callable[[dict[str, Any]], Any],
    tool_label: Callable[[str, dict[str, Any]], str],
) -> tuple[bool, Any, str]:
    """One tool call from a script, shown on the page as its own line."""
    item = chat._add(  # noqa: SLF001
        "tool",
        name=tool,
        label=f"{script}: {tool_label(tool, args)}",
        input=args,
        status="running",
        script=script,
    )
    waiting = chat._run.tools.setdefault(tool, [])  # noqa: SLF001
    waiting.append(item["id"])
    try:
        out = await handler(args)
    except Exception as exc:  # noqa: BLE001 - the script reads it
        out = _error(f"{tool} failed: {exc}")
    finally:
        if item["id"] in waiting:
            waiting.remove(item["id"])
    text = _content_text(out.get("content") or [])
    failed = bool(out.get("is_error"))
    chat._update(  # noqa: SLF001
        item, status="failed" if failed else "done", result=text[:2000] or None
    )
    chat.memory.log_attempt(
        turn=chat._run.turn,  # noqa: SLF001
        task=chat._run.request,  # noqa: SLF001
        tool=tool,
        args=args,
        result=text,
        failed=failed,
    )
    try:
        result: Any = json.loads(text)
    except ValueError:
        result = text
    return failed, result, text


async def run_with_chat(
    chat: Any,
    name: str,
    inputs: dict[str, Any] | None,
    steps: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
    tool_label: Callable[[str, dict[str, Any]], str],
    *,
    timeout_s: float = TIMEOUT_S,
) -> dict[str, Any]:
    """Run the approved script ``name`` with the chat's tools (``steps()``:
    the handlers and specs routines use). Returns its summary."""
    import asyncio  # noqa: PLC0415

    store = store_for(chat)
    script = await asyncio.to_thread(store.runnable, name)
    handlers, _specs = steps()
    handlers = {k: v for k, v in handlers.items() if k not in TOOL_NAMES}
    loop = asyncio.get_running_loop()

    def call(tool: str, args: dict[str, Any]) -> tuple[bool, Any, str]:
        future = asyncio.run_coroutine_threadsafe(
            _call_one(chat, name, tool, args, handlers[tool], tool_label), loop
        )
        return future.result()

    def say(text: str) -> None:
        loop.call_soon_threadsafe(lambda: chat._add("note", text=text))  # noqa: SLF001

    # Its own flag: the turn's stop flag is cleared when the turn ends, and a
    # cancelled turn must not leave the script's thread calling tools.
    cancel = threading.Event()
    try:
        summary = await asyncio.to_thread(
            run_script,
            script,
            inputs,
            call,
            frozenset(handlers),
            say=say,
            cancelled=lambda: cancel.is_set() or bool(chat._stopping),  # noqa: SLF001
            timeout_s=timeout_s,
        )
    finally:
        cancel.set()
    await asyncio.to_thread(store.log_run, name, summary)
    return summary


def chat_tools(
    chat: Any,
    tool: Any,
    schema: Any,
    steps: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
    tool_label: Callable[[str, dict[str, Any]], str],
) -> list[Any]:
    """The script tools, for :func:`.chat.server_tools`."""
    import asyncio  # noqa: PLC0415

    store = store_for(chat)
    chat._script_steps = steps  # noqa: SLF001 - the page's Run uses them too

    async def write(args: dict[str, Any]) -> dict[str, Any]:
        try:
            script = await asyncio.to_thread(
                store.save,
                str(args.get("name") or ""),
                str(args.get("code") or ""),
                str(args.get("description") or ""),
            )
        except ScriptProblem as exc:
            return _error(str(exc))
        except OSError as exc:
            return _error(f"The script couldn't be saved: {exc}")
        return _text(
            {
                "saved": script.name,
                "status": script.status,
                "inputs": script.inputs,
                "next": "Tell the operator to read and approve it on the Memory "
                "view; then run_script runs it.",
            }
        )

    async def listing(args: dict[str, Any]) -> dict[str, Any]:
        scripts = await asyncio.to_thread(store.list)
        if not scripts:
            return _text("No scripts yet.")
        return _text(
            [
                {
                    "name": s.name,
                    "description": s.description,
                    "inputs": s.inputs,
                    "defaults": s.defaults,
                    "status": s.status,
                    "runs": s.runs,
                    "finished": s.finished,
                    "last": s.last,
                }
                for s in scripts
            ]
        )

    async def running(args: dict[str, Any]) -> dict[str, Any]:
        given = args.get("inputs")
        timeout = args.get("timeout_s")
        try:
            summary = await run_with_chat(
                chat,
                str(args.get("name") or ""),
                given if isinstance(given, dict) else None,
                steps,
                tool_label,
                timeout_s=float(timeout)
                if isinstance(timeout, (int, float)) and math.isfinite(timeout)
                else TIMEOUT_S,
            )
        except ScriptProblem as exc:
            return _error(str(exc))
        if summary.get("finished"):
            return _text(summary)
        return {**_text(summary), "is_error": True}

    go = {"write_script": write, "list_scripts": listing, "run_script": running}
    out = []
    for name, text, props, required in TOOLS:
        out.append(tool(name, text, schema(props, required))(go[name]))
    return out


async def start(
    chat: Any,
    name: str,
    inputs: dict[str, Any] | None,
    tool_label: Callable[[str, dict[str, Any]], str],
    make_steps: Callable[[], None],
    run_factory: Callable[..., Any],
) -> None:
    """Start the approved script ``name`` from the page or the API, as its own
    turn in the chat (Stop ends it). Raises :class:`ScriptProblem` when the
    chat is busy or the script may not run."""
    import asyncio  # noqa: PLC0415

    if chat._busy:  # noqa: SLF001
        raise ScriptProblem("The agent is busy. Wait for it, or press Stop.")
    await asyncio.to_thread(store_for(chat).runnable, name)
    if getattr(chat, "_script_steps", None) is None:
        make_steps()
    steps = chat._script_steps  # noqa: SLF001
    text = f"Run the script {name}"
    chat._add("user", text=text)  # noqa: SLF001
    chat._set_busy(True)  # noqa: SLF001
    chat.tools.resume()
    chat._run = run_factory(turn=f"{time.time():.3f}", request=text)  # noqa: SLF001
    chat.transcript.user(chat._run.turn, text)  # noqa: SLF001

    async def turn() -> None:
        try:
            with chat.tools.bound():
                summary = await run_with_chat(chat, name, inputs, steps, tool_label)
            if summary.get("finished"):
                chat._add("assistant", text=f"The script {name} finished.")  # noqa: SLF001
            else:
                where = f" (line {summary['line']})" if summary.get("line") else ""
                chat._add(  # noqa: SLF001
                    "error",
                    text=f"The script {name} stopped{where}: {summary.get('why')}",
                )
        except ScriptProblem as exc:
            chat._add("error", text=str(exc))  # noqa: SLF001
        except Exception as exc:  # noqa: BLE001 - shown in the chat
            chat._add("error", text=f"The script {name} failed: {exc}")  # noqa: SLF001
        finally:
            run = chat._run  # noqa: SLF001
            for ids in run.tools.values():
                for i in ids:
                    items = chat._items  # noqa: SLF001
                    item = items[i - 1] if 0 < i <= len(items) else None
                    if item is not None and item.get("status") == "running":
                        chat._update(item, status="stopped")  # noqa: SLF001
            run.tools = {}
            stopping = bool(chat._stopping)  # noqa: SLF001
            chat.memory.log_end(
                turn=run.turn, task=run.request, reply="", stopped=stopping
            )
            if stopping:
                chat._add("note", text="Stopped.")  # noqa: SLF001
            chat.transcript.end(stopped=stopping)
            chat._stopping = False  # noqa: SLF001
            if not stopping:
                chat.tools.resume()
            chat._set_busy(False)  # noqa: SLF001

    chat._run.task = asyncio.create_task(turn())  # noqa: SLF001
