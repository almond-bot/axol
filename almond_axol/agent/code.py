"""Run agent-written Python against the robot SDK.

The code runs in this process, on a worker thread, with these names:

==============  ==========================================================
``robot``       The session's :class:`~.robot.Robot` (sim or real).
``skills``      The skill library: ``skills.NAME(**kwargs)`` runs a saved
                skill with this robot.
``np``, ``math``, ``time``
``top_down``    :func:`~.robot.top_down_quaternion`.
``Pose``        :class:`~.robot.Pose`.
``print``       Captured: what the code prints comes back to the agent.
==============  ==========================================================

When the last statement is an expression, its value is returned, like a
REPL. Stop on the Agent page or the time limit ends the code: the robot's
stop flag makes the next robot call raise, and the worker thread gets an
exception raised into it for code that never calls the robot.

This executes arbitrary code on the robot's computer, as the operator who
runs ``axol serve``. On the real robot every run waits for the operator's
approval unless approvals are turned off.
"""

from __future__ import annotations

import ast
import ctypes
import io
import math
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .robot import Pose, Robot, Stopped, top_down_quaternion

MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT_S = 120.0
MAX_TIMEOUT_S = 900.0


class CodeTimeout(BaseException):
    """Raised inside a worker thread that ran out of time (BaseException so
    a bare ``except Exception`` in agent code doesn't swallow it)."""


@dataclass
class CodeResult:
    ok: bool
    output: str = ""
    value: Any = None
    error: str | None = None
    duration: float = 0.0
    images: list[bytes] = field(default_factory=list)

    def to_text(self) -> str:
        parts = []
        if self.output:
            parts.append(f"Output:\n{self.output}")
        if self.value is not None:
            parts.append(f"Result: {_short_repr(self.value)}")
        if self.error:
            parts.append(f"Error:\n{self.error}")
        parts.append(f"({self.duration:.1f} s)")
        return "\n".join(parts) if parts else "(no output)"


def _short_repr(value: Any, limit: int = 4000) -> str:
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[:limit] + "..."


class _Output:
    def __init__(self) -> None:
        self._buf = io.StringIO()
        self._lock = threading.Lock()
        self.images: list[bytes] = []

    def print(self, *args: Any, sep: str = " ", end: str = "\n", **_kw: Any) -> None:
        with self._lock:
            if self._buf.tell() < MAX_OUTPUT_CHARS:
                self._buf.write(sep.join(str(a) for a in args) + end)

    def text(self) -> str:
        text = self._buf.getvalue()
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS] + "\n... (output cut)"
        return text


def build_namespace(
    robot: Robot | None, out: _Output, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    from .skills import SkillsProxy

    def show(image: Any) -> None:
        """Hand an image (an RGB array or a CameraFrame) back to the agent."""
        from .perception import encode_jpeg

        rgb = getattr(image, "rgb", image)
        out.images.append(encode_jpeg(np.asarray(rgb)))

    def find_color(
        frame: Any, color: str | None = None, rgb: Any = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Blobs of a color in a CameraFrame, largest first (see camera_find_color)."""
        from .perception import find_color as _find

        return _find(frame, color, tuple(rgb) if rgb is not None else None, **kwargs)

    ns: dict[str, Any] = {
        "__name__": "__agent__",
        "robot": robot,
        "find_color": find_color,
        "np": np,
        "math": math,
        "time": time,
        "top_down": top_down_quaternion,
        "Pose": Pose,
        "print": out.print,
        "show": show,
    }
    ns["skills"] = SkillsProxy(robot, ns) if robot is not None else None
    if extra:
        ns.update(extra)
    return ns


def compile_code(code: str, filename: str = "<agent>") -> tuple[Any, Any | None]:
    """``(body, last_expression)`` code objects; the expression may be None."""
    tree = ast.parse(code, filename=filename, mode="exec")
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        expr = ast.Expression(tree.body.pop().value)
        last = compile(expr, filename, "eval")
    body = compile(tree, filename, "exec")
    return body, last


def run_code(
    code: str,
    robot: Robot | None,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    cancel: threading.Event | None = None,
    extra: dict[str, Any] | None = None,
) -> CodeResult:
    """Run ``code`` (see the module docs). Never raises for errors in the code."""
    timeout = float(min(max(timeout, 1.0), MAX_TIMEOUT_S))
    try:
        body, last = compile_code(code)
    except SyntaxError as exc:
        return CodeResult(False, error=f"SyntaxError: {exc.msg} (line {exc.lineno})")
    out = _Output()
    ns = build_namespace(robot, out, extra)
    result: dict[str, Any] = {}
    started = time.monotonic()

    def target() -> None:
        try:
            exec(body, ns)  # noqa: S102 - the agent's code, approved on the robot
            if last is not None:
                result["value"] = eval(last, ns)  # noqa: S307
        except Stopped as exc:
            result["error"] = f"Stopped: {exc}"
        except CodeTimeout:
            result["error"] = f"Timed out after {timeout:.0f} s."
        except BaseException:  # noqa: BLE001 - reported to the agent
            result["error"] = _format_error(code)

    thread = threading.Thread(target=target, name="agent-code", daemon=True)
    thread.start()
    deadline = started + timeout
    while thread.is_alive():
        if cancel is not None and cancel.is_set():
            _raise_in(thread, Stopped)
            break
        if time.monotonic() > deadline:
            if robot is not None:
                robot.cancel.set()
            _raise_in(thread, CodeTimeout)
            break
        thread.join(0.05)
    thread.join(5.0)
    if robot is not None and not (cancel is not None and cancel.is_set()):
        robot.cancel.clear()
    error = result.get("error")
    if thread.is_alive():
        error = (
            error or ""
        ) + "\nThe code did not stop; it keeps running in the background."
    value = result.get("value")
    return CodeResult(
        ok=error is None,
        output=out.text(),
        value=_plain(value),
        error=error,
        duration=time.monotonic() - started,
        images=out.images,
    )


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return np.round(value, 5).tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _format_error(code: str) -> str:
    """The traceback of the error being handled, without this module's frames:
    the agent sees only its own code."""
    del code
    exc_type, exc, tb = sys.exc_info()
    report = traceback.TracebackException(exc_type, exc, tb)
    report.stack = traceback.StackSummary.from_list(
        [frame for frame in report.stack if frame.filename != __file__]
    )
    return "".join(report.format()).rstrip("\n")[-6000:]


def _raise_in(thread: threading.Thread, exc: type[BaseException]) -> None:
    """Raise ``exc`` inside ``thread`` at its next Python instruction."""
    ident = thread.ident
    if ident is None:
        return
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(ident), ctypes.py_object(exc)
    )
