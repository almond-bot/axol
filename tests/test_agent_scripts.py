"""Agent scripts (agent/scripts.py): the static check, approval by content,
and runs through a fake tool executor."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from almond_axol.agent import scripts
from almond_axol.agent.scripts import ScriptProblem, ScriptStore, check_code

GOOD = '''"""Take a labelled box out of the shelf."""

import math
import numpy as np

INPUTS = {"label": "the text on the box", "pull_cm": "how far to pull"}
DEFAULTS = {"pull_cm": 6}


def run(robot, label, pull_cm):
    found = robot.read_text(camera="overhead", text=label)
    robot.check(found.get("match"), f"No {label} label in view.")
    at = np.array(found["match"]["at_cm"], dtype=float)
    robot.say(f"Found it at {math.hypot(at[0], at[1]):.0f} cm.")
    robot.drag(arm="right", direction="toward", distance_cm=pull_cm)
    return {"done": True, "at": [float(v) for v in at]}
'''


def _fake_call(log: list[tuple[str, dict[str, Any]]], fail: str | None = None):
    def call(tool: str, args: dict[str, Any]) -> tuple[bool, Any, str]:
        log.append((tool, args))
        if tool == fail:
            return True, f"{tool} couldn't reach it.", f"{tool} couldn't reach it."
        if tool == "read_text":
            return False, {"match": {"text": args["text"], "at_cm": [30, 40, 55]}}, ""
        return False, {"done": True}, ""

    return call


def _run(code: str, inputs: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    script = scripts.Script(
        name="t",
        code=code,
        status="approved",
        **{
            k: v
            for k, v in scripts.describe(code).items()
            if k in ("description", "inputs", "defaults")
        },
    )
    log: list[tuple[str, dict[str, Any]]] = kw.pop("log", [])
    said: list[str] = kw.pop("said", [])
    return scripts.run_script(
        script,
        inputs,
        kw.pop("call", _fake_call(log, kw.pop("fail", None))),
        kw.pop("tools", {"read_text", "drag", "survey"}),
        say=said.append,
        cancelled=kw.pop("cancelled", lambda: False),
        **kw,
    )


def test_a_plain_script_passes_the_check() -> None:
    assert check_code(GOOD) == []


@pytest.mark.parametrize(
    ("code", "word"),
    [
        ("import os\ndef run(robot): pass", "import os"),
        ("import subprocess\ndef run(robot): pass", "subprocess"),
        ("from socket import socket\ndef run(robot): pass", "socket"),
        ("def run(robot):\n    open('/etc/passwd')", "open"),
        ("def run(robot):\n    eval('1')", "eval"),
        ("def run(robot):\n    return ().__class__", "__class__"),
        ("def run(robot):\n    return robot._call_tool", "_call_tool"),
        ("import numpy as np\ndef run(robot):\n    np.load('x')", ".load"),
        ("def run(robot):\n    '{0.x}'.format(robot)", ".format"),
        ("def run(robot):\n    getattr(robot, 'x')", "getattr"),
        ("async def run(robot):\n    pass", "async"),
        ("def go(robot):\n    pass", "run(robot"),
        ("def run(arm):\n    pass", "robot"),
        ("def run(robot)\n    pass", "Line 1"),
    ],
)
def test_the_check_refuses_what_a_script_may_not_do(code: str, word: str) -> None:
    problems = " ".join(check_code(code))
    assert word in problems


def test_approval_holds_only_for_the_contents_approved(tmp_path: Path) -> None:
    store = ScriptStore(tmp_path)
    saved = store.save("take_box", GOOD)
    assert saved.status == "draft"
    assert saved.inputs == {
        "label": "the text on the box",
        "pull_cm": "how far to pull",
    }
    assert saved.defaults == {"pull_cm": 6}
    with pytest.raises(ScriptProblem, match="isn't approved"):
        store.runnable("take_box")
    with pytest.raises(ScriptProblem, match="changed since you opened it"):
        store.approve("take_box", sha="0" * 64)
    assert store.approve("take_box", sha=scripts.sha256(GOOD)).status == "approved"
    assert store.runnable("take_box").status == "approved"
    # An edit needs approving again, whoever made it.
    (tmp_path / "take_box.py").write_text(GOOD + "\n# edited\n")
    assert store.get("take_box").status == "changed"
    with pytest.raises(ScriptProblem, match="approve it again"):
        store.runnable("take_box")
    store.approve("take_box")
    store.save("take_box", GOOD.replace("6}", "8}"))
    assert store.get("take_box").status == "changed"
    assert [s.name for s in store.list()] == ["take_box"]
    assert store.delete("take_box")
    assert store.list() == []


def test_a_bad_script_or_name_is_not_saved(tmp_path: Path) -> None:
    store = ScriptStore(tmp_path)
    with pytest.raises(ScriptProblem, match="import os"):
        store.save("x", "import os\ndef run(robot): pass")
    with pytest.raises(ScriptProblem, match="name"):
        store.save("../evil", GOOD)
    assert not list(tmp_path.glob("*"))


def test_a_run_calls_the_tools_and_returns_what_run_returned() -> None:
    log: list[tuple[str, dict[str, Any]]] = []
    said: list[str] = []
    out = _run(GOOD, {"label": "Cafe Jelly Estop"}, log=log, said=said)
    assert out["finished"], out
    assert out["result"] == {"done": True, "at": [30.0, 40.0, 55.0]}
    assert out["calls"] == 2
    assert log == [
        ("read_text", {"camera": "overhead", "text": "Cafe Jelly Estop"}),
        ("drag", {"arm": "right", "direction": "toward", "distance_cm": 6}),
    ]
    assert said == ["Found it at 50 cm."]


def test_a_failing_tool_ends_the_run_with_its_message_and_line() -> None:
    out = _run(GOOD, {"label": "x"}, fail="drag")
    assert not out["finished"]
    assert out["tool"] == "drag"
    assert out["why"] == "drag couldn't reach it."
    assert out["line"] == 15  # the drag call


def test_check_and_script_errors_say_why_and_where() -> None:
    code = "def run(robot):\n    robot.check(False, 'Nothing there.')\n"
    out = _run(code)
    assert (out["finished"], out["why"], out["line"]) == (False, "Nothing there.", 2)
    out = _run("def run(robot):\n    return 1 / 0\n")
    assert out["why"].startswith("ZeroDivisionError") and out["line"] == 2
    out = _run("def run(robot):\n    robot.teleport()\n")
    assert "no tool teleport" in out["why"]


def test_inputs_are_checked_before_anything_moves() -> None:
    log: list[tuple[str, dict[str, Any]]] = []
    with pytest.raises(ScriptProblem, match="Give the input label"):
        _run(GOOD, {}, log=log)
    with pytest.raises(ScriptProblem, match="no input colour"):
        _run(GOOD, {"label": "x", "colour": "red"}, log=log)
    assert log == []


def test_stop_ends_the_run_at_the_next_call_and_even_in_a_busy_loop() -> None:
    stop = threading.Event()
    log: list[tuple[str, dict[str, Any]]] = []
    base = _fake_call(log)

    def call(tool: str, args: dict[str, Any]) -> tuple[bool, Any, str]:
        stop.set()  # Stop pressed while the first tool runs
        return base(tool, args)

    out = _run(GOOD, {"label": "x"}, call=call, cancelled=stop.is_set)
    assert not out["finished"] and out["why"] == "Stopped by the operator."
    assert [t for t, _ in log] == ["read_text"]
    # A loop with no robot calls ends too, and `except Exception` can't hold it.
    busy = (
        "def run(robot):\n    while True:\n        try:\n            pass\n"
        "        except Exception:\n            pass\n"
    )
    flag = {"stop": False}
    threading.Timer(0.3, lambda: flag.update(stop=True)).start()
    started = time.monotonic()
    out = _run(busy, cancelled=lambda: flag["stop"])
    assert not out["finished"] and out["why"] == "Stopped by the operator."
    assert time.monotonic() - started < 5.0


def test_the_time_limit_ends_a_run() -> None:
    out = _run("def run(robot):\n    while True:\n        pass\n", timeout_s=1.0)
    assert not out["finished"] and "time limit" in out["why"]


def test_a_script_has_no_way_to_the_interpreter() -> None:
    # Even past the check (the code is run as given here), the builtins have
    # no open and imports are limited.
    out = _run("def run(robot):\n    return open('/etc/hostname').read()\n")
    assert not out["finished"] and "NameError" in out["why"]
    out = _run("def run(robot):\n    import os\n    return os.getcwd()\n")
    assert not out["finished"] and "isn't allowed" in out["why"]


def test_the_store_keeps_how_runs_went(tmp_path: Path) -> None:
    store = ScriptStore(tmp_path)
    store.save("take_box", GOOD)
    store.log_run("take_box", {"finished": True, "calls": 2})
    store.log_run("take_box", {"finished": False, "why": "slipped", "calls": 1})
    got = store.get("take_box")
    assert (got.runs, got.finished) == (2, 1)
    assert got.last is not None and got.last["why"] == "slipped"
