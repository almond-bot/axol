"""Agent scripts (agent/scripts.py): the static check, approval by content,
and runs through a fake tool executor."""

from __future__ import annotations

import json
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from almond_axol.agent import scripts
from almond_axol.agent.scripts import (
    ALLOWED_IMPORTS,
    ALLOWED_SUBMODULES,
    ScriptProblem,
    ScriptStore,
    _facade,
    check_code,
)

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
        ("from dataclasses import sys\ndef run(robot): pass", "import sys"),
        ("from numpy import savetxt\ndef run(robot): pass", "import savetxt"),
        ("from numpy import *\ndef run(robot): pass", "import *"),
        ("import numpy.f2py\ndef run(robot): pass", "numpy.f2py"),
        (
            "def run(robot):\n    try:\n        pass\n    except:\n        pass",
            "except",
        ),
        (
            "def run(robot):\n    try:\n        pass\n    finally:\n        pass",
            "finally",
        ),
        ("import numpy as np\ndef run(robot):\n    np.ones(3).dump('x')", ".dump"),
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


def test_an_allowed_module_leads_to_no_other() -> None:
    # Modules hold the ones they import: dataclasses has sys and inspect,
    # and those have importlib.
    for way in ("dataclasses.inspect.importlib", "statistics.random", "numpy.core"):
        name = way.split(".")[0]
        code = f"import {name}\ndef run(robot):\n    return {way}\n"
        out = _run(code)
        assert not out["finished"] and "AttributeError" in out["why"], way
    assert _facade("numpy.linalg") is not None
    for path in (*ALLOWED_IMPORTS, *ALLOWED_SUBMODULES):
        for name, value in vars(_facade(path)).items():
            if isinstance(value, types.ModuleType):
                assert f"{path}.{name}" in ALLOWED_SUBMODULES
    out = _run(
        "import numpy as np\nfrom numpy.linalg import norm\nfrom math import hypot\n"
        "def run(robot):\n    return [float(norm(np.ones(4))), "
        "float(np.linalg.norm([3, 4])), hypot(3, 4)]\n"
    )
    assert out["finished"] and out["result"] == [2.0, 5.0, 5.0], out


def test_the_store_keeps_how_runs_went(tmp_path: Path) -> None:
    store = ScriptStore(tmp_path)
    store.save("take_box", GOOD)
    store.log_run("take_box", {"finished": True, "calls": 2})
    store.log_run("take_box", {"finished": False, "why": "slipped", "calls": 1})
    got = store.get("take_box")
    assert (got.runs, got.finished) == (2, 1)
    assert got.last is not None and got.last["why"] == "slipped"


# -- with the chat and the page ------------------------------------------------------


def test_a_run_through_the_chat_shows_each_call_and_keeps_how_it_went(
    tmp_path: Path,
) -> None:
    import asyncio

    from almond_axol.agent.chat import tool_label
    from tests.test_agent_memory import _chat

    chat = _chat(tmp_path)
    store = scripts.store_for(chat)
    store.save("take_box", GOOD)
    store.approve("take_box")
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(name: str):
        async def go(args: dict[str, Any]) -> dict[str, Any]:
            calls.append((name, args))
            if name == "read_text":
                found = {"match": {"text": args["text"], "at_cm": [30, 40, 55]}}
                return {"content": [{"type": "text", "text": json.dumps(found)}]}
            return {"content": [{"type": "text", "text": '{"done": true}'}]}

        return go

    handlers = {n: handler(n) for n in ("read_text", "drag", "run_script")}

    async def go() -> dict[str, Any]:
        return await scripts.run_with_chat(
            chat,
            "take_box",
            {"label": "Cafe Jelly Estop"},
            lambda: (handlers, {}),
            tool_label,
        )

    summary = asyncio.run(go())
    assert summary["finished"], summary
    assert [c[0] for c in calls] == ["read_text", "drag"]
    shown = [i for i in chat._items if i.get("kind") == "tool"]  # noqa: SLF001
    assert [i["status"] for i in shown] == ["done", "done"]
    assert shown[0]["label"].startswith("take_box: ")
    assert any(i.get("text") == "Found it at 50 cm." for i in chat._items)  # noqa: SLF001
    assert store.get("take_box").runs == 1
    # A draft doesn't run.
    store.save("take_box", GOOD + "\n")
    with pytest.raises(ScriptProblem, match="approve it again"):
        asyncio.run(go())


def test_the_page_reads_approves_and_deletes_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.serve import app as app_module

    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    with TestClient(app_module.create_app()) as client:
        assert client.get("/api/agent/scripts").json() == {"scripts": []}
        ScriptStore(tmp_path / "agent" / "scripts").save("take_box", GOOD)
        listed = client.get("/api/agent/scripts").json()["scripts"]
        assert [(s["name"], s["status"]) for s in listed] == [("take_box", "draft")]
        assert "code" not in listed[0]
        memory = client.get("/api/agent/memory").json()
        assert [s["name"] for s in memory["scripts"]] == ["take_box"]
        one = client.get("/api/agent/scripts/take_box").json()
        assert one["code"] == GOOD and one["sha"] == scripts.sha256(GOOD)
        assert client.get("/api/agent/scripts/nothing").status_code == 404
        # Approval is for what the operator read.
        stale = client.post("/api/agent/scripts/take_box/approve", json={"sha": "x"})
        assert stale.status_code == 409 and "changed" in stale.json()["error"]
        ok = client.post(
            "/api/agent/scripts/take_box/approve", json={"sha": one["sha"]}
        )
        assert ok.status_code == 200 and ok.json()["status"] == "approved"
        assert client.delete("/api/agent/scripts/take_box").json() == {
            "deleted": "take_box"
        }
        assert client.delete("/api/agent/scripts/take_box").status_code == 404


def test_the_command_reads_inputs_as_json_or_text() -> None:
    from almond_axol.cli.agent_script import parse_inputs

    assert parse_inputs(["label=Cafe Jelly Estop", "pull_cm=6", "both=true"]) == {
        "label": "Cafe Jelly Estop",
        "pull_cm": 6,
        "both": True,
    }
    with pytest.raises(SystemExit, match="key=value"):
        parse_inputs(["nothing"])


def test_the_page_starts_a_script_as_its_own_turn_and_stop_ends_it(
    tmp_path: Path,
) -> None:
    import asyncio

    from almond_axol.agent.chat import server_tools
    from tests.test_agent_memory import _chat

    chat = _chat(tmp_path)
    store = scripts.store_for(chat)
    # Every chat tool is on robot; robot_state answers without a robot.
    store.save(
        "state",
        "def run(robot):\n    robot.robot_state()\n    robot.say('Checked.')\n",
    )
    store.save("slow", "def run(robot):\n    robot.wait(60)\n")
    assert "write_script" in {t.name for t in server_tools(chat)}

    async def go() -> None:
        with pytest.raises(ScriptProblem, match="isn't approved"):
            await chat.start_script("state", None)
        store.approve("state")
        store.approve("slow")
        await chat.start_script("state", None)
        with pytest.raises(ScriptProblem, match="busy"):
            await chat.start_script("state", None)
        await chat._run.task  # noqa: SLF001
        assert not chat._busy  # noqa: SLF001
        await chat.start_script("slow", None)
        await asyncio.sleep(0.3)
        started = time.monotonic()
        await chat.stop()
        await chat._run.task  # noqa: SLF001
        assert time.monotonic() - started < 5.0

    asyncio.run(go())
    texts = [str(i.get("text") or i.get("label") or "") for i in chat._items]  # noqa: SLF001
    assert "Run the script state" in texts
    assert any(t.startswith("state: ") for t in texts)
    assert store.get("state").runs == 1
    last = store.get("slow").last
    assert last is not None and last["why"] == "Stopped by the operator."
    assert any("stopped" in t and "slow" in t for t in texts)
