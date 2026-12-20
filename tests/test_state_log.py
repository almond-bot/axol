from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from almond_axol.serve import state_log
from almond_axol.serve.state_log import StateRecorder, classify
from almond_axol.teleop_activity import TeleopActivity


def _motor(reachable: bool | None, status: str | None = "DISABLED") -> dict[str, Any]:
    return {
        "arm": "left",
        "joint": "SHOULDER_1",
        "reachable": reachable,
        "status": status,
    }


def _robot_status(
    state: str = "connected",
    motors: list[dict[str, Any]] | None = None,
    faults: list[dict[str, Any]] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    motors = motors if motors is not None else [_motor(True), _motor(True)]
    return {
        "state": state,
        "error": error,
        "motors": motors,
        "reachableCount": sum(1 for m in motors if m["reachable"] is True),
        "faults": faults or [],
    }


def _session(command: str = "teleop", status: str = "running", sid: str = "s1"):
    return SimpleNamespace(command_id=command, status=status, id=sid)


# -- classify -------------------------------------------------------------


def test_operation_wins_over_everything() -> None:
    state, details = classify(
        _robot_status(state="busy"),
        _session("collect-data", "starting"),
        [{"command": "can.setup", "status": "running", "id": "m1"}],
        TeleopActivity(token="t", pid=42, started_at=1.0),
    )
    assert state == "collect-data"
    assert details == {"source": "panel", "sessionId": "s1", "phase": "starting"}


def test_finished_operation_falls_through_to_panel_command() -> None:
    state, details = classify(
        _robot_status(state="busy"),
        _session("teleop", "exited"),
        [
            {"command": "motor.dump-config", "status": "exited", "id": "m0"},
            {"command": "tune.factory", "status": "running", "id": "m1"},
        ],
        None,
    )
    assert state == "tune.factory"
    assert details["sessionId"] == "m1"


def test_terminal_teleop() -> None:
    state, details = classify(
        _robot_status(), None, [], TeleopActivity(token="t", pid=42, started_at=1.0)
    )
    assert (state, details) == ("teleop", {"source": "terminal", "pid": 42})


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        ("disconnected", "disconnected"),
        ("connecting", "connecting"),
        ("busy", "busy"),
        ("weird", "unknown"),
    ],
)
def test_link_states(link: str, expected: str) -> None:
    assert classify(_robot_status(state=link), None, [], None)[0] == expected


def test_link_error_keeps_message() -> None:
    state, details = classify(
        _robot_status(state="error", error="CAN down"), None, [], None
    )
    assert (state, details) == ("error", {"error": "CAN down"})


def test_no_robot_status() -> None:
    assert classify(None, None, [], None) == ("unknown", {})


def test_connected_before_first_ping_is_connecting() -> None:
    status = _robot_status(motors=[_motor(None), _motor(None)])
    assert classify(status, None, [], None)[0] == "connecting"


def test_all_unreachable_is_powered_off() -> None:
    status = _robot_status(
        motors=[_motor(False), _motor(False)],
        faults=[{"arm": "left", "joint": "SHOULDER_1", "problem": "unreachable"}] * 2,
    )
    state, details = classify(status, None, [], None)
    assert state == "powered_off"
    assert details == {"motors": 2, "reachable": 0}


def test_partial_faults() -> None:
    status = _robot_status(
        motors=[_motor(True), _motor(False)],
        faults=[{"arm": "right", "joint": "WRIST_2", "problem": "unreachable"}],
    )
    state, details = classify(status, None, [], None)
    assert state == "fault"
    assert details["faultCount"] == 1
    assert details["faults"] == ["right:WRIST_2 unreachable"]


def test_healthy_is_idle() -> None:
    state, details = classify(_robot_status(), None, [], None)
    assert (state, details) == ("idle", {"motors": 2, "reachable": 2})


# -- StateRecorder ---------------------------------------------------------


class _Clock:
    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _Fakes:
    def __init__(self) -> None:
        self.robot_status: dict[str, Any] = _robot_status()
        self.session: Any = None
        self.sessions: list[dict[str, Any]] = []
        self.terminal: TeleopActivity | None = None
        self.robot = SimpleNamespace(status=lambda: self.robot_status)
        self.runner = SimpleNamespace(current=lambda: self.session)
        self.manager = SimpleNamespace(list=lambda: self.sessions)


def _noon(day: str = "2026-12-17") -> float:
    return dt.datetime.fromisoformat(f"{day}T12:00:00").timestamp()


def _recorder(tmp_path: Path, fakes: _Fakes, clock: _Clock, **kw: Any):
    return StateRecorder(
        fakes.robot,
        fakes.runner,
        fakes.manager,
        directory=tmp_path,
        clock=clock,
        terminal_teleop=lambda: fakes.terminal,
        **kw,
    )


def _lines(tmp_path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(tmp_path.glob("*.jsonl")):
        out += [json.loads(line) for line in path.read_text().splitlines()]
    return out


def _start_without_thread(rec: StateRecorder, monkeypatch) -> None:
    """start() but with the poll thread a no-op, so the test drives polls."""
    monkeypatch.setattr(rec, "_run", lambda: None)
    rec.start()


def test_logs_changes_only_with_debounce(tmp_path, monkeypatch) -> None:
    fakes, clock = _Fakes(), _Clock(_noon())
    rec = _recorder(tmp_path, fakes, clock)
    _start_without_thread(rec, monkeypatch)

    clock.now += 1
    rec.poll_once()  # idle seen once: pending
    assert [r["state"] for r in _lines(tmp_path)] == ["serve_started"]
    clock.now += 1
    rec.poll_once()  # seen twice: logged at first sighting
    clock.now += 1
    rec.poll_once()  # unchanged: nothing
    lines = _lines(tmp_path)
    assert [r["state"] for r in lines] == ["serve_started", "idle"]
    assert lines[1]["prev"] == "serve_started"
    assert lines[1]["ts"] == pytest.approx(_noon() + 1)
    assert lines[1]["prevDurationS"] == pytest.approx(1.0)
    assert lines[1]["reachable"] == 2


def test_single_flap_is_not_logged(tmp_path, monkeypatch) -> None:
    fakes, clock = _Fakes(), _Clock(_noon())
    rec = _recorder(tmp_path, fakes, clock)
    _start_without_thread(rec, monkeypatch)
    rec.poll_once()
    rec.poll_once()  # idle logged
    fakes.robot_status = _robot_status(motors=[_motor(False), _motor(False)])
    rec.poll_once()  # powered_off once
    fakes.robot_status = _robot_status()
    rec.poll_once()  # back to idle: pending discarded
    rec.poll_once()
    assert [r["state"] for r in _lines(tmp_path)] == ["serve_started", "idle"]


def test_operation_logged_immediately_and_per_session(tmp_path, monkeypatch) -> None:
    fakes, clock = _Fakes(), _Clock(_noon())
    rec = _recorder(tmp_path, fakes, clock)
    _start_without_thread(rec, monkeypatch)
    fakes.session = _session("teleop", "starting", "a")
    rec.poll_once()
    fakes.session = _session("teleop", "running", "a")  # same session: no line
    rec.poll_once()
    fakes.session = _session("teleop", "running", "b")  # new session: new line
    rec.poll_once()
    states = [(r["state"], r.get("sessionId")) for r in _lines(tmp_path)]
    assert states == [("serve_started", None), ("teleop", "a"), ("teleop", "b")]


def test_shutdown_writes_stopped_once(tmp_path, monkeypatch) -> None:
    fakes, clock = _Fakes(), _Clock(_noon())
    rec = _recorder(tmp_path, fakes, clock)
    _start_without_thread(rec, monkeypatch)
    fakes.session = _session()
    rec.poll_once()
    clock.now += 30
    rec.shutdown()
    rec.shutdown()
    rec.poll_once()  # after shutdown: ignored
    lines = _lines(tmp_path)
    assert [r["state"] for r in lines] == ["serve_started", "teleop", "serve_stopped"]
    assert lines[-1]["prev"] == "teleop"
    assert lines[-1]["prevDurationS"] == pytest.approx(30.0)


def test_shutdown_without_start_writes_nothing(tmp_path) -> None:
    rec = _recorder(tmp_path, _Fakes(), _Clock(_noon()))
    rec.shutdown()
    assert _lines(tmp_path) == []


def test_day_rollover_and_pruning(tmp_path, monkeypatch) -> None:
    old = tmp_path / "2026-09-01.jsonl"
    old.write_text("{}\n")
    recent = tmp_path / "2026-12-01.jsonl"
    recent.write_text("{}\n")
    keep = tmp_path / "notes.jsonl"
    keep.write_text("{}\n")

    fakes, clock = _Fakes(), _Clock(_noon("2026-12-17"))
    rec = _recorder(tmp_path, fakes, clock, retention_days=30)
    _start_without_thread(rec, monkeypatch)
    assert not old.exists()
    assert recent.exists() and keep.exists()

    clock.now = _noon("2026-12-18")
    fakes.session = _session()
    rec.poll_once()
    assert (tmp_path / "2026-12-17.jsonl").exists()
    day2 = (tmp_path / "2026-12-18.jsonl").read_text().splitlines()
    assert [json.loads(line)["state"] for line in day2] == ["teleop"]


def test_write_failure_does_not_raise(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    fakes, clock = _Fakes(), _Clock(_noon())
    rec = StateRecorder(
        fakes.robot,
        fakes.runner,
        fakes.manager,
        directory=blocker / "states",  # parent is a file: mkdir fails
        clock=clock,
        terminal_teleop=lambda: None,
    )
    _start_without_thread(rec, monkeypatch)
    rec.poll_once()
    rec.poll_once()
    rec.shutdown()
    assert rec.state == "serve_stopped"


def test_sample_failure_is_skipped(tmp_path, monkeypatch) -> None:
    fakes, clock = _Fakes(), _Clock(_noon())

    def boom() -> dict[str, Any]:
        raise RuntimeError("link gone")

    fakes.robot = SimpleNamespace(status=boom)
    rec = _recorder(tmp_path, fakes, clock)
    _start_without_thread(rec, monkeypatch)
    rec.poll_once()
    assert rec.state == "serve_started"


def test_default_directory_follows_almond_home(monkeypatch, tmp_path) -> None:
    monkeypatch.undo()  # drop the conftest redirect for this check
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    assert state_log.states_dir() == tmp_path / "logs" / "states"


def test_thread_polls(tmp_path) -> None:
    fakes = _Fakes()
    rec = StateRecorder(
        fakes.robot,
        fakes.runner,
        fakes.manager,
        directory=tmp_path,
        interval_s=0.01,
        terminal_teleop=lambda: None,
    )
    rec.start()
    try:
        import time

        deadline = time.monotonic() + 2.0
        while rec.state != "idle" and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        rec.shutdown()
    states = [r["state"] for r in _lines(tmp_path)]
    assert states == ["serve_started", "idle", "serve_stopped"]
