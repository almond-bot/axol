"""On-disk log of the robot's operating state, written by ``axol serve``.

Once a second the recorder looks at what the serve process already knows:

- the in-process operation the runner is driving (teleop, collect-data, ...),
- any panel command running as a subprocess (tune.factory, can.setup, ...),
- a teleop started from a terminal (the ``teleop_activity`` marker),
- the idle robot link's state and the motors' last ping.

It reduces that to one state name and appends a JSON line to
``<ALMOND_HOME>/logs/states/<YYYY-MM-DD>.jsonl`` only when the state changes.
Every line carries the previous state and how long it lasted, so a day's file
reads as a timeline on its own. ``serve_started`` / ``serve_stopped`` lines
bracket each server lifetime; a ``serve_started`` with no ``serve_stopped``
before it means the server or host went down without a clean shutdown.

Link-derived states must be seen on two consecutive polls before they are
logged, so a single missed ping does not record a power cut. Operation states
are explicit and logged on first sight. The recorder never raises into the
server: failures to sample or write are logged and skipped.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ..teleop_activity import TeleopActivity, active_teleop
from ..utils.paths import adopt_state_file, almond_path

_logger = logging.getLogger(__name__)

STATE_SERVE_STARTED = "serve_started"
STATE_SERVE_STOPPED = "serve_stopped"
STATE_IDLE = "idle"
STATE_POWERED_OFF = "powered_off"
STATE_FAULT = "fault"
STATE_DISCONNECTED = "disconnected"
STATE_CONNECTING = "connecting"
STATE_ERROR = "error"
STATE_BUSY = "busy"
STATE_UNKNOWN = "unknown"

DEFAULT_INTERVAL_S = 1.0
DEFAULT_RETENTION_DAYS = 90

# Session statuses that mean the operation or command still owns the robot.
_ACTIVE_STATUSES = frozenset({"starting", "running", "stopping"})
# Faults listed per line; the rest are counted.
_MAX_FAULTS_LISTED = 8


def states_dir() -> Path:
    """Where the daily state files live (resolved per call, like ALMOND_HOME)."""
    return almond_path("logs", "states")


def _active_session(status: Any) -> bool:
    return str(status) in _ACTIVE_STATUSES


def classify(
    robot_status: dict[str, Any] | None,
    runner_session: Any | None,
    manager_sessions: Iterable[dict[str, Any]],
    terminal_teleop: TeleopActivity | None,
) -> tuple[str, dict[str, Any]]:
    """Reduce the server's view of the robot to ``(state, details)``.

    Precedence: an in-process operation, then a panel subprocess command, then
    a teleop launched from a terminal, then the idle robot link.
    """
    if runner_session is not None and _active_session(runner_session.status):
        return str(runner_session.command_id), {
            "source": "panel",
            "sessionId": runner_session.id,
            "phase": str(runner_session.status),
        }

    for session in manager_sessions:
        if _active_session(session.get("status")):
            return str(session.get("command")), {
                "source": "panel",
                "sessionId": session.get("id"),
                "phase": str(session.get("status")),
            }

    if terminal_teleop is not None:
        return "teleop", {"source": "terminal", "pid": terminal_teleop.pid}

    if robot_status is None:
        return STATE_UNKNOWN, {}
    link = robot_status.get("state")
    if link == "disconnected":
        return STATE_DISCONNECTED, {}
    if link == "connecting":
        return STATE_CONNECTING, {}
    if link == "error":
        return STATE_ERROR, {"error": robot_status.get("error")}
    if link == "busy":
        # The link handed the bus to something this recorder did not see.
        return STATE_BUSY, {}
    if link != "connected":
        return STATE_UNKNOWN, {"link": link}

    motors = list(robot_status.get("motors") or [])
    known = [m for m in motors if m.get("reachable") is not None]
    if not known:
        # Connected, but the first ping has not answered yet.
        return STATE_CONNECTING, {}
    counts = {"motors": len(motors), "reachable": robot_status.get("reachableCount")}
    if all(m.get("reachable") is False for m in motors):
        return STATE_POWERED_OFF, counts
    faults = list(robot_status.get("faults") or [])
    if faults:
        listed = [
            f"{f.get('arm')}:{f.get('joint')} {f.get('problem')}"
            for f in faults[:_MAX_FAULTS_LISTED]
        ]
        return STATE_FAULT, {**counts, "faultCount": len(faults), "faults": listed}
    return STATE_IDLE, counts


def _identity(state: str, details: dict[str, Any]) -> tuple[Any, ...]:
    """What makes two samples the same state (a new session is a new entry)."""
    return state, details.get("sessionId"), details.get("pid")


def _local(ts: float) -> _dt.datetime:
    return _dt.datetime.fromtimestamp(ts).astimezone()


class StateRecorder:
    """Polls :func:`classify` and appends state changes to daily JSONL files."""

    def __init__(
        self,
        robot: Any,
        runner: Any,
        manager: Any,
        *,
        directory: Path | None = None,
        interval_s: float = DEFAULT_INTERVAL_S,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        clock: Callable[[], float] = time.time,
        terminal_teleop: Callable[[], TeleopActivity | None] = active_teleop,
    ) -> None:
        self._robot = robot
        self._runner = runner
        self._manager = manager
        self._directory = directory
        self._interval_s = interval_s
        self._retention_days = retention_days
        self._clock = clock
        self._terminal_teleop = terminal_teleop

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: str | None = None
        self._identity: tuple[Any, ...] | None = None
        self._since: float | None = None
        # (identity, first-seen ts, state, details) awaiting a second sighting.
        self._pending: tuple[tuple[Any, ...], float, str, dict[str, Any]] | None = None
        self._pruned_on: _dt.date | None = None
        self._write_failing = False

    @property
    def directory(self) -> Path:
        return self._directory if self._directory is not None else states_dir()

    @property
    def state(self) -> str | None:
        """The last state written (None before :meth:`start`)."""
        with self._lock:
            return self._state

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Write ``serve_started``, then poll on a daemon thread."""
        with self._lock:
            if self._thread is not None:
                return
            self._transition(STATE_SERVE_STARTED, {}, self._clock())
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="axol-state-log", daemon=True
            )
            self._thread.start()

    def shutdown(self) -> None:
        """Stop polling and write ``serve_stopped``. Safe to call twice."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(2.0, 2 * self._interval_s))
        with self._lock:
            if self._thread is None or self._state == STATE_SERVE_STOPPED:
                return
            self._transition(STATE_SERVE_STOPPED, {}, self._clock())
            self._pending = None

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.poll_once()

    # -- sampling ------------------------------------------------------------

    def _sample(self) -> tuple[str, dict[str, Any]]:
        runner_session = self._runner.current() if self._runner is not None else None
        sessions = self._manager.list() if self._manager is not None else []
        try:
            terminal = self._terminal_teleop()
        except Exception:  # noqa: BLE001 - a bad marker must not stop logging
            terminal = None
        robot_status = self._robot.status() if self._robot is not None else None
        return classify(robot_status, runner_session, sessions, terminal)

    def poll_once(self) -> None:
        """Take one sample and log it if the state changed."""
        now = self._clock()
        try:
            state, details = self._sample()
        except Exception as exc:  # noqa: BLE001 - never break the server
            _logger.debug("state log sample failed: %s", exc)
            return
        identity = _identity(state, details)
        with self._lock:
            if self._state == STATE_SERVE_STOPPED:
                return
            if identity == self._identity:
                self._pending = None
                return
            if details.get("source") is not None:
                # Operations are explicit events: no debounce.
                self._pending = None
                self._transition(state, details, now)
                return
            pending = self._pending
            if pending is not None and pending[0] == identity:
                self._pending = None
                # Timestamp the change at its first sighting, with the
                # details from then.
                self._transition(pending[2], pending[3], pending[1])
                return
            self._pending = (identity, now, state, details)

    # -- writing -------------------------------------------------------------

    def _transition(self, state: str, details: dict[str, Any], ts: float) -> None:
        """Record ``state`` as current from ``ts`` and append it. Lock held."""
        previous = self._state
        record: dict[str, Any] = {
            "t": _local(ts).isoformat(timespec="seconds"),
            "ts": round(ts, 3),
            "state": state,
            "prev": previous,
        }
        if previous is not None and self._since is not None:
            record["prevDurationS"] = round(max(0.0, ts - self._since), 1)
        record.update(details)
        self._state = state
        self._identity = _identity(state, details)
        self._since = ts
        self._append(record, ts)

    def _append(self, record: dict[str, Any], ts: float) -> None:
        day = _local(ts).date()
        directory = self.directory
        try:
            if not directory.exists():
                directory.mkdir(parents=True, exist_ok=True)
                adopt_state_file(directory.parent)
                adopt_state_file(directory)
            path = directory / f"{day.isoformat()}.jsonl"
            created = not path.exists()
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            if created:
                adopt_state_file(path)
        except OSError as exc:
            if not self._write_failing:
                _logger.warning(
                    "could not write robot state log in %s: %s", directory, exc
                )
            self._write_failing = True
            return
        self._write_failing = False
        if self._pruned_on != day:
            self._pruned_on = day
            self._prune(directory, day)

    def _prune(self, directory: Path, today: _dt.date) -> None:
        cutoff = today - _dt.timedelta(days=self._retention_days)
        try:
            candidates = list(directory.glob("*.jsonl"))
        except OSError:
            return
        for path in candidates:
            try:
                day = _dt.date.fromisoformat(path.stem)
            except ValueError:
                continue
            if day < cutoff:
                try:
                    path.unlink()
                except OSError as exc:
                    _logger.debug("could not prune %s: %s", path, exc)
