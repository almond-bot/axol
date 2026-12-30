"""The relay's camera watch: a camera that stops is released, then reopened.

Fakes stand in for the gst cameras and for the relay subprocess. They act
the way a ZED X camera does after ``nvargus-daemon`` restarts: frames stop
(or ``grab()`` fails), the first reopens fail while the daemon comes back,
and a release can hang while the ZED SDK holds the camera.
"""

from __future__ import annotations

import multiprocessing
import multiprocessing.connection
import os
import signal
import threading
import time
from typing import Any

import pytest

from almond_axol.video import video_proc
from almond_axol.video.camera_watch import (
    FAILED,
    FAILED_MESSAGE,
    LIVE,
    RECONNECTING,
    RECONNECTING_MESSAGE,
    RESTARTING_MESSAGE,
    CameraWatch,
)

BACKOFF = (0.05, 0.1, 0.2)


class _Cam:
    """A camera that stops when told, and fails its first ``fail_reopens``."""

    def __init__(self, name: str, log: list[tuple[str, str, float]]) -> None:
        self.name = name
        self.log = log
        self.problem: str | None = None
        self.fail_reopens = 0
        self.release_blocks = threading.Event()
        self.release_blocks.set()
        self.reopen_s = 0.0
        self.open = True

    def frame_problem(self, now: float) -> str | None:
        return self.problem if self.open else None

    def release(self) -> None:
        self.log.append((self.name, "release", time.monotonic()))
        self.release_blocks.wait()
        self.open = False

    def reopen(self) -> None:
        self.log.append((self.name, "reopen", time.monotonic()))
        if self.reopen_s:
            time.sleep(self.reopen_s)
        if self.fail_reopens > 0:
            self.fail_reopens -= 1
            raise RuntimeError("Connecting to nvargus-daemon failed")
        self.log.append((self.name, "open", time.monotonic()))
        self.problem = None
        self.open = True


class _Reports:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str | None]] = []
        self.changed = threading.Condition()

    def __call__(self, name: str, state: str, message: str | None) -> None:
        with self.changed:
            self.items.append((name, state, message))
            self.changed.notify_all()

    def wait_for(self, name: str, state: str, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        with self.changed:
            while (name, state) not in [(n, s) for n, s, _ in self.items]:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"{name} never became {state}: {self.items}")
                self.changed.wait(left)

    def states(self, name: str) -> list[str]:
        return [s for n, s, _ in self.items if n == name]


def _watch(cams: dict[str, _Cam], reports: _Reports, **kw: Any) -> CameraWatch:
    kw.setdefault("backoff_s", BACKOFF)
    kw.setdefault("release_timeout_s", 1.0)
    return CameraWatch(cams, reports, **kw)


def _steps(log: list, name: str) -> list[str]:
    return [step for n, step, _ in log if n == name]


def test_a_stopped_camera_is_released_then_reopened_with_backoff() -> None:
    log: list = []
    cam = _Cam("overhead", log)
    reports = _Reports()
    watch = _watch({"overhead": cam}, reports)
    assert watch.check() == []
    cam.problem = "no new frame for 3.1 s"
    cam.fail_reopens = 2  # nvargus-daemon is still restarting
    assert watch.check() == ["overhead"]
    # It says so at once, before anything is torn down.
    assert reports.items[0] == ("overhead", RECONNECTING, RECONNECTING_MESSAGE)
    reports.wait_for("overhead", LIVE)
    assert _steps(log, "overhead") == ["release", "reopen", "reopen", "reopen", "open"]
    # Each reopen waited at least the next backoff delay after the last step.
    times = [t for n, step, t in log if n == "overhead" and step != "open"]
    gaps = [b - a for a, b in zip(times, times[1:])]
    for gap, delay in zip(gaps, BACKOFF):
        assert gap >= delay * 0.9
    assert reports.states("overhead") == [RECONNECTING, LIVE]
    assert watch.state("overhead") == LIVE
    watch.stop()


def test_a_check_while_recovering_starts_nothing_twice() -> None:
    log: list = []
    cam = _Cam("overhead", log)
    cam.reopen_s = 0.2
    reports = _Reports()
    watch = _watch({"overhead": cam}, reports)
    cam.problem = "pipeline error"
    assert watch.check() == ["overhead"]
    assert watch.check() == []
    assert watch.recovering() == ["overhead"]
    reports.wait_for("overhead", LIVE)
    assert _steps(log, "overhead").count("release") == 1
    watch.stop()


def test_the_camera_recovers_from_several_argus_restarts_in_a_row() -> None:
    log: list = []
    cam = _Cam("left_arm", log)
    reports = _Reports()
    watch = _watch({"left_arm": cam}, reports)
    for _ in range(3):
        cam.problem = "no new frame for 3.0 s"
        cam.fail_reopens = 1
        assert watch.check() == ["left_arm"]
        deadline = time.monotonic() + 5.0
        while watch.recovering() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert watch.state("left_arm") == LIVE
    assert reports.states("left_arm") == [RECONNECTING, LIVE] * 3
    watch.stop()


def test_the_watch_thread_catches_a_stop_within_its_check_period() -> None:
    log: list = []
    cam = _Cam("overhead", log)
    reports = _Reports()
    watch = _watch({"overhead": cam}, reports, check_s=0.05)
    watch.start()
    try:
        cam.problem = "no new frame for 3.0 s"
        stopped = time.monotonic()
        reports.wait_for("overhead", RECONNECTING, timeout=1.0)
        assert time.monotonic() - stopped < 0.5
        reports.wait_for("overhead", LIVE)
    finally:
        watch.stop()


def test_reopens_run_one_camera_at_a_time() -> None:
    log: list = []
    cams = {name: _Cam(name, log) for name in ("overhead", "left_arm", "right_arm")}
    reports = _Reports()
    watch = _watch(cams, reports, backoff_s=(0.01,))
    for cam in cams.values():
        cam.reopen_s = 0.1
        cam.problem = "the pipeline stopped"
    assert sorted(watch.check()) == sorted(cams)
    for name in cams:
        reports.wait_for(name, LIVE)
    spans = sorted((t, step) for _n, step, t in log if step in ("reopen", "open"))
    # reopen/open alternate: no reopen starts before the last one finished.
    assert [s for _t, s in spans] == ["reopen", "open"] * 3
    watch.stop()


def test_a_release_that_hangs_restarts_the_relay() -> None:
    log: list = []
    cam = _Cam("overhead", log)
    cam.release_blocks.clear()  # the ZED SDK holds the camera
    reports = _Reports()
    stuck: list[str] = []
    done = threading.Event()

    def on_stuck(name: str) -> None:
        stuck.append(name)
        done.set()

    watch = _watch({"overhead": cam}, reports, release_timeout_s=0.1, on_stuck=on_stuck)
    cam.problem = "no new frame for 3.0 s"
    watch.check()
    assert done.wait(2.0)
    assert stuck == ["overhead"] and watch.stuck == "overhead"
    # Nothing tried to open the sensor the old session still held.
    assert "reopen" not in _steps(log, "overhead")
    # And the watch stopped: the relay is about to go.
    assert watch.check() == []
    cam.release_blocks.set()


def test_a_release_that_hangs_without_a_restart_reports_failed() -> None:
    log: list = []
    cam = _Cam("overhead", log)
    cam.release_blocks.clear()
    reports = _Reports()
    watch = _watch({"overhead": cam}, reports, release_timeout_s=0.1)
    cam.problem = "no new frame for 3.0 s"
    watch.check()
    reports.wait_for("overhead", FAILED, timeout=2.0)
    assert reports.items[-1] == ("overhead", FAILED, FAILED_MESSAGE)
    # A failed camera isn't retried by later checks.
    assert watch.check() == []
    cam.release_blocks.set()
    watch.stop()


def test_reopens_that_keep_failing_restart_the_relay() -> None:
    log: list = []
    cam = _Cam("right_arm", log)
    cam.fail_reopens = 99
    reports = _Reports()
    done = threading.Event()
    watch = _watch(
        {"right_arm": cam},
        reports,
        backoff_s=(0.01,),
        max_failures=3,
        on_stuck=lambda name: done.set(),
    )
    cam.problem = "no new frame for 3.0 s"
    watch.check()
    assert done.wait(2.0)
    assert _steps(log, "right_arm") == ["release", "reopen", "reopen", "reopen"]


def test_reopens_keep_trying_when_the_relay_cannot_restart() -> None:
    log: list = []
    cam = _Cam("right_arm", log)
    cam.fail_reopens = 5
    reports = _Reports()
    watch = _watch({"right_arm": cam}, reports, backoff_s=(0.01,), max_failures=2)
    cam.problem = "no new frame for 3.0 s"
    watch.check()
    reports.wait_for("right_arm", LIVE)
    assert _steps(log, "right_arm").count("reopen") == 6
    watch.stop()


def test_stop_ends_a_recovery_between_its_steps() -> None:
    log: list = []
    cam = _Cam("overhead", log)
    reports = _Reports()
    watch = _watch({"overhead": cam}, reports, backoff_s=(0.5,))
    cam.problem = "no new frame for 3.0 s"
    watch.check()
    time.sleep(0.1)
    watch.stop()
    time.sleep(0.6)
    assert _steps(log, "overhead") == ["release"]


# -- in the relay process ------------------------------------------------------------


class _StatusConn:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    def send(self, msg: Any) -> None:
        self.sent.append(msg)


class _Writer:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_the_relay_sends_camera_states_and_exits_for_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list = []
    cam = _Cam("overhead", log)
    cam.release_blocks.clear()
    status = _StatusConn()
    writer = _Writer()
    exits: list[int] = []
    exited = threading.Event()

    def fake_exit(code: int) -> None:
        exits.append(code)
        exited.set()

    monkeypatch.setattr(video_proc.os, "_exit", fake_exit)
    # Only cameras that can report their health are watched.
    watch = video_proc._start_camera_watch(
        {"overhead": cam, "sdk": object()},
        status,  # type: ignore[arg-type]
        [writer],
        restartable=True,
    )
    try:
        watch._release_timeout_s = 0.1
        cam.problem = "no new frame for 3.0 s"
        assert exited.wait(3.0)
        assert exits == [video_proc.EXIT_RESTART]
        # The shared-memory blocks were let go before the exit.
        assert writer.closed
        assert status.sent[0] == (
            "camera",
            "overhead",
            RECONNECTING,
            RECONNECTING_MESSAGE,
        )
    finally:
        watch.stop()
        cam.release_blocks.set()


# -- in the parent ---------------------------------------------------------------------


class _Proc:
    def __init__(self, ready: tuple | None) -> None:
        self.ready = ready
        self.started = False
        self.alive = False
        self.exitcode: int | None = None
        self.sentinel = object()

    def start(self) -> None:
        self.started = True
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout: float | None = None) -> None:
        pass

    def terminate(self) -> None:
        self.alive = False

    def kill(self) -> None:
        self.alive = False


class _Conn:
    def __init__(self, proc: _Proc | None = None) -> None:
        self.proc = proc
        self.closed = False
        self.sent: list[Any] = []

    def poll(self, _timeout: float = 0.0) -> bool:
        return self.proc is not None and self.proc.ready is not None

    def recv(self) -> Any:
        assert self.proc is not None and self.proc.ready is not None
        msg, self.proc.ready = self.proc.ready, None
        return msg

    def send(self, msg: Any) -> None:
        self.sent.append(msg)

    def close(self) -> None:
        self.closed = True


def _relay(sources: list[str]) -> video_proc.VideoRelayProcess:
    relay = video_proc.VideoRelayProcess.__new__(video_proc.VideoRelayProcess)
    relay._cameras = {"overhead": {}, "left_arm": {}, "right_arm": {}}
    relay._want_raw = False
    relay._lock = threading.Lock()
    relay._state_lock = threading.Lock()
    relay._shutdown_requested = threading.Event()
    relay._conn = _Conn()
    relay._status_conn = _Conn()
    relay._proc = _Proc(None)
    relay._raw_cond = None
    relay._preview_alive = None
    relay.sources = list(sources)
    relay.preview = None
    relay.depth_meta, relay.depth_sources = [], []
    relay.camera_states = {}
    relay.on_camera_states = None
    relay.on_depth_sources = None
    return relay


def test_the_parent_passes_on_camera_states() -> None:
    relay = _relay(["overhead_sbs"])
    seen: list[dict] = []
    relay.on_camera_states = seen.append
    relay._handle_status(("camera", "left_arm", RECONNECTING, RECONNECTING_MESSAGE))
    assert relay.camera_states == {
        "left_arm": {"state": RECONNECTING, "message": RECONNECTING_MESSAGE}
    }
    relay._handle_status(("camera", "left_arm", LIVE, None))
    assert relay.camera_states == {}
    assert seen[-1] == {}
    relay._handle_status(("not", "a", "state"))
    assert len(seen) == 2


def test_the_parent_starts_a_new_relay_with_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_proc, "_RESTART_BACKOFF_S", (0.05, 0.1))
    resets: list[float] = []
    monkeypatch.setattr(
        video_proc, "_reset_camera_stack", lambda: resets.append(time.monotonic())
    )
    wanted = ["left_arm", "overhead_sbs", "right_arm"]
    depth = [{"slot": "overhead", "shm_name": "axdm_new"}]
    # The first new relay comes up before nvargus-daemon: a camera is missing.
    procs = [
        _Proc(("ready", ["overhead_sbs"], {}, {}, None, [])),
        _Proc(("ready", wanted, {}, {}, None, depth)),
    ]
    spawned: list[float] = []

    relay = _relay(wanted)
    old_conn, old_proc = relay._conn, relay._proc

    def spawn() -> tuple:
        spawned.append(time.monotonic())
        proc = procs[len(spawned) - 1]
        return _Conn(proc), _Conn(), _Conn(), _Conn(), proc

    relay._spawn = spawn  # type: ignore[method-assign]
    attached: list[Any] = []
    relay._attach_depth = lambda meta: (  # type: ignore[method-assign]
        attached.append(meta),
        setattr(relay, "depth_sources", ["spec"]),
    )
    states: list[dict] = []
    depth_seen: list[list] = []
    relay.on_camera_states = states.append
    relay.on_depth_sources = depth_seen.append

    started = time.monotonic()
    assert relay._restart(-11) is True
    # Waited the first delay, then the second after the short relay.
    assert spawned[0] - started >= 0.05 * 0.9
    assert spawned[1] - spawned[0] >= 0.1 * 0.9
    # After the short relay, the camera stack was reset once (it returned
    # nothing true here, so no extra settle), between the two spawns.
    assert len(resets) == 1 and spawned[0] <= resets[0] <= spawned[1]
    # The short relay was stopped, the full one adopted.
    assert procs[0].alive is False
    assert relay._proc is procs[1] and relay._conn is not old_conn
    assert old_conn.closed and old_proc is not relay._proc
    assert relay.sources == wanted
    assert attached == [depth]
    assert depth_seen == [["spec"]]
    # Every camera read "Restarting the cameras." until the new relay was up.
    assert states[0] == {
        name: {"state": RECONNECTING, "message": RESTARTING_MESSAGE}
        for name in ("overhead", "left_arm", "right_arm")
    }
    assert states[-1] == {}


@pytest.mark.parametrize("exitcode", [0, 1, -2, -9, -15, None])
def test_a_relay_stopped_on_purpose_is_not_restarted(exitcode: int | None) -> None:
    # Stop's SIGINT, the serve watchdog's SIGKILL, a normal exit: a new
    # relay would take the cameras back from a stopping operation.
    relay = _relay(["overhead"])
    relay._spawn = lambda: pytest.fail("must not spawn")  # type: ignore[method-assign]
    assert relay._restart(exitcode) is False


class _DyingProc(_Proc):
    """A relay whose pipe closed: its exit code reads None for ``late`` reads.

    A process's pipes close before it can be reaped, so the parent sees the
    sentinel first. ``code`` None is an exit code that never comes.
    """

    def __init__(self, code: int | None, late: int = 3) -> None:
        super().__init__(None)
        self._code, self._late = code, late
        self.reads = 0
        self.sentinel, self._write = os.pipe()
        os.close(self._write)  # the read end is ready from here on

    @property
    def exitcode(self) -> int | None:
        self.reads += 1
        return self._code if self.reads > self._late else None

    @exitcode.setter
    def exitcode(self, _value: int | None) -> None:
        pass

    def close(self) -> None:
        os.close(self.sentinel)


def _supervise(relay: video_proc.VideoRelayProcess, proc: _DyingProc) -> list:
    """Run the supervisor on ``proc``; the exit codes it acted on."""
    relay._proc, relay._status_conn = proc, None
    acted: list[int | None] = []
    relay._restart = lambda code: acted.append(code) or False  # type: ignore[method-assign]
    thread = threading.Thread(target=relay._supervise)
    thread.start()
    thread.join(5.0)
    try:
        assert not thread.is_alive()
    finally:
        relay._shutdown_requested.set()
        thread.join(5.0)
        proc.close()
    return acted


def test_a_crashed_relay_is_restarted_when_its_exit_code_comes_late() -> None:
    # A relay the camera libraries took down (SIGSEGV after a GPU fault): the
    # supervisor acts on the crash, not on the None it reads first.
    proc = _DyingProc(-signal.SIGSEGV)
    assert _supervise(_relay(["overhead"]), proc) == [-signal.SIGSEGV]
    assert proc.reads > 3


def test_a_stopped_relay_is_not_taken_for_a_crash_when_its_exit_code_comes_late() -> (
    None
):
    assert _supervise(_relay(["overhead"]), _DyingProc(-signal.SIGINT)) == [
        -signal.SIGINT
    ]


def test_the_wait_for_an_exit_code_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_proc, "_EXIT_CODE_WAIT_S", 0.1)
    started = time.monotonic()
    assert _supervise(_relay(["overhead"]), _DyingProc(None)) == [None]
    assert 0.1 * 0.9 <= time.monotonic() - started < 2.0


def test_shutdown_ends_the_wait_for_an_exit_code() -> None:
    relay = _relay(["overhead"])
    proc = _DyingProc(None)
    result: list[int | None] = []
    thread = threading.Thread(target=lambda: result.append(relay._exit_code(proc)))
    thread.start()
    time.sleep(0.05)
    relay._shutdown_requested.set()
    thread.join(1.0)
    proc.close()
    assert result == [None]


def test_a_real_crashed_process_gives_its_signal() -> None:
    # The real thing: a child that dies of SIGSEGV with threads running. Its
    # exit code is the signal however early the parent looks.
    ctx = multiprocessing.get_context("spawn")
    relay = _relay(["overhead"])
    for _ in range(3):
        proc = ctx.Process(target=_crash_with_threads, daemon=True)
        proc.start()
        multiprocessing.connection.wait([proc.sentinel])
        assert relay._exit_code(proc) == -signal.SIGSEGV


def _crash_with_threads() -> None:
    for _ in range(40):
        threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
    time.sleep(0.05)
    os.kill(os.getpid(), signal.SIGSEGV)


def test_a_recording_relay_is_not_restarted() -> None:
    relay = _relay(["overhead"])
    relay._want_raw = True
    relay._spawn = lambda: pytest.fail("must not spawn")  # type: ignore[method-assign]
    assert relay._restart(75) is False


def test_shutdown_stops_a_restart_under_way(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_proc, "_RESTART_BACKOFF_S", (5.0,))
    relay = _relay(["overhead"])
    relay._spawn = lambda: pytest.fail("must not spawn")  # type: ignore[method-assign]
    result: list[bool] = []
    thread = threading.Thread(target=lambda: result.append(relay._restart(75)))
    thread.start()
    time.sleep(0.05)
    relay._shutdown_requested.set()
    thread.join(1.0)
    assert result == [False]


def test_a_relay_that_opens_every_camera_first_time_resets_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_proc, "_RESTART_BACKOFF_S", (0.01,))
    monkeypatch.setattr(
        video_proc, "_reset_camera_stack", lambda: pytest.fail("must not reset")
    )
    wanted = ["left_arm", "overhead_sbs", "right_arm"]
    proc = _Proc(("ready", wanted, {}, {}, None, []))
    relay = _relay(wanted)
    relay._spawn = lambda: (_Conn(proc), _Conn(), _Conn(), _Conn(), proc)  # type: ignore[method-assign]
    relay._attach_depth = lambda meta: None  # type: ignore[method-assign]
    assert relay._restart(75) is True
    assert relay._proc is proc


def test_cameras_that_stay_down_get_one_camera_stack_reset_then_its_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A wedged camera link: new relays keep missing a camera until the
    # camera drivers are reloaded. One reset per restart, then the settle.
    monkeypatch.setattr(video_proc, "_RESTART_BACKOFF_S", (0.01, 0.01, 0.01, 0.01))
    monkeypatch.setattr(video_proc._camera_stack, "SETTLE_S", 0.2)
    resets: list[float] = []

    def reset() -> bool:
        resets.append(time.monotonic())
        return True

    monkeypatch.setattr(video_proc, "_reset_camera_stack", reset)
    wanted = ["left_arm", "overhead_sbs", "right_arm"]
    short = ("ready", ["overhead_sbs"], {}, {}, None, [])
    procs = [_Proc(short), _Proc(short), _Proc(("ready", wanted, {}, {}, None, []))]
    spawned: list[float] = []
    relay = _relay(wanted)

    def spawn() -> tuple:
        spawned.append(time.monotonic())
        proc = procs[len(spawned) - 1]
        return _Conn(proc), _Conn(), _Conn(), _Conn(), proc

    relay._spawn = spawn  # type: ignore[method-assign]
    relay._attach_depth = lambda meta: None  # type: ignore[method-assign]
    assert relay._restart(75) is True
    assert len(spawned) == 3 and relay._proc is procs[2]
    # Reset once, after the first failed relay, and before the next spawn,
    # which waited the settle rather than the short backoff.
    assert len(resets) == 1
    assert spawned[0] <= resets[0] <= spawned[1]
    assert spawned[1] - resets[0] >= 0.2 * 0.9
    # The failed relays were stopped before the reset: none holds a camera.
    assert procs[0].alive is False and procs[1].alive is False
