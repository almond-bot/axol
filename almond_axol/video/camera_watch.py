"""Reopen a relay camera that stopped delivering frames.

The video relay (:mod:`almond_axol.video.video_proc`) owns the ZED cameras
through ``zedsrc`` / ``zedxonesrc`` pipelines. When an Argus capture fails on
a Jetson, Stereolabs' ``zed_x_daemon`` restarts ``nvargus-daemon``. Every
capture session in the relay dies with it. The ZED SDK then retries inside
``grab()`` and either keeps failing or comes back in a state that delivers
no frames, or frames whose timestamps no longer line up. The pipeline itself
stays PLAYING, so nothing downstream notices.

:class:`CameraWatch` checks each camera's
:meth:`~almond_axol.video.gst_zed._GstPipelineBase.frame_problem` every
:data:`CHECK_S`. A camera with a problem is recovered on a thread of its own:

1. Report it ``reconnecting``.
2. Release it: the pipeline goes to NULL, ``zedsrc`` closes its ZED camera
   and so its Argus session. That is what frees the sensor ("Device 0 is in
   use" is a reopen that raced a session nobody closed). The release runs on
   a helper thread and may take :data:`RELEASE_TIMEOUT_S`.
3. Wait the next :data:`REOPEN_BACKOFF_S` delay (``nvargus-daemon`` takes a
   few seconds to come back), then reopen. Reopens run one camera at a time,
   the way the relay opened them at start.
4. Report it ``live`` again, or try again after the next, longer delay.

A release that doesn't finish, or :data:`MAX_REOPEN_FAILURES` failed reopens
in a row, means this process can't get the camera back (its Argus client
may be beyond repair). ``on_stuck`` is called then: the relay exits and its
parent starts a fresh one, which is what restarting Teleop used to do by
hand. Without ``on_stuck`` the watch keeps trying at the longest delay, or
reports the camera ``failed`` when it can't even release it.

The watch runs in the relay process, on its own threads, so nothing here can
hold up the robot's control loop or the relay's WebRTC event loop.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

_logger = logging.getLogger(__name__)

# How often every camera's health is checked (s).
CHECK_S = 0.5
# How long releasing a stopped camera may take before the relay gives up on
# it (s). Closing a ZED X camera normally takes well under a second; the SDK
# can hold it while it retries the camera inside grab().
RELEASE_TIMEOUT_S = 10.0
# Delays before each reopen attempt (s); the last one repeats. The first
# gives nvargus-daemon time to restart (zed_x_daemon restarts it after the
# failure that stopped the camera).
REOPEN_BACKOFF_S = (2.0, 4.0, 8.0, 15.0, 30.0)
# Failed reopens in a row before the relay restarts as a whole.
MAX_REOPEN_FAILURES = 3

# Camera states, as the scene status shows them.
LIVE = "live"
RECONNECTING = "reconnecting"
FAILED = "failed"

# Operator-facing lines for those states.
RECONNECTING_MESSAGE = "This camera stopped sending images. Reconnecting."
RESTARTING_MESSAGE = "Restarting the cameras."
FAILED_MESSAGE = "This camera can't reconnect. Stop and start the operation."

Report = Callable[[str, str, "str | None"], None]


class CameraWatch:
    """Watch ``cameras`` and reopen any that stops delivering.

    ``cameras`` maps a camera name to an object with ``frame_problem(now)``,
    ``release()`` and ``reopen()`` (a :class:`~almond_axol.video.gst_zed`
    camera). ``report(name, state, message)`` is called on every state
    change. ``clock`` must be the clock ``frame_problem`` takes
    (``time.perf_counter``).
    """

    def __init__(
        self,
        cameras: Mapping[str, Any],
        report: Report,
        on_stuck: Callable[[str], None] | None = None,
        *,
        check_s: float = CHECK_S,
        release_timeout_s: float = RELEASE_TIMEOUT_S,
        backoff_s: tuple[float, ...] = REOPEN_BACKOFF_S,
        max_failures: int = MAX_REOPEN_FAILURES,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not backoff_s:
            raise ValueError("backoff_s needs at least one delay")
        self._cameras = dict(cameras)
        self._report = report
        self._on_stuck = on_stuck
        self._check_s = float(check_s)
        self._release_timeout_s = float(release_timeout_s)
        self._backoff_s = tuple(float(d) for d in backoff_s)
        self._max_failures = max(1, int(max_failures))
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._open_lock = threading.Lock()
        self._states = {name: LIVE for name in self._cameras}
        self._workers: dict[str, threading.Thread] = {}
        self._thread: threading.Thread | None = None
        self.stuck: str | None = None
        """The camera ``on_stuck`` was called for, if any."""

    # -- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        """Check the cameras every ``check_s`` on a daemon thread."""
        if self._thread is not None or not self._cameras:
            return
        self._thread = threading.Thread(
            target=self._run, name="relay-camera-watch", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        """Stop checking and stop any recovery between its steps.

        A release or reopen already under way finishes on its own thread
        (they are daemon threads and can't be interrupted).
        """
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.wait(self._check_s):
            try:
                self.check()
            except Exception:  # noqa: BLE001 - the watch must keep running
                _logger.exception("camera watch: check failed")

    # -- state -----------------------------------------------------------------

    def state(self, name: str) -> str:
        with self._lock:
            return self._states[name]

    def recovering(self) -> list[str]:
        """Names of the cameras being recovered now."""
        with self._lock:
            return [n for n, t in self._workers.items() if t.is_alive()]

    def _set(self, name: str, state: str, message: str | None) -> None:
        with self._lock:
            if self._states.get(name) == state:
                return
            self._states[name] = state
        try:
            self._report(name, state, message)
        except Exception:  # noqa: BLE001 - reporting must not stop recovery
            _logger.exception("camera watch: report for %s failed", name)

    # -- checking --------------------------------------------------------------

    def check(self, now: float | None = None) -> list[str]:
        """Check every camera once; start recovering the ones that stopped.

        Returns the names whose recovery this call started.
        """
        if self._stop.is_set():
            return []
        now = self._clock() if now is None else now
        started: list[str] = []
        for name, cam in self._cameras.items():
            with self._lock:
                busy = name in self._workers or self._states[name] == FAILED
            if busy:
                continue
            try:
                problem = cam.frame_problem(now)
            except Exception as exc:  # noqa: BLE001 - treat as stopped
                problem = f"its health check failed ({exc})"
            if problem is None:
                continue
            _logger.warning(
                "camera watch: %s stopped (%s); releasing and reopening it",
                name,
                problem,
            )
            self._set(name, RECONNECTING, RECONNECTING_MESSAGE)
            worker = threading.Thread(
                target=self._recover,
                args=(name, cam),
                name=f"relay-recover-{name}",
                daemon=True,
            )
            with self._lock:
                self._workers[name] = worker
            worker.start()
            started.append(name)
        return started

    # -- recovery --------------------------------------------------------------

    def _recover(self, name: str, cam: Any) -> None:
        try:
            if not self._release(name, cam):
                return
            failures = 0
            while True:
                delay = self._backoff_s[min(failures, len(self._backoff_s) - 1)]
                if self._stop.wait(delay):
                    return
                with self._open_lock:
                    if self._stop.is_set():
                        return
                    started = time.monotonic()
                    try:
                        cam.reopen()
                    except Exception as exc:  # noqa: BLE001 - try again later
                        failures += 1
                        _logger.warning(
                            "camera watch: reopening %s failed (attempt %d, "
                            "%.1f s): %s",
                            name,
                            failures,
                            time.monotonic() - started,
                            exc,
                        )
                    else:
                        _logger.info(
                            "camera watch: %s is streaming again (%.1f s to reopen)",
                            name,
                            time.monotonic() - started,
                        )
                        self._set(name, LIVE, None)
                        return
                if failures >= self._max_failures and self._on_stuck is not None:
                    self._give_up(name, f"{failures} reopens failed")
                    return
        finally:
            with self._lock:
                self._workers.pop(name, None)

    def _release(self, name: str, cam: Any) -> bool:
        """Release ``cam`` within the timeout. False: it is stuck."""
        done = threading.Event()
        error: list[BaseException] = []

        def run() -> None:
            try:
                cam.release()
            except BaseException as exc:  # noqa: BLE001 - reported below
                error.append(exc)
            finally:
                done.set()

        threading.Thread(target=run, name=f"relay-release-{name}", daemon=True).start()
        if not done.wait(self._release_timeout_s):
            self._give_up(
                name, f"releasing it took longer than {self._release_timeout_s:.0f} s"
            )
            return False
        if error:
            # The pipeline is gone either way; the reopen builds a new one.
            _logger.warning("camera watch: releasing %s: %s", name, error[0])
        return True

    def _give_up(self, name: str, why: str) -> None:
        if self._on_stuck is None:
            _logger.error(
                "camera watch: %s can't be recovered in this process (%s)", name, why
            )
            self._set(name, FAILED, FAILED_MESSAGE)
            return
        _logger.error(
            "camera watch: %s can't be recovered in this process (%s); "
            "restarting the camera relay",
            name,
            why,
        )
        self.stuck = name
        self._stop.set()
        try:
            self._on_stuck(name)
        except Exception:  # noqa: BLE001 - nothing left to try here
            _logger.exception("camera watch: restarting the relay failed")
