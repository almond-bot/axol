"""Stream every connected ZED camera while another diagnostic runs.

The arm cycle (``diag.arm-cycle``) runs this alongside its sweeps to catch a
camera link that drops when the arms move: a GMSL cable pinched or pulled at a
wrist stops the stream only at certain poses, which the 5-second
``diag.zed-cable`` check on a still robot never sees.

:class:`CameraStreamCheck` restarts the camera service, finds every connected
camera, and streams all of them in one ``gst-launch-1.0`` pipeline at
1920x1200 and 60 fps (the zed-gstreamer ``zedxonesrc`` / ``zedsrc`` sources
into ``fpsdisplaysink``, which reports each camera's frame rate every 2 s). A
watchdog thread fails the check at the first camera failure:

* once every camera has streamed, a camera that reports no frames for
  :data:`STALL_S` (or a pipeline that exits) is a *stream stop*: the pipeline
  is killed, nothing is restarted, and the check has failed;
* before that, a pipeline that exits, or that doesn't get frames from every
  camera within :data:`START_TIMEOUT_S`, is a *failed start*: it is retried
  after :data:`RETRY_DELAY_S`, and every :data:`FAILED_STARTS_BEFORE_RESTART`
  failed starts in a row also restart the camera service. Cameras that still
  haven't all streamed :data:`START_DEADLINE_S` after the check started fail
  it too.

The host diagnostic polls :attr:`CameraStreamCheck.failure` and stops its run
when it is set. A check that ends with the cameras not streaming (stopped
during a failed start) counts as failed as well, so the host can exit with an
error instead of a pass.

A follower on the kernel log (``dmesg -w``) collects the camera link's error
lines (sensor, deserializer and camera IMU errors), which show the instant a
link fails more precisely than the frame reports. The host diagnostic calls
:meth:`CameraStreamCheck.note_step` as it moves so each stream stop is tagged
with what the arms were doing.

:meth:`CameraStreamCheck.finish` stops everything and returns the report. It is
idempotent and fast (a few seconds at most), so the host calls it first on every
way out, including a stop from the control panel, which sends SIGINT and then
SIGTERM after a grace period. The child processes run in their own session so
that SIGINT doesn't stop them before the report is taken, and they are tied to
this process's life so a SIGKILL never leaves a pipeline holding the cameras.

The pure bookkeeping (:class:`StreamState`, the line parsers and
:func:`format_report`) takes explicit times so it can be tested without
cameras.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

TARGET_FPS = 60
# camera-resolution value for 1920x1200 on both zedxonesrc and zedsrc.
_HD1200 = 2
RESOLUTION_TEXT = "1920x1200"
# fpsdisplaysink report interval.
_REPORT_INTERVAL_MS = 2000

# A camera that reports no frames for this long has stopped streaming. The
# reports come every 2 s, so this is five missed reports.
STALL_S = 10.0
# Every camera must report frames this soon after the pipeline starts.
START_TIMEOUT_S = 30.0
# Wait before retrying a failed start.
RETRY_DELAY_S = 5.0
# This many failed starts in a row also restart the camera service.
FAILED_STARTS_BEFORE_RESTART = 3
# Every camera must have streamed this soon after the check starts, or the
# check fails (room for three failed starts and one service restart).
START_DEADLINE_S = 120.0
# A 2 s report below this rate counts as slow (90% of 60 fps).
SLOW_FPS = 54.0
# Reports this soon after a (re)start are warm-up and don't count as slow.
WARMUP_S = 6.0
# How long finish() waits for the pipeline to exit on SIGINT before SIGKILL.
_STOP_WAIT_S = 1.5
# Watchdog check interval.
_TICK_S = 1.0
_STOPPED_EARLY = "the test stopped before the cameras started streaming."

_FPS_RE = re.compile(
    r"GstFPSDisplaySink:cam(?P<serial>\d+): last-message = rendered: "
    r"(?P<rendered>\d+), dropped: \d+, current: (?P<fps>[\d.]+)"
)
_KERNEL_TS_RE = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\dT[\d:]+,\d+[+-]\d\d:\d\d) (?P<text>.*)$"
)
_CAMERA_DEVICE_RE = re.compile(
    r"zedx|max929|max9671|bmi088|spsc_bmi|tegra-capture|camrtc|nvcsi|vi5",
    re.IGNORECASE,
)
_ERROR_RE = re.compile(r"error|fail|timeout|timed out|no camera", re.IGNORECASE)
_PROBE_SERIAL_RE = re.compile(
    r"zedx (?P<dev>\S+): zedx_probe: Serial Number : (?P<serial>\d+)"
)


# -- line parsing -------------------------------------------------------------


def parse_fps_line(line: str) -> tuple[int, int, float] | None:
    """``(serial, frames rendered, current fps)`` from an fpsdisplaysink report."""
    m = _FPS_RE.search(line)
    if m is None:
        return None
    return int(m["serial"]), int(m["rendered"]), float(m["fps"])


def parse_kernel_line(line: str) -> tuple[float, str] | None:
    """``(epoch time, message)`` from a ``dmesg --time-format iso`` line."""
    m = _KERNEL_TS_RE.match(line.strip())
    if m is None:
        return None
    try:
        ts = datetime.fromisoformat(m["ts"].replace(",", ".")).timestamp()
    except ValueError:
        return None
    return ts, m["text"].strip()


def is_camera_error(message: str) -> bool:
    """Whether a kernel message is an error from the camera link."""
    return bool(_CAMERA_DEVICE_RE.search(message) and _ERROR_RE.search(message))


# -- bookkeeping ----------------------------------------------------------------


@dataclass
class StreamStop:
    """One time the stream stopped (or failed to start) and how it came back."""

    # Wall time of the first camera's last frame report (or of the failed
    # start when no camera had reported).
    at: float
    # (serial, wall time of its last report) for each camera that went quiet,
    # earliest first. Empty for a stop found as a failed start.
    order: list[tuple[int, float]]
    # Cameras still streaming when the pipeline was restarted.
    still_streaming: list[int]
    step: str | None
    failed_start: bool = False
    recovered_at: float | None = None
    service_restarts: int = 0
    failed_starts: int = 0
    # This stop failed the check, which ended the host's test.
    ended_test: bool = False


@dataclass
class CameraStats:
    serial: int
    kind: str
    frames: int = 0  # summed over every pipeline run
    run_frames: int = 0  # frames rendered in the current pipeline run
    lowest_fps: float | None = None
    slow: list[tuple[float, float]] = field(default_factory=list)  # (time, fps)
    last_report: float | None = None  # this pipeline run only


@dataclass
class KernelError:
    count: int
    first: float
    last: float


class StreamState:
    """Frame reports, stream stops and kernel errors for one check.

    Every method takes the wall time explicitly; :class:`CameraStreamCheck`
    feeds it from the pipeline and kernel log readers and calls :meth:`poll`
    from its watchdog.
    """

    def __init__(self, cameras: list[tuple[int, str]], started: float) -> None:
        self.started = started
        self.cameras = {s: CameraStats(s, kind) for s, kind in cameras}
        self.stops: list[StreamStop] = []
        self.kernel_errors: dict[str, KernelError] = {}
        self.devices: dict[int, str] = {}  # serial -> kernel sensor device
        self.steps: list[tuple[float, str]] = []
        self.run_started: float | None = None
        self.failed_in_a_row = 0
        self.service_restarts = 0
        # True once every camera has reported in one pipeline run.
        self.streamed = False
        # The stop that failed the check (see poll and close).
        self.failure: StreamStop | None = None

    # The host diagnostic's progress.
    def note_step(self, label: str, now: float) -> None:
        self.steps.append((now, label))

    def step_at(self, t: float) -> str | None:
        label = None
        for ts, text in self.steps:
            if ts > t:
                break
            label = text
        return label

    # Pipeline lifecycle.
    def pipeline_started(self, now: float) -> None:
        self.run_started = now
        for cam in self.cameras.values():
            cam.frames += cam.run_frames
            cam.run_frames = 0
            cam.last_report = None

    def on_report(self, serial: int, rendered: int, fps: float, now: float) -> None:
        cam = self.cameras.get(serial)
        if cam is None:
            return
        cam.run_frames = rendered
        cam.last_report = now
        everyone = all(c.last_report is not None for c in self.cameras.values())
        if everyone:
            self.streamed = True
        stop = self.open_stop()
        if stop is not None and everyone:
            stop.recovered_at = now
            self.failed_in_a_row = 0
        if self.run_started is not None and now - self.run_started < WARMUP_S:
            return
        if cam.lowest_fps is None or fps < cam.lowest_fps:
            cam.lowest_fps = fps
        if fps < SLOW_FPS:
            cam.slow.append((now, fps))

    def open_stop(self) -> StreamStop | None:
        if self.stops and self.stops[-1].recovered_at is None:
            return self.stops[-1]
        return None

    def poll(self, now: float, exited: bool) -> str | None:
        """What the watchdog should do now: ``"stop"``, ``"failed"`` or None.

        ``"stop"``: the check has failed (see :attr:`failure`) and the
        watchdog stops streaming. That is a streaming camera going quiet (or
        the pipeline exiting after every camera reported), or the cameras
        not all streaming by :data:`START_DEADLINE_S`. ``"failed"``: the
        pipeline exited, or timed out, before every camera reported, and is
        retried.
        """
        if self.run_started is None or self.failure is not None:
            return None
        reported = [c for c in self.cameras.values() if c.last_report is not None]
        everyone = len(reported) == len(self.cameras)
        quiet = [c for c in reported if now - c.last_report >= STALL_S]
        if everyone and (exited or quiet) and self.open_stop() is None:
            self._record_stop(now)
            self._fail(self.stops[-1])
            return "stop"
        if not self.streamed and now - self.started >= START_DEADLINE_S:
            stop = self.open_stop()
            if stop is None:
                stop = StreamStop(
                    at=self.started,
                    order=[],
                    still_streaming=[],
                    step=self.step_at(self.started),
                    failed_start=True,
                )
                self.stops.append(stop)
            self._fail(stop)
            return "stop"
        if quiet and not everyone:
            # Some cameras came back after a stop and then went quiet again
            # before the rest started: still part of the same recovery.
            return "failed"
        if exited or (not everyone and now - self.run_started >= START_TIMEOUT_S):
            return "failed"
        return None

    def _fail(self, stop: StreamStop) -> None:
        stop.ended_test = True
        self.failure = stop

    def close(self) -> None:
        """At the end of the check: cameras not streaming count as a failure."""
        stop = self.open_stop()
        if self.failure is None and stop is not None:
            self.failure = stop

    def _record_stop(self, now: float) -> None:
        reported = [
            (c.serial, c.last_report)
            for c in self.cameras.values()
            if c.last_report is not None
        ]
        quiet = sorted(
            ((s, t) for s, t in reported if now - t >= STALL_S), key=lambda x: x[1]
        )
        if not quiet:
            quiet = sorted(reported, key=lambda x: x[1])
        quiet_serials = {s for s, _ in quiet}
        at = quiet[0][1]
        self.stops.append(
            StreamStop(
                at=at,
                order=quiet,
                still_streaming=[s for s, _ in reported if s not in quiet_serials],
                step=self.step_at(at),
            )
        )

    def record_failed_start(self, now: float) -> bool:
        """Count a failed start; True when the camera service should restart."""
        stop = self.open_stop()
        if stop is None:
            stop = StreamStop(
                at=self.run_started or now,
                order=[],
                still_streaming=[],
                step=self.step_at(self.run_started or now),
                failed_start=True,
            )
            self.stops.append(stop)
        stop.failed_starts += 1
        self.failed_in_a_row += 1
        if self.failed_in_a_row >= FAILED_STARTS_BEFORE_RESTART:
            self.failed_in_a_row = 0
            return True
        return False

    def record_service_restart(self) -> None:
        self.service_restarts += 1
        stop = self.open_stop()
        if stop is not None:
            stop.service_restarts += 1

    # Kernel log.
    def on_kernel(self, ts: float, message: str) -> None:
        # The sensor probe lines name each camera's kernel device. They come
        # from the camera service restart just before the check starts, so
        # read them from the log history too.
        probe = _PROBE_SERIAL_RE.search(message)
        if probe is not None:
            self.devices[int(probe["serial"])] = probe["dev"]
            return
        if ts < self.started - 1.0 or not is_camera_error(message):
            return
        err = self.kernel_errors.get(message)
        if err is None:
            self.kernel_errors[message] = KernelError(1, ts, ts)
        else:
            err.count += 1
            err.last = ts

    def total_frames(self, serial: int) -> int:
        cam = self.cameras[serial]
        return cam.frames + cam.run_frames


# -- report ---------------------------------------------------------------------


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def _span(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {sec} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


def _kind_name(kind: str) -> str:
    return "ZED X" if kind == "stereo" else "ZED X One"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def failure_message(state: StreamState) -> str | None:
    """One sentence on why the check failed, or None while it hasn't."""
    stop = state.failure
    if stop is None:
        return None
    if stop.failed_start:
        return "The cameras didn't start streaming."
    where = f" during {stop.step}" if stop.step else ""
    return f"Camera {stop.order[0][0]} stopped streaming{where}."


def _describe_stop(stop: StreamStop, ended: float) -> str:
    when = f"{_clock(stop.at)}  "
    arm = f"Arm: {stop.step}. " if stop.step else ""
    if stop.failed_start:
        what = "The cameras didn't start streaming."
    else:
        first, first_t = stop.order[0]
        what = f"{first} stopped first"
        rest = [f"{s} {round(t - first_t)} s later" for s, t in stop.order[1:]]
        if rest:
            what += ", then " + ", ".join(rest)
        what += "."
        if stop.still_streaming:
            what += (
                " Still streaming: "
                + ", ".join(str(s) for s in stop.still_streaming)
                + "."
            )
    if stop.recovered_at is not None:
        back = f" Back after {_span(stop.recovered_at - stop.at)}"
    elif stop.ended_test:
        back = " The test stopped"
    else:
        back = f" Not back when the test ended ({_span(ended - stop.at)} later)"
    actions = []
    if stop.service_restarts:
        actions.append(_plural(stop.service_restarts, "camera service restart"))
    if stop.failed_starts:
        actions.append(_plural(stop.failed_starts, "failed start"))
    back += f" ({', '.join(actions)})." if actions else "."
    return when + arm + what + back


def format_report(state: StreamState, ended: float) -> list[str]:
    """The camera report as log lines."""
    lines = ["", "=== CAMERA CHECK ==="]
    n = len(state.cameras)
    lines.append(
        f"Streamed {_plural(n, 'camera')} at {RESOLUTION_TEXT}, {TARGET_FPS} fps "
        f"for {_span(ended - state.started)}."
    )
    stops_by_camera: dict[int, int] = {s: 0 for s in state.cameras}
    for stop in state.stops:
        for serial, _ in stop.order[:1]:
            stops_by_camera[serial] += 1
    for serial, cam in sorted(state.cameras.items()):
        device = state.devices.get(serial)
        where = f", {device}" if device else ""
        name = f"{serial} ({_kind_name(cam.kind)}{where})"
        lowest = (
            f"lowest {cam.lowest_fps:.0f} fps"
            if cam.lowest_fps is not None
            else "no frame rate reported"
        )
        lines.append(
            f"  {name}: {state.total_frames(serial):,} frames, {lowest}, "
            f"stopped first {_plural(stops_by_camera[serial], 'time')}."
        )

    slow = sum(len(c.slow) for c in state.cameras.values())
    if not state.stops and not slow and not state.kernel_errors:
        lines.append("No camera issues.")
        return lines

    if state.stops:
        lines.append(f"The stream stopped {_plural(len(state.stops), 'time')}:")
        lines.extend(f"  {_describe_stop(s, ended)}" for s in state.stops)
    if slow:
        lines.append(f"Slow frames (2 s windows below {SLOW_FPS:.0f} fps):")
        for serial, cam in sorted(state.cameras.items()):
            if not cam.slow:
                continue
            worst_t, worst = min(cam.slow, key=lambda x: x[1])
            lines.append(
                f"  {serial}: {_plural(len(cam.slow), 'window')}, lowest "
                f"{worst:.0f} fps at {_clock(worst_t)}."
            )
    if state.kernel_errors:
        lines.append("Kernel camera errors:")
        ordered = sorted(state.kernel_errors.items(), key=lambda kv: kv[1].first)
        for message, err in ordered:
            when = (
                _clock(err.first)
                if err.count == 1
                else f"{_clock(err.first)} to {_clock(err.last)}"
            )
            lines.append(f"  {err.count} x  {message}  ({when})")
    if state.open_stop() is not None:
        lines.append(
            "The cameras weren't streaming when the test ended. Restart the camera "
            "service before you use them."
        )
    return lines


# -- process management ------------------------------------------------------------


def _die_with_parent() -> None:
    """Child preexec: SIGKILL this child when the parent process dies (Linux)."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - best effort; finish() still stops it
        pass


def _spawn(argv: list[str]) -> subprocess.Popen[str]:
    # Own session: the control panel's SIGINT to our process group must not
    # stop the stream before finish() reads the report.
    return subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        preexec_fn=_die_with_parent,
    )


def _signal_group(proc: subprocess.Popen[str], sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _element_installed(element: str) -> bool:
    try:
        return (
            subprocess.run(
                ["gst-inspect-1.0", element],
                capture_output=True,
                timeout=20,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def pipeline_argv(cameras: list[tuple[int, str]]) -> list[str]:
    """``gst-launch-1.0`` argv streaming every camera into an fps reporter."""
    argv = ["gst-launch-1.0", "-v"]
    for serial, kind in cameras:
        if kind == "stereo":
            src = [
                "zedsrc",
                f"camera-sn={serial}",
                f"camera-resolution={_HD1200}",
                f"camera-fps={TARGET_FPS}",
                "stream-type=7",
                "depth-mode=0",
            ]
        else:
            src = [
                "zedxonesrc",
                f"camera-sn={serial}",
                f"camera-resolution={_HD1200}",
                f"camera-fps={TARGET_FPS}",
                "stream-type=1",
            ]
        argv += [
            *src,
            "!",
            "video/x-raw(memory:NVMM)",
            "!",
            "fpsdisplaysink",
            f"name=cam{serial}",
            "video-sink=fakesink",
            "text-overlay=false",
            "sync=false",
            f"fps-update-interval={_REPORT_INTERVAL_MS}",
        ]
    return argv


class CameraStreamCheck:
    """Stream every connected camera in the background and report problems.

    Call :meth:`start` (blocking, about 10 s: it restarts the camera service and
    finds the cameras), :meth:`note_step` as the host diagnostic moves, and
    :meth:`finish` on every way out. ``start`` never raises: when the check
    can't run it prints why and the host carries on without it.
    """

    def __init__(
        self,
        restart_service: Callable[[], None] | None = None,
        list_devices: Callable[[], list[dict[str, Any]]] | None = None,
        out_dir: Path | None = None,
        emit: Callable[[str], None] = print,
    ) -> None:
        self._restart_service = restart_service
        self._list_devices = list_devices
        self._out_dir = out_dir
        self._emit = emit
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._state: StreamState | None = None
        self._cameras: list[tuple[int, str]] = []
        self._pipeline: subprocess.Popen[str] | None = None
        self._kernel: subprocess.Popen[str] | None = None
        self._kernel_note: str | None = None
        self._watchdog: threading.Thread | None = None
        self._report: list[str] | None = None

    # -- public API ----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._state is not None and not self._stopping.is_set()

    def start(self) -> bool:
        """Restart the camera service, find the cameras and start streaming."""
        self._emit("Camera check: restarting the camera service ...")
        reason = self._start()
        if reason is not None:
            self._emit(f"Camera check off: {reason}")
            return False
        names = ", ".join(f"{s} ({_kind_name(k)})" for s, k in self._cameras)
        self._emit(
            f"Camera check: streaming {names} at {RESOLUTION_TEXT}, {TARGET_FPS} fps "
            "until the test ends. The test stops if a camera stops."
        )
        return True

    def note_step(self, label: str) -> None:
        """Record what the host diagnostic is doing, for the report."""
        with self._lock:
            if self._state is not None:
                self._state.note_step(label, time.time())

    @property
    def failure(self) -> str | None:
        """Why the check failed, or None while it hasn't (or never started).

        Set by the watchdog as soon as a camera stops, so the host can stop
        its test. After :meth:`finish`, also set when the cameras weren't
        streaming at the end.
        """
        with self._lock:
            return failure_message(self._state) if self._state is not None else None

    def finish(self) -> list[str] | None:
        """Stop streaming, print and save the report, and return its lines.

        Idempotent: later calls return the first report without printing it
        again. Returns None when the check never started. A call while
        :meth:`start` is still running (a stop during the camera service
        restart) makes ``start`` give up without streaming.
        """
        with self._lock:
            self._stopping.set()
            if self._report is not None or self._state is None:
                return self._report
            pipeline, kernel = self._pipeline, self._kernel
            self._pipeline = self._kernel = None
        if pipeline is not None:
            _signal_group(pipeline, signal.SIGINT)
            try:
                pipeline.wait(timeout=_STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                _signal_group(pipeline, signal.SIGKILL)
        if kernel is not None:
            _signal_group(kernel, signal.SIGKILL)
        ended = time.time()
        with self._lock:
            assert self._state is not None
            self._state.close()
            lines = format_report(self._state, ended)
            if self._kernel_note:
                lines.append(self._kernel_note)
            self._report = lines
        path = self._save(lines)
        if path is not None:
            lines.append(f"Camera report saved to {path}")
        for line in lines:
            self._emit(line)
        return lines

    # -- internals -----------------------------------------------------------

    def _start(self) -> str | None:
        if shutil.which("gst-launch-1.0") is None:
            return "GStreamer isn't installed. Run `axol gst.install`."
        restart = self._restart_service
        if restart is None:
            from ...zed.daemon import restart_zed_daemon

            restart = restart_zed_daemon
        try:
            restart()
        except Exception as exc:  # noqa: BLE001 - report and carry on without it
            return f"couldn't restart the camera service ({exc})."
        if self._stopping.is_set():
            return _STOPPED_EARLY
        list_devices = self._list_devices
        if list_devices is None:
            from ...zed.devices import list_zed_devices

            list_devices = list_zed_devices  # type: ignore[assignment]
        try:
            devices = list_devices()
        except ImportError:
            return "the ZED SDK isn't installed. Run `axol zed.install`."
        except Exception as exc:  # noqa: BLE001
            return f"couldn't list the cameras ({exc})."
        if self._stopping.is_set():
            return _STOPPED_EARLY
        if not devices:
            return "no cameras found."
        cameras = [(int(d["serial"]), str(d["kind"])) for d in devices]
        kinds = {k for _, k in cameras}
        for kind, element in (("mono", "zedxonesrc"), ("stereo", "zedsrc")):
            if kind in kinds and not _element_installed(element):
                return (
                    f"the ZED GStreamer source ({element}) isn't installed. "
                    "Run `axol gst.install`."
                )
        self._cameras = cameras
        self._restart_service = restart
        with self._lock:
            # Checked under the lock finish() takes, so a stop either lands
            # before this (no stream starts) or after (finish stops it).
            if self._stopping.is_set():
                return _STOPPED_EARLY
            self._state = StreamState(cameras, started=time.time())
            self._watchdog = threading.Thread(
                target=self._watch, name="camera-check", daemon=True
            )
            self._watchdog.start()
        return None

    def _start_kernel_log(self) -> None:
        try:
            proc = _spawn(["dmesg", "-w", "--time-format", "iso"])
        except OSError:
            self._kernel_note = "The kernel log couldn't be read, so kernel camera errors aren't listed."
            return
        with self._lock:
            self._kernel = proc
        threading.Thread(
            target=self._read_kernel,
            args=(proc,),
            name="camera-check-dmesg",
            daemon=True,
        ).start()

    def _read_kernel(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        got_any = False
        for line in proc.stdout:
            parsed = parse_kernel_line(line)
            if parsed is None:
                continue
            got_any = True
            with self._lock:
                if self._state is not None:
                    self._state.on_kernel(*parsed)
        if not got_any and not self._stopping.is_set():
            self._kernel_note = "The kernel log couldn't be read, so kernel camera errors aren't listed."

    def _read_pipeline(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            parsed = parse_fps_line(line)
            if parsed is None:
                continue
            with self._lock:
                if self._state is not None and self._pipeline is proc:
                    self._state.on_report(*parsed, time.time())

    def _launch_pipeline(self) -> bool:
        with self._lock:
            if self._stopping.is_set():
                return False
            try:
                proc = _spawn(pipeline_argv(self._cameras))
            except OSError as exc:
                _logger.warning("camera check: gst-launch failed to start: %s", exc)
                return False
            self._pipeline = proc
            assert self._state is not None
            self._state.pipeline_started(time.time())
        threading.Thread(
            target=self._read_pipeline,
            args=(proc,),
            name="camera-check-gst",
            daemon=True,
        ).start()
        return True

    def _kill_pipeline(self) -> None:
        with self._lock:
            proc, self._pipeline = self._pipeline, None
        if proc is not None:
            _signal_group(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def _restart(self) -> None:
        with self._lock:
            assert self._state is not None
            self._state.record_service_restart()
        try:
            assert self._restart_service is not None
            self._restart_service()
        except Exception:  # noqa: BLE001 - keep trying; the report shows the stop
            _logger.exception("camera check: camera service restart failed")

    def _wait(self, seconds: float) -> bool:
        """Sleep unless finishing; True when the check is finishing."""
        return self._stopping.wait(seconds)

    def _watch(self) -> None:
        # Spawn every child from this long-lived thread: the kernel's
        # parent-death signal fires when the *thread* that forked the child
        # exits, so a child started from a short-lived worker thread would be
        # killed early.
        self._start_kernel_log()
        if not self._launch_pipeline():
            return
        while not self._wait(_TICK_S):
            with self._lock:
                proc = self._pipeline
                state = self._state
                if proc is None or state is None:
                    return
                action = state.poll(time.time(), exited=proc.poll() is not None)
                restart = False
                if action == "failed":
                    restart = state.record_failed_start(time.time())
            if action is None:
                continue
            self._kill_pipeline()
            if self._stopping.is_set():
                return
            if action == "stop":
                # The check has failed and the host stops its test. Don't
                # restart anything, but keep this thread until finish(): the
                # kernel log follower dies with the thread that spawned it.
                self._emit(f"Camera check failed: {self.failure}")
                self._stopping.wait()
                return
            if restart:
                self._restart()
            elif self._wait(RETRY_DELAY_S):
                return
            if not self._launch_pipeline():
                return

    def _save(self, lines: list[str]) -> Path | None:
        try:
            from ...utils.state_files import secure_open_new_text
            from ..telemetry_log import CAPTURE_DIR

            out_dir = self._out_dir or CAPTURE_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")
            path = out_dir / f"cameras_{stamp}.txt"
            with secure_open_new_text(path) as f:
                f.write("\n".join(line for line in lines if line) + "\n")
            return path
        except Exception:  # noqa: BLE001 - the log already has the report
            _logger.exception("camera check: couldn't save the report")
            return None
