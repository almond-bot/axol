"""In-process runner for the core operations.

Unlike :class:`~almond_axol.serve.manager.SessionManager` (which spawns the
generic calibration/setup commands as ``axol <cmd>`` subprocesses), the core
operations — teleop, gravity-comp, collect-data, run-policy, replay-dataset —
run *inside* the serve process here, so they share the persistent robot
connection instead of opening their own from a child process.

Only one operation runs at a time. Its ``logging`` output and ``print``s are
captured into a :class:`~almond_axol.serve.manager.Session` ring buffer (the
same object the log WebSocket streams), so the UI sees live output exactly as
it did for subprocesses.

Which operations exist, and how each one runs, comes entirely from the command
registry (:mod:`.commands`) — nothing here is keyed on an operation's id, so a
downstream package's registered operation runs on the same paths as the
built-in five:

- ``execution="async"`` (teleop / gravity-comp) runs ``await _run(cfg)`` on a
  dedicated event loop in a worker thread, stopped by cancelling the task (both
  tear down cleanly on ``CancelledError`` via their ``async with`` robot
  context).
- ``execution="thread"`` (collect-data / run-policy / replay-dataset) runs
  ``_run(cfg, stop_event=...)`` on a worker thread, stopped via the
  ``threading.Event``. An op declaring ``episode_control`` (run-policy,
  collect-data, waypoints) also gets ``control=``, a queue-backed object
  taking save/rerecord/quit from the UI.

Before a hardware operation starts the runner releases the robot link's CAN
bus; when the operation ends it hands the bus back.

Something that is not an operation can hold the hardware the same way: the
robot agent drives the arms and Jelly itself (:mod:`almond_axol.agent.hardware`)
and takes the buses with :meth:`OperationRunner.hold_hardware`. While a hold
is out no operation starts, and the buses come back through the same checks
as an operation's end (:meth:`OperationRunner.release_hardware`).
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
import re
import sys
import threading
import time
from collections.abc import Collection
from typing import Any

from .. import progress
from ..constants import PARK_TIMEOUT_S, PARK_ZERO_TIMEOUT_S
from ..motor.bus import STALL_DETECT_S, stalled_channels
from ..robot.base import HardwareCleanupError, is_hardware_cleanup_uncertain
from ..utils.logquiet import quiet_noisy_loggers
from ..zed import stereo_serials
from .commands import (
    flag_default,
    flag_enabled,
    flag_value,
    is_robot_free,
    normalize_boolean_args,
    safety_flags,
)
from .manager import Session

_logger = logging.getLogger(__name__)

# How long a stop waits for the op to unwind cleanly before force-killing the
# op's child subprocesses, and how long it then waits for the freed-up worker
# thread to finish. Kept short so Stop feels immediate: the worker thread can be
# stuck for *minutes* on a child subprocess with no stop check in between —
# either tearing down (``recorder.close()`` waits up to 180s for an in-flight
# save; the video relay / IK joins add more) or still starting up (it blocks in
# ``teleop.connect()`` on the IK worker's "ready" message, which only arrives
# after JAX finishes compiling the IK solver — a cold compile is minutes). The
# only reliable way to stop fast in all those cases is to kill the children out
# from under it, which makes the blocked join/recv return.
_STOP_GRACE_S = 6.0
# The teleop and collect-data ops park the arms on Stop — rest, then zero
# (``almond_axol.teleop.shutdown``) — before the torque comes off, and the
# second leg needs the IK worker alive for its plan. Give those ops the two
# park caps plus the hardware disconnect before any child is killed. Jog
# returns the arms to rest on Stop too.
_PARK_STOP_GRACE_S = PARK_TIMEOUT_S + PARK_ZERO_TIMEOUT_S + 4.0
_FORCE_GRACE_S = 5.0

# Subprocesses the serve process itself owns, though one may start while an
# op runs: the 3D scene worker (``SceneHub``) is shared by every viewer and
# stops on its own when the op stops streaming depth.
SERVE_CHILDREN = frozenset({"axol-scene"})

# The dataset recorder subprocess (``record_proc``'s "dataset-recorder") is
# the one child the fast kill must spare: after Stop it is *finalizing* the
# dataset — encoding the last episode, closing the parquet writers, writing
# meta — and a SIGKILL there leaves unreadable parquet with no error anywhere.
# Its shutdown is already bounded on its own (``DatasetRecorderProcess.close``
# joins for up to 180s, then terminates it with a loud log), so the watchdog
# first kills everything else (relay, IK worker — the joins the thread is
# usually stuck on) and gives the recorder that long before killing it too.
_RECORDER_PROC_NAME = "dataset-recorder"
_FINALIZE_GRACE_S = 200.0

_BRIDGE_STOP_TIMEOUT_S = 4.0

# Cadence of the bus-stall watchdog while a hardware operation runs. A stall
# means motor power went away mid-run (the PSU is the operators' e-stop), which
# the operation itself never notices: its motion commands are fire-and-forget.
# The bus already needs STALL_DETECT_S of a non-draining TX queue to declare
# the stall, and the same window is required again here before stopping, so a
# stall that recovers on its own does not end a healthy run.
_STALL_POLL_S = 0.25
STALL_STOP_ERROR = "motor power lost"
HOLD_POWER_LOST = "Motor power was lost: no motor is answering on the CAN bus."


class _LogEmitter:
    """Stands in for a session's log where there is no operation."""

    def emit(self, line: str) -> None:
        _logger.info("%s", line.removeprefix("[serve] "))


def held_text(label: str) -> str:
    """Why an operation can't start while ``label`` holds the robot."""
    if label == "The agent":
        return (
            "The agent is using the robot. Press Turn off robot on the Agent page, "
            "then try again."
        )
    return f"{label} is using the robot. Stop it first, then try again."


class HardwareHold:
    """The robot's CAN buses lent to something that is not an operation.

    From :meth:`OperationRunner.hold_hardware`; give it back with
    :meth:`OperationRunner.release_hardware`. ``lost`` is set (and
    ``on_lost`` called with the reason) when motor power goes away while the
    hold is out: the holder should stop driving and release it.
    """

    def __init__(
        self,
        label: str,
        *,
        robot: bool,
        jelly: bool,
        on_lost: Any = None,
    ) -> None:
        self.label = label
        """Who holds the robot, for refusals ("The agent")."""
        self.robot = robot
        """Whether the idle robot link was released for this hold."""
        self.jelly = jelly
        """Whether the idle Jelly link was released for this hold."""
        self.on_lost = on_lost
        self.lost = threading.Event()
        self.lost_reason: str | None = None
        self.power_lost: frozenset[str] = frozenset()
        self.released = False
        self._stop = threading.Event()


# Loggers whose records we never forward to the UI: webserver lifecycle,
# access logs, low-level asyncio chatter. We still want the underlying ops'
# own logs (``almond_axol.*``, ``can.*``, lerobot, jaxls, pyroki, etc.).
_IGNORED_LOGGER_PREFIXES = (
    "uvicorn",
    "fastapi",
    "starlette",
    "watchfiles",
    "websockets",
    "httptools",
    "asyncio",
)

# ANSI escape sequences (colours, cursor moves). uvicorn colourises its logs,
# and various native tools emit them too; strip them before matching/emitting so
# the filter below works and the UI console isn't littered with raw ``\x1b[..``.
# The real terminal still gets the coloured originals via the tee's echo.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

# uvicorn's DefaultFormatter / AccessFormatter writes lines like
# "INFO:     Started server process [...]"  or
# "INFO:     127.0.0.1:36514 - \"GET /api/robot/status HTTP/1.1\" 200 OK".
# Detect that distinctive ``LEVEL:<4+ spaces>`` prefix so the same lines that
# go to the actual terminal don't also pollute the op's session log. Matched
# against the ANSI-stripped line, since uvicorn colourises the ``LEVEL`` prefix.
_UVICORN_LINE = re.compile(r"^(INFO|WARNING|ERROR|DEBUG|CRITICAL|TRACE):\s{2,}")

# The camera slots the control panel can configure serials for.
_CAMERA_SLOTS = ("overhead", "left_arm", "right_arm")


def _managed_mantis_run_channels(cfg: Any) -> tuple[str, str]:
    """Resolve and validate the gripper channels a parsed Mantis run opens."""
    from ..constants import CAN_LEFT, CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT, CAN_RIGHT
    from ..utils.can_channels import require_mantis_channels

    robot_config = getattr(cfg, "robot_config", None)
    left = getattr(robot_config, "left_channel", getattr(cfg, "left_channel", None))
    right = getattr(robot_config, "right_channel", getattr(cfg, "right_channel", None))
    if left == CAN_LEFT:
        left = CAN_MANTIS_LEFT
    if right == CAN_RIGHT:
        right = CAN_MANTIS_RIGHT
    return require_mantis_channels((left, right))


def _bind_managed_mantis_trigger_channels(config: Any, cfg: Any) -> None:
    """Make bridge trigger readers follow this run's gripper channel map."""
    left, right = _managed_mantis_run_channels(cfg)
    config.trigger_can_left = left
    config.trigger_can_right = right


def _managed_tracker_bridge_main(
    config: Any,
    stop_event: Any,
    command_queue: Any,
    ready_conn: Any,
    port: int,
    auto_engage: bool,
    pose_source_id: str,
) -> None:
    """Spawn-process entry point for a control-panel-owned tracker bridge."""
    logging.basicConfig(level=logging.INFO, force=True)
    ready_sent = False

    def ready() -> None:
        nonlocal ready_sent
        ready_conn.send({"ok": True})
        ready_sent = True
        ready_conn.close()

    try:
        from ..cli.tracker_bridge import run_configured_bridge
        from ..tracker.bridge import StopEventControls

        run_configured_bridge(
            config,
            port=port,
            controls=StopEventControls(stop_event, command_queue),
            on_ready=ready,
            auto_engage=auto_engage,
            require_live_inputs=True,
            pose_source_id=pose_source_id,
        )
    except BaseException as exc:
        if not ready_sent:
            try:
                ready_conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            except (BrokenPipeError, EOFError, OSError):
                pass
        raise
    finally:
        try:
            ready_conn.close()
        except OSError:
            pass


def _takes_stream_resolution(op_id: str) -> bool:
    """Whether ``op_id`` can stream its headset feed smaller than its capture.

    Collect data and Collect DAgger can (any recording format): their cameras
    capture at the larger of the two resolutions, so the dataset is saved at
    the Recording resolution even when the headset streams smaller.
    """
    from .commands import get_schema

    try:
        return "stream_resolution" in get_schema(op_id).emit
    except Exception:  # noqa: BLE001 - an op without a schema can't
        return False


def fold_camera_args(
    args: dict[str, Any],
    cameras: dict[str, Any] | None,
    *,
    streams_video: bool,
    scaled_stream: bool = False,
) -> dict[str, Any]:
    """``args`` with the saved Axol camera spec folded in.

    The panel does this when it starts an op whose camera serials are
    draccus inputs (``camera_mode == "argv"``: Collect data, Run policy):
    each assigned camera's serial, eyes, capture size and rate, and the
    recording resolution. A process that builds such an op's config itself
    (the camera calibration builds Collect data's) calls this to get the same
    cameras.
    """
    spec = OperationRunner._camera_spec_for_profile(cameras, mantis=False)
    if not spec:
        return dict(args)
    # The helpers it calls are static methods, so the class stands in for an
    # instance.
    return OperationRunner._merge_camera_args(
        OperationRunner,  # type: ignore[arg-type]
        args,
        spec,
        streams_video=streams_video,
        scaled_stream=scaled_stream,
    )


def _forward_line(sink: Any, line: str) -> None:
    """Emit a completed output line to a session sink.

    Strips ANSI escapes (the UI console renders them as literal ``\\x1b[..``),
    then drops uvicorn's own access / lifecycle lines — those still reach the
    real terminal via the tee, but shouldn't pollute the op's session log.
    """
    line = _ANSI_ESCAPE.sub("", line)
    if _UVICORN_LINE.match(line):
        return
    try:
        sink(line)
    except Exception:  # noqa: BLE001 - a broken sink must never break output
        pass


def prove_motors_torque_free(
    robot: Any, power_lost: Collection[str] = ()
) -> str | None:
    """Prove every motor is torque-free, or say why that could not be shown.

    Used when an operation could not confirm it disabled the motors. Rather
    than assume, this looks: reacquire the idle link if a task had released
    it, force one ping sweep, and accept only when each motor reads
    ``DISABLED`` or does not answer at all (``reachable is False``, i.e. it
    is unpowered). A motor that answers and is not disabled is holding torque
    nobody supervises; a motor with no reading (``reachable is None``) proves
    nothing. Both refuse.

    A MyActuator motor never reads ``DISABLED`` (its status is only OK or an
    error), so once powered again it could only pass by being unpowered at
    the moment of the check: the operator had to hold the E-Stop in while
    pressing Re-check. ``power_lost`` names the arm CAN channels that went
    dead during the operation (no motor answering: the E-Stop cut motor
    power). The two arms share the power supply the E-Stop cuts, and the
    first dead bus stops the run before the other is seen dead, so one is
    enough for both. An arm whose Damiao motors now read ``DISABLED`` (or
    don't answer, at least one ``DISABLED``) was then power-cycled: the
    operation had them enabled, its disable never got through, and the
    lockout keeps anything else from enabling or disabling them. A motor
    powers up torque-free, so that arm's MyActuator motors reading OK are
    accepted too. A dead bus with the power still on (a cable pulled)
    leaves its Damiao motors enabled, so that arm doesn't pass.

    Returns ``None`` on proof, otherwise the refusal reason. The probe only
    borrows the buses: the failed operation may still hold them, so on
    refusal a link this call brought up is handed back (``busy``) exactly as
    it was before. A link that was already connected is left alone.
    """
    reacquired = False

    def refuse(error: str) -> str:
        if reacquired:
            try:
                robot.release()
            except Exception as exc:  # noqa: BLE001 - report with the refusal
                error = f"{error}; also could not hand the buses back: {exc}"
        return error

    try:
        reacquired = bool(robot.reacquire())
        status = robot.probe()
    except Exception as exc:  # noqa: BLE001 - any unread motor keeps the lockout
        return refuse(f"could not reach the motors to prove they are disabled: {exc}")
    live = [
        m
        for m in status["motors"]
        if m["reachable"] is not False and m["status"] != "DISABLED"
    ]
    cycled = _power_cycled_arms(robot, status["motors"], power_lost)
    live = [
        m
        for m in live
        if not (
            m["arm"] in cycled
            and m.get("type") == "myactuator"
            and m["reachable"] is True
            and m["status"] == "OK"
        )
    ]
    if live:
        return refuse(
            "these motors still answer and are not disabled: "
            + ", ".join(
                f"{m['arm']} {m['joint'].lower()}"
                f" ({str(m['status']).replace('_', ' ').lower()})"
                for m in live
            )
        )
    return None


def _power_cycled_arms(
    robot: Any, motors: list[dict[str, Any]], power_lost: Collection[str]
) -> set[str]:
    """Arms shown power-cycled since the operation (see prove_motors_torque_free).

    Only after a power loss on either arm's CAN channel (``power_lost``): an
    arm counts when every Damiao motor on it reads ``DISABLED`` or doesn't
    answer, at least one of them ``DISABLED`` (all silent proves nothing
    about the rest of the arm).
    """
    try:
        left, right = robot.channels()
    except Exception:  # noqa: BLE001 - no channel map, no power-cycle proof
        return set()
    if not set(power_lost) & {left, right} - {None}:
        return set()
    cycled: set[str] = set()
    for side, channel in (("left", left), ("right", right)):
        if channel is None:
            continue
        damiao = [m for m in motors if m["arm"] == side and m.get("type") == "damiao"]
        if (
            damiao
            and any(m["status"] == "DISABLED" for m in damiao)
            and all(
                m["status"] == "DISABLED" or m["reachable"] is False for m in damiao
            )
        ):
            cycled.add(side)
    return cycled


class _StreamTee:
    """Mirror a stream to the original fd and emit each completed line."""

    def __init__(self, original: Any, sink: Any) -> None:
        self._original = original
        self._sink = sink
        self._buf = ""

    def write(self, s: str) -> int:
        try:
            self._original.write(s)
        except Exception:  # noqa: BLE001 - original may be closed
            pass
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            _forward_line(self._sink, line)
        return len(s)

    def flush(self) -> None:
        try:
            self._original.flush()
        except Exception:  # noqa: BLE001
            pass

    def isatty(self) -> bool:
        return False


class _SessionLogHandler(logging.Handler):
    """Logging handler that forwards formatted records into a session.

    Drops records from web-server / framework loggers (``uvicorn.*`` etc.)
    so an operation's log feed only contains output from the operation
    itself and the libraries it uses.
    """

    def __init__(self, sink: Any) -> None:
        super().__init__()
        self._sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        name = record.name or ""
        for prefix in _IGNORED_LOGGER_PREFIXES:
            if name == prefix or name.startswith(prefix + "."):
                return
        try:
            self._sink(self.format(record))
        except Exception:  # noqa: BLE001
            pass


class _Capture:
    """Route ``logging`` + stdout/stderr into a session for one op's lifetime.

    Two capture layers run together:

    * Python-level ``logging``/``print`` go through a :class:`_StreamTee` that
      writes to a *saved dup* of the original fd (so the real terminal/journald
      still see them) and forwards each line to the session.
    * OS file descriptors 1 and 2 are redirected to a pipe drained by a reader
      thread. This is the only way to capture output that bypasses Python's
      ``sys.stdout``/``sys.stderr`` objects: native libraries (the ZED SDK,
      GStreamer, CUDA) writing straight to fd 2, and the spawned video-relay /
      recorder / encoder subprocesses that inherit these fds. Without it a
      camera/ZED failure only reaches the service log and the UI shows a bare
      "exited" with no reason.

    Because the tee writes Python output to the saved fd (never fd 1/2) and the
    reader drains only fd 1/2, a line is captured by exactly one path — no
    double emission. The redirect is installed before the op spawns its children
    so they inherit the pipe; if it can't be set up we fall back to Python-only
    capture (the prior behaviour).

    ``logging`` records get the same guarantee. A root ``StreamHandler`` that
    predates the op (a ``basicConfig()`` at import time, as the axol_pi wrapper
    does) holds the *original* fd-2 stream object — which the redirect has just
    pointed at the pipe — so every record it wrote reached the session twice:
    raw via the pipe and formatted via :class:`_SessionLogHandler`. Such
    handlers are rebound to the saved terminal-only stream for the op's
    lifetime and restored afterwards. Conversely an op that calls
    ``basicConfig(force=True)`` (this package's CLIs) replaces the root
    handlers with one bound to the current ``sys.stderr`` — the tee — which
    would keep feeding the finished session after the op; ``__exit__`` moves it
    to the restored real stream.
    """

    def __init__(self, session: Session, level: int) -> None:
        self._session = session
        self._level = level
        self._handler: _SessionLogHandler | None = None
        self._old_stdout: Any = None
        self._old_stderr: Any = None
        self._old_root_level: int | None = None
        # fd-level tee state (None when unavailable / not installed).
        self._saved_out_fd: int | None = None
        self._saved_err_fd: int | None = None
        self._saved_out: Any = None
        self._saved_err: Any = None
        self._reader: threading.Thread | None = None
        # The tees installed as sys.stdout/sys.stderr for the op's lifetime.
        self._tee_out: _StreamTee | None = None
        self._tee_err: _StreamTee | None = None
        # Root StreamHandlers moved off fd 1/2 for the op, with their streams.
        self._rebound: list[tuple[logging.StreamHandler, Any]] = []

    def __enter__(self) -> _Capture:
        sink = self._session.emit
        self._handler = _SessionLogHandler(sink)
        self._handler.setFormatter(
            logging.Formatter("%(levelname)s %(name)s: %(message)s")
        )
        root = logging.getLogger()
        self._old_root_level = root.level
        root.setLevel(self._level)
        # A DEBUG op must not unmute aiortc's per-packet lines etc. (the
        # in-process CLIs do the same right after their basicConfig).
        quiet_noisy_loggers()
        root.addHandler(self._handler)
        self._old_stdout, self._old_stderr = sys.stdout, sys.stderr
        try:
            self._install_fd_tee(sink)
        except Exception:  # noqa: BLE001 - degrade to Python-only capture
            _logger.exception(
                "fd-level log capture unavailable; native/child-process output "
                "won't reach the UI log"
            )
            self._tee_out = _StreamTee(self._old_stdout, sink)
            self._tee_err = _StreamTee(self._old_stderr, sink)
            sys.stdout, sys.stderr = self._tee_out, self._tee_err
        return self

    @staticmethod
    def _stream_fd(stream: Any) -> int | None:
        try:
            return int(stream.fileno())
        except Exception:  # noqa: BLE001 - not a real file (tee, StringIO, closed)
            return None

    def _rebind_fd_handlers(self) -> None:
        """Point root StreamHandlers on fd 1/2 at the saved terminal-only streams.

        Their records already reach the session once, formatted, through
        :class:`_SessionLogHandler`; through the redirected fd they would
        arrive a second time as raw text.
        """
        for handler in list(logging.getLogger().handlers):
            if not isinstance(handler, logging.StreamHandler):
                continue
            stream = getattr(handler, "stream", None)
            if stream is None or isinstance(stream, _StreamTee):
                continue
            fd = self._stream_fd(stream)
            if stream is self._old_stderr or fd == 2:
                target = self._saved_err
            elif stream is self._old_stdout or fd == 1:
                target = self._saved_out
            else:
                continue
            if target is None:
                continue
            self._rebound.append((handler, handler.setStream(target)))

    def _restore_handlers(self) -> None:
        """Undo :meth:`_rebind_fd_handlers`; move tee-bound handlers to the real streams."""
        for handler, previous in self._rebound:
            try:
                handler.setStream(previous)
            except Exception:  # noqa: BLE001
                pass
        self._rebound = []
        # An op's basicConfig(force=True) installed a handler on the tee. The
        # tee's terminal side is about to be closed and its session is over,
        # so let the handler keep logging to the real terminal/journald.
        for handler in list(logging.getLogger().handlers):
            if not isinstance(handler, logging.StreamHandler):
                continue
            stream = getattr(handler, "stream", None)
            if stream is self._tee_err:
                handler.setStream(sys.stderr)
            elif stream is self._tee_out:
                handler.setStream(sys.stdout)
        self._tee_out = self._tee_err = None

    def _install_fd_tee(self, sink: Any) -> None:
        # Save the real fds so we can keep echoing to the terminal/journald and
        # restore them on exit.
        self._saved_out_fd = os.dup(1)
        self._saved_err_fd = os.dup(2)
        pipe_r, pipe_w = os.pipe()
        # Start the drainer *before* redirecting fd 1/2, so the pipe always has a
        # reader — otherwise a failure between the redirect and the thread start
        # could let the pipe fill and wedge the whole serve process.
        self._reader = threading.Thread(
            target=self._drain_pipe,
            args=(pipe_r, self._saved_err_fd, sink),
            name=f"log-tee-{self._session.id}",
            daemon=True,
        )
        self._reader.start()
        # Point the process's fd 1/2 at the pipe: everything writing to them from
        # now on — native code and inherited child processes — lands there.
        os.dup2(pipe_w, 1)
        os.dup2(pipe_w, 2)
        os.close(pipe_w)
        # Line-buffered text wrappers over the *saved* fds. Python-level writes
        # go here (real terminal + session) and never touch the pipe, so a
        # print/log line isn't captured twice. closefd=False: we own the fds.
        self._saved_out = os.fdopen(self._saved_out_fd, "w", buffering=1, closefd=False)
        self._saved_err = os.fdopen(self._saved_err_fd, "w", buffering=1, closefd=False)
        self._tee_out = _StreamTee(self._saved_out, sink)
        self._tee_err = _StreamTee(self._saved_err, sink)
        sys.stdout, sys.stderr = self._tee_out, self._tee_err
        self._rebind_fd_handlers()

    @staticmethod
    def _drain_pipe(pipe_r: int, echo_fd: int, sink: Any) -> None:
        """Read fd-level output, echo it to the terminal, forward lines."""
        buf = ""
        try:
            while True:
                chunk = os.read(pipe_r, 65536)
                if not chunk:
                    break
                # Echo the raw bytes to the saved fd so the service log is
                # unchanged; os.write (not the buffered stream) avoids racing
                # the tee's writes to the same fd from the op thread.
                try:
                    os.write(echo_fd, chunk)
                except OSError:
                    pass
                buf += chunk.decode("utf-8", "replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    _forward_line(sink, line)
        except OSError:
            pass
        finally:
            if buf:
                _forward_line(sink, buf)
            try:
                os.close(pipe_r)
            except OSError:
                pass

    def __exit__(self, *_: object) -> None:
        sys.stdout, sys.stderr = self._old_stdout, self._old_stderr
        root = logging.getLogger()
        if self._handler is not None:
            root.removeHandler(self._handler)
        if self._old_root_level is not None:
            root.setLevel(self._old_root_level)
            # The cap follows the root level: re-derive it for the restored
            # level so a finished DEBUG op's INFO cap does not outlive it
            # under a stricter root (nor an ERROR op's cap mute warnings).
            quiet_noisy_loggers()
        # Before the saved streams close below: handlers must not be left on them.
        self._restore_handlers()
        self._teardown_fd_tee()

    def _teardown_fd_tee(self) -> None:
        for stream in (self._saved_out, self._saved_err):
            if stream is not None:
                try:
                    stream.flush()
                except Exception:  # noqa: BLE001
                    pass
        # Restore the real fds. This drops the serve process's own write ends of
        # the pipe; once the op's children (which inherited them) are gone the
        # reader hits EOF and exits. Their teardown already ran in the op body.
        if self._saved_out_fd is not None:
            try:
                os.dup2(self._saved_out_fd, 1)
            except OSError:
                pass
        if self._saved_err_fd is not None:
            try:
                os.dup2(self._saved_err_fd, 2)
            except OSError:
                pass
        # Wait briefly for the reader to drain; it's a daemon, so a lingering
        # child can't wedge shutdown.
        if self._reader is not None:
            self._reader.join(timeout=2.0)
        # TextIOWrapper.close() must run while its underlying descriptor still
        # exists. These wrappers use closefd=False, so closing them marks the
        # Python object closed (and performs its final flush) without taking
        # ownership of the saved fd. The old order closed the raw fd first;
        # when GC later finalized the wrapper — often during a heavy Torch
        # import at collect-data startup — its implicit flush raised an
        # ignored ``OSError: [Errno 9] Bad file descriptor``.
        for stream in (self._saved_out, self._saved_err):
            if stream is not None:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        self._saved_out = self._saved_err = None
        for fd in (self._saved_out_fd, self._saved_err_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._saved_out_fd = self._saved_err_fd = None
        self._reader = None


class OperationRunner:
    """Runs one core operation in-process at a time, with log capture."""

    def __init__(
        self, robot_link: Any = None, settings: Any = None, jelly_link: Any = None
    ) -> None:
        self._robot_link = robot_link
        # Idle links to Jelly's wheel bus and lift controller
        # (serve.jelly_link.JellyLink). Released for every hardware run that
        # could drive Jelly (teleop drives it whenever it is attached) and
        # reacquired when the run ends. True while this runner holds them.
        self._jelly_link = jelly_link
        self._jelly_released = False
        # Shared operator settings (serve.settings.SettingsStore). Folded into
        # every op start beneath the request's own args, so per-run values win.
        self._settings = settings
        self._lock = threading.Lock()
        self._session: Session | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        # Set once a stop has been kicked off for the current op, so a second
        # Stop click (or a stop racing the op's own exit) is a no-op.
        self._stopping = False
        # multiprocessing children that already existed when the op started, so
        # the force-kill only targets subprocesses this op spawned (relay,
        # recorder, IK worker) and never anything the serve process owns.
        self._baseline_children: set[int] = set()
        # Mantis operations launched from the panel own a tracker bridge child
        # for exactly the operation's lifetime.
        self._bridge_process: multiprocessing.Process | None = None
        self._bridge_stop_event: Any = None
        self._bridge_commands: Any = None
        self._bridge_monitor: threading.Thread | None = None
        # asyncio op plumbing (set while an async op runs).
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self._async_task: asyncio.Task[Any] | None = None
        # Episode control of the live op (set while an op declaring
        # episode_control runs, e.g. run-policy or collect-data): a
        # queue-backed object with push()/snapshot() that the op's episode
        # loop drains.
        self._episode_control: Any = None
        # A command reported that its hardware disconnect/disable did not
        # complete, and the probe ``_finish`` ran right after it could not
        # prove the motors torque-free (see prove_motors_torque_free).  The
        # command may still own one or both CAN buses, so no later operation
        # may start and the idle RobotLink does not reacquire them on its own.
        # Ways out: ``/api/op/clear-lockout`` re-runs the same probe (after
        # the operator cuts motor power, typically), or the serve process
        # restarts.
        self._hardware_cleanup_uncertain = False
        # CAN channels that went dead (motor power lost) during the current
        # or last operation, and those that the lockout was set with: the
        # probe accepts a power-cycled arm on them (prove_motors_torque_free).
        self._run_power_lost: frozenset[str] = frozenset()
        self._lockout_power_lost: frozenset[str] = frozenset()
        # The hardware lent out to something that is not an operation (the
        # robot agent), see hold_hardware.
        self._hold: HardwareHold | None = None

    # -- lookup / subscribe (mirrors SessionManager so app.py can reuse it) --

    def get(self, session_id: str) -> Session | None:
        s = self._session
        return s if s is not None and s.id == session_id else None

    def current(self) -> Session | None:
        return self._session

    def subscribe(self, session: Session) -> "asyncio.Queue[str | None]":
        q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1000)
        session.subscribers.add(q)
        return q

    def unsubscribe(self, session: Session, q: "asyncio.Queue[str | None]") -> None:
        session.subscribers.discard(q)

    def is_running(self, *, ignore_cleanup_lockout: bool = False) -> bool:
        # "stopping" still counts as running: the op owns the CAN bus until its
        # worker thread unwinds, so a new op must not start until it's gone.
        # An exception records the terminal error before the worker finishes
        # stopping its managed tracker bridge and reacquiring the idle robot
        # link.  Keep reporting busy while that worker is alive so another
        # launch cannot overlap that cleanup window.
        s = self._session
        active_status = s is not None and s.status in (
            "starting",
            "running",
            "stopping",
        )
        worker_alive = self._thread is not None and self._thread.is_alive()
        # A non-None bridge is owned until teardown has positively reaped it.
        # In particular, Process.start() may fail after partially creating the
        # child, and multiprocessing rejects is_alive() on an unstarted object.
        bridge_owned = self._bridge_process is not None
        # The lockout reserves the robot, not the host: the operations that
        # exist to end it — host power, and the lockout clear itself — pass
        # ``ignore_cleanup_lockout`` so they see only live work.
        locked_out = self._hardware_cleanup_uncertain and not ignore_cleanup_lockout
        held = self._hold is not None
        return active_status or worker_alive or bridge_owned or locked_out or held

    def hardware_cleanup_lockout(self) -> bool:
        """Whether an unverified hardware teardown is still reserving the robot."""
        return self._hardware_cleanup_uncertain

    def clear_hardware_cleanup_lockout(self) -> None:
        """Release the lockout once the motors have been proven torque-free.

        The caller owns that proof (see the ``/api/op/clear-lockout`` probe);
        this only drops the reservation the failed teardown left behind.
        """
        with self._lock:
            self._hardware_cleanup_uncertain = False
            self._lockout_power_lost = frozenset()

    def lockout_power_lost(self) -> frozenset[str]:
        """The CAN channels that lost motor power in the run that locked out."""
        return self._lockout_power_lost

    # -- the hardware lent out (not an operation) ----------------------------

    def holder(self) -> str | None:
        """Who holds the robot outside an operation ("The agent"), or None."""
        hold = self._hold
        return None if hold is None else hold.label

    def hold_hardware(
        self, label: str, *, robot: bool = True, on_lost: Any = None
    ) -> HardwareHold:
        """Lend the robot's CAN buses to ``label``, which drives them itself.

        Releases the idle robot link (``robot``) and Jelly's idle links, as
        :meth:`start` does for a hardware operation, and watches the arm
        buses for a motor power loss. No operation starts until
        :meth:`release_hardware`. Raises :class:`RuntimeError` when an
        operation runs, the robot is locked out or another hold is out.

        The caller makes the checks an operation's start makes first (motor
        faults, the CAN link survey), holding the server's launch
        reservation.
        """
        with self._lock:
            if self._hold is not None:
                raise RuntimeError(held_text(self._hold.label))
            if self._hardware_cleanup_uncertain:
                raise RuntimeError(
                    "The robot is locked out: an earlier run could not confirm the "
                    "motors are off. Cut motor power, then press Re-check motors on "
                    "the control panel."
                )
            if self.is_running():
                raise RuntimeError("An operation is running on the robot.")
            release_robot = (
                robot
                and self._robot_link is not None
                and self._robot_link.profile() == "axol"
            )
            hold = HardwareHold(label, robot=False, jelly=False, on_lost=on_lost)
            self._hold = hold
        try:
            if release_robot:
                self._robot_link.release()
                hold.robot = True
            if self._jelly_link is not None:
                # A failed Jelly release reopens what it closed itself.
                self._jelly_link.release()
                hold.jelly = True
        except Exception:
            hold.released = True
            self._give_back(hold)
            with self._lock:
                self._hold = None
            raise
        if hold.robot:
            threading.Thread(
                target=self._watch_hold_stall,
                args=(hold,),
                name="axol-hold-stall",
                daemon=True,
            ).start()
        return hold

    def release_hardware(
        self, hold: HardwareHold, *, cleanup_uncertain: bool = False
    ) -> str | None:
        """Take the buses back from ``hold``. Returns a lockout message or None.

        ``cleanup_uncertain``: the holder could not confirm it turned the
        motors off. As for an operation, the motors are probed, and the robot
        stays reserved (the lockout) unless they read torque-free.
        """
        with self._lock:
            if hold.released:
                return None
            hold.released = True
            hold._stop.set()
        message: str | None = None
        if cleanup_uncertain:
            refusal = (
                "no robot link to probe the motors with"
                if self._robot_link is None
                else prove_motors_torque_free(self._robot_link, hold.power_lost)
            )
            if refusal is not None:
                message = (
                    f"{refusal}. The robot stays reserved. Cut motor power, then "
                    "press Re-check motors on the control panel."
                )
                with self._lock:
                    self._hardware_cleanup_uncertain = True
                    self._lockout_power_lost = hold.power_lost
                    if self._hold is hold:
                        self._hold = None
                _logger.warning("hardware hold ended in a lockout: %s", refusal)
                return message
        try:
            self._give_back(hold)
        finally:
            with self._lock:
                if self._hold is hold:
                    self._hold = None
        return message

    def _give_back(self, hold: HardwareHold) -> None:
        """Reacquire the idle links a hold released."""
        if hold.robot and self._robot_link is not None:
            try:
                self._robot_link.reacquire()
            except Exception as exc:  # noqa: BLE001 - the link shows its error
                _logger.warning("robot reacquire after a hold failed: %s", exc)
        if hold.jelly and self._jelly_link is not None:
            try:
                self._jelly_link.reacquire()
            except Exception as exc:  # noqa: BLE001 - devices left in error state
                _logger.warning("Jelly reacquire after a hold failed: %s", exc)

    def _watch_hold_stall(self, hold: HardwareHold) -> None:
        """Tell the holder when its arm buses stay stalled: motor power is gone.

        The same test as an operation's (:meth:`_watch_bus_stall`).
        """
        inherited = stalled_channels()
        stalled_since: float | None = None
        while not hold._stop.wait(_STALL_POLL_S):
            current = stalled_channels()
            inherited &= current
            if not current - inherited:
                stalled_since = None
                continue
            now = time.monotonic()
            if stalled_since is None:
                stalled_since = now
            elif now - stalled_since >= STALL_DETECT_S:
                _logger.warning("motor power lost while %s held the robot", hold.label)
                hold.power_lost = frozenset(current - inherited)
                hold.lost_reason = HOLD_POWER_LOST
                hold.lost.set()
                if hold.on_lost is not None:
                    try:
                        hold.on_lost(HOLD_POWER_LOST)
                    except Exception:  # noqa: BLE001 - the holder sees ``lost``
                        _logger.warning(
                            "hold power-loss callback failed", exc_info=True
                        )
                return

    # -- lifecycle ----------------------------------------------------------

    def start(
        self,
        op_id: str,
        args: dict[str, Any],
        cameras: dict[str, Any] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> Session:
        from .commands import COMMANDS

        cmd = COMMANDS.get(op_id)
        if cmd is None or not cmd.is_operation:
            raise KeyError(op_id)
        if cmd.alias_of is not None:
            # An old name (``jog`` runs Teleop): start the operation it names,
            # with its args renamed to match.
            if op_id == "jog":
                from ..cli.jog import teleop_args

                args = teleop_args(args)
            op_id = cmd.alias_of
            cmd = COMMANDS[op_id]
        with self._lock:
            hold = self._hold
            if hold is not None:
                raise RuntimeError(held_text(hold.label))
            if self.is_running():
                raise RuntimeError("an operation is already running")
            session = Session(op_id, args)
            # A Stop choice left over from an earlier run never applies here.
            from ..teleop.shutdown import request_stop_choice

            request_stop_choice(None)
            # The op runs on a worker thread; route subscriber wakeups back to
            # the server loop so the log WebSocket stays responsive.
            session.loop = loop
            self._session = session
            self._stop_event = threading.Event()
            self._stopping = False
            # Snapshot pre-existing children so a later force-kill only targets
            # the subprocesses this op is about to spawn.
            self._baseline_children = {c.pid for c in multiprocessing.active_children()}

        # Fold the shared settings and camera spec in and build the config up
        # front, so every config error — a bad stored value as much as a bad
        # request arg — surfaces synchronously as a failed session instead of
        # an unhandled 500 that would leave this session wedged in "starting".
        try:
            # Shared operator settings go beneath the request's args (per-run
            # values win); the stored camera spec is the fallback when the
            # request didn't carry one (older UIs still send it explicitly).
            if self._settings is not None:
                args = self._settings.merged_args(op_id, args)
                if cameras is None:
                    cameras = self._settings.cameras()
            args = normalize_boolean_args(op_id, args)

            requested_mantis = flag_enabled(args.get("mantis"))
            # Mantis teleop is grippers-only by design: the run drives the
            # grippers from CAN and starts no tracker bridge or VR server.
            grippers_only = False
            if requested_mantis and not cmd.supports_mantis:
                raise ValueError(
                    f"{op_id} does not support Mantis; use teleop or collect-data"
                )
            mantis_mode = cmd.supports_mantis and requested_mantis

            cameras = self._camera_spec_for_profile(cameras, mantis=mantis_mode)

            # Fold the camera spec into the argv-style args for the ops whose
            # camera serials are required draccus inputs.
            if cameras and cmd.camera_mode == "argv":
                args = self._merge_camera_args(
                    args,
                    cameras,
                    streams_video=cmd.streams_video,
                    scaled_stream=_takes_stream_resolution(op_id),
                )

            # Expose the immutable, fully merged run selection to every UI
            # client. In particular, changing the saved Mantis source while a
            # run is live must not relabel its hints/reset controls.
            session.args = dict(args)

            cfg = self._build_config(op_id, args)
            # A whole-config file is lower priority than explicit argv, but it
            # can still supply a safety-critical mode when the request omitted
            # that field.  The API classified/surveyed the launch from
            # ``args`` before entering the runner, so require the fully parsed
            # config to describe exactly the same hardware/no-hardware mode.
            # Otherwise (for example) ``mantis: true`` in config_path could
            # borrow an Axol survey and then open the Mantis buses.
            parsed_flags: dict[str, bool] = {}
            for flag in safety_flags(cmd):
                default = flag_default(cmd, flag)
                requested = flag_value(args.get(flag), default)
                parsed = flag_value(getattr(cfg, flag, default), default)
                if parsed != requested:
                    raise ValueError(
                        f"{op_id}'s parsed {flag}={parsed} does not match the "
                        f"submitted {flag}={requested}; safety modes in "
                        "config_path must also be supplied explicitly"
                    )
                parsed_flags[flag] = parsed

            parsed_mantis = flag_enabled(getattr(cfg, "mantis", False))
            if parsed_mantis != mantis_mode:
                raise ValueError(
                    f"{op_id}'s parsed mantis={parsed_mantis} does not match "
                    f"the submitted mantis={mantis_mode}; select Mantis only "
                    "through the control panel's Mantis tile"
                )
            if cmd.requires_cameras and not self._has_recording_camera(cfg):
                raise ValueError(
                    f"{op_id} requires at least one assigned camera with "
                    "recording enabled. Choose a recording resolution and "
                    "enable Record for that camera in Settings."
                )
            if mantis_mode:
                if op_id == "collect-data":
                    from ..cli.collect_data import (
                        _prepare_mantis_collection,
                        _require_mantis_tracking_validation,
                        _resolve_lighthouse_quality,
                    )
                    from ..cli.mantis_bridge import (
                        require_mantis_tracker_readiness,
                        set_managed_pose_source_id,
                    )

                    # Fail missing/ambiguous tracker→TCP calibration before
                    # releasing CAN or opening the managed tracker backend.
                    _prepare_mantis_collection(cfg)
                    # Resolve the Lighthouse policy once: the validation gate,
                    # the episode's live checks and the managed bridge started
                    # below all follow this value.
                    _resolve_lighthouse_quality(cfg)
                    _require_mantis_tracking_validation(cfg)
                    # Quest is checked live by the WebXR handshake. External
                    # sources must pass the same supported-runtime/access gate
                    # as direct CLI commands before releasing CAN or opening
                    # hardware.
                    require_mantis_tracker_readiness(str(cfg.mantis_source))
                    if str(cfg.mantis_source) != "quest":
                        set_managed_pose_source_id(cfg)
                elif op_id == "teleop":
                    from ..cli.teleop import _prepare_mantis_teleop

                    # Mantis teleop drives the grippers from the rig triggers
                    # over CAN only; tracking belongs to data collection.
                    _prepare_mantis_teleop(cfg)
                    grippers_only = True

                _managed_mantis_run_channels(cfg)
            robot_config = getattr(cfg, "robot_config", None)
            if robot_config is not None:
                from ..lerobot.robot.config_mantis import MantisRobotConfig

                parsed_mantis_robot = isinstance(robot_config, MantisRobotConfig)
                if parsed_mantis_robot != mantis_mode:
                    raise ValueError(
                        f"{op_id}'s robot_config hardware profile does not match "
                        f"mantis={mantis_mode}; select Mantis only through the "
                        "control panel's Mantis tile"
                    )

            # A robot-free run (sim, Mantis, or teleop with the arms switched
            # off) never touches the arms, so the persistent robot link stays
            # connected and its motor telemetry keeps streaming while the op
            # runs.
            robot_free = is_robot_free(cmd, parsed_flags)
            hardware_profile = "mantis" if mantis_mode else "axol"
            link_matches_run = (
                self._robot_link is not None
                and self._robot_link.profile() == hardware_profile
            )
            # Only release an idle link whose buses this run will use. An Axol
            # link and a Mantis run (or vice versa) own distinct CAN interfaces.
            needs_robot = (
                cmd.uses_can_bus
                and link_matches_run
                and (not robot_free or hardware_profile == "mantis")
            )
            # Jelly is inferred from the attached CAN interfaces at run time,
            # so any real-hardware Axol run on the CAN bus may open the wheel
            # and lift buses (teleop drives Jelly whenever it is attached; an
            # arm-free teleop is Jelly-only). Sim never touches Jelly and a
            # Mantis run owns only the rig's hub.
            sim_run = cmd.sim_flag is not None and parsed_flags.get(cmd.sim_flag, False)
            needs_jelly = (
                cmd.uses_can_bus
                and not sim_run
                and not mantis_mode
                and self._jelly_link is not None
            )
            if (
                needs_robot
                and hardware_profile == "axol"
                and self._robot_link is not None
            ):
                axol_config = getattr(cfg, "axol", None)
                if axol_config is None:
                    robot_config = getattr(cfg, "robot_config", None)
                    axol_config = getattr(robot_config, "axol_config", None)
                configured_has_gripper = flag_enabled(
                    getattr(axol_config, "has_gripper", True)
                )
                if (
                    configured_has_gripper
                    and self._robot_link.status().get("hasGripper") is not True
                ):
                    raise ValueError(
                        "the operation config enables grippers, but the connected "
                        "Axol survey is gripperless; disable has_gripper before "
                        "starting"
                    )
        except Exception as exc:  # noqa: BLE001 - surface config errors to UI
            session.status = "error"
            session.error = f"{type(exc).__name__}: {exc}"
            session.emit(f"[serve] config error: {session.error}")
            session.close_stream()
            return session

        # Teleop relays the local ZED cameras to the headset when serials are
        # configured (its ``cameras`` dict isn't reachable via flat argv).
        # Best-effort: camera streaming is an optional add-on for teleop, and
        # the spec is now always present via the settings store — a host that
        # can't apply it (e.g. no ZED stack on a dev machine running sim) still
        # gets a camera-less teleop instead of a failed start. Grippers-only
        # Mantis teleop starts no VR server, so it has no headset to feed.
        if cmd.camera_mode == "teleop" and not grippers_only:
            try:
                self._attach_cameras_to_teleop(cfg, cameras, session, op_id)
            except Exception as exc:  # noqa: BLE001
                session.emit(
                    f"[serve] {op_id}: camera streaming unavailable ({exc}); "
                    "continuing without cameras"
                )

        log_level = self._log_level(args)

        session.status = "running"
        session.emit(f"[serve] starting {op_id} (in-process)")
        if grippers_only:
            session.emit(
                "[serve] teleop: Mantis grippers only. The rig triggers "
                "drive the grippers, and the rigs are not tracked."
            )

        if needs_robot and self._robot_link is not None:
            session.emit("[serve] releasing robot link for task")
            try:
                self._robot_link.release()
            except Exception as exc:  # noqa: BLE001
                session.status = "error"
                session.error = f"{type(exc).__name__}: {exc}"
                session.emit(
                    "[serve] error: robot link could not be released; "
                    "operation was not started"
                )
                session.close_stream()
                return session
        self._jelly_released = False
        if needs_jelly:
            try:
                self._jelly_link.release()
                self._jelly_released = True
            except Exception as exc:  # noqa: BLE001
                session.status = "error"
                session.error = f"{type(exc).__name__}: {exc}"
                session.emit(
                    "[serve] error: Jelly link could not be released; "
                    "operation was not started"
                )
                if needs_robot and self._robot_link is not None:
                    try:
                        self._robot_link.reacquire()
                    except Exception as reacquire_exc:  # noqa: BLE001
                        session.emit(
                            f"[serve] error: robot link reacquire failed: "
                            f"{reacquire_exc}"
                        )
                session.close_stream()
                return session

        if cmd.execution == "async":
            target = self._run_async
        else:
            target = self._run_thread
        # Only Mantis data collection tracks; teleop is always grippers-only.
        mantis_source = str(getattr(cfg, "mantis_source", "lighthouse"))
        manage_bridge = mantis_mode and mantis_source != "quest" and not grippers_only
        run_args = (session, op_id, cfg, log_level, needs_robot, manage_bridge)
        session.progress = progress.begin()
        self._thread = threading.Thread(
            target=target, args=run_args, name=f"axol-op-{op_id}", daemon=True
        )
        self._thread.start()
        return session

    def _start_stall_watchdog(self, session: Session, needs_robot: bool) -> None:
        """Watch the CAN buses for a power loss while this operation runs."""
        if not needs_robot:
            return
        threading.Thread(
            target=self._watch_bus_stall,
            args=(session, self._stop_event),
            name="axol-op-stall",
            daemon=True,
        ).start()

    def _watch_bus_stall(self, session: Session, stop_event: threading.Event) -> None:
        """Stop the operation when its CAN buses stay stalled: motor power is gone.

        The operation drives the arms with fire-and-forget motion commands, so
        losing motor power mid-run leaves it happily commanding a dead bus with
        the panel still showing it as running. The buses themselves already
        classify that (``stalled_channels``); this turns it into the Stop the
        operator would otherwise have to ask for, and marks the session with
        why it ended.
        """
        # Only a stall that begins during this run belongs to it. A channel
        # already stalled at launch was left that way by an earlier owner
        # (an abandoned worker that never closed its bus), and stopping this
        # operation would not fix it.
        inherited = stalled_channels()
        self._run_power_lost = frozenset()
        stalled_since: float | None = None
        while not stop_event.wait(_STALL_POLL_S):
            if self._session is not session or session.status not in (
                "starting",
                "running",
            ):
                return
            current = stalled_channels()
            # A channel that recovered stops being inherited, so if it stalls
            # again that stall did begin during this run.
            inherited &= current
            if not current - inherited:
                stalled_since = None
                continue
            now = time.monotonic()
            if stalled_since is None:
                stalled_since = now
            elif now - stalled_since >= STALL_DETECT_S:
                session.emit(
                    "[serve] Motor power lost: no motor is answering on the CAN "
                    "bus. Stopping the operation."
                )
                _logger.warning(
                    "motor power lost during %s; stopping", session.command_id
                )
                self._run_power_lost = frozenset(current - inherited)
                self.stop()
                self._mark_terminal(session, "error", error=STALL_STOP_ERROR)
                return

    def arms_need_stop_choice(self) -> bool:
        """Whether a Stop now should first ask what to do with the arms.

        True while a teleop session runs on hardware arms that are away from
        rest (see ``almond_axol.teleop.shutdown.arms_away_from_rest``).
        """
        from ..teleop.shutdown import arms_away_from_rest

        session = self._session
        if session is None or session.command_id != "teleop":
            return False
        if session.status not in ("starting", "running") or self._stopping:
            return False
        return arms_away_from_rest()

    def stop(self, arms: str | None = None) -> Session | None:
        """Begin stopping the current op and return immediately.

        ``arms`` (teleop only): ``"rest"`` parks the arms (the default),
        ``"hold"`` leaves the motors holding them where they are.

        Signals the op to unwind and hands off to a background watchdog that
        force-kills the op's child subprocesses if it doesn't exit within the
        grace period — so the HTTP request never blocks on a slow teardown
        (e.g. a 180s dataset save). The session goes to ``stopping`` now and to
        ``exited`` once the worker thread finishes (or is abandoned).
        """
        session = self._session
        if session is None:
            return None
        if not self.is_running():
            # Already finished (or finishing): nothing to stop, and we must not
            # flip a terminal session back to "stopping".
            return session
        if arms is not None and session.command_id == "teleop":
            from ..teleop.shutdown import request_stop_choice

            request_stop_choice(arms)
        if not self._begin_stop(session):
            return session
        if arms == "hold" and session.command_id == "teleop":
            session.emit("[serve] the arms stay where they are; the motors stay on")
        thread = self._thread
        watchdog = threading.Thread(
            target=self._await_stop,
            args=(session, thread),
            name="axol-op-stop",
            daemon=True,
        )
        watchdog.start()
        return session

    def _begin_stop(self, session: Session) -> bool:
        """Signal the op to unwind. Returns ``False`` if there's nothing to stop.

        The status check + flip happen under the lock, and the terminal
        transitions (:meth:`_mark_terminal`) take the same lock, so a Stop that
        races the op's own exit can't resurrect a finished session as
        ``stopping``: either we flip a still-running op to ``stopping`` (and a
        later ``_finish`` moves it to ``exited``), or the op already reached a
        terminal state and we bail.
        """
        with self._lock:
            if self._stopping:
                return False
            if session.status not in ("starting", "running"):
                return False
            self._stopping = True
            session.status = "stopping"
        session.emit("[serve] stopping…")
        self._stop_event.set()
        bridge_stop = self._bridge_stop_event
        if bridge_stop is not None:
            bridge_stop.set()
        loop, task = self._async_loop, self._async_task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass
        return True

    def _await_stop(self, session: Session, thread: threading.Thread | None) -> None:
        """Wait for the op to exit, force-killing its children if it stalls.

        Two-phase: the fast kill spares the dataset recorder (it is finalizing
        the dataset — killing it corrupts the parquet files), which then gets
        its own, much longer grace before it too is killed.
        """
        if thread is None:
            return
        grace = (
            _PARK_STOP_GRACE_S
            if session.command_id in ("teleop", "collect-data")
            else _STOP_GRACE_S
        )
        thread.join(timeout=grace)
        if thread.is_alive():
            session.emit(
                f"[serve] Still stopping after {grace:.0f}s. Force-stopping the "
                "operation's child processes, except the dataset recorder."
            )
            spared = self._kill_op_children(session, spare={_RECORDER_PROC_NAME})
            if spared and thread.is_alive():
                session.emit(
                    "[serve] waiting for the dataset recorder to finalize the "
                    f"dataset (up to {_FINALIZE_GRACE_S:.0f}s)…"
                )
                thread.join(timeout=_FINALIZE_GRACE_S)
        if thread.is_alive():
            self._kill_op_children(session)
            thread.join(timeout=_FORCE_GRACE_S)
        if thread.is_alive():
            # The thread is stuck on something we can't kill (an in-process
            # native call); leave it abandoned rather than block forever. It
            # still owns the CAN bus, so the session stays "running"/"stopping"
            # and is_running() keeps a new op from clobbering it.
            session.emit(
                "[serve] The operation did not exit after a force stop. "
                "Restart axol serve if this keeps happening."
            )

    def _kill_op_children(
        self, session: Session, spare: set[str] | None = None
    ) -> bool:
        """SIGKILL every subprocess this op spawned (relay, recorder, IK worker).

        The worker thread blocks on these children either while tearing down
        (``recorder.close()`` / ``relay.shutdown()`` / ``teleop.disconnect()``
        joins) or while starting up (waiting on the IK worker's "ready" message
        across the pipe while it compiles JAX). Killing the children makes the
        blocked join/recv return so the thread can finish.

        Children whose process name is in ``spare`` are left running (the
        dataset recorder mid-finalize). Returns ``True`` if any such child was
        spared, so the caller knows to keep waiting for it.
        """
        # Snapshot the targets under the lock and only if this is still the
        # op being stopped: a slow watchdog could otherwise wake after the
        # stopped worker exited and a *new* op started, and SIGKILL the new
        # op's subprocesses. ``start()`` swaps ``_session`` / ``_baseline_children``
        # under the same lock, so either we see the old op (and its children) or
        # we see the swap and bail — never a mix.
        with self._lock:
            if self._session is not session:
                return False
            targets = [
                c
                for c in multiprocessing.active_children()
                if c.pid not in self._baseline_children and c.name not in SERVE_CHILDREN
            ]
        spared_any = False
        for child in targets:
            if spare and child.name in spare:
                session.emit(
                    f"[serve] sparing child process {child.name} "
                    f"(pid {child.pid}) while the dataset finishes saving"
                )
                spared_any = True
                continue
            session.emit(
                f"[serve] killing child process {child.name} (pid {child.pid})"
            )
            try:
                child.kill()
            except Exception as exc:  # noqa: BLE001 - best-effort
                session.emit(f"[serve] failed to kill pid {child.pid}: {exc}")
        return spared_any

    def episode_command(self, command: str) -> bool:
        """Forward an episode command (start/s/r/q) to the live op's control.

        Returns ``False`` when no op with episode control is running.
        """
        # Managed Mantis teleop and collection always track. Reject the old
        # toggle command explicitly so a stale panel (or forged API request)
        # cannot enqueue a disengage pulse. Reset remains a valid bridge
        # action because it does not serve as an operator pause control.
        if command == "bridge-toggle":
            return False
        bridge_command = {"bridge-reset": "reset"}.get(command)
        if bridge_command is not None and self._bridge_commands is not None:
            try:
                self._bridge_commands.put(bridge_command)
                return True
            except (OSError, ValueError):
                return False
        control = self._episode_control
        if control is None:
            return False
        control.push(command)
        return True

    def policy_state(self) -> dict[str, Any] | None:
        """The live op's episode phase/message/count, or None if there is none.

        Read by /api/op/status (as the ``policy`` key, kept for UI
        compatibility) so the control panel reflects whether an episode is
        recording or sitting at the between-episode gate on any computer.
        """
        control = self._episode_control
        return control.snapshot() if control is not None else None

    async def shutdown(self) -> None:
        # Server shutdown: stop and block until the op is actually gone (unlike
        # the API stop, which returns early and lets the watchdog finish).
        if self.is_running():
            await asyncio.to_thread(self._stop_blocking)

    def _stop_blocking(self) -> None:
        session = self._session
        thread = self._thread
        if session is None:
            return
        self._begin_stop(session)
        self._await_stop(session, thread)

    # -- config building ----------------------------------------------------

    @staticmethod
    def _camera_spec_for_profile(
        cameras: dict[str, Any] | None, *, mantis: bool
    ) -> dict[str, Any] | None:
        """Select the saved camera assignment for the active hardware profile.

        Both profiles support an overhead/head camera and two wrist cameras.
        Mantis keeps its own assignments so changing them does not overwrite
        the Axol rig. Missing slots in older saved specs fall back to Axol's
        entries; an explicitly blank serial keeps that Mantis slot unassigned.
        An inherited head camera must not already occupy a Mantis wrist slot.
        """
        if not cameras:
            return cameras

        selected = dict(cameras)
        # Migrate the pre-branch camera shape in memory. Before Stream and
        # Record became independent, an assigned camera was always recorded;
        # preserve that contract for stored specs and older REST clients.
        selected.setdefault("stream_resolution", selected.get("resolution") or "SVGA")
        selected.setdefault("record_resolution", "SVGA")
        selected.setdefault("stream", {})
        selected.setdefault("record", {})
        if not mantis:
            return selected

        axol_serials = cameras.get("serials") or {}
        raw_mantis = cameras.get("mantis_serials")
        mantis_serials = raw_mantis if isinstance(raw_mantis, dict) else {}
        # Wrist slots fall back to the Axol layout as before. The Head slot is
        # new to Mantis: a layout saved before it existed recorded wrists
        # only, so never inherit Axol's overhead camera into it (that would
        # silently add a third camera, or block Start when it is not attached).
        selected["serials"] = {
            slot: mantis_serials.get(
                slot, "" if slot == "overhead" else axol_serials.get(slot, "")
            )
            for slot in _CAMERA_SLOTS
        }
        return selected

    @staticmethod
    def _camera_serials(cameras: dict[str, Any] | None) -> dict[str, int]:
        """Valid ``slot -> serial`` pairs from a camera spec (empty if none)."""
        serials: dict[str, int] = {}
        for slot, raw in ((cameras or {}).get("serials") or {}).items():
            if slot not in _CAMERA_SLOTS:
                continue
            try:
                serial = int(str(raw).strip())
            except (TypeError, ValueError):
                continue
            if serial > 0:
                serials[slot] = serial
        return serials

    @staticmethod
    def _has_recording_camera(cfg: Any) -> bool:
        """Whether the parsed operation config has a real recorded camera."""
        robot_config = getattr(cfg, "robot_config", None)
        cameras = getattr(robot_config, "cameras", None)
        if not isinstance(cameras, dict):
            return False
        return any(
            int(getattr(camera, "serial", 0) or 0) > 0
            and bool(getattr(camera, "record", True))
            for camera in cameras.values()
        )

    @staticmethod
    def _resolution(
        cameras: dict[str, Any] | None, key: str, legacy: str | None = None
    ) -> str | None:
        """Resolution name for a branch, or ``None`` when off/unset.

        A value of ``"off"`` (or empty) disables the whole branch (streaming or
        recording). ``legacy`` reads the old single ``resolution`` key as the
        streaming resolution for back-compat.
        """
        from ..video.zed_sdk import ZED_RESOLUTION_DIMS

        val = (cameras or {}).get(key)
        if val is None and legacy:
            val = (cameras or {}).get(legacy)
        val = str(val or "").strip()
        if not val or val.lower() == "off":
            return None
        if val not in ZED_RESOLUTION_DIMS:
            raise ValueError(f"unknown ZED resolution {val!r}")
        return val

    @staticmethod
    def _branch(
        cameras: dict[str, Any] | None, key: str, slot: str, global_on: bool
    ) -> tuple[bool, str | None]:
        """``(enabled, eyes)`` for one camera in one branch (stream / record).

        ``cameras[key][slot]`` is per-camera participation: ``False`` / ``"off"``
        opts the camera out; an eye name (``"both"`` / ``"left"`` / ``"right"``)
        opts a stereo camera in with that eye selection; ``True`` (or absent,
        the default) opts a mono camera in. The branch is only enabled when its
        global resolution is set (``global_on``).
        """
        raw = ((cameras or {}).get(key) or {}).get(slot, True)
        enabled = raw not in (False, None, "off", "")
        eyes = raw if raw in ("both", "left", "right") else None
        return (global_on and enabled), eyes

    def _merge_camera_args(
        self,
        args: dict[str, Any],
        cameras: dict[str, Any],
        *,
        streams_video: bool,
        scaled_stream: bool = False,
    ) -> dict[str, Any]:
        """Fold a camera spec into collect-data / run-policy form args.

        Serials, capture resolution, stereo flag, per-branch enable, and per-eye
        selection map to dotted ``robot_config.cameras.*`` keys the command
        schema emits, so the result is parsed like any CLI override (those fields
        are hidden from the UI's generated form — the Cameras dialog owns them).
        Whether a slot is stereo is auto-detected from its serial (see
        :func:`almond_axol.zed.stereo_serials`).

        Streaming (the headset) and recording (the dataset) are configured
        independently, globally and per camera:

        - ``stream_resolution`` / ``record_resolution`` set the capture and
          dataset-downscale resolutions; ``"off"`` (or unset) disables that whole
          branch. ``record_resolution`` maps to collect-data's top-level
          ``dataset_resolution`` (run-policy has no such field; ``build_argv``
          drops the unknown key there).
        - ``stream`` / ``record`` are per-slot maps deciding which cameras (and,
          for stereo, which eyes) take part — mapping to ``cameras.<slot>.stream``
          / ``.record`` plus ``.stream_eyes`` (headset) and ``.eyes`` (dataset).

        A camera that takes part in neither branch is omitted entirely. Capture
        resolution per camera is the streaming resolution when it streams, else
        the recording resolution (no point grabbing larger than it records).
        ``streams_video`` says whether the *command* relays camera video to the
        headset at all; when it doesn't (run-policy), the whole streaming
        branch is ignored so every camera captures at the recording
        resolution — the size the dataset was recorded at and the policy was
        trained on.

        ``scaled_stream`` (an op with a ``stream_resolution`` field:
        collect-data, collect-dagger) lets a camera capture at the larger of
        the two resolutions and stream a smaller headset feed, scaled down on
        the GPU: the capture is the larger resolution and ``stream_resolution``
        carries the headset's. Without it the relay never scales the dataset
        up, so a recording resolution above the streaming one would silently
        record at the streaming resolution.

        Recording/policy fps is independent of the fixed 30 fps headset stream.
        Cameras normally stay at their 60 fps capture rate and the dataset or
        policy selects its configured cadence. A requested rate above the
        default raises each recording camera's physical capture rate to match;
        higher rates may still be rejected at large capture resolutions.
        """
        from ..video.zed_sdk import ZED_RESOLUTION_DIMS, ZedSdkCameraConfig

        merged = dict(args)
        serials = self._camera_serials(cameras)
        # A command that never streams headset video has no streaming branch,
        # whatever the saved settings say.
        stream_res = (
            self._resolution(cameras, "stream_resolution", legacy="resolution")
            if streams_video
            else None
        )
        record_res = self._resolution(cameras, "record_resolution")
        detected = stereo_serials()

        # The op's recording fps (settings already folded in; 0 = unset).
        try:
            recording_fps = int(float(str(args.get("fps") or 0)))
        except (TypeError, ValueError):
            recording_fps = 0
        # Same default as the LeRobot ZedCameraConfig the op parses this into.
        default_capture_fps = ZedSdkCameraConfig.fps or 0

        for slot, serial in serials.items():
            streams, s_eyes = self._branch(
                cameras, "stream", slot, stream_res is not None
            )
            records, r_eyes = self._branch(
                cameras, "record", slot, record_res is not None
            )
            if not (streams or records):
                continue  # disabled in both branches → don't open this camera
            prefix = f"robot_config.cameras.{slot}"
            merged[f"{prefix}.serial"] = serial
            merged[f"{prefix}.stream"] = streams
            merged[f"{prefix}.record"] = records
            if serial in detected:
                # Flag stereo explicitly so apply_detected_stereo leaves our eye
                # selection untouched. Recorded eyes default to the head/wrist
                # policy when omitted; stream eyes default to follow them.
                merged[f"{prefix}.stereo"] = True
                merged[f"{prefix}.eyes"] = r_eyes or (
                    "both" if slot == "overhead" else "left"
                )
                if s_eyes is not None:
                    merged[f"{prefix}.stream_eyes"] = s_eyes
            # Capture at the streaming resolution when the camera streams,
            # otherwise at the recording resolution. An op that can scale its
            # headset stream down captures at the larger of the two, so a
            # small headset feed never limits the recording.
            cap = stream_res if streams else record_res
            if scaled_stream and streams and records and stream_res and record_res:
                cap = max(
                    (stream_res, record_res),
                    key=lambda name: ZED_RESOLUTION_DIMS[name][0]
                    * ZED_RESOLUTION_DIMS[name][1],
                )
            if cap:
                dims = ZED_RESOLUTION_DIMS[cap]
                merged[f"{prefix}.width"] = dims[0]
                merged[f"{prefix}.height"] = dims[1]
            # Recording cameras must capture at least at the recording/policy
            # fps. Lower output rates are selected/decimated downstream; raise
            # physical capture only when the setting exceeds the default.
            if records and recording_fps > default_capture_fps:
                merged[f"{prefix}.fps"] = recording_fps

        if record_res is not None:
            merged["dataset_resolution"] = record_res
        if scaled_stream and stream_res is not None:
            merged["stream_resolution"] = stream_res
        return merged

    def _attach_cameras_to_teleop(
        self,
        cfg: Any,
        cameras: dict[str, Any] | None,
        session: Session,
        op_id: str = "teleop",
    ) -> None:
        """Point teleop's headset video at the configured local ZED cameras.

        Teleop only streams (no recording), so only the streaming branch applies:
        cameras opted out of streaming (or all, when streaming is globally off)
        are left off the headset feed. Teleop's ``cameras`` / ``camera_eyes``
        fields are dicts (not reachable via flat argv), so they're written onto
        the built config directly.
        """
        serials = self._camera_serials(cameras)
        if not serials:
            return
        stream_res = self._resolution(cameras, "stream_resolution", legacy="resolution")
        detected = stereo_serials()
        cam_map: dict[str, int] = {}
        camera_eyes: dict[str, str] = {}
        for slot, serial in serials.items():
            streams, s_eyes = self._branch(
                cameras, "stream", slot, stream_res is not None
            )
            if not streams:
                continue
            cam_map[slot] = serial
            if serial in detected and s_eyes is not None:
                camera_eyes[slot] = s_eyes
        if not cam_map:
            session.emit(f"[serve] {op_id}: streaming disabled (no cameras)")
            return
        cfg.cameras = cam_map
        if camera_eyes:
            cfg.camera_eyes = camera_eyes
        if stream_res:
            cfg.resolution = stream_res
        stereo_slots = sorted(s for s in cam_map if cam_map[s] in detected)
        stereo_note = f" (stereo: {', '.join(stereo_slots)})" if stereo_slots else ""
        resolution_note = f" @ {stream_res}" if stream_res else ""
        viewer = {
            "teleop": "the Teleop page and the headset",
            "sensors": "the Sensors page",
        }.get(op_id, "the headset")
        session.emit(
            f"[serve] {op_id}: streaming cameras to {viewer} "
            f"({', '.join(sorted(cam_map))}){stereo_note}{resolution_note}"
        )

    def robot_config(self, args: dict[str, Any]) -> Any:
        """Teleop's config for ``args`` on the robot, cameras attached.

        The robot agent drives the hardware with the same settings Teleop
        starts with (arm channels and gains, Jelly, kinematics, the cameras
        set to stream), without running Teleop.
        """
        if self._settings is not None:
            args = self._settings.merged_args("teleop", args)
        args = normalize_boolean_args("teleop", args)
        cfg = self._build_config("teleop", args)
        cameras = self._settings.cameras() if self._settings is not None else None
        try:
            self._attach_cameras_to_teleop(
                cfg,
                self._camera_spec_for_profile(cameras, mantis=False),
                _LogEmitter(),
                "teleop",
            )
        except Exception as exc:  # noqa: BLE001 - the robot works without cameras
            _logger.warning("robot cameras unavailable: %s", exc)
        return cfg

    def _build_config(self, op_id: str, args: dict[str, Any]) -> Any:
        from ..cli.config import parse
        from .commands import COMMANDS, build_argv

        config_class = COMMANDS[op_id].load()
        argv = build_argv(op_id, args)
        return parse(config_class, argv)

    def _log_level(self, args: dict[str, Any]) -> int:
        raw = str(args.get("log_level", "INFO")).upper()
        return getattr(logging, raw, logging.INFO)

    @staticmethod
    def _bridge_port(cfg: Any) -> int:
        """VR server port from native teleop or LeRobot collection config."""
        server = getattr(cfg, "vr_server", None)
        if server is None:
            teleop = getattr(cfg, "teleop_config", None)
            server = getattr(teleop, "vr_server_config", None)
        return int(getattr(server, "port", 8000))

    def _start_tracker_bridge(self, session: Session, cfg: Any, op_id: str) -> None:
        """Start the selected tracker bridge and wait for initialization."""
        from ..tracker import load_tracker_config
        from ..tracker.config import select_tracker_backend, validate_lighthouse_quality
        from ..tracker.lighthouse_validation import LIGHTHOUSE_ACQUISITION_TIMEOUT_S
        from ..tracker.trigger import validate_trigger_full_scale

        config = load_tracker_config()
        source = str(getattr(cfg, "mantis_source", "lighthouse"))
        if source != "lighthouse":
            raise RuntimeError(
                f"Mantis source {source!r} does not use a tracker bridge"
            )
        backend = "survive"
        select_tracker_backend(config, backend)
        # Lighthouse must receive fresh station identity broadcasts before it
        # reports ready. Give the child its full acquisition window plus spawn
        # overhead.
        ready_timeout = LIGHTHOUSE_ACQUISITION_TIMEOUT_S + 15.0
        server = getattr(cfg, "vr_server", None)
        if server is None:
            teleop = getattr(cfg, "teleop_config", None)
            server = getattr(teleop, "vr_server_config", None)
        pose_source_id = getattr(server, "expected_pose_source_id", None)
        if not pose_source_id:
            raise RuntimeError(
                "managed Mantis operation is missing its exact pose-source token"
            )
        # A managed Mantis run has one authoritative channel map: the channels
        # its grippers open.  tracker.bridge may have custom trigger overrides
        # for standalone diagnostics, but carrying those into an operation
        # could leave its controls attached to the old logical side after a hub
        # swap, so managed trigger readers always follow the run config.
        _bind_managed_mantis_trigger_channels(config, cfg)
        config.trigger_full_scale_left = validate_trigger_full_scale(
            getattr(cfg, "mantis_left_trigger_full_scale", 1.0)
        )
        config.trigger_full_scale_right = validate_trigger_full_scale(
            getattr(cfg, "mantis_right_trigger_full_scale", 1.0)
        )
        # Pin the policy collect-data resolved so its gates and the bridge
        # cannot disagree if the saved setting changes meanwhile.
        quality = getattr(cfg, "_lighthouse_quality", None)
        if quality is not None:
            config.lighthouse_quality = validate_lighthouse_quality(quality)
        if (
            config.left is None or config.right is None
        ) and not config.allow_single_side:
            raise RuntimeError(
                f"No complete {source} tracker binding is saved; open Settings → "
                "Mantis and select Identify trackers first"
            )
        ctx = multiprocessing.get_context("spawn")
        stop_event = ctx.Event()
        command_queue = ctx.Queue()
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_managed_tracker_bridge_main,
            args=(
                config,
                stop_event,
                command_queue,
                child_conn,
                self._bridge_port(cfg),
                op_id in {"teleop", "collect-data"},
                pose_source_id,
            ),
            name="tracker-bridge",
            daemon=True,
        )
        # Publish ownership before start(): multiprocessing can raise after a
        # child has already inherited the tracker dongle, and an interrupt in
        # that window must still leave an object the common teardown can reap.
        with self._lock:
            self._bridge_process = process
            self._bridge_stop_event = stop_event
            self._bridge_commands = command_queue

        try:
            process.start()
            child_conn.close()
            try:
                if not parent_conn.poll(ready_timeout):
                    raise RuntimeError(
                        f"tracker bridge did not initialize within {ready_timeout:.0f}s"
                    )
                result = parent_conn.recv()
                if not result.get("ok"):
                    raise RuntimeError(result.get("error") or "tracker bridge failed")
            except (EOFError, OSError) as exc:
                raise RuntimeError("tracker bridge exited during startup") from exc
        except BaseException as startup_error:
            try:
                self._stop_tracker_bridge(session)
            except BaseException as cleanup_error:
                startup_error.add_note(
                    "additional tracker-bridge startup cleanup failure: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise
        finally:
            try:
                child_conn.close()
            except OSError:
                pass
            try:
                parent_conn.close()
            except OSError:
                pass
        session.emit(
            f"[serve] Mantis tracker bridge ready (pid {process.pid}, "
            f"backend {config.backend})"
        )
        monitor = threading.Thread(
            target=self._monitor_tracker_bridge,
            args=(session, process, stop_event),
            name="tracker-bridge-monitor",
            daemon=True,
        )
        with self._lock:
            self._bridge_monitor = monitor
        try:
            monitor.start()
        except BaseException as startup_error:
            try:
                self._stop_tracker_bridge(session)
            except BaseException as cleanup_error:
                startup_error.add_note(
                    "additional tracker-bridge monitor cleanup failure: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise

    def _monitor_tracker_bridge(
        self, session: Session, process: multiprocessing.Process, stop_event: Any
    ) -> None:
        """Turn an unexpected post-readiness bridge exit into an op failure."""
        process.join()
        with self._lock:
            expected = (
                stop_event.is_set()
                or self._bridge_process is not process
                or self._session is not session
            )
        if expected:
            return
        detail = (
            f"exit code {process.exitcode}"
            if process.exitcode is not None
            else "unknown exit status"
        )
        message = f"Mantis tracker bridge exited unexpectedly ({detail})"
        session.emit(f"[serve] error: {message}")
        self._mark_terminal(session, "error", error=message)
        self._stop_event.set()
        loop, task = self._async_loop, self._async_task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def _stop_tracker_bridge(self, session: Session) -> None:
        """Stop and reap the bridge child owned by the current operation."""
        with self._lock:
            process = self._bridge_process
            stop_event = self._bridge_stop_event
            command_queue = self._bridge_commands
            monitor = self._bridge_monitor
        if process is None:
            return
        if stop_event is not None:
            stop_event.set()
        # A Process whose start() failed before native creation has pid=None and
        # rejects join()/is_alive(); it still owns the queue objects above.
        process_started = getattr(process, "pid", object()) is not None
        if process_started:
            process.join(timeout=_BRIDGE_STOP_TIMEOUT_S)
        process_alive = process_started and process.is_alive()
        if process_alive:
            session.emit("[serve] tracker bridge did not stop cleanly; terminating")
            process.terminate()
            process.join(timeout=1.0)
            process_alive = process.is_alive()
        if process_alive:
            session.emit("[serve] tracker bridge ignored terminate; killing")
            process.kill()
            process.join(timeout=1.0)
            process_alive = process.is_alive()
        if command_queue is not None:
            command_queue.close()
            # Reset commands are disposable once this bridge is stopping.
            # Never let a stuck multiprocessing feeder wedge operation cleanup.
            command_queue.cancel_join_thread()
        if (
            monitor is not None
            and monitor is not threading.current_thread()
            and (monitor.ident is not None or monitor.is_alive())
        ):
            monitor.join(timeout=1.0)
        if process_alive:
            # Retain ownership so is_running() keeps future operations out of
            # this process until the server is restarted and the native child
            # can no longer hold the tracker dongle.
            message = "Mantis tracker bridge could not be killed; restart axol serve"
            session.emit(f"[serve] error: {message}")
            self._mark_terminal(session, "error", error=message)
            return
        with self._lock:
            if self._bridge_process is process:
                self._bridge_process = None
                self._bridge_stop_event = None
                self._bridge_commands = None
                self._bridge_monitor = None
        session.emit("[serve] Mantis tracker bridge stopped")

    # -- async ops (teleop / gravity-comp) ----------------------------------

    def _run_async(
        self,
        session: Session,
        op_id: str,
        cfg: Any,
        log_level: int,
        needs_robot: bool,
        manage_bridge: bool,
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._async_loop = loop

        async def _wrap() -> None:
            from .commands import COMMANDS

            core = COMMANDS[op_id].load_entrypoint()
            await core(cfg)

        cleanup_uncertain = False
        self._start_stall_watchdog(session, needs_robot)
        with _Capture(session, log_level):
            try:
                if manage_bridge:
                    self._start_tracker_bridge(session, cfg, op_id)
                task = loop.create_task(_wrap())
                self._async_task = task
                loop.run_until_complete(task)
            except asyncio.CancelledError:
                pass
            except HardwareCleanupError as exc:
                cleanup_uncertain = True
                self._mark_terminal(
                    session, "error", error=f"{type(exc).__name__}: {exc}"
                )
                session.emit(f"[serve] error: {session.error}")
            except Exception as exc:  # noqa: BLE001
                cleanup_uncertain = is_hardware_cleanup_uncertain(exc)
                self._mark_terminal(
                    session, "error", error=f"{type(exc).__name__}: {exc}"
                )
                session.emit(f"[serve] error: {session.error}")
            finally:
                if manage_bridge:
                    self._stop_tracker_bridge(session)
                try:
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:  # noqa: BLE001
                    pass
                loop.close()
                self._async_loop = None
                self._async_task = None
        self._finish(session, needs_robot, cleanup_uncertain=cleanup_uncertain)

    # -- thread ops (collect-data / run-policy / replay-dataset) ------------

    def _run_thread(
        self,
        session: Session,
        op_id: str,
        cfg: Any,
        log_level: int,
        needs_robot: bool,
        manage_bridge: bool,
    ) -> None:
        from .commands import COMMANDS

        cmd = COMMANDS[op_id]
        cleanup_uncertain = False
        self._start_stall_watchdog(session, needs_robot)
        with _Capture(session, log_level):
            try:
                if manage_bridge:
                    self._start_tracker_bridge(session, cfg, op_id)
                core = cmd.load_entrypoint()
                control_cls = cmd.load_episode_control()
                if control_cls is None:
                    core(cfg, stop_event=self._stop_event)
                else:
                    # Episode decisions (save / rerecord / quit) arrive from the
                    # API rather than stdin; the op blocks on this object and the
                    # panel reads its phase back via policy_state().
                    control = control_cls(self._stop_event)
                    self._episode_control = control
                    core(cfg, stop_event=self._stop_event, control=control)
            except HardwareCleanupError as exc:
                cleanup_uncertain = True
                self._mark_terminal(
                    session, "error", error=f"{type(exc).__name__}: {exc}"
                )
                session.emit(f"[serve] error: {session.error}")
            except Exception as exc:  # noqa: BLE001
                cleanup_uncertain = is_hardware_cleanup_uncertain(exc)
                self._mark_terminal(
                    session, "error", error=f"{type(exc).__name__}: {exc}"
                )
                session.emit(f"[serve] error: {session.error}")
            finally:
                self._episode_control = None
                if manage_bridge:
                    self._stop_tracker_bridge(session)
        self._finish(session, needs_robot, cleanup_uncertain=cleanup_uncertain)

    # -- shared teardown ----------------------------------------------------

    def _mark_terminal(
        self, session: Session, status: str, *, error: str | None = None
    ) -> None:
        """Move a session to a terminal state (``exited`` / ``error``).

        Taken under the lock so it can't interleave with :meth:`_begin_stop`'s
        running-check-then-flip. Never downgrades an existing ``error`` (the
        first failure wins, and a stop arriving after an error stays ``error``).
        """
        with self._lock:
            if session.status == "error":
                return
            if error is not None:
                session.error = error
            session.status = status
            if status == "exited":
                session.exit_code = 0

    def _finish(
        self,
        session: Session,
        needs_robot: bool,
        *,
        cleanup_uncertain: bool = False,
    ) -> None:
        if session.progress is not None:
            progress.end(session.progress)
        if cleanup_uncertain:
            # The operation could not confirm it torqued the motors off.  Do
            # not make the operator prove it by hand: look now, and only
            # reserve the robot when the motors really cannot be shown safe.
            if self._robot_link is None:
                refusal: str | None = "no robot link to probe the motors with"
            else:
                session.emit(
                    "[serve] hardware cleanup could not be verified; probing the motors"
                )
                refusal = prove_motors_torque_free(
                    self._robot_link, self._run_power_lost
                )
            if refusal is None:
                cleanup_uncertain = False
                session.emit(
                    "[serve] every motor reads disabled or unpowered; robot released"
                )
            else:
                with self._lock:
                    self._hardware_cleanup_uncertain = True
                    self._lockout_power_lost = self._run_power_lost
                message = (
                    f"{refusal}; robot ownership remains reserved. Cut motor "
                    "power, then use Re-check motors in the control panel "
                    "(POST /api/op/clear-lockout) to release it"
                )
                self._mark_terminal(session, "error", error=session.error or message)
                session.emit(f"[serve] safety lockout: {message}")
        self._mark_terminal(session, "exited")
        session.emit(f"[serve] {session.command_id} finished")
        if needs_robot and self._robot_link is not None and not cleanup_uncertain:
            try:
                self._robot_link.reacquire()
                session.emit("[serve] robot link reacquired")
            except Exception as exc:  # noqa: BLE001
                message = f"robot link reacquire failed: {exc}"
                self._mark_terminal(session, "error", error=message)
                session.emit(f"[serve] error: {message}")
                _logger.warning("robot reacquire failed: %s", exc)
        if self._jelly_released and not cleanup_uncertain:
            self._jelly_released = False
            try:
                if self._jelly_link.reacquire():
                    session.emit("[serve] Jelly link reacquired")
            except Exception as exc:  # noqa: BLE001 - devices left in error state
                session.emit(f"[serve] warning: Jelly link reacquire failed: {exc}")
                _logger.warning("Jelly reacquire failed: %s", exc)
        session.close_stream()
