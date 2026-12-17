"""Process + socket link to the ``axol-rt`` realtime core.

Owns the ``axol-rt serve`` subprocess and the length-prefixed Unix-socket
protocol (see ``rust/axol-rt/src/serve.rs`` for the wire format and the
core's safety semantics).
"""

from __future__ import annotations

import asyncio
import logging
import os
import select
import shutil
import struct
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ..constants import RT_TARGET_FIELDS
from ..motor.bus import is_stall_report, set_channel_stalled

_logger = logging.getLogger(__name__)

_TARGET_SLOT_FMT = struct.Struct(f"<{RT_TARGET_FIELDS}d")
# Pseudo-state queued by the reader when the core drops the socket, so a
# pending state wait fails at once (the core never emits a state with this
# text — its states are lowercase words / "fault: ..." / "limp: ...").
_CLOSED_STATE = "<connection closed>"

# One telemetry entry per slot: pos (rad), vel (rad/s), tau (Nm), age_us.
_FEEDBACK_SLOTS = 8
_FEEDBACK_FMT = struct.Struct("<BB" + "3dI" * _FEEDBACK_SLOTS)
# Trailer after the slots: whether a target has been applied, its seq, and
# the age (us) of the first CAN frame sent from it.
_APPLIED_FMT = struct.Struct("<BII")
# Last: when the core built the packet, on CLOCK_MONOTONIC (s). The ages are
# relative to it.
_SENT_FMT = struct.Struct("<d")
_SENT_OFFSET = 1 + _FEEDBACK_FMT.size + _APPLIED_FMT.size

#: One parsed telemetry slot: (position, velocity, torque, receive_ts) —
#: receive_ts is the frame's CAN receive time reconstructed on this host's
#: ``time.time()`` clock from the packet's per-slot age.
FeedbackSlot = tuple[float, float, float, float]

_CONNECT_TIMEOUT_S = 5.0
# PREP includes the MyActuator reset settle (~2.2 s per bus, run serially).
_PREP_TIMEOUT_S = 15.0
_ARM_TIMEOUT_S = 15.0

#: Config/target protocol generation this package speaks; every ``C`` config
#: opens with ``proto <CONFIG_PROTO>`` and the core refuses a mismatch (see
#: ``CONFIG_PROTO`` in ``rust/axol-rt/src/serve.rs`` for the history). Bump
#: both together whenever the config or target layout changes meaning — a
#: package and a binary from different checkouts must fail at configure
#: time, not arm and then silently reject every target. 18 changes no layout:
#: it requires a core that stops on the arm hub's no-ACK report, because this
#: package flashes hubs to the firmware that no longer backs up on an e-stop.
#: 19 adds the optional ``tracking_profile mink`` line (Mink IK sessions).
#: 20 adds the ``thermal`` line (the Damiao wrists' temperature limit,
#: :class:`~almond_axol.robot.config.WristThermalConfig`).
#: 21 changes no layout: it requires a core that refuses a MyActuator with
#: Exchange Phase 0 and Change Motor Direction off, or with a current sample
#: resistor that doesn't match its model, and sets MAX_TORQUE to the model's
#: rating at bring-up.
#: 22 adds the applied trailer to ``F`` telemetry: the newest target each bus
#: has started using and when its first CAN frame went out.
CONFIG_PROTO = 22


def config_header() -> list[str]:
    """The lines every ``C`` config starts with (the protocol declaration)."""
    return [f"proto {CONFIG_PROTO}"]


def find_binary() -> str:
    """Locate ``axol-rt``: env override, this checkout's build, then PATH."""
    env = os.environ.get("AXOL_RT_BIN")
    if env:
        return env
    repo_build = (
        Path(__file__).resolve().parents[2]
        / "rust"
        / "axol-rt"
        / "target"
        / "release"
        / "axol-rt"
    )
    if repo_build.exists():
        return str(repo_build)
    on_path = shutil.which("axol-rt")
    if on_path:
        return on_path
    raise FileNotFoundError(
        "axol-rt binary not found — build it with "
        "`cargo build --release` in rust/axol-rt, put it on PATH, or set "
        "AXOL_RT_BIN"
    )


# Longest a message may wait for room on the socket. The core drains it every
# tick, so this only ever runs out when the core has stopped.
_WRITE_TIMEOUT_S = 0.25


class RtLinkError(RuntimeError):
    """The realtime core reported a fault or went away."""


class RtLink:
    """One ``axol-rt serve`` subprocess and its socket connection."""

    def __init__(
        self, binary: str | None = None, trace_prefix: str | None = None
    ) -> None:
        self._binary = binary or find_binary()
        self._trace_prefix = trace_prefix
        self._socket_path = f"/tmp/axol-rt-{os.getpid()}.sock"
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        # The connected socket's descriptor. Every message is written to it
        # directly under ``_write_lock`` (see :meth:`_send`), so a thread other
        # than the event loop's, such as Joint Tracker's, can send a target on
        # time while the loop is busy. None until connected, and after close.
        self._write_fd: int | None = None
        self._write_lock = threading.Lock()
        # Set when a write could not finish, which leaves a partial message on
        # the socket: nothing more can be framed after it.
        self._write_error: str | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._states: asyncio.Queue[str] = asyncio.Queue()
        self._fault: str | None = None
        self._limp: str | None = None
        # Interfaces this core has reported a TX stall on (published through
        # ``motor.bus.stalled_channels`` for the serve layer's power-loss
        # watchdog); cleared when the link closes.
        self._stalled_ifaces: set[str] = set()
        # Called for each telemetry packet: (side, {slot: FeedbackSlot}).
        self.on_feedback: Callable[[int, dict[int, FeedbackSlot]], None] | None = None
        # Per side: (seq, applied_ts) of the newest target the core has started
        # sending to the motors, applied_ts on time.time(). Updated before
        # on_feedback runs for the same packet.
        self.applied: dict[int, tuple[int, float]] = {}

    async def start(self) -> None:
        """Launch the core and connect. The core is idle until configured."""
        self._fault = None
        self._limp = None
        # stdout/stderr inherit the console: the core logs little, and what
        # it does log (bring-up, faults) belongs in the teleop output.
        env = dict(os.environ)
        # Keep the motor deadlines independent of Python/IK/video scheduling.
        # On every partitioned host (4+ cores — Jetson and Pi 5 alike)
        # affinity.core_groups() reserves two CAN cores disjoint from Python
        # control; the Rust process pins one bus thread to each and enters
        # SCHED_FIFO on it. The binary carries CAP_SYS_NICE (`axol rt.install`
        # sets it) so that works from any launcher; without it the core
        # refuses to arm rather than run the phase-sensitive damping on CFS
        # timing (see configure_bus_scheduling in serve.rs).
        from ..utils.affinity import core_groups

        groups = core_groups()
        if groups is not None:
            can_cores = sorted(groups["can"])
            background_cores = sorted(groups["recorder"])
            if background_cores:
                # The Rust trace writers are spawned by the CAN threads. Give
                # them an explicit throughput-safe destination so trace file
                # flush/truncate work runs with the dataset recorder instead
                # of inheriting either a CAN core or this process's realtime
                # core (on 12+ cores the recorder's own pair, free of FIFO
                # camera work). Rust validates and applies the mask before
                # opening or writing the trace.
                env["AXOL_RT_BACKGROUND_CPUS"] = ",".join(
                    str(core) for core in background_cores
                )
            if len(can_cores) >= 2 and groups["can"].isdisjoint(groups["realtime"]):
                env["AXOL_RT_CPU_LEFT"] = str(can_cores[0])
                env["AXOL_RT_CPU_RIGHT"] = str(can_cores[1])
                env["AXOL_RT_FIFO_PRIORITY"] = "20"
        if self._trace_prefix is not None:
            env["AXOL_RT_TRACE"] = f"{self._trace_prefix}_rt"
            env["AXOL_RT_TRACE_GATED"] = "1"
        # Own process group: a terminal Ctrl-C (and the serve manager's Stop,
        # which SIGINTs the whole group) must reach *Python only*. The core
        # treats SIGINT/SIGTERM as "exit holding", so if it shared our group
        # the interrupt would kill the motor owner at the very moment the
        # flow starts its return-to-rest ramp. Python still ends the core
        # itself in close(); a Python that dies outright drops the socket and
        # the core exits on the lost client, motors holding.
        self._proc = subprocess.Popen(
            [self._binary, "serve", "--socket", self._socket_path],
            env=env,
            process_group=0,
        )
        deadline = asyncio.get_running_loop().time() + _CONNECT_TIMEOUT_S
        while True:
            try:
                self._reader, self._writer = await asyncio.open_unix_connection(
                    self._socket_path
                )
                break
            except (ConnectionRefusedError, FileNotFoundError):
                if self._proc.poll() is not None:
                    raise RtLinkError(
                        f"axol-rt exited during startup (code {self._proc.returncode})"
                    ) from None
                if asyncio.get_running_loop().time() > deadline:
                    raise RtLinkError("timed out connecting to axol-rt") from None
                await asyncio.sleep(0.05)
        sock = self._writer.get_extra_info("socket")
        if sock is not None:
            with self._write_lock:
                self._write_fd = sock.fileno()
                self._write_error = None
        self._reader_task = asyncio.create_task(
            self._read_loop(), name="rt-link-reader"
        )

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                header = await self._reader.readexactly(4)
                (size,) = struct.unpack("<I", header)
                payload = await self._reader.readexactly(size)
                tag = payload[:1]
                if tag == b"F":
                    sent = self._packet_time(payload)
                    applied = self._parse_applied(payload, sent)
                    if applied is not None:
                        self.applied[payload[1]] = applied
                    if self.on_feedback is not None:
                        side, slots = self._parse_feedback(payload, sent)
                        self.on_feedback(side, slots)
                    continue
                body = payload[1:].decode("utf-8", errors="replace")
                if tag == b"S":
                    if body.startswith("limp:"):
                        # Loss-of-trust fault (timing, silent motor): the
                        # core is still serving, but every arm joint is at
                        # kp = 0 with the streamed gravity feedforward, and
                        # stays that way for the session. Sends remain open —
                        # Axol turns motion_control into gravity comp so
                        # the t_ff keeps tracking the hand-guided pose.
                        _logger.warning("axol-rt: %s", body)
                        if self._limp is None:
                            self._limp = body
                    elif body.startswith("fault:"):
                        # The core has stopped streaming on both buses and
                        # left the motors on their last command (it never
                        # disables on a fault). Latch the reason so the next
                        # target/control action fails too, instead of
                        # leaving a UI operation apparently alive after its
                        # motor owner has stopped.
                        _logger.info("axol-rt: %s", body)
                        self._fault = body
                        self._note_stall(body)
                    else:
                        _logger.info("axol-rt: %s", body)
                    self._states.put_nowait(body)
                elif tag == b"L":
                    _logger.info("axol-rt: %s", body)
                elif tag == b"W":
                    # A degraded transition the core wants noticed (timing
                    # degraded with its stall attribution, memory not
                    # locked): not a state change, but worth the journal's
                    # WARNING level so a field log can be read for it.
                    _logger.warning("axol-rt: %s", body)
                else:
                    _logger.warning("axol-rt: unknown message tag %r", tag)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            _logger.info("axol-rt: connection closed")
            # Wake any state wait immediately (a refused config, a crash)
            # instead of leaving it to run out its timeout.
            self._states.put_nowait(_CLOSED_STATE)
        except asyncio.CancelledError:
            raise

    @staticmethod
    def _packet_time(payload: bytes) -> float:
        """When the core built an `F` packet, on this host's ``time.time()``.

        The core stamps the packet on CLOCK_MONOTONIC, the clock
        ``time.monotonic()`` reads, so the time it waited in the socket for
        this reader is subtracted out: a reader that stalls doesn't move the
        receive times it reconstructs from the packet's ages. A packet
        without the stamp (an older core) counts as built now.
        """
        now = time.time()
        if len(payload) < _SENT_OFFSET + _SENT_FMT.size:
            return now
        (sent_mono,) = _SENT_FMT.unpack_from(payload, _SENT_OFFSET)
        return now - max(0.0, time.monotonic() - sent_mono)

    @staticmethod
    def _parse_feedback(
        payload: bytes, sent: float | None = None
    ) -> tuple[int, dict[int, FeedbackSlot]]:
        """Decode one `F` telemetry packet (layout: see ``build_feedback``
        in ``serve.rs`` and its ``feedback_packet_layout`` test).

        Per-slot receive timestamps are the packet's build time (``sent``,
        from :meth:`_packet_time`) less each slot's age_us: the frames' CAN
        receive times on this host's ``time.time()`` clock, however late the
        packet is read.
        """
        vals = _FEEDBACK_FMT.unpack_from(payload, 1)
        side, mask = vals[0], vals[1]
        now = RtLink._packet_time(payload) if sent is None else sent
        slots: dict[int, FeedbackSlot] = {}
        for i in range(_FEEDBACK_SLOTS):
            if not mask & (1 << i):
                continue
            pos, vel, tau, age_us = vals[2 + i * 4 : 6 + i * 4]
            slots[i] = (pos, vel, tau, now - age_us / 1e6)
        return side, slots

    @staticmethod
    def _parse_applied(
        payload: bytes, sent: float | None = None
    ) -> tuple[int, float] | None:
        """``(seq, applied_ts)`` from an `F` packet's applied trailer.

        ``applied_ts`` is when the core sent the first CAN frame computed from
        target ``seq``, reconstructed on ``time.time()`` from the trailer's age
        like the slot timestamps. ``None`` before any target has gone out (or
        from a packet without the trailer).
        """
        offset = 1 + _FEEDBACK_FMT.size
        if len(payload) < offset + _APPLIED_FMT.size:
            return None
        valid, seq, age_us = _APPLIED_FMT.unpack_from(payload, offset)
        if not valid:
            return None
        now = RtLink._packet_time(payload) if sent is None else sent
        return seq, now - age_us / 1e6

    @property
    def fault(self) -> str | None:
        """The latched ``fault: ...`` state from the core, if any.

        Set once the core reports a fault; the bus threads have stopped
        streaming and the motors are holding their last command. Teardown
        consults this to leave them holding rather than disabling.
        """
        return self._fault

    @property
    def limp(self) -> str | None:
        """The latched ``limp: ...`` state from the core, if any.

        Set once the core has dropped every arm joint to kp = 0 with gravity
        feedforward after a loss-of-trust fault. The link stays open — the
        core still wants gravity-comp targets — but the session is over as
        far as motion is concerned; teardown leaves the motors limp rather
        than disabling.
        """
        return self._limp

    def _send(self, payload: bytes, *, allow_faulted: bool = False) -> None:
        """Frame and write one message. Safe from any thread.

        Messages go straight to the socket under ``_write_lock``, never into
        the asyncio transport's buffer, so a writer on another thread can't
        interleave with a buffered write and each message stays whole. A
        message the socket can't take at once waits for room, up to
        ``_WRITE_TIMEOUT_S``: the core reads continuously, so a full socket
        means it has stopped, and the link is then broken.
        """
        if self._fault is not None and not allow_faulted:
            raise RtLinkError(f"axol-rt: {self._fault}")
        if self._writer is None or self._writer.is_closing():
            raise RtLinkError("axol-rt link is not connected")
        frame = struct.pack("<I", len(payload)) + payload
        with self._write_lock:
            if self._write_error is not None:
                raise RtLinkError(f"axol-rt link is broken: {self._write_error}")
            fd = self._write_fd
            if fd is None:
                # Not connected through connect() (a test's stand-in writer).
                self._writer.write(frame)
                return
            self._write_all(fd, frame)

    def _write_all(self, fd: int, frame: bytes) -> None:
        """Write all of ``frame`` to ``fd``; the caller holds ``_write_lock``."""
        view = memoryview(frame)
        deadline = time.monotonic() + _WRITE_TIMEOUT_S
        while view:
            try:
                view = view[os.write(fd, view) :]
                continue
            except (BlockingIOError, InterruptedError):
                pass
            except OSError as exc:
                self._write_error = str(exc) or type(exc).__name__
                raise RtLinkError(f"axol-rt link write failed: {exc}") from exc
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._write_error = "the core stopped reading"
                raise RtLinkError(
                    "axol-rt stopped reading: a message could not be sent in "
                    f"{_WRITE_TIMEOUT_S:g} s"
                )
            select.select([], [fd], [], remaining)

    async def _await_state(
        self, expected: str, timeout: float, *, tolerate_fault: bool = False
    ) -> None:
        """Wait for a state message; a ``fault:`` state raises unless
        ``tolerate_fault`` (teardown after a fault still wants the ack)."""
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise RtLinkError(f"timed out waiting for {expected!r} from axol-rt")
            try:
                state = self._states.get_nowait()
            except asyncio.QueueEmpty:
                # A core that exits without acking (a config it refused, a
                # crash) never sends a state; notice the exit instead of
                # sitting out the whole timeout with the operator none the
                # wiser. An ack the core sent just before exiting (disarm)
                # may still be in flight to the reader task, so give it a
                # moment to land before calling the exit unacked.
                proc = self._proc
                exited = proc is not None and proc.poll() is not None
                wait = min(remaining, 0.5 if exited else 0.1)
                try:
                    state = await asyncio.wait_for(self._states.get(), wait)
                except asyncio.TimeoutError:
                    if exited:
                        assert proc is not None
                        raise RtLinkError(
                            f"axol-rt exited (code {proc.returncode}) "
                            f"before acking {expected!r}"
                        ) from None
                    continue
            if state == expected:
                return
            if state.startswith("fault:") and not tolerate_fault:
                raise RtLinkError(f"axol-rt: {state}")
            if state == _CLOSED_STATE:
                raise RtLinkError(
                    f"axol-rt closed the connection while {expected!r} was awaited"
                )
            # Unrelated state (e.g. a stats line routed as state) — keep waiting.

    async def configure(self, config_text: str) -> None:
        """Ship the ``C`` config and wait for ``config-ok``.

        The core refuses a config whose ``proto`` line does not match its
        own :data:`CONFIG_PROTO` (or that has none) by exiting; its reason
        goes to the inherited stderr. Here that becomes an error naming the
        binary and the fix, since the usual cause is a package updated
        without rebuilding the core (or the reverse).
        """
        self._send(b"C" + config_text.encode())
        try:
            await self._await_state("config-ok", 5.0)
        except RtLinkError as exc:
            proc = self._proc
            if proc is None or proc.poll() is None:
                raise
            raise RtLinkError(
                f"axol-rt at {self._binary} refused the configuration and exited "
                f"(code {proc.returncode}). This package speaks proto "
                f"{CONFIG_PROTO}; a binary built from another checkout will not. "
                "Rebuild it with `axol rt.install` (dev checkout: `cargo build "
                "--release` in rust/axol-rt) so both come from the same commit."
            ) from exc

    async def prep(self) -> None:
        self._send(b"P")
        await self._await_state("prepped", _PREP_TIMEOUT_S)

    async def arm(self) -> None:
        self._send(b"A")
        await self._await_state("armed", _ARM_TIMEOUT_S)

    async def disarm(self) -> None:
        # Always deliverable, fault or not. On a healthy session `D` is the
        # deliberate stop and the core disables the motors. After a fault the
        # core's bus threads have already stopped *without* disabling, and
        # while limp they are serving gravity comp; in both cases `D` only
        # stops the threads and acks so teardown proceeds in order — torque
        # stays as it is.
        self._send(b"D", allow_faulted=True)
        await self._await_state("disarmed", 5.0, tolerate_fault=True)

    def send_target(
        self,
        side: int,
        seq: int,
        cmds: list[tuple[float, ...]],
    ) -> None:
        """Ship one arm's 8 slot tuples (p_des, mode, kp, kd, gravity t_ff,
        kd_host, damp_w0, damp_q, j_eff, tau_cap — ``RT_TARGET_FIELDS``
        each; the gripper slot repurposes the first three as
        target/speed/torque). mode ≥ 0.5 runs the core's tracker +
        friction/inertia terms, 0 is passthrough (gravity comp). tau_cap is
        a per-command spring-torque cap in Nm that tightens the joint's
        configured cap for this command; 0 leaves the configured cap alone.
        Sync and safe from any thread: the message is written to the
        socket at once (see :meth:`_send`)."""
        payload = struct.pack("<cBI", b"T", side, seq & 0xFFFFFFFF) + b"".join(
            _TARGET_SLOT_FMT.pack(*cmd) for cmd in cmds
        )
        self._send(payload)

    def set_recording_engaged(self, engaged: bool) -> None:
        """Gate the automatic Rust trace to the current teleop segment."""
        if self._trace_prefix is None:
            return
        if engaged:
            self._send(struct.pack("<cBd", b"R", 1, time.monotonic()))
        else:
            self._send(struct.pack("<cB", b"R", 0))

    def _note_stall(self, fault: str) -> None:
        """Publish a ``fault: <iface>: TX queue stalled ...`` process-wide.

        The core owns the CAN sockets while armed, so it — not a
        :class:`~almond_axol.motor.bus.CanBus` — is the one that sees the
        e-stop cut motor power (nothing ACKs, the TX queue stays full past
        ``STALL_DETECT``). The bus thread names its interface at the front of
        the message, which is what the serve layer's watchdog keys on.
        """
        if not is_stall_report(fault):
            return
        body = fault.removeprefix("fault:").strip()
        iface, sep, _rest = body.partition(":")
        iface = iface.strip()
        if not sep or not iface or any(ch.isspace() for ch in iface):
            _logger.warning("axol-rt: stall report without an interface: %s", fault)
            return
        if iface not in self._stalled_ifaces:
            self._stalled_ifaces.add(iface)
            set_channel_stalled(iface, True)

    async def close(self) -> None:
        """Tear down the link and the core process."""
        # A closed core reports nothing: the stall belonged to this session's
        # bus owner, not to whoever opens the interface next.
        for iface in self._stalled_ifaces:
            set_channel_stalled(iface, False)
        self._stalled_ifaces.clear()
        if self._reader_task is not None:
            reader_task = self._reader_task
            self._reader_task = None
            reader_task.cancel()
            try:
                await reader_task
            except asyncio.CancelledError:
                pass
            except BaseException:  # noqa: BLE001 - process teardown is mandatory
                _logger.exception("axol-rt: reader failed during link teardown")
        with self._write_lock:  # no thread writes to a descriptor being closed
            self._write_fd = None
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:  # noqa: BLE001 - still terminate the core
                _logger.exception("axol-rt: writer failed during link teardown")
            self._writer = None
        if self._proc is not None:
            if self._proc.poll() is None:
                # SIGTERM → the core stops streaming and exits. It does not
                # disable on a signal; a disarm (`D`) must already have run
                # if torque-off was wanted.
                self._proc.terminate()
                try:
                    await asyncio.to_thread(self._proc.wait, 5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    await asyncio.to_thread(self._proc.wait)
            self._proc = None
        try:
            os.unlink(self._socket_path)
        except OSError:
            pass
