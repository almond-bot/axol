"""
Telescoping lift on Jelly — jelly_legs CAN driver.

The lift legs are driven by our own PCB (firmware: ``jelly_legs`` in the
circuits-py repo, ``designs/jelly_legs/firmware``), which replaced the
Jiecang JCB35N2 control box. Two wirings are supported, and ``axol
can.setup`` tells them apart by probing:

- **Own chest bus** — the board sits alone on a second single-channel
  adapter (:data:`~almond_axol.constants.CAN_CHEST`).
- **Shared wheel bus** — the board hangs off the same bus as the four
  Damiao wheel motors (:data:`~almond_axol.constants.CAN_BASE`). Its IDs
  (0x420-0x422) are clear of every Damiao range (commands 0x01-0x04,
  mode frames 0x101-0x304, feedback 0x11-0x14, register access 0x7FF), and
  the firmware only queues frames addressed to 0x420, so both protocols
  coexist on one 1 Mbps bus.

:func:`resolve_lift_channel` picks the interface for the ``None`` default:
the chest bus when that interface exists, otherwise the wheel bus.

Protocol (classic CAN 2.0, 11-bit IDs, 1 Mbps, little-endian; the firmware
README is the spec):

- The board listens on **0x420** (byte 0 = opcode) and answers/broadcasts
  status on **0x421** (power telemetry on **0x422**).
- Positions on the wire are permille of homed travel (0 = fully lowered,
  1000 = fully raised, 0xFFFF = not homed); speeds are encoder counts/s
  (~650 = full speed).
- ``JOG`` (opcode 0x06) is hold-to-move with a **300 ms deadman**: it must
  be re-sent while held, and a dead host stops the legs. This maps exactly
  onto :meth:`Lift.command`'s +1/0/-1 latch. While a command source is
  attached (from the first :meth:`Lift.command` until :meth:`Lift.suspend`)
  the driver task streams one motion frame every 50 ms — ``JOG`` while a
  direction is held, ``STOP`` while idle — so the legs only ever move under
  a live, continuously refreshed command, and a lost STOP frame is simply
  re-sent on the next tick. When the source goes away the driver stops once
  and then goes **silent**: no keepalive, so the firmware deadman is the
  safety layer rather than a host re-sending a stale command.
- The board stays silent until it has received at least one frame, and the
  CANable gs_usb adapters starve their own TX path while continuously
  receiving the 50 ms status broadcast. By default the driver therefore turns
  the broadcast off (``SET_RATE 0``) and polls with ``GET_STATUS`` instead. A
  slower receive-only broadcast can be selected for diagnostics with
  ``status_period_ms``.
- ``GET_POWER`` (opcode 0x08) answers one power frame on **0x422**: the 24 V
  rail (VM) in mV, each leg's motor current in mA, and the same driver
  health bytes as status. In polling mode the driver asks for one every
  second; the rail is Jelly's battery voltage (see
  :mod:`almond_axol.robot.battery`). Older firmware ignores the opcode, so
  :attr:`Lift.power` simply stays ``None``.

A leg stalling mid-move sets the ``stall fault`` status flag and aborts the
move. Any new motion command clears the fault and retries, so a host must
not blindly re-send: :class:`Lift` latches the fault against the held
direction and refuses to jog again until the operator releases to STOP.

Firmware before v0.10 clears the stall on the next streamed JOG and restarts
both legs: one jammed leg then lets the other run on alone and rack the frame.
:class:`Lift` therefore asks for a status right before every JOG, while the
flag is still up. As a backstop it watches ``drift`` (leg 1 - leg 2): it stops,
and refuses to move the legs together, while they are :data:`MAX_DRIFT_COUNTS` or more apart. Releasing the
control does not clear that; levelling the legs does. Position is the mean of
the two legs and must not be trusted while they are apart.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import operator
import struct
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from ..constants import CAN_BASE, CAN_CHEST
from ..motor import CanBus
from .battery import BatteryEstimator, BatteryStatus, estimate_battery

_logger = logging.getLogger(__name__)

UP = 1
STOP = 0
DOWN = -1

# Arbitration IDs. Clear of the Damiao wheel-motor ranges so the board can
# share the wheel bus (see the module docstring).
_ID_CMD = 0x420
_ID_STATUS = 0x421
_ID_POWER = 0x422

_SYS_NET = Path("/sys/class/net")


def resolve_lift_channel(channel: str | None = None) -> str:
    """The SocketCAN interface carrying the jelly_legs board.

    An explicit ``channel`` is returned unchanged. ``None`` selects by
    topology, as pinned by ``axol can.setup``: the chest bus
    (:data:`~almond_axol.constants.CAN_CHEST`) when that interface exists on
    this host, otherwise the wheel bus (:data:`~almond_axol.constants.CAN_BASE`)
    the lift shares with the Damiao motors. With neither interface present
    the chest name is returned so the eventual "interface not found" error
    names the canonical bus.
    """
    if channel is not None:
        return channel
    if (_SYS_NET / CAN_CHEST).exists():
        return CAN_CHEST
    if (_SYS_NET / CAN_BASE).exists():
        return CAN_BASE
    return CAN_CHEST


# Opcodes (command frame byte 0).
_OP_SET_POS = 0x01
_OP_STOP = 0x02
_OP_HOME = 0x03
_OP_GET_STATUS = 0x04
_OP_SET_RATE = 0x05
_OP_JOG = 0x06
_OP_GET_POWER = 0x08

# HOME mode byte (firmware v0.9+; older firmware ignores it and always homes
# each leg against its own stops).
HOME_MODE_TOGETHER = 0
HOME_MODE_INDEPENDENT = 1

# Default jog speed in encoder counts/s (650 ≈ the firmware's full speed).
JOG_SPEED = 650
# The homed travel in encoder counts (jelly_legs firmware: ~11900, measured
# at the homing speed) and the height it spans at the arms: two 336 mm stages
# (the stroke, measured from the floor to the top of the Axol mount plate:
# 590 mm fully lowered, 1262 mm fully raised).
TRAVEL_COUNTS = 11900
TRAVEL_ARMS_M = 0.672
# How fast the arms rise or lower once the legs cruise at JOG_SPEED (m/s):
# ~37 mm/s, the full 672 mm in ~18 s. The desk legs are rated 40 mm/s, but the
# firmware's velocity loop caps them at 650 counts/s. Each stage moves at half
# this. Measured on an Axol on Jelly (2026-12-05, full-travel jogs with the
# arms out): the legs cruised at 646-649 counts/s and covered 5.52 %/s both up
# and down (full travel 18.1 s, 37.1 mm/s at the arms), so the arms' weight
# doesn't slow them. Averaged over a whole move, ramps included, it was 17.5
# mm/s per stage.
JOG_SPEED_ARMS_M_S = TRAVEL_ARMS_M * JOG_SPEED / TRAVEL_COUNTS

# Legs this far apart (counts, ~7 mm) are racking the frame. Healthy legs stay
# within a few counts; firmware v0.10+ stops at 100 by itself, and the status
# frame saturates at 127.
MAX_DRIFT_COUNTS = 120
# Consecutive status frames that must agree before a drift reading counts: on
# older firmware a leg that starts late can pass the limit for an instant.
_DRIFT_FRAMES = 2

# The firmware's jog deadman (s): a JOG not refreshed within it stops the legs.
JOG_DEADMAN_S = 0.3

# Motion-frame stream cadence while a command source is attached (JOG or
# STOP every tick); must stay well inside the firmware's jog deadman.
_JOG_RESEND_S = 0.05
# Status poll cadence while not jogging (broadcast is off — see the module
# docstring). A jog polls on every motion frame.
_STATUS_POLL_S = 0.2
# Power telemetry poll cadence (polling mode only). The pack voltage moves
# over minutes; this is plenty and adds one frame a second to the bus.
_POWER_POLL_S = 1.0
# A power frame older than this no longer describes the battery.
_POWER_FRESH_S = 5.0
# A leg drawing more than this is moving (idle reads ~25 mA of ADC offset).
_LEG_LOAD_A = 0.3
# Retry receive-only mode after this many missing broadcast intervals.
_BROADCAST_STALE_FRAMES = 3
# One warning if the board never answers (chest unpowered / unplugged).
_SILENT_WARN_S = 2.0


@dataclass(frozen=True)
class LiftStatus:
    """One decoded jelly_legs status frame."""

    position_permille: int | None  # 0-1000, None until the legs are homed
    velocity: int  # counts/s, + = up
    drift: int  # leg1 - leg2, counts
    homed: bool
    moving: bool
    pos_move: bool
    stall_fault: bool
    at_lower: bool
    at_upper: bool
    homing: bool
    jog: bool
    # Firmware v0.4+ appends driver health in bytes 6-7; v0.8 defines bit 3 of
    # byte 7 as save-pending. Keep these optional so a six-byte legacy status
    # remains decodable. A v0.8 diagnostic additionally verifies save-pending
    # behavior during motion because an older eight-byte frame looks the same
    # while idle.
    driver_fault_mask: int | None = None
    drivers_enabled: bool | None = None
    vm_present: bool | None = None
    flash_interlock: bool | None = None
    save_pending: bool | None = None
    # v0.9 driver-state bits 4-6. Older eight-byte frames leave them clear.
    fw_trial: bool | None = None  # new firmware on trial, motion locked
    fw_updating: bool | None = None  # CAN firmware update, motion locked
    independent_homing: bool | None = None  # HOME mode 1 in progress
    # v0.10 driver-state bit 7: the firmware refuses to move the legs together.
    uneven_fault: bool | None = None

    @property
    def legs_uneven(self) -> bool:
        """The legs are too far apart to be moved together (any firmware).

        Always False while homing: the counts are not a height yet.
        """
        if self.homing:
            return False
        return bool(self.uneven_fault) or abs(self.drift) >= MAX_DRIFT_COUNTS

    @property
    def height_percent(self) -> float | None:
        """Height as percent of homed travel (0 = lowered), None until homed."""
        if self.position_permille is None:
            return None
        return self.position_permille / 10.0


def decode_status(data: bytes) -> LiftStatus:
    """Decode one jelly_legs status frame (``0x421`` payload, 6 or 8 bytes)."""
    pos, vel, flags, drift = struct.unpack("<HhBb", data[:6])
    # Treat driver health as one versioned extension: a short/legacy frame must
    # not look like a healthy controller merely because its missing bits would
    # otherwise decode as zero.
    driver_fault_mask = data[6] if len(data) >= 8 else None
    driver_state = data[7] if len(data) >= 8 else None
    return LiftStatus(
        position_permille=None if pos == 0xFFFF else pos,
        velocity=vel,
        drift=drift,
        homed=bool(flags & 0x01),
        moving=bool(flags & 0x02),
        pos_move=bool(flags & 0x04),
        stall_fault=bool(flags & 0x08),
        at_lower=bool(flags & 0x10),
        at_upper=bool(flags & 0x20),
        homing=bool(flags & 0x40),
        jog=bool(flags & 0x80),
        driver_fault_mask=driver_fault_mask,
        drivers_enabled=(
            bool(driver_state & 0x01) if driver_state is not None else None
        ),
        vm_present=(bool(driver_state & 0x02) if driver_state is not None else None),
        flash_interlock=(
            bool(driver_state & 0x04) if driver_state is not None else None
        ),
        save_pending=(bool(driver_state & 0x08) if driver_state is not None else None),
        fw_trial=(bool(driver_state & 0x10) if driver_state is not None else None),
        fw_updating=(bool(driver_state & 0x20) if driver_state is not None else None),
        independent_homing=(
            bool(driver_state & 0x40) if driver_state is not None else None
        ),
        uneven_fault=(bool(driver_state & 0x80) if driver_state is not None else None),
    )


# Historical private name, kept for callers and tests that still use it.
_decode_status = decode_status


@dataclass(frozen=True)
class PowerStatus:
    """One decoded jelly_legs power frame (``0x422``)."""

    supply_volts: float  # VM, the 24 V rail (Jelly's battery)
    leg_currents: tuple[float, float]  # amps, leg 1 / leg 2 motor
    driver_fault_mask: int
    drivers_enabled: bool
    vm_present: bool
    flash_interlock: bool
    save_pending: bool


def decode_power(data: bytes) -> PowerStatus:
    """Decode one jelly_legs power frame (``0x422`` payload, 8 bytes)."""
    if len(data) < 8:
        raise ValueError(f"jelly_legs power frame needs 8 bytes, got {len(data)}")
    vm_mv, m1_ma, m2_ma, fault_mask, state = struct.unpack("<HHHBB", data[:8])
    return PowerStatus(
        supply_volts=vm_mv / 1000.0,
        leg_currents=(m1_ma / 1000.0, m2_ma / 1000.0),
        driver_fault_mask=fault_mask,
        drivers_enabled=bool(state & 0x01),
        vm_present=bool(state & 0x02),
        flash_interlock=bool(state & 0x04),
        save_pending=bool(state & 0x08),
    )


def power_under_load(power: PowerStatus, status: LiftStatus | None) -> bool:
    """Whether a power sample was taken while the legs drew current."""
    moving = status is not None and (status.moving or status.homing)
    return moving or max(power.leg_currents) > _LEG_LOAD_A


class LegsUnevenError(RuntimeError):
    """The lift's legs are too far apart to be moved together."""


class Lift:
    """Hold-to-move lift commands over the lift's CAN bus (chest or shared wheel bus).

    Typical usage (from :class:`almond_axol.robot.jelly.Jelly`)::

        lift = Lift()
        await lift.start()
        lift.command(UP)      # from any thread, at any rate
        ...
        await lift.close()

    :meth:`command` only latches the direction; the internal task owns all
    bus traffic — a continuous motion-frame stream (JOG while held, STOP
    while idle) inside the firmware deadman for as long as a command source
    is attached, an immediate stop on release, and the status poll feeding
    :attr:`status` / :attr:`height_percent`. A source that dies calls
    :meth:`suspend` (or simply stops calling :meth:`command` — Jelly does
    the former on its behalf): one STOP goes out and the stream ends, so
    the firmware deadman — not a host keepalive — decides what the legs do.
    """

    def __init__(
        self,
        channel: str | None = None,
        jog_speed: int = JOG_SPEED,
        status_period_ms: int = 0,
    ) -> None:
        """Create a lift driver.

        Args:
            channel: SocketCAN interface carrying the jelly_legs controller.
                ``None`` resolves it from the host's pinned interfaces (see
                :func:`resolve_lift_channel`): the chest bus when present,
                otherwise the wheel bus the lift shares with the motors.
            jog_speed: Held-jog speed in encoder counts/s.
            status_period_ms: Firmware status broadcast period in milliseconds.
                Zero (the default) disables broadcasts and explicitly polls at
                5 Hz, preserving the interactive/cart behavior. Diagnostics
                may use 200 ms to receive status without transmitting while
                the motors are moving.
        """
        self._channel = resolve_lift_channel(channel)
        self._jog_speed = self._validate_jog_speed(jog_speed)
        self._status_period_ms = self._validate_status_period(status_period_ms)
        self._bus: CanBus | None = None
        self._task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._direction = STOP
        # STOP is the one canonical firmware abort: unlike JOG 0 it also
        # cancels HOME and SET_POS.  ``command`` is synchronous, so it queues
        # this flag for the bus-owning task when a held control is released.
        self._stop_requested = False
        self._one_shot_active = False
        # True from the first command() until suspend(): the task streams a
        # motion frame (JOG or idle STOP) every tick only while a live command
        # source is attached. Off by default so a lift with no source yet (or
        # one driven purely by one-shot HOME/SET_POS) stays quiet on the bus.
        self._streaming = False
        # Last jog direction actually sent by the task; a release queues the
        # canonical STOP opcode (which cancels jog, HOME, and SET_POS alike).
        self._last_jog_sent = STOP
        # Direction latched at a stall fault: jogging that way stays refused
        # until the operator releases to STOP (see the module docstring).
        self._stall_dir = STOP
        self._stall_logged = False
        self._uneven_frames = 0  # consecutive status frames with legs apart
        self._uneven_logged = False
        self._status: LiftStatus | None = None
        self._last_status_monotonic: float | None = None
        self._status_timestamps: deque[float] = deque(maxlen=64)
        # A diagnostic can temporarily suppress solicited recovery traffic
        # while proving that firmware broadcasts really arrive on their own.
        self._recover_stale_broadcasts = True
        self._power: PowerStatus | None = None
        self._last_power_monotonic: float | None = None
        self._battery = BatteryEstimator()
        # Set by the owner while something else on the rail draws current
        # (Jelly: the wheels are turning), so the sag is not read as charge.
        self.external_load = False
        # The board's firmware once :meth:`read_firmware` has asked:
        # ``{"firmware": "0.9", "build_id": "0x..."}``, or empty.
        self.firmware: dict[str, str] = {}

    @staticmethod
    def _validate_jog_speed(speed: int) -> int:
        try:
            value = operator.index(speed)
        except TypeError:
            raise ValueError(
                "jog_speed must be an integer between 0 and 32767"
            ) from None
        if isinstance(speed, bool) or not 0 <= value <= 0x7FFF:
            raise ValueError("jog_speed must be between 0 and 32767")
        return int(value)

    @staticmethod
    def _validate_status_period(period_ms: int) -> int:
        period_ms = int(period_ms)
        if not 0 <= period_ms <= 0xFFFF:
            raise ValueError("status_period_ms must be between 0 and 65535")
        return period_ms

    @property
    def channel(self) -> str:
        """The SocketCAN interface this driver talks to (resolved at construction)."""
        return self._channel

    @property
    def status(self) -> LiftStatus | None:
        """The latest status frame, or None before the board first answers."""
        return self._status

    @property
    def legs_uneven(self) -> bool:
        """True while the legs are apart: jogs and moves are refused."""
        status = self._status
        if status is None or not status.legs_uneven:
            return False
        return bool(status.uneven_fault) or self._uneven_frames >= _DRIFT_FRAMES

    def _require_level_legs(self) -> None:
        if self.legs_uneven:
            raise LegsUnevenError(
                "the lift's legs are at different heights, so moving them "
                "together would twist the frame"
            )

    @property
    def last_status_monotonic(self) -> float | None:
        """Monotonic receive time of the latest status frame, if any."""
        return self._last_status_monotonic

    @property
    def status_timestamps(self) -> tuple[float, ...]:
        """Recent status receive times, oldest first, for cadence validation."""
        return tuple(self._status_timestamps)

    @property
    def status_age(self) -> float | None:
        """Seconds since the latest status frame, or None before any reply."""
        if self._last_status_monotonic is None:
            return None
        return max(0.0, time.monotonic() - self._last_status_monotonic)

    def status_is_fresh(self, max_age_s: float) -> bool:
        """Whether a status frame arrived within ``max_age_s`` seconds."""
        if max_age_s < 0:
            raise ValueError("max_age_s must be non-negative")
        age = self.status_age
        return age is not None and age <= max_age_s

    @property
    def status_period_ms(self) -> int:
        """Configured firmware status period; zero means explicit polling."""
        return self._status_period_ms

    @property
    def height_percent(self) -> float | None:
        """Height as percent of homed travel, or None (not homed / no reply)."""
        return self._status.height_percent if self._status is not None else None

    @property
    def power(self) -> PowerStatus | None:
        """The latest power frame, or None (no reply yet / older firmware)."""
        return self._power

    @property
    def power_age(self) -> float | None:
        """Seconds since the latest power frame, or None before any reply."""
        if self._last_power_monotonic is None:
            return None
        return max(0.0, time.monotonic() - self._last_power_monotonic)

    @property
    def battery(self) -> BatteryStatus | None:
        """Jelly's battery estimate from the board's rail voltage.

        ``None`` before the first power frame, once the frames stop arriving
        (board silent, or firmware without ``GET_POWER``), or when no pack is
        connected (the board is running from USB).
        """
        age = self.power_age
        if age is None or age > _POWER_FRESH_S:
            return None
        return self._battery.status

    async def start(self, *, request_status: bool = True) -> None:
        """Open the lift's bus and start the jog/status task.

        Brings the interface up if it isn't yet (mirroring Jelly's wheel
        bus); a missing interface raises ``RuntimeError`` naming it. On a
        shared wheel bus this opens a second SocketCAN socket next to the
        ``axol-rt jelly`` core's — the kernel delivers every frame to both,
        and :meth:`_on_message` only decodes the board's status ID. Set
        ``request_status=False`` only when a configured periodic stream will
        establish readiness without a solicited bootstrap response.
        """
        from ..cli.can.setup import bring_up_interfaces, iface_up

        # A Lift instance may be restarted; never let a previous connection's
        # status satisfy a new connection's readiness/freshness checks.
        self._status = None
        self._uneven_frames = 0
        self._uneven_logged = False
        self._last_status_monotonic = None
        self._status_timestamps.clear()
        self._power = None
        self._last_power_monotonic = None
        self._battery.reset()
        self._direction = STOP
        self._last_jog_sent = STOP
        self._stop_requested = False
        self._one_shot_active = False
        self._streaming = False
        if not iface_up(self._channel):
            bring_up_interfaces([self._channel])
        self._bus = CanBus(self._channel)
        try:
            self._bus._add_listener(self._on_message)
            await self._bus.start()
            # Quiesce the firmware's default 50 ms broadcast before doing any
            # request/response traffic: the CANable adapter's TX path can starve
            # while that stream is arriving. Request one immediate status, then
            # opt into the caller's slower receive-only broadcast when configured.
            await self._send_required(_OP_SET_RATE, struct.pack("<H", 0))
            if request_status:
                await self._send(_OP_GET_STATUS)
            if self._status_period_ms:
                await self._send_required(
                    _OP_SET_RATE, struct.pack("<H", self._status_period_ms)
                )
        except BaseException as start_error:
            # No motion opcode has been issued yet, so closing this partially
            # opened transport is safe and prevents a failed setup from leaking
            # the SocketCAN reader into a long-lived serve process.
            try:
                await self._bus.close()
            except BaseException as close_error:
                start_error.add_note(
                    "partial lift startup also failed to close its CAN bus: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            else:
                self._bus = None
            raise
        self._task = asyncio.create_task(self._run(), name="lift-command")
        _logger.info("lift: jelly_legs driver on %s", self._channel)

    async def read_firmware(self) -> dict[str, str]:
        """Ask the board for its firmware version and build (FW_INFO) and
        keep it in :attr:`firmware`. Empty when the board doesn't answer
        (or runs firmware without FW_INFO); never raises. Call it after
        :meth:`start`."""
        from .lift_firmware import LiftFirmwareUpdater

        bus = self._bus
        if bus is None:
            return {}
        updater: LiftFirmwareUpdater | None = None
        try:
            updater = LiftFirmwareUpdater(bus)
            info = await updater.info(timeout=0.2, retries=2)
        except Exception:  # noqa: BLE001 - the version is informational
            info = None
        finally:
            if updater is not None:
                with contextlib.suppress(AttributeError, ValueError):
                    bus._listeners.remove(updater._on_message)
        self.firmware = (
            {}
            if info is None
            else {"firmware": info.version, "build_id": f"0x{info.build_id:08x}"}
        )
        return self.firmware

    async def close(self) -> None:
        """Stop all motion, quiet broadcasts, and close the bus.

        Safety-critical cleanup errors are never swallowed.  If STOP or
        SET_RATE fails, the bus remains attached so a caller can retry
        ``close()``; a failed bus close is likewise retryable.
        """
        task_error: BaseException | None = None
        external_cancel: asyncio.CancelledError | None = None
        if self._task is not None:
            task = self._task
            self._task = None
            task.cancel()
            try:
                (result,) = await asyncio.gather(
                    task,
                    return_exceptions=True,
                )
            except asyncio.CancelledError as exc:
                # Expected child cancellation is returned by gather. Reaching
                # this branch means the caller canceled close() itself.
                external_cancel = exc
                (result,) = await asyncio.gather(
                    task,
                    return_exceptions=True,
                )
                if isinstance(result, BaseException) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    task_error = result
            else:
                if isinstance(result, BaseException) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    task_error = result
        if self._bus is not None:
            cleanup_errors: list[BaseException] = []
            try:
                await self.stop_motion()
            except BaseException as exc:  # keep the live bus for a retry
                if isinstance(exc, asyncio.CancelledError):
                    external_cancel = external_cancel or exc
                cleanup_errors.append(exc)
            try:
                # A diagnostic may have enabled receive-only broadcasts. Leave
                # the shared CAN bus quiet for the next owner even if stopping
                # the legs above failed.
                await self._send_required(_OP_SET_RATE, struct.pack("<H", 0))
            except BaseException as exc:  # keep the live bus for a retry
                if isinstance(exc, asyncio.CancelledError):
                    external_cancel = external_cancel or exc
                cleanup_errors.append(exc)
            if cleanup_errors:
                error: BaseException = external_cancel or cleanup_errors[0]
                for extra in cleanup_errors:
                    if extra is error:
                        continue
                    error.add_note(
                        f"additional lift cleanup failure: "
                        f"{type(extra).__name__}: {extra}"
                    )
                if task_error is not None:
                    error.add_note(
                        f"lift command task also failed: "
                        f"{type(task_error).__name__}: {task_error}"
                    )
                raise error
            try:
                await self._bus.close()
            except BaseException as close_error:
                if isinstance(close_error, asyncio.CancelledError):
                    external_cancel = external_cancel or close_error
                if external_cancel is not None and close_error is not external_cancel:
                    external_cancel.add_note(
                        "lift CAN close also failed: "
                        f"{type(close_error).__name__}: {close_error}"
                    )
                if task_error is not None:
                    (external_cancel or close_error).add_note(
                        f"lift command task also failed: "
                        f"{type(task_error).__name__}: {task_error}"
                    )
                raise external_cancel or close_error
            self._bus = None
        self._direction = STOP
        self._stop_requested = False
        self._one_shot_active = False
        self._streaming = False
        if external_cancel is not None:
            if task_error is not None:
                external_cancel.add_note(
                    "lift command task also failed: "
                    f"{type(task_error).__name__}: {task_error}"
                )
            raise external_cancel
        if task_error is not None:
            raise task_error

    async def home(
        self,
        *,
        independent: bool = False,
        before_send: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Start the firmware's two-ended homing sequence (takes ~1-2 min).

        The legs drive up to the top stop, then down to the bottom stop; on
        success the firmware rebases the counters (bottom = 0), sets soft
        limits, and saves both to flash — so homing normally happens once
        ever, not per boot. Watch :attr:`status` (``homing`` while running,
        then ``homed``) for completion; any abort rolls back to the previous
        calibration.

        By default the legs home **together**, for legs bolted to the robot:
        they move as one and the first leg to reach a stop ends the phase for
        both, so the frame is never racked (any height offset they started
        with is kept). ``independent=True`` homes each leg against its own
        stops, which levels loose legs that start at different heights —
        only with the legs off the robot. Firmware before v0.9 ignores the
        mode and always homes the legs independently.

        Homing together keeps the height difference and calls it level, so it
        raises :class:`LegsUnevenError` while the legs are apart.
        """
        # Never let HOME implicitly supersede a jog or another one-shot move.
        await self.stop_motion()
        if before_send is not None:
            await before_send()
        if not independent:
            self._require_level_legs()
        self._one_shot_active = True
        try:
            mode = HOME_MODE_INDEPENDENT if independent else HOME_MODE_TOGETHER
            await self._send_required(_OP_HOME, bytes([mode]))
        except BaseException:
            self._one_shot_active = False
            raise

    async def set_position(
        self,
        permille: int,
        vmax: int = 0,
        *,
        before_send: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Start an absolute move of both legs (requires a homed lift).

        Args:
            permille: Target height, 0 (fully lowered) to 1000 (fully raised).
            vmax:     Speed cap in encoder counts/s; 0 = full speed (~650).

        One-shot and not deadman-guarded (unlike jogging): the move runs to
        completion on its own. The firmware refuses it while unhomed — check
        ``status.homed`` first. Watch ``status.moving`` / ``status.pos_move``
        for completion and ``status.stall_fault`` for an aborted move. Raises
        :class:`LegsUnevenError` while the legs are apart.
        """
        try:
            permille_value = operator.index(permille)
        except TypeError:
            raise ValueError("permille must be an integer between 0 and 1000") from None
        try:
            vmax_value = operator.index(vmax)
        except TypeError:
            raise ValueError("vmax must be an integer between 0 and 65535") from None
        if isinstance(permille, bool):
            raise ValueError("permille must be an integer between 0 and 1000")
        if isinstance(vmax, bool):
            raise ValueError("vmax must be an integer between 0 and 65535")
        permille = int(permille_value)
        vmax = int(vmax_value)
        if not 0 <= permille <= 1000:
            raise ValueError("permille must be between 0 and 1000")
        if not 0 <= vmax <= 0xFFFF:
            raise ValueError("vmax must be between 0 and 65535")
        # Validate first, then canonically cancel any prior firmware mode.
        # Invalid input must never mutate the live command latch.
        await self.stop_motion()
        # STOP is an awaited wire operation. A caller with a safety interlock
        # must be able to re-check it after that gap and immediately before the
        # motion opcode is issued.
        if before_send is not None:
            await before_send()
        self._require_level_legs()
        self._one_shot_active = True
        try:
            await self._send_required(_OP_SET_POS, struct.pack("<HH", permille, vmax))
        except BaseException:
            self._one_shot_active = False
            raise

    async def stop_motion(self) -> None:
        """Controlled stop of any motion, including homing and position moves."""
        self._direction = self._last_jog_sent = STOP
        self._stop_requested = False
        try:
            await self._send_required(_OP_STOP)
        except BaseException:
            # Surface the failed direct request, but leave an attached driver's
            # background task armed to retry the canonical STOP.
            self._stop_requested = True
            raise
        self._one_shot_active = False

    async def set_status_period(
        self,
        period_ms: int,
        *,
        recover_stale: bool = True,
    ) -> None:
        """Select firmware broadcasts, or zero to return to explicit polling.

        The setting is retained if this instance is closed and restarted.
        When connected, it is applied immediately; otherwise it takes effect
        on the next :meth:`start`.
        """
        self._status_period_ms = self._validate_status_period(period_ms)
        self._recover_stale_broadcasts = bool(recover_stale)
        if self._bus is not None:
            await self._send_required(
                _OP_SET_RATE, struct.pack("<H", self._status_period_ms)
            )

    def enable_broadcast_recovery(self) -> None:
        """Resume SET_RATE/GET_STATUS recovery after broadcast-only proof."""
        self._recover_stale_broadcasts = True

    def command(self, direction: int) -> None:
        """Latch the commanded direction. +1 = up, 0 = stop, -1 = down.

        Safe to call from any thread at any rate (a latch, like
        ``Jelly.set_command``); the driver task consumes the latest value and
        streams it to the board every tick (JOG while held, STOP while idle)
        until :meth:`suspend`. Should the caller die mid-hold without
        suspending, the firmware's 300 ms jog deadman stops the legs on its
        own — but a caller that *knows* its source is gone should call
        :meth:`suspend` so the idle STOP stream ends too and nothing on the
        bus pretends the source is still alive.
        """
        try:
            value = operator.index(direction)
        except TypeError:
            raise ValueError("direction must be one of DOWN, STOP, or UP") from None
        if isinstance(direction, bool) or value not in (DOWN, STOP, UP):
            raise ValueError("direction must be one of DOWN, STOP, or UP")
        direction = int(value)
        self._streaming = True
        if direction == STOP:
            self._stall_dir = STOP  # release re-arms a stalled direction
            self._stall_logged = False
            if (
                self._direction != STOP
                or self._last_jog_sent != STOP
                or self._one_shot_active
            ):
                self._stop_requested = True
        elif self._one_shot_active:
            # Never let a jog implicitly supersede HOME/SET_POS.  Queue the
            # canonical abort first; the jog begins on the following tick.
            self._stop_requested = True
        self._direction = direction

    def suspend(self) -> None:
        """The command source is gone: stop once, then go silent.

        Called by Jelly when its command stream (headset frames, gamepad
        polls) goes stale. Any held jog or one-shot move gets one canonical
        STOP; after that the task sends no motion frames at all — no idle
        STOP keepalive — until the next :meth:`command` re-attaches a source.
        Going quiet, rather than re-sending a stale STOP forever, is what
        lets the firmware's own deadman be the safety layer. Safe to call
        from any thread, idempotent.
        """
        if (
            self._direction != STOP
            or self._last_jog_sent != STOP
            or self._one_shot_active
        ):
            self._stop_requested = True
        self._direction = STOP
        self._stall_dir = STOP
        self._stall_logged = False
        self._streaming = False

    @property
    def streaming(self) -> bool:
        """True while a command source is attached and motion frames stream."""
        return self._streaming

    def _on_message(self, msg) -> None:  # noqa: ANN001 - can.Message, typed lazily
        if msg.arbitration_id == _ID_STATUS and len(msg.data) >= 6:
            status = decode_status(bytes(msg.data))
            self._uneven_frames = self._uneven_frames + 1 if status.legs_uneven else 0
            self._status = status
            received_at = time.monotonic()
            self._last_status_monotonic = received_at
            self._status_timestamps.append(received_at)
        elif msg.arbitration_id == _ID_POWER and len(msg.data) >= 8:
            power = decode_power(bytes(msg.data))
            self._power = power
            self._last_power_monotonic = time.monotonic()
            self._battery.update(
                power.supply_volts,
                under_load=power_under_load(power, self._status) or self.external_load,
            )

    async def _send(self, op: int, payload: bytes = b"") -> bool:
        assert self._bus is not None
        async with self._send_lock:
            return await self._bus._send(_ID_CMD, bytes([op]) + payload)

    async def _send_required(self, op: int, payload: bytes = b"") -> None:
        """Send a one-shot command and fail if CanBus deliberately dropped it."""
        delivered = await self._send(op, payload) if payload else await self._send(op)
        if delivered is False:
            raise OSError(
                f"lift CAN command 0x{op:02x} was not delivered on "
                f"{self._channel} (interface lost, stalled, or unavailable)"
            )

    async def _run(self) -> None:
        """Stream motion frames, poll in quiet mode, and recover stale broadcasts.

        Every tick sends exactly one motion frame while a source is attached
        (:attr:`streaming`): the held JOG, or STOP when idle. Detached
        (never commanded, or :meth:`suspend`ed), only a queued STOP goes out
        — otherwise the bus stays silent apart from the status poll.
        """
        next_poll = 0.0
        started = asyncio.get_running_loop().time()
        # First power request a beat after the first status poll.
        next_power = started + _POWER_POLL_S
        warned_silent = False
        prev_stall = False
        while True:
            now = asyncio.get_running_loop().time()

            direction = self._direction
            # A stall aborts the move firmware-side; re-sending the jog would
            # clear the fault and grind at the obstruction, so hold off until
            # the operator releases (command(STOP) re-arms). Latched on the
            # flag's rising edge: the firmware keeps the flag up until its
            # next accepted motion command, so a deliberate release-and-retry
            # still sees it set and must be allowed through (the retry's jog
            # is what clears it).
            status = self._status
            stall = status is not None and status.stall_fault
            if direction != STOP and stall and not prev_stall:
                self._stall_dir = direction
            prev_stall = stall
            if direction != STOP and direction == self._stall_dir:
                if not self._stall_logged:
                    self._stall_logged = True
                    _logger.warning(
                        "lift: leg stall — jog refused until the control is released"
                    )
                direction = STOP

            # Backstop for a stall the flag did not show. Not re-armed by a release: one leg stays where it is, so
            # every retry would rack the frame further.
            if self.legs_uneven:
                if not self._uneven_logged:
                    self._uneven_logged = True
                    _logger.error(
                        "lift: the legs are at different heights (drift %+d "
                        "counts) — stopped, and refusing to move them together. "
                        "Inspect both columns before using the lift again",
                        status.drift if status is not None else 0,
                    )
                if direction != STOP or (status is not None and status.pos_move):
                    self._stop_requested = True
                direction = STOP
            else:
                self._uneven_logged = False

            # Ask for a status right before every JOG: firmware before v0.10
            # clears its stall flag on the next JOG, so this is the only moment
            # it can be read. A STOP never waits behind a poll.
            polled = False
            if (
                self._status_period_ms == 0
                and direction != STOP
                and not self._stop_requested
            ):
                polled = True
                next_poll = now + _STATUS_POLL_S
                await self._send(_OP_GET_STATUS)

            if self._stop_requested:
                delivered = await self._send(_OP_STOP)
                if delivered is not False:
                    self._stop_requested = False
                    self._one_shot_active = False
                    self._last_jog_sent = STOP
                direction = STOP
            elif direction != STOP:
                await self._send(
                    _OP_JOG, struct.pack("<h", direction * self._jog_speed)
                )
            elif self._last_jog_sent != STOP:
                # Defensive fallback for a direction changed outside command().
                # STOP is canonical because it cancels every firmware mode.
                delivered = await self._send(_OP_STOP)
                if delivered is False:
                    self._stop_requested = True
            elif self._streaming and not self._one_shot_active:
                # Idle keepalive: the source is alive and asking for "stopped",
                # so say so on every tick. Suppressed during HOME/SET_POS (STOP
                # would cancel them) and once the source is suspended.
                await self._send(_OP_STOP)
            self._last_jog_sent = direction

            broadcast_stale = False
            if self._status_period_ms:
                age = self.status_age
                broadcast_stale = age is None or age > max(
                    _STATUS_POLL_S * 2,
                    _BROADCAST_STALE_FRAMES * self._status_period_ms / 1000,
                )
            should_poll = self._status_period_ms == 0 or (
                broadcast_stale and self._recover_stale_broadcasts
            )
            if should_poll and not polled and now >= next_poll:
                next_poll = now + _STATUS_POLL_S
                if broadcast_stale:
                    # CanBus deliberately drops sends while its interface is
                    # lost/stalled. If SET_RATE was one of those drops, do not
                    # stop monitoring forever: retry the requested rate and
                    # solicit one status until periodic frames resume.
                    await self._send(
                        _OP_SET_RATE, struct.pack("<H", self._status_period_ms)
                    )
                await self._send(_OP_GET_STATUS)
            if self._status_period_ms == 0 and now >= next_power:
                # Polling mode only: broadcast mode is for diagnostics that
                # keep this host's TX quiet while the legs move.
                next_power = now + _POWER_POLL_S
                await self._send(_OP_GET_POWER)

            if (
                not warned_silent
                and self._status is None
                and now - started > _SILENT_WARN_S
            ):
                warned_silent = True
                _logger.warning(
                    "lift: no status from the jelly_legs board on %s after "
                    "%.0fs — is the lift controller powered and on this bus? "
                    "(Monitoring continues.)",
                    self._channel,
                    _SILENT_WARN_S,
                )

            await asyncio.sleep(_JOG_RESEND_S)


async def read_power(
    channel: str | None = None, *, timeout: float = 2.0
) -> PowerStatus | None:
    """One-shot read of the lift board's power telemetry (never moves the legs).

    Opens the lift's bus, quiets the board's status broadcast (``SET_RATE 0``,
    the same bring-up every other host tool does), asks for one power frame,
    and closes. Returns ``None`` when the board does not answer within
    ``timeout`` — unpowered, not on this bus, or firmware without
    ``GET_POWER``. Feed :attr:`PowerStatus.supply_volts` to
    :func:`almond_axol.robot.battery.estimate_battery` for the charge.
    """
    from ..cli.can.setup import bring_up_interfaces, iface_up

    channel = resolve_lift_channel(channel)
    if not iface_up(channel):
        bring_up_interfaces([channel])
    loop = asyncio.get_running_loop()
    reply: asyncio.Future[PowerStatus] = loop.create_future()

    def on_message(msg) -> None:  # noqa: ANN001 - can.Message, typed lazily
        if msg.arbitration_id == _ID_POWER and len(msg.data) >= 8 and not reply.done():
            reply.set_result(decode_power(bytes(msg.data)))

    bus = CanBus(channel)
    bus._add_listener(on_message)
    await bus.start()
    try:
        await bus._send(_ID_CMD, bytes([_OP_SET_RATE, 0x00, 0x00]))
        deadline = loop.time() + timeout
        # Re-ask a few times: one lost frame should not read as "no board".
        while not reply.done() and loop.time() < deadline:
            await bus._send(_ID_CMD, bytes([_OP_GET_POWER]))
            try:
                await asyncio.wait_for(
                    asyncio.shield(reply), min(0.25, deadline - loop.time())
                )
            except asyncio.TimeoutError:
                continue
        return reply.result() if reply.done() else None
    finally:
        await bus.close()


async def read_battery(
    channel: str | None = None, *, timeout: float = 2.0
) -> BatteryStatus | None:
    """One-shot battery estimate from the lift board, or ``None``.

    A single sample: if the legs happen to be moving the reading sags and
    ``under_load`` is set. ``None`` when the board is silent or reports no
    pack (running from USB).
    """
    power = await read_power(channel, timeout=timeout)
    if power is None:
        return None
    return estimate_battery(
        power.supply_volts, under_load=power_under_load(power, None)
    )
