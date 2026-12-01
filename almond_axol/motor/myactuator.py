"""MyActuator RMD motor driver implementing the 0x140-series CAN protocol."""

# Protocol source: myactuator_rmd/include/myactuator_rmd/driver/can_address_offset.hpp
#                  myactuator_rmd/include/myactuator_rmd/protocol/command_type.hpp
#                  myactuator_rmd/include/myactuator_rmd/protocol/motion_control_request.hpp
#                  myactuator_rmd/include/myactuator_rmd/actuator_state/error_code.hpp
#                  myactuator_rmd/include/myactuator_rmd/actuator_state/acceleration_type.hpp

from __future__ import annotations

import asyncio
import logging
import math
import re
import struct
from collections.abc import Mapping
from typing import Callable

import can

from .bus import CanBus
from .config import (
    MYACTUATOR_FW_ENCODER_524288,
    MYACTUATOR_FW_V44,
    MYACTUATOR_PARAMS,
    PARAM_SWEEP_RANGE,
    MotorParam,
    MyActuatorParam,
)
from .driver import MotorDriver
from .errors import MotorError
from .types import ControlMode, MotorGains, MotorStatus

_logger = logging.getLogger(__name__)

_MA_REQ = 0x140  # standard command request  → 0x140 + motor_id
_MA_RESP = 0x240  # standard command response ← 0x240 + motor_id
_MA_MC_REQ = 0x400  # motion control request    → 0x400 + motor_id
_MA_MC_RESP = 0x500  # motion control response   ← 0x500 + motor_id

_MA_SHUTDOWN = 0x80
_MA_RESET = 0x76  # system reset; no response — motor restarts immediately
_MA_READ_STATUS1 = 0x9A  # temperature, voltage, error flags
_MA_READ_VERSION = 0xB2  # system software VersionDate (uint32, e.g. 2026042402)
_MA_READ_MODEL = 0xB5  # motor model string (5 ASCII chars per index)
_MA_MULTI_TURN_ANGLE = 0x92
_MA_MOTOR_STATUS_2 = 0x9C  # temperature, current, velocity, encoder
_MA_SET_ENCODER_ZERO = 0x64
_MA_POS_CONTROL = 0xA4  # absolute position closed-loop control
_MA_VELOCITY_CONTROL = 0xA2  # speed closed-loop control
_MA_FUNCTION_CONTROL = 0x20  # function control; byte 1 = index, bytes 4-7 = value
_MA_FC_SET_CANID = 0x05  # function control index: set CAN ID
# Loop-gain (PID parameter) access. Protocol V4.2 (2024-05) changed these from
# a bulk read/write of six uint8 values to an indexed float32 per parameter:
# request [cmd, index, 0, 0, 0, 0, 0, 0], reply echoes the index in byte 1 with
# the little-endian float in bytes 4-7. Pre-V4.2 firmware instead replies with
# the six uint8 gains in bytes 2-7 (byte 1 zero) — the index echo is how the
# driver tells the two formats apart at runtime.
_MA_READ_GAINS = 0x30
_MA_WRITE_GAINS_ROM = 0x32  # persistent by command; 0x31 (RAM) is not used
# Settle after a 0x32 write before the read-back: the flash commit is not
# instant, and a read that races it returns the old value.
_MA_ROM_SETTLE_S = 0.3

# Indexed float32 parameter indices for 0x30/0x31/0x32 (V4.2+).
_MA_PID_IDX = {
    "current_kp": 0x01,
    "current_ki": 0x02,
    "speed_kp": 0x04,
    "speed_ki": 0x05,
    "position_kp": 0x07,
    "position_ki": 0x08,
    "position_kd": 0x09,
}


def _gain_matches(stored: float, wanted: float) -> bool:
    """``stored`` is ``wanted`` up to float32 rounding of the wire value."""
    return abs(stored - wanted) <= 1e-6 * max(1.0, abs(wanted))


_MA_SET_ACCELERATION = 0x43  # write acceleration to RAM and ROM; persistent by command
_MA_READ_ACCELERATION = 0x42  # read one acceleration type; int32 dps/s in bytes 4-7

# Configuration-parameter access. These two commands are absent from MyActuator's
# published protocol (V4.4) — they were recovered from the vendor setup software,
# which uses them for every "advanced" / protection parameter the GUI exposes.
#
#   request: [0xC0, 0x00, index, rw, v0, v1, v2, v3]
#
# where ``rw`` selects read or write and ``v0..v3`` are a little-endian float32
# (the value in the parameter's display unit — Volts for the threshold below).
# A read echoes the frame back (so byte 2 carries the index) with the stored
# value in bytes 4-7. Writes only land in RAM; 0xC1 commits every parameter
# written since the last commit to ROM.
_MA_PARAM_ACCESS = 0xC0
_MA_PARAM_SAVE = 0xC1  # commit 0xC0 writes to ROM; sent with an empty payload
_MA_PARAM_READ = 0x01  # byte 3 of a 0xC0 frame
_MA_PARAM_WRITE = 0x00

# Second-encoder resolution (pulses/rev) the setup software writes alongside
# each ENABLE_2ND_ENCODER mode. Its Save handler sets the resolution only for
# these two modes and leaves it untouched for 0 (disabled) and 1, so this does
# the same.
_MA_2ND_ENCODER_RESOLUTION = {2: 16384.0, 3: 131072.0}

# Undervoltage threshold applied to every motor on enable(). Negative, so the
# bus voltage can never fall below it and the motor never latches the level-2
# undervoltage fault (status-1 bit 0x0004).
_MA_LOW_VOLTAGE_THRESHOLD_V = -2.0

# Match tolerance (V) when checking the stored threshold against the target.
# Only a mismatch triggers a write, so an already-provisioned motor doesn't
# burn a ROM write cycle on every enable().
_MA_LOW_VOLTAGE_TOL_V = 0.05

# Pause before enable() retries a capability read the motor didn't answer.
_MA_DETECT_RETRY_S = 0.5

# Attempts per 0xB5 model block before it counts as unanswered.
_MA_MODEL_READ_TRIES = 3

# Seconds to wait after a 0x76 system reset before the motor answers again.
# Measured reboot time is ~1.12s; 2.0s leaves margin across motors/temperature.
_MA_RESET_SETTLE_S = 2.0
# 0x64 writes the zero to ROM before it answers. One X6-P20 elbow twice gave
# no answer within the 0.1 s that reads get (2026-12-01) while its other
# commands and every other joint answered in time, so the zero write gets its
# own, longer wait.
_MA_ZERO_WRITE_TIMEOUT_S = 1.0

# AccelerationType enum values from acceleration_type.hpp
_MA_ACC_POS_PLAN = 0x00  # position planning acceleration
_MA_DEC_POS_PLAN = 0x01  # position planning deceleration
_MA_ACC_VEL_PLAN = 0x02  # velocity planning acceleration
_MA_DEC_VEL_PLAN = 0x03  # velocity planning deceleration

# MIT / motion-control (0x400) parameter ranges.
#
# MyActuator firmware dated 2026042402 (VersionDate) and later implements
# protocol V4.4, which widened several MIT-command ranges. The motor scales the
# fixed-point command/feedback fields against whichever range its firmware uses,
# so the host MUST match the motor's firmware or the applied torque/damping is
# silently wrong — e.g. a t_ff encoded for the legacy ±24 Nm range decodes to
# ~2.5x on V4.4 firmware (±60 Nm on an X6). The active firmware is detected
# per-motor in enable() via the 0xB2 version read.
_MA_FW_V44_VERSION = MYACTUATOR_FW_V44

# Unchanged across firmware versions.
_MA_V_MAX = 45.0  # rad/s
# kp decodes against 0-500 on ALL firmware. The V4.4 manual claims the MIT
# kp range is 0-1000, but hardware behavior says otherwise (same story as
# kd below): step-response torque measured on fleet motors matches
# kp x error for kp encoded against 0-500 exactly — e.g. a 3° step at
# kp=180 produced the predicted 6.9 Nm spring torque, where a 0-1000
# decode would have delivered double. The torque scale itself is
# independently validated by gravity calibration (t_ff in physical Nm
# holds the arm to within millidegrees), so the kp fit is not a
# torque-range artifact.
_MA_KP_MAX = 500.0
# kd decodes against 0-5 on ALL firmware. The V4.4 changelog claims the MIT
# kd range widened to 0-50, but hardware behavior says otherwise: encoding
# against 0-50 delivers one tenth of the requested damping (verified by the
# tuning history — every gain tuned under the 0-50 encoding matched the
# behavior of value/10 on the 0-5 scale).
_MA_KD_MAX = 5.0

# Legacy firmware (< V4.4).
_MA_P_MAX_LEGACY = 12.5  # rad
_MA_T_MAX_LEGACY = 24.0  # Nm — fixed range for both t_ff and feedback torque

# V4.4 firmware (>= _MA_FW_V44_VERSION). p_des widened; the t_ff /
# feedback-torque range becomes ±(motor max torque) read from the model.
_MA_P_MAX_V44 = 12.566  # rad

# Motor max torque (Nm) keyed by model series — the "X<n>" token found in the
# 0xB5 model string (e.g. "RMD-X8-P20" -> 8). Used as the V4.4 t_ff range and
# to decode feedback torque. Extend as new series are introduced.
_MA_SERIES_MAX_TORQUE: dict[int, float] = {
    6: 60.0,
    8: 129.0,
}

# Variants rated below their series, keyed by (series, model suffix): the
# third 0xB5 block carries the suffix ("RMD-X6-P20-50" -> (6, 50)).
_MA_VARIANT_MAX_TORQUE: dict[tuple[int, int], float] = {
    (6, 50): 50.0,
}

# Fallback when the model can't be read or its series isn't in the table above.
_MA_DEFAULT_MAX_TORQUE = 24.0

# Protocol V4.4 defines the t_ff / feedback-torque range as the motor's own
# MAX_TORQUE parameter (0xC0 index 0x46, "Max Torque" in the vendor software),
# not as a property of the model. The host encodes against the model's rating
# (60 Nm on an X6-P20-60, 50 Nm on an X6-P20-50, 129 Nm on an X8-P20), so the
# setting must match it. Firmware 2026052501 ships X6-P20s with MAX_TORQUE at
# 1.5 (the KT_OUT value), which makes every torque command 40x weak. enable()
# writes the rating to ROM when the setting is off by more than this fraction
# of it.
_MA_MAX_TORQUE_TOLERANCE = 0.05

# Acceleration range in dps/s²; [100, 60000] — 0 disables ramping.
_MA_ACC_MIN_DPS_S2 = 100
_MA_ACC_MAX_DPS_S2 = 60000

# Status-1 (0x9A) error bitmask → MotorStatus, ordered by severity (first match
# wins). Bit definitions per protocol V4.4 §2.13: level-1 (non-recoverable)
# faults are listed first so they win over recoverable level-2 faults.
_MA_ERROR_MAP: list[tuple[int, MotorStatus]] = [
    (0x0010, MotorStatus.OVER_CURRENT),  # phase overcurrent (L1)
    (0x0002, MotorStatus.MOTOR_STALL),  # (L1)
    (0x0080, MotorStatus.CALIBRATION_ERROR),  # calibration parameter write error (L1)
    (0x2000, MotorStatus.ENCODER_ERROR),  # encoder calibration error (L1)
    (0x4000, MotorStatus.ENCODER_ERROR),  # encoder data abnormal (L1)
    (0x0800, MotorStatus.OVER_TEMPERATURE),  # component (PCB) overtemp (L2)
    (0x1000, MotorStatus.OVER_TEMPERATURE),  # motor overtemp (L2)
    (0x0008, MotorStatus.OVER_VOLTAGE),  # (L2)
    (0x0004, MotorStatus.UNDER_VOLTAGE),  # (L2)
    (0x0040, MotorStatus.POWER_OVERRUN),  # (L2)
    (0x0100, MotorStatus.SPEEDING),  # overspeed (L2)
]


def _float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    """Encode a clamped float into a fixed-point uint for the MIT protocol byte layout."""
    if not math.isfinite(x):
        raise ValueError("cannot encode a non-finite motor command")
    x = max(x_min, min(x_max, x))
    return int((x - x_min) * ((1 << bits) - 1) / (x_max - x_min))


def _uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    """Decode a fixed-point uint from the MIT protocol byte layout back into a float."""
    return float(x_int) * (x_max - x_min) / ((1 << bits) - 1) + x_min


def _ma_error_to_status(error_code: int) -> MotorStatus:
    """Map a MyActuator status-1 error bitmask to a MotorStatus (first match by severity)."""
    if error_code == 0:
        return MotorStatus.OK
    for bit, status in _MA_ERROR_MAP:
        if error_code & bit:
            return status
    return MotorStatus.UNKNOWN


def mit_ranges(version: int | None, model: str | None) -> tuple[float, float]:
    """``(p_max, t_max)`` the given firmware scales MIT command/feedback against.

    The single source of truth for the firmware-dependent ranges: used by the
    driver's capability detection and by anything decoding feedback frames
    without owning the motor (e.g. :class:`~.observer.BusObserver`, whose
    ranges the serve robot link syncs from the motors' version/model reads).
    """
    if version is not None and version >= _MA_FW_V44_VERSION:
        return _MA_P_MAX_V44, _model_max_torque(model)
    return _MA_P_MAX_LEGACY, _MA_T_MAX_LEGACY


def _model_max_torque(model: str | None) -> float:
    """Return the motor's max torque (Nm) inferred from its 0xB5 model string.

    The model string contains an ``X<n>`` series token (e.g. ``"RMD-X8-P20"`` ->
    ``8``); ``n`` selects the rated max torque from ``_MA_SERIES_MAX_TORQUE``.
    Falls back to ``_MA_DEFAULT_MAX_TORQUE`` for unknown or unreadable models.
    """
    rated = _model_rated_torque(model)
    return _MA_DEFAULT_MAX_TORQUE if rated is None else rated


def _model_rated_torque(model: str | None) -> float | None:
    """The rated max torque (Nm) of a model in ``_MA_SERIES_MAX_TORQUE``, else None."""
    if model:
        match = re.search(r"X(\d+)(?:-[^-]*-(\d+))?", model.strip().upper())
        if match is not None:
            series = int(match.group(1))
            if match.group(2) is not None:
                variant = _MA_VARIANT_MAX_TORQUE.get((series, int(match.group(2))))
                if variant is not None:
                    return variant
            return _MA_SERIES_MAX_TORQUE.get(series)
    return None


# The current-sense resistor (mOhm) each X series' drive is built with, which
# CURRENT_SAMPLE_RES must match: every X8-P20 on Axol reads 2 and every
# X6-P20 reads 3. The drive scales its measured current by the setting, so a
# wrong value scales every torque it delivers while it still reports the
# torque it was asked for: an X8 shoulder_2 set to an X6's 3 pushed 1.5x its
# command and lifted the arm in gravity comp. Mirrors proto::ma_sample_res.
_MA_SERIES_SAMPLE_RES: dict[int, float] = {
    6: 3.0,
    8: 2.0,
}

# Variants whose drive differs from their series, keyed by (series, model
# suffix) as in _MA_VARIANT_MAX_TORQUE. The RMD-X8-P20-150 (firmware
# 2026083101, factory-dated 2026-09) ships at 1 where every X8-P20-120 reads 2,
# with the -120's current ratings, KT_OUT and MAX_TORQUE otherwise unchanged.
# All four seen arrived that way, so 1 is taken as the drive's resistor.
# Checked on the assembled arms (2026-11-13/14): the torque the motor reports
# while holding is 0.95-1.00x the gravity model on six shoulder joints of
# four arms, where a wrong resistor would read 0.5x or 2x.
_MA_VARIANT_SAMPLE_RES: dict[tuple[int, int], float] = {
    (8, 150): 1.0,
}


def _model_sample_res(model: str | None) -> float | None:
    """The CURRENT_SAMPLE_RES (mOhm) a model's drive needs, else None.

    A model missing its suffix (the third 0xB5 block unanswered) gets its
    series value, so an X8-P20-150 read as "RMD-X8-P20" is refused rather
    than driven.
    """
    if model:
        match = re.search(r"X(\d+)(?:-[^-]*-(\d+))?", model.strip().upper())
        if match is not None:
            series = int(match.group(1))
            if match.group(2) is not None:
                variant = _MA_VARIANT_SAMPLE_RES.get((series, int(match.group(2))))
                if variant is not None:
                    return variant
            return _MA_SERIES_SAMPLE_RES.get(series)
    return None


# The current-loop gains (0x30 indices 0x01 / 0x02) each firmware ships with,
# keyed by (X series, firmware VersionDate). The current loop is the one
# firmware loop that still runs under the MIT impedance frame: it turns every
# commanded torque into phase current. The set belongs to the firmware, not
# to the model, and a motor does not always carry its own firmware's set: a
# left wrist_1 (RMD-X6-P20-60, firmware 2026052501, factory-dated 2026-05-16)
# held 0.5 / 0.05, the 2026042402 set, where its five X6 siblings on the same
# firmware held 0.4 / 1e-4. With a 2 kg item gripped it wobbled 30-69 mdeg
# while holding (3-15 on the other arm) and looked jittery through the ROM
# sweep; with empty grippers nothing showed but a choppier torque. Writing
# the 2026052501 set brought the hold to 5-17 mdeg (2026-11-18, one robot,
# one run before and one after). Rows are what every motor of that series and
# firmware read on the assembled arms:
#
#   X6, 2025070202   0.5  / 0.05   six RMD-X6-P20-60 of one robot
#   X6, 2026042402   0.5  / 0.05   six RMD-X6-P20-60 of one robot
#   X6, 2026052501   0.4  / 1e-4   two RMD-X6-P20-50, three RMD-X6-P20-60
#   X8, 2026042402   0.8  / 0.08   four RMD-X8-P20-120
#   X8, 2026042403   0.8  / 0.08   four RMD-X8-P20-120
#   X8, 2026083101   1.03 / 0.02   four RMD-X8-P20-150
#
# A series or firmware outside the table has no known set and is left alone.
_MA_STOCK_CURRENT_GAINS: dict[tuple[int, int], tuple[float, float]] = {
    (6, 2025070202): (0.5, 0.05),
    (6, 2026042402): (0.5, 0.05),
    (6, 2026052501): (0.4, 1e-4),
    (8, 2026042402): (0.8, 0.08),
    (8, 2026042403): (0.8, 0.08),
    (8, 2026083101): (1.03, 0.02),
}


def stock_current_gains(
    model: str | None, firmware: int | None
) -> dict[str, float] | None:
    """The current-loop gains ``firmware`` ships with on ``model``'s series.

    ``{"current_kp": ..., "current_ki": ...}`` (keys of ``_MA_PID_IDX``), or
    ``None`` when the model names no X series or the pair is not in
    ``_MA_STOCK_CURRENT_GAINS``.
    """
    if not model or firmware is None:
        return None
    match = re.search(r"X(\d+)", model.strip().upper())
    if match is None:
        return None
    gains = _MA_STOCK_CURRENT_GAINS.get((int(match.group(1)), int(firmware)))
    if gains is None:
        return None
    return {"current_kp": gains[0], "current_ki": gains[1]}


def max_torque_matches(configured: float, rated: float) -> bool:
    """Whether a MAX_TORQUE setting is within tolerance of the model's rating."""
    return math.isfinite(configured) and abs(configured - rated) <= (
        _MA_MAX_TORQUE_TOLERANCE * rated
    )


def max_torque_mismatch(
    channel: str, motor_id: int, model: str, configured: float, rated: float
) -> str | None:
    """Operator message when a V4.4 motor's MAX_TORQUE is off its model's rating.

    ``None`` when the setting is within ``_MA_MAX_TORQUE_TOLERANCE`` of the
    rating (see that constant).
    """
    if max_torque_matches(configured, rated):
        return None
    return (
        f"Motor {motor_id:#04x} on {channel} has its max torque set to "
        f"{configured:g} Nm, but an {model} is rated {rated:g} Nm, so its torque "
        f"commands would be scaled wrong. Run `axol motor.set-config --channel "
        f"{channel} --id {motor_id:#04x} --param MAX_TORQUE --value {rated:g} "
        f"--force-protected`, then try again."
    )


class MyActuatorMotor(MotorDriver):
    """MotorDriver implementation for MyActuator RMD motors using the 0x140-series protocol."""

    MOTOR_TYPE = "myactuator"
    PARAMS = MYACTUATOR_PARAMS
    # The 0xC0 table is still incomplete, so a raw sweep has something to find.
    PARAM_SWEEP_RANGE = PARAM_SWEEP_RANGE

    def __init__(self, bus: CanBus, motor_id: int, kt: float) -> None:
        """Construct a MyActuator driver.

        Args:
            bus:      Shared CAN bus.
            motor_id: Motor CAN ID; request/response arbitration IDs are derived
                      from it (0x140/0x240/0x400/0x500 + motor_id).
            kt:       Torque constant (Nm/A) used to convert current to torque.
        """
        self._bus = bus
        self._motor_id = motor_id
        self._kt = kt
        self._pending: dict[tuple[int, int], asyncio.Future[bytes]] = {}
        self._on_feedback: Callable[[float, float, float, float], None] | None = None

        # Firmware-dependent MIT-command ranges. Default to the conservative
        # legacy ranges until enable() reads the firmware version and model.
        self._fw_version: int | None = None
        self._model: str | None = None
        self._p_max = _MA_P_MAX_LEGACY
        self._kd_max = _MA_KD_MAX  # same on every firmware, see the constant
        self._t_max = _MA_T_MAX_LEGACY  # range for t_ff and feedback torque
        self._max_torque = _MA_DEFAULT_MAX_TORQUE  # motor's rated max torque (Nm)

        bus._add_listener(self._on_message)

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _on_message(self, msg: can.Message) -> None:
        mc_resp_id = _MA_MC_RESP + self._motor_id
        if msg.arbitration_id == mc_resp_id:
            if self._on_feedback is not None:
                data = bytes(msg.data)
                pos_int = (data[1] << 8) | data[2]
                vel_int = (data[3] << 4) | (data[4] >> 4)
                torq_int = ((data[4] & 0x0F) << 8) | data[5]
                position = _uint_to_float(pos_int, -self._p_max, self._p_max, 16)
                velocity = _uint_to_float(vel_int, -_MA_V_MAX, _MA_V_MAX, 12)
                torque = _uint_to_float(torq_int, -self._t_max, self._t_max, 12)
                self._on_feedback(position, velocity, torque, msg.timestamp)
            return
        key = (msg.arbitration_id, msg.data[0])
        fut = self._pending.pop(key, None)
        if fut is not None and not fut.done():
            fut.set_result(bytes(msg.data))

    async def _request(self, data: bytes, timeout: float = 0.1) -> bytes:
        resp_id = _MA_RESP + self._motor_id
        key = (resp_id, data[0])
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bytes] = loop.create_future()
        self._pending[key] = fut
        await self._bus._send(_MA_REQ + self._motor_id, data)
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            raise MotorError(
                f"MyActuator motor {self._motor_id:#04x} did not respond within {timeout}s"
            )

    @staticmethod
    def _cmd(byte: int) -> bytes:
        return bytes([byte, 0, 0, 0, 0, 0, 0, 0])

    async def _get_status1(self) -> bytes:
        """Request status frame 1 (temperature, voltage, error flags)."""
        return await self._request(self._cmd(_MA_READ_STATUS1))

    async def _running_state(self) -> tuple[bool, int]:
        """Return ``(running, error_bits)`` from a status-1 read.

        ``running`` is status-1 byte 3. Observed on fleet firmware
        (2025070202) it reads 1 only while the motor is actively executing commands — 0 when
        disabled, freshly enabled but never commanded, or just reset — which
        makes it exactly the "enabled and holding" signal attach/is_holding
        need.
        """
        resp = await self._get_status1()
        error_bits = struct.unpack_from("<H", resp, 6)[0]
        return resp[3] == 0x01, int(error_bits)

    async def _get_status2(self) -> bytes:
        """Request status frame 2 (temperature, current, velocity, encoder)."""
        return await self._request(self._cmd(_MA_MOTOR_STATUS_2))

    async def _read_firmware_version(self) -> int:
        """Read the firmware VersionDate (uint32, e.g. 2026042402) via 0xB2."""
        resp = await self._request(self._cmd(_MA_READ_VERSION))
        return int(struct.unpack_from("<I", resp, 4)[0])

    async def _read_model(self) -> str:
        """Read the full motor model string via 0xB5 (e.g. ``"RMD-X6-P20-60"``).

        The model is up to 15 characters, read 5 at a time by index 1-3. The
        last block carries the variant suffix (``-60`` / ``-50`` on an
        X6-P20), which the first 10 characters leave out. Each block is
        retried; the first two must answer, since they hold the series every
        range and check depends on. A third block that never answers leaves
        the 10-character model (``"RMD-X6-P20"``), which still names the
        series, rather than failing the whole read.
        """
        raw = b""
        for index in (0x01, 0x02, 0x03):
            block: bytes | None = None
            for _ in range(_MA_MODEL_READ_TRIES):
                try:
                    block = await self._request(
                        bytes([_MA_READ_MODEL, 0x01, index, 0, 0, 0, 0, 0])
                    )
                    break
                except MotorError:
                    continue
            if block is None:
                if index < 0x03:
                    raise MotorError(
                        f"MyActuator motor {self._motor_id:#04x} did not answer "
                        f"model block {index}"
                    )
                _logger.warning(
                    "Motor %#04x on %s: model block 3 did not answer, using %r",
                    self._motor_id,
                    self._bus.channel,
                    raw.split(b"\x00", 1)[0].decode("ascii", errors="ignore"),
                )
                break
            raw += bytes(block[3:8])
        chars = raw.split(b"\x00", 1)[0]
        return chars.decode("ascii", errors="ignore").strip()

    async def _read_param(self, index: int) -> float:
        """Read configuration parameter ``index`` via 0xC0.

        Every parameter shares one response CAN ID and command byte, so
        concurrent reads on the same motor would race — keep them sequential.
        """
        data = bytes([_MA_PARAM_ACCESS, 0x00, index, _MA_PARAM_READ, 0, 0, 0, 0])
        resp = await self._request(data)
        # Every 0xC0 reply shares one response ID and command byte, so a late
        # reply to an earlier read can resolve this one; the index echo in
        # byte 2 is what tells them apart.
        if resp[2] != index:
            raise MotorError(
                f"MyActuator motor {self._motor_id:#04x}: reply to parameter "
                f"{index:#04x} echoed {resp[2]:#04x}"
            )
        return float(struct.unpack_from("<f", resp, 4)[0])

    async def _write_param(
        self, index: int, value: float, *, commit: bool = True
    ) -> None:
        """Write configuration parameter ``index`` via 0xC0.

        A 0xC0 write only lands in RAM. Pass ``commit=False`` to defer the 0xC1
        that flushes it to ROM, so a batch of writes costs one ROM cycle
        instead of one per parameter.
        """
        data = bytes([_MA_PARAM_ACCESS, 0x00, index, _MA_PARAM_WRITE]) + struct.pack(
            "<f", value
        )
        await self._request(data)
        if commit:
            await self._commit_params()

    async def _commit_params(self) -> None:
        """Commit every 0xC0 write made since the last commit to ROM."""
        await self._request(self._cmd(_MA_PARAM_SAVE))

    async def _apply_low_voltage_threshold(self) -> None:
        """Bring the undervoltage threshold to :data:`_MA_LOW_VOLTAGE_THRESHOLD_V`.

        Reads first so an already-provisioned motor is left untouched. A motor
        that doesn't answer keeps whatever threshold it has — that only costs
        the (optional) undervoltage suppression, so warn rather than fail the
        whole enable().
        """
        try:
            current = await self.get_low_voltage_threshold()
            if math.isclose(
                current, _MA_LOW_VOLTAGE_THRESHOLD_V, abs_tol=_MA_LOW_VOLTAGE_TOL_V
            ):
                return
            await self.set_low_voltage_threshold(_MA_LOW_VOLTAGE_THRESHOLD_V)
        except MotorError as exc:
            _logger.warning(
                "MyActuator motor %#04x: could not set undervoltage threshold to %.1f V (%s)",
                self._motor_id,
                _MA_LOW_VOLTAGE_THRESHOLD_V,
                exc,
            )

    async def _detect_capabilities(self) -> None:
        """Read firmware version + model once and configure MIT-command ranges.

        Cached after the first success; raises MotorError if the motor doesn't
        answer (enable() then refuses the motor).
        """
        if self._fw_version is not None:
            return
        version = await self._read_firmware_version()
        model = await self._read_model()
        self._fw_version = version
        self._model = model
        self._max_torque = _model_max_torque(model)
        self._p_max, self._t_max = mit_ranges(version, model)

    async def _direction_flag_needed(self) -> bool:
        """True when this motor turns the reverse of the fleet.

        That is EXCHANGE_PHASE 0 with CHANGE_DIRECTION off (see the note on
        the rule in ``config.py``). A flag that is already on never counts,
        whatever the phase reads. A motor that answers neither read predates
        these parameters and turns the fleet's way.
        """
        try:
            if await self._read_param(MyActuatorParam.CHANGE_DIRECTION) != 0.0:
                return False
            return await self._read_param(MyActuatorParam.EXCHANGE_PHASE) == 0.0
        except MotorError:
            return False

    async def _check_direction(self) -> None:
        """Refuse a motor that turns the reverse of the fleet.

        Bring-up never sets CHANGE_DIRECTION itself: flipping it moves the
        joint's zero, so the joint has to be re-zeroed afterwards, and
        :meth:`set_direction_flag` (run by zeroing) does both in order.
        """
        if not await self._direction_flag_needed():
            return
        raise MotorError(
            f"Motor {self._motor_id:#04x} on {self._bus.channel} turns the wrong "
            f"way until Change Motor Direction is on. Zero this arm with "
            f"`axol motor.set-zero-pos --guided`, which turns it on, then try "
            f"again."
        )

    async def set_direction_flag(self) -> bool:
        """Turn CHANGE_DIRECTION on if this motor needs it, before zeroing.

        Writes the flag to ROM, resets the motor so it takes effect and reads
        it back. The motor's angle reading is reflected about the encoder's
        own zero, not the stored one, so the caller must zero the joint
        afterwards. Returns True when the flag was turned on.

        Raises:
            MotorError: If the flag doesn't read back on after the reset.
        """
        if not await self._direction_flag_needed():
            return False
        await self._write_param(MyActuatorParam.CHANGE_DIRECTION, 1.0)
        await self.reset()
        flag = await self._read_param(MyActuatorParam.CHANGE_DIRECTION)
        if flag != 1.0:
            raise MotorError(
                f"Motor {self._motor_id:#04x} on {self._bus.channel}: Change "
                f"Motor Direction reads {flag:g} after it was turned on. "
                f"Power-cycle Axol, then zero the arm again."
            )
        _logger.warning(
            "Motor %#04x on %s: turned Change Motor Direction on",
            self._motor_id,
            self._bus.channel,
        )
        return True

    async def _check_torque_scale(self, *, fix: bool) -> None:
        """Bring a V4.4 motor's MAX_TORQUE to its model's rating, or refuse it.

        Runs before the motor is driven, never on config access, so a
        mismatched motor can still be dumped. With ``fix`` (enable(), on a
        cold motor) a mismatch is written to ROM and read back, and only a
        write that doesn't stick refuses. Without it (attach(), on a motor
        already holding) a mismatch refuses: changing the torque scale under
        a live hold would step its torque. Skipped on legacy firmware (fixed
        ±24 Nm range), on models outside the rating table, and when the read
        goes unanswered: those keep the ranges ``_detect_capabilities`` chose.
        """
        version, model = self._fw_version, self._model
        if version is None or version < _MA_FW_V44_VERSION or not model:
            return
        rated = _model_rated_torque(model)
        if rated is None:
            return
        try:
            configured = await self._read_param(MyActuatorParam.MAX_TORQUE)
        except MotorError:
            return
        if max_torque_matches(configured, rated):
            return
        if fix:
            # The write takes effect in RAM at once; the commit keeps it
            # across power cycles.
            await self._write_param(MyActuatorParam.MAX_TORQUE, rated)
            stored = await self._read_param(MyActuatorParam.MAX_TORQUE)
            if max_torque_matches(stored, rated):
                _logger.warning(
                    "Motor %#04x on %s: set max torque from %g Nm to %g Nm, "
                    "the rating of an %s",
                    self._motor_id,
                    self._bus.channel,
                    configured,
                    rated,
                    model,
                )
                return
            configured = stored
        problem = max_torque_mismatch(
            self._bus.channel, self._motor_id, model, configured, rated
        )
        if problem is not None:
            raise MotorError(problem)

    async def _check_sample_res(self) -> None:
        """Refuse a motor whose CURRENT_SAMPLE_RES doesn't match its model.

        Never written here: a wrong value means the motor's settings were
        copied from another model, so a person checks it first. Models
        outside ``_model_sample_res`` and an unanswered read pass.
        """
        expected = _model_sample_res(self._model)
        if expected is None:
            return
        try:
            configured = await self._read_param(MyActuatorParam.CURRENT_SAMPLE_RES)
        except MotorError:
            return
        if abs(configured - expected) < 1e-3:
            return
        raise MotorError(
            f"Motor {self._motor_id:#04x} on {self._bus.channel} has its current "
            f"sample resistor set to {configured:g} mOhm, but an {self._model} "
            f"uses {expected:g}, so it would deliver the wrong torque. Its other "
            f"settings may have been copied from another motor too. Run `axol "
            f"motor.set-config --channel {self._bus.channel} --id "
            f"{self._motor_id:#04x} --param CURRENT_SAMPLE_RES --value "
            f"{expected:g} --force-protected`, power-cycle Axol, then try again."
        )

    # ------------------------------------------------------------------ #
    # Public API (implements MotorDriver)                                  #
    # ------------------------------------------------------------------ #

    @property
    def kd_max(self) -> float:
        # 5 on every firmware. The V4.4 changelog advertises a widened 0-50
        # kd range, but hardware decodes the 12-bit kd field against 0-5
        # regardless of version — encoding against 0-50 silently delivered
        # one tenth of the requested damping (all pre-rescale tuned kd
        # values were set under that encoding; see config.py).
        return self._kd_max

    async def enable(self) -> None:
        # Detect firmware version + model so the MIT command and feedback decode
        # use the ranges this motor's firmware actually implements, and so the
        # Max Torque and current-sense checks below can run. A motor still
        # booting gets one retry; one that won't say what it is isn't driven,
        # as in axol-rt's prepare.
        try:
            await self._detect_capabilities()
        except MotorError:
            await asyncio.sleep(_MA_DETECT_RETRY_S)
            try:
                await self._detect_capabilities()
            except MotorError as exc:
                raise MotorError(
                    f"Motor {self._motor_id:#04x} on {self._bus.channel} did not "
                    f"report its firmware and model ({exc}). Check its power and "
                    f"CAN cable, then try again."
                ) from exc
        await self._check_direction()
        await self._check_torque_scale(fix=True)
        await self._check_sample_res()
        await self._apply_low_voltage_threshold()
        # The joints have no brake, so there is nothing to release: the motor
        # takes torque on its first motion command. Read status 1 so a motor
        # that doesn't answer still fails enable().
        await self._get_status1()

    async def attach(self) -> None:
        # Reads only. The capability detection must succeed here (unlike
        # enable(), which tolerates a silent motor still booting): a motor
        # that doesn't answer can't be verified as holding. Crucially there
        # is no 0x76 reset (that reboots the motor, killing torque for ~2 s)
        # — the whole point of attach is to leave torque untouched.
        await self._detect_capabilities()
        await self._check_direction()
        await self._check_torque_scale(fix=False)
        await self._check_sample_res()
        running, error_bits = await self._running_state()
        if error_bits:
            raise MotorError(
                f"MyActuator motor {self._motor_id:#04x} has a latched fault "
                f"({_ma_error_to_status(error_bits).value}) — attach is not "
                f"possible; use enable() for a full bring-up"
            )
        if not running:
            raise MotorError(
                f"MyActuator motor {self._motor_id:#04x} is not running "
                f"(not enabled and holding) — attach is not possible; "
                f"use enable() for a full bring-up"
            )

    async def is_holding(self) -> bool:
        running, error_bits = await self._running_state()
        return running and not error_bits

    async def get_firmware_version(self) -> int | None:
        return await self._read_firmware_version()

    async def stock_current_gains(self) -> dict[str, float] | None:
        """The current-loop gains this motor's firmware ships with, else None.

        Reads the model (0xB5) and firmware version (0xB2) and looks the pair
        up (:func:`stock_current_gains`). Reads only, so it works on a motor
        that is enabled and holding.
        """
        return stock_current_gains(
            await self._read_model(), await self._read_firmware_version()
        )

    async def get_planner_acceleration(self) -> tuple[int, int]:
        """The position planner's stored ``(acceleration, deceleration)`` in
        dps/s (0x42 types 0x00 / 0x01).

        0 puts the position loop (0xA4) in direct PI tracking of each new
        target, which a streamed trajectory needs; any other value makes the
        firmware plan a velocity profile to every target and a 200 Hz stream
        then never gets going. Note that a joint left at 0 executes a stored
        target at its speed cap the moment it wakes.
        """
        out: list[int] = []
        for kind in (_MA_ACC_POS_PLAN, _MA_DEC_POS_PLAN):
            resp = await self._request(
                bytes([_MA_READ_ACCELERATION, kind, 0, 0, 0, 0, 0, 0])
            )
            out.append(int(struct.unpack_from("<i", resp, 4)[0]))
        return out[0], out[1]

    async def firmware_gain_mismatches(
        self, wanted: Mapping[str, float]
    ) -> dict[str, tuple[float, float]]:
        """``{name: (running, wanted)}`` for each of ``wanted`` that differs.

        Reads only (0x30 gains, 0x42 planner), so it works on a motor that is
        enabled and holding — the values its running loop uses. A gain the
        firmware cannot report (pre-V4.2 indexed format) is left out.
        """
        wanted = dict(wanted)
        out: dict[str, tuple[float, float]] = {}
        planner = wanted.pop("planner_accel", None)
        if planner is not None:
            # Acceleration only: it selects the loop, and the deceleration
            # has a firmware floor (see _ensure_planner_acceleration).
            acc, _dec = await self.get_planner_acceleration()
            if acc != int(round(planner)):
                out["planner_accel"] = (float(acc), float(planner))
        for name, value in wanted.items():
            have = await self._read_gain_indexed(_MA_PID_IDX[name])
            if have is not None and not _gain_matches(have, value):
                out[name] = (have, float(value))
        return out

    async def _ensure_planner_acceleration(
        self, value: int
    ) -> tuple[float, float] | None:
        """Set the position planner's acceleration to ``value`` if it differs.

        The acceleration is what selects the loop (0 = direct tracking,
        60000 = the planner). The deceleration is written the same, but not
        required to match: the X8-P20's 2026042402 firmware keeps its own
        floor of 10 dps/s and reads back ``0/10`` after a 0 — requiring 0
        there made every enable fail to apply shoulder_1 / shoulder_2's
        firmware gains (2026-09-22).

        Returns ``(before, after)`` acceleration when written, else None. The
        caller resets the motor afterwards: on the X6-P20's 2025070202
        firmware a 0 written into a running position loop is ignored until
        the reset (non-zero values apply live on every firmware seen).
        """
        acc, _dec = await self.get_planner_acceleration()
        if acc == value:
            return None
        for kind in (_MA_ACC_POS_PLAN, _MA_DEC_POS_PLAN):
            await self._request(
                bytes([_MA_SET_ACCELERATION, kind, 0, 0])
                + struct.pack("<I", max(0, value))
            )
            await asyncio.sleep(_MA_ROM_SETTLE_S)
        after, after_dec = await self.get_planner_acceleration()
        if after != value:
            raise MotorError(
                f"MyActuator motor {self._motor_id:#04x}: wrote planner accel/decel "
                f"{value} but the motor reads back {after}/{after_dec}"
            )
        return float(acc), float(after)

    async def get_model(self) -> str | None:
        return await self._read_model()

    async def disable(self) -> None:
        await self._request(self._cmd(_MA_SHUTDOWN))

    async def reset(self) -> None:
        """0x76 system reset and the settle the motor needs before it answers.

        Reboots the motor: torque drops, RAM state (0x31 gains) is lost, and
        the ROM parameters — loop gains written with 0x32, the planner
        acceleration — are (re)loaded. On the X6-P20's 2025070202 firmware a
        0x32 write does not reach the running loop without this: the right
        elbow provisioned at enable and streamed straight after held its
        pose through a whole replay (2026-09-21), and tracked once rebooted.
        """
        await self._bus._send(_MA_REQ + self._motor_id, self._cmd(_MA_RESET))
        await asyncio.sleep(_MA_RESET_SETTLE_S)

    async def set_control_mode(self, mode: ControlMode) -> None:
        # MyActuator has no persistent control mode register; the active mode is
        # determined by which command is sent. Reset the motor to clear internal
        # state so it comes back ready for the next command type.
        await self.reset()

    async def clear_errors(self) -> None:
        pass  # MyActuator has no clear-errors command

    async def set_zero_position(self) -> None:
        # The flag reflects the reading about the encoder's own zero, so it
        # has to be on before the zero is taken, never after.
        await self.set_direction_flag()
        await self._request(
            self._cmd(_MA_SET_ENCODER_ZERO), timeout=_MA_ZERO_WRITE_TIMEOUT_S
        )
        await self._bus._send(_MA_REQ + self._motor_id, self._cmd(_MA_RESET))
        await asyncio.sleep(_MA_RESET_SETTLE_S)

    async def get_position(self) -> float:
        resp = await self._request(self._cmd(_MA_MULTI_TURN_ANGLE))
        raw = struct.unpack_from("<i", resp, 4)[0]
        return raw * (0.01 * math.pi / 180.0)  # 0.01 deg/LSB → rad

    async def get_velocity(self) -> float:
        resp = await self._get_status2()
        speed_dps = struct.unpack_from("<h", resp, 4)[0]
        return speed_dps * (math.pi / 180.0)  # dps → rad/s

    async def get_torque(self) -> float:
        resp = await self._get_status2()
        return struct.unpack_from("<h", resp, 2)[0] * 0.01 * self._kt  # 0.01 A/LSB → Nm

    async def get_telemetry(
        self,
        on_position: Callable[[float], None],
        on_torque: Callable[[float], None] | None = None,
    ) -> None:
        def _on_pos(task: asyncio.Task) -> None:
            if not task.cancelled() and task.exception() is None:
                on_position(task.result())

        pos_task = asyncio.create_task(self.get_position())
        pos_task.add_done_callback(_on_pos)
        tasks: list[asyncio.Task] = [pos_task]

        if on_torque is not None:

            def _on_torq(task: asyncio.Task) -> None:
                if not task.cancelled() and task.exception() is None:
                    on_torque(task.result())

            torq_task = asyncio.create_task(self.get_torque())
            torq_task.add_done_callback(_on_torq)
            tasks.append(torq_task)

        await asyncio.gather(*tasks, return_exceptions=True)

    async def get_temperature(self) -> float:
        resp = await self._get_status2()
        return float(struct.unpack_from("b", resp, 1)[0])  # int8 °C

    async def get_voltage(self) -> float:
        resp = await self._get_status1()
        raw = struct.unpack_from("<H", resp, 4)[0]
        return raw * 0.1  # 0.1 V/LSB

    async def get_low_voltage_threshold(self) -> float:
        return await self._read_param(MyActuatorParam.LOW_VOLTAGE)

    async def set_low_voltage_threshold(self, volts: float) -> None:
        await self._write_param(MyActuatorParam.LOW_VOLTAGE, volts)

    async def param_supported(self, param: MotorParam) -> bool:
        minimum = self.PARAMS[param].min_firmware
        if minimum is None:
            return True
        await self._detect_capabilities()
        assert self._fw_version is not None
        return self._fw_version >= minimum

    async def write_config(self, param: MotorParam, value: float) -> None:
        await super().write_config(param, value)
        if param is MyActuatorParam.ENABLE_2ND_ENCODER and float(value).is_integer():
            resolution = _MA_2ND_ENCODER_RESOLUTION.get(int(value))
            if resolution is not None:
                # The mode-to-resolution pairing is only known up to the
                # firmware before MYACTUATOR_FW_ENCODER_524288; a newer motor
                # keeps the resolution it reports instead of being rewritten.
                await self._detect_capabilities()
                assert self._fw_version is not None
                if self._fw_version >= MYACTUATOR_FW_ENCODER_524288:
                    _logger.info(
                        "MyActuator motor %#04x: firmware %d left "
                        "SECOND_ENCODER_RESOLUTION as the motor reports it",
                        self._motor_id,
                        self._fw_version,
                    )
                    return
                await super().write_config(
                    MyActuatorParam.SECOND_ENCODER_RESOLUTION, resolution
                )

    async def _config_read(self, index: int) -> float:
        return await self._read_param(index)

    async def _config_write(self, index: int, value: float) -> None:
        await self._write_param(index, value, commit=False)

    async def _config_commit(self) -> None:
        await self._commit_params()

    async def get_error_code(self) -> MotorStatus:
        resp = await self._get_status1()
        error_bits = struct.unpack_from("<H", resp, 6)[0]
        return _ma_error_to_status(error_bits)

    async def set_position_velocity(self, position: float, max_speed: float) -> None:
        # bytes 2-3: uint16 max speed in dps; bytes 4-7: int32 position in 0.01 degree units
        speed_dps = int(max_speed * (180.0 / math.pi))
        pos_centideg = int(position * (18000.0 / math.pi))  # rad → 0.01 deg units
        data = (
            bytes([_MA_POS_CONTROL, 0x00])
            + struct.pack("<H", speed_dps)
            + struct.pack("<i", pos_centideg)
        )
        await self._request(data)

    async def set_velocity(self, velocity: float) -> None:
        # bytes 4-7: int32 in centidps (dps × 100); rad/s → dps → centidps
        centidps = int(velocity * (18000.0 / math.pi))
        data = bytes([_MA_VELOCITY_CONTROL, 0, 0, 0]) + struct.pack("<i", centidps)
        await self._request(data)

    async def set_acceleration(
        self, acceleration: float, deceleration: float | None = None
    ) -> None:
        # Command 0x43 writes to both RAM and ROM — no separate store step needed.
        dec = deceleration if deceleration is not None else acceleration

        async def _send(accel_type: int, value_rad_s2: float) -> None:
            dps_s2 = max(
                _MA_ACC_MIN_DPS_S2,
                min(_MA_ACC_MAX_DPS_S2, int(value_rad_s2 * (180.0 / math.pi))),
            )
            data = bytes([_MA_SET_ACCELERATION, accel_type, 0, 0]) + struct.pack(
                "<I", dps_s2
            )
            await self._request(data)

        # All four types share the same response CAN ID — must be sequential.
        await _send(_MA_ACC_POS_PLAN, acceleration)
        await _send(_MA_DEC_POS_PLAN, dec)
        await _send(_MA_ACC_VEL_PLAN, acceleration)
        await _send(_MA_DEC_VEL_PLAN, dec)

    async def _read_gain_indexed(self, index: int) -> float | None:
        """Read one loop gain via the V4.2+ indexed float32 format.

        Returns None if the motor answered in the pre-V4.2 bulk format (no
        index echo), so the caller can fall back to the legacy parse. All
        gain reads share one response CAN ID — keep them sequential.
        """
        resp = await self._request(bytes([_MA_READ_GAINS, index, 0, 0, 0, 0, 0, 0]))
        if resp[1] != index:
            return None
        return float(struct.unpack_from("<f", resp, 4)[0])

    async def get_gains(self) -> MotorGains:
        values: dict[str, float] = {}
        for name, index in _MA_PID_IDX.items():
            value = await self._read_gain_indexed(index)
            if value is None:
                # Pre-V4.2 firmware: one bulk frame carries all six gains.
                resp = await self._request(self._cmd(_MA_READ_GAINS))
                return MotorGains(
                    speed_kp=float(resp[4]),
                    speed_ki=float(resp[5]),
                    position_kp=float(resp[6]),
                    position_ki=float(resp[7]),
                    current_kp=float(resp[2]),
                    current_ki=float(resp[3]),
                )
            values[name] = value
        return MotorGains(**values)

    async def ensure_rom_gains(
        self, wanted: Mapping[str, float]
    ) -> dict[str, tuple[float, float]]:
        """Bring the named firmware loop gains to ``wanted`` in ROM (0x32).

        ``wanted`` maps parameter names (keys of ``_MA_PID_IDX``) to values,
        plus ``planner_accel``: the 0xA4 position planner's acceleration and
        deceleration (dps/s, 0x43 — RAM and ROM in one command), written raw
        so 0 (direct tracking) is reachable; :meth:`set_acceleration` clamps
        to its 100 dps/s floor.
        Each gain is read first and written only when it differs beyond
        float32 rounding, so a provisioned motor costs reads only and the
        flash is written once per change. Every write is read back.

        Returns ``{name: (before, after)}`` for the gains that were written.

        The motor must be **disabled**: the firmware commits a 0x32 write to
        ROM only in that state (protocol V4.4 §2.3) and silently keeps the
        old value otherwise, which the read-back turns into a
        :class:`MotorError`. Pre-V4.2 firmware (bulk uint8 gains) is refused
        with a :class:`MotorError` rather than written.
        """
        wanted = dict(wanted)
        planner = wanted.pop("planner_accel", None)
        unknown = set(wanted) - set(_MA_PID_IDX)
        if unknown:
            raise ValueError(f"unknown firmware gain(s) {sorted(unknown)}")
        changed: dict[str, tuple[float, float]] = {}
        if planner is not None:
            moved = await self._ensure_planner_acceleration(int(round(planner)))
            if moved is not None:
                changed["planner_accel"] = moved
        for name, value in wanted.items():
            index = _MA_PID_IDX[name]
            before = await self._read_gain_indexed(index)
            if before is None:
                raise MotorError(
                    f"MyActuator motor {self._motor_id:#04x}: firmware predates the "
                    f"indexed gain format (protocol V4.2); cannot set {name}"
                )
            if _gain_matches(before, value):
                continue
            await self._request(
                bytes([_MA_WRITE_GAINS_ROM, index, 0, 0])
                + struct.pack("<f", float(value))
            )
            await asyncio.sleep(_MA_ROM_SETTLE_S)
            after = await self._read_gain_indexed(index)
            if after is None or not _gain_matches(after, value):
                raise MotorError(
                    f"MyActuator motor {self._motor_id:#04x}: wrote {name}={value:g} "
                    f"to ROM but the motor reads back {after}; ROM writes only take "
                    "while the motor is disabled"
                )
            changed[name] = (before, after)
        return changed

    async def set_gains(self, gains: MotorGains) -> None:
        # Command 0x32 writes directly to ROM — no separate store step needed.
        # Probe the read format first so a V4.2+ motor never receives the
        # legacy bulk frame (and vice versa), which would store garbage gains.
        probe = await self._read_gain_indexed(_MA_PID_IDX["current_kp"])
        if probe is not None:
            writes = {
                "speed_kp": gains.speed_kp,
                "speed_ki": gains.speed_ki,
                "position_kp": gains.position_kp,
                "position_ki": gains.position_ki,
            }
            if gains.position_kd is not None:
                writes["position_kd"] = gains.position_kd
            if gains.current_kp is not None:
                writes["current_kp"] = gains.current_kp
            if gains.current_ki is not None:
                writes["current_ki"] = gains.current_ki
            for name, value in writes.items():
                data = bytes(
                    [_MA_WRITE_GAINS_ROM, _MA_PID_IDX[name], 0, 0]
                ) + struct.pack("<f", float(value))
                await self._request(data)
            return

        current_kp = int(max(0, min(255, gains.current_kp or 0)))
        current_ki = int(max(0, min(255, gains.current_ki or 0)))
        speed_kp = int(max(0, min(255, gains.speed_kp)))
        speed_ki = int(max(0, min(255, gains.speed_ki)))
        pos_kp = int(max(0, min(255, gains.position_kp)))
        pos_ki = int(max(0, min(255, gains.position_ki)))
        # Legacy SDK byte layout: [cmd, 0, cur_kp, cur_ki, spd_kp, spd_ki, pos_kp, pos_ki]
        data = bytes(
            [
                _MA_WRITE_GAINS_ROM,
                0,
                current_kp,
                current_ki,
                speed_kp,
                speed_ki,
                pos_kp,
                pos_ki,
            ]
        )
        await self._request(data)

    async def set_can_id(self, can_id: int) -> None:
        # no response; motor must be reset for the new ID to take effect
        data = bytes(
            [
                _MA_FUNCTION_CONTROL,
                _MA_FC_SET_CANID,
                0x00,
                0x00,
                can_id & 0xFF,
                (can_id >> 8) & 0xFF,
                0x00,
                0x00,
            ]
        )
        await self._bus._send(_MA_REQ + self._motor_id, data)
        await asyncio.sleep(0.1)
        await self._bus._send(_MA_REQ + self._motor_id, self._cmd(_MA_RESET))
        await asyncio.sleep(_MA_RESET_SETTLE_S)
        self._motor_id = can_id

    async def set_impedance(
        self,
        p_des: float,
        v_des: float,
        kp: float,
        kd: float,
        t_ff: float,
    ) -> None:
        p_u = _float_to_uint(p_des, -self._p_max, self._p_max, 16)
        v_u = _float_to_uint(v_des, -_MA_V_MAX, _MA_V_MAX, 12)
        kp_u = _float_to_uint(kp, 0.0, _MA_KP_MAX, 12)
        kd_u = _float_to_uint(kd, 0.0, self._kd_max, 12)
        t_u = _float_to_uint(t_ff, -self._t_max, self._t_max, 12)

        data = bytes(
            [
                (p_u >> 8) & 0xFF,
                p_u & 0xFF,
                (v_u >> 4) & 0xFF,
                ((v_u & 0xF) << 4) | ((kp_u >> 8) & 0xF),
                kp_u & 0xFF,
                (kd_u >> 4) & 0xFF,
                ((kd_u & 0xF) << 4) | ((t_u >> 8) & 0xF),
                t_u & 0xFF,
            ]
        )

        await self._bus._send(_MA_MC_REQ + self._motor_id, data)
