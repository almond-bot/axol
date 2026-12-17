"""Hardware control classes for the Almond Axol dual-arm robot.

Provides :class:`AxolArm` (single-arm CAN bus controller) and
:class:`AxolHardware` (dual-arm context manager that opens both buses and
constructs all 16 motor drivers).

``AxolHardware`` is internal to the package: it sends CAN from Python on the
caller's schedule, which is what calibration and diagnostics tooling needs
on a quiet bus. The public robot object is :class:`almond_axol.robot.Axol`
(``almond_axol.rt.robot``): it presents this same surface, owns an
``AxolHardware`` underneath, and hands the buses to the Rust realtime core
(``axol-rt``) while enabled.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any

import can
import numpy as np

from ..constants import (
    ARM_JOINTS,
    GRIPPER_TYPES,
    RT_TARGET_FIELDS,
    AxolModel,
    is_parcel_gripper,
)
from ..motor import (
    CanBus,
    ControlMode,
    Joint,
    Motor,
    MotorError,
    MotorGains,
    MotorStatus,
)
from ..motor.damiao import DamiaoMotor
from ..motor.myactuator import MyActuatorMotor
from ..settings import SHARED
from ..utils.paths import almond_path
from ..utils.state_files import secure_atomic_write_json, secure_read_text
from .base import RobotBase, mark_hardware_cleanup_uncertain
from .config import AxolConfig, gripper_close_direction
from .control import (
    DAMP_BP_Q,
    DAMP_BP_W0,
    VEL_CUTOFF_FREQ,
    BandPass,
    Differentiator,
    TorqueDither,
    compute_friction,
    stiction_amplitude,
    stiction_compensation,
    stribeck_amplitude,
    stribeck_excess,
)
from .gravity import GravityCompensator, PayloadSide, payload_sides
from .joint_tracker import JointTrackerShaper

_logger = logging.getLogger(__name__)

# Per-joint position limits (rad).  shoulder_1, shoulder_2, and elbow are mirrored across arms.
SHOULDER_1_LEFT_LIMITS = (math.radians(-90), math.radians(180))
SHOULDER_1_RIGHT_LIMITS = (math.radians(-180), math.radians(90))
SHOULDER_2_LEFT_LIMITS = (math.radians(-180), math.radians(20))
SHOULDER_2_RIGHT_LIMITS = (math.radians(-20), math.radians(180))
ELBOW_LEFT_LIMITS = (math.radians(0), math.radians(150))
ELBOW_RIGHT_LIMITS = (math.radians(-150), math.radians(0))
# How far past straight the elbow bends on every Axol version except the
# legacy one (AxolModel.CLASSIC, whose elbow stops at straight): the e1 limit
# in their URDFs, which the IK solves against. ``ELBOW_*_LIMITS`` above are
# the legacy range, and stay the reference for zeroing: the elbow is zeroed at
# its fully bent stop on every version (see closer_end_stop).
ELBOW_HYPEREXTENSION = 0.4189

LIMITS: dict[Joint, tuple[float, float]] = {
    Joint.SHOULDER_3: (math.radians(-135), math.radians(135)),
    Joint.WRIST_1: (math.radians(-135), math.radians(135)),
    Joint.WRIST_2: (math.radians(-90), math.radians(90)),
    Joint.WRIST_3: (math.radians(-90), math.radians(90)),
    # Gripper absent: both end stops vary per unit, found at runtime by _calibrate_gripper().
}

# Nominal open-to-close travel of the gripper (rad). For the arms it is only a
# placeholder: the real stroke is measured between the two hard stops by
# ``AxolArm._calibrate_gripper()`` at enable time, and it seeds the
# pre-calibration gripper range and bounds the calibration sweep. The Mantis
# (:mod:`almond_axol.robot.mantis`) carries the same gripper and measures its
# stroke the same way.
GRIPPER_TRAVEL = math.radians(290)
# Nominal stroke of each gripper design (rad): the parallel gripper, and the
# parcel gripper, whose two versions (``PARCEL_GRIPPERS``) share one. The two
# are far enough apart that a measured stroke tells them apart: calibration
# refuses a stroke that matches the other design's, which is what a wrong
# setting measures. A stroke cannot tell the parcel versions apart.
_GRIPPER_NOMINAL_STROKE = {
    "parallel": GRIPPER_TRAVEL,
    "parcel": math.radians(185),
}


def _gripper_design(gripper: str) -> str:
    """The ``_GRIPPER_NOMINAL_STROKE`` key for an ``AxolConfig.gripper``."""
    return "parcel" if is_parcel_gripper(gripper) else "parallel"


def _gripper_nominal_stroke(gripper: str) -> float:
    """Nominal stroke (rad) of an ``AxolConfig.gripper``."""
    return _GRIPPER_NOMINAL_STROKE[_gripper_design(gripper)]


# How close (rad) a measured stroke must be to a type's nominal one to count
# as that type's. Units vary by a few degrees; a stroke matching neither type
# (a sweep cut short by an object in the jaws or a sticky stop) is accepted
# with a warning rather than taken as the other gripper.
_GRIPPER_STROKE_TOLERANCE = math.radians(25)

# Gripper end-stop calibration parameters.
_GRIPPER_TORQUE_THRESHOLD = 0.5  # Nm — pushing this hard into a stop ends a sweep
_GRIPPER_CALIB_STEP = 0.005  # rad per step
_GRIPPER_CALIB_SETTLE = 0.001  # s per step
# Two-stop sweep (AxolArm._seek_gripper_stop): longest sweep tolerated before
# concluding there is no stop in that direction, as a multiple of the
# configured gripper type's nominal stroke.
_GRIPPER_CALIB_MAX_SWEEP_STROKES = 2.5
# A stop is only recognised from torque pushing *along* the sweep. Torque
# this far against the sweep with the shaft lagging the target by at least
# half what it takes to make it at the calibration stiffness (abort / kp),
# two reads running, means the reported torque sign disagrees with the
# commanded motion — abort rather than wind the impedance target further
# into the mechanism. Against
# torque with the shaft *ahead* of the target is the hold braking a jaw that
# sprang off the stop it was pressed on, and the sweep goes on.
_GRIPPER_CALIB_TORQUE_ABORT = 2.0  # Nm
# The threshold alone is not a stop: breaking a jaw free from where it rests
# (pressed on a stop) or a stiff patch of its travel spikes the torque past
# it while the shaft still follows. A stop is the threshold held while the
# shaft advances less than this fraction of a step, this many reads running.
_GRIPPER_STALL_FRACTION = 0.5
_GRIPPER_STALL_READS = 2
# A jaw resting on a stop can need more than the threshold to break free of
# it, and then both sweeps "find" a stop where it started. A pair of stops
# closer than _GRIPPER_MIN_TRAVEL is retried at each of these thresholds in
# turn (Nm, all under _GRIPPER_CALIB_TORQUE_ABORT) before calibration fails.
_GRIPPER_BREAKAWAY_THRESHOLDS = (_GRIPPER_TORQUE_THRESHOLD, 1.0, 1.5)
# Two stops closer together than this are not a gripper stroke (jammed jaw,
# or a sweep that stalled on an obstruction).
_GRIPPER_MIN_TRAVEL = math.radians(30)
# Impedance gains used only during gripper end-stop calibration.
_GRIPPER_CALIB_KP = 50.0
_GRIPPER_CALIB_KD = 1.0

# The gripper end stops vary per unit and are measured at runtime by
# ``_calibrate_gripper()``. They are persisted here so a reconnecting
# ``enable()`` can restore them without re-running the sweep (which physically
# closes then opens the jaw, dropping anything a holding gripper grips).
_GRIPPER_CALIB_PATH = almond_path("gripper_calibration.json")

# Tolerance (rad) around the calibrated travel range when validating a
# persisted calibration against the gripper's current position on restore.
# A shaft position outside the range means the calibration no longer matches
# the encoder (motor re-zeroed or power-cycled) and must not be trusted.
_GRIPPER_CALIB_MARGIN = 0.35


async def _await_all_hardware_actions(*actions: Awaitable[object]) -> None:
    """Wait for every issued hardware action before surfacing a failure.

    ``asyncio.gather`` normally raises as soon as one child fails while its
    siblings keep running.  That is unsafe during bus/motor bring-up: cleanup
    can otherwise close a transport underneath a still-running enable or mode
    change.  Collect every result first, then raise the first failure.
    """
    results = await asyncio.gather(*actions, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def _arm_is_unpowered(arm: "AxolArm", bus: CanBus) -> bool:
    """True when *arm*'s bus is stalled and no motor on it answers a status read.

    Distinguishes the ways a torque-off can fail to confirm: motor power was
    removed (the e-stop, so every read times out and the torque is gone
    already), or a powered motor is refusing to disable (which no read can
    excuse, and which must keep the caller's cleanup uncertain).

    Both signals are required. Failed reads alone are not proof: a lost CAN
    interface (the hub dropping off USB) or a proxy that died for any other
    reason makes every read fail in exactly the same way while the motors stay
    powered and holding torque. Only the bus can tell the two apart — it
    declares a stall when nothing on the wire ACKs its frames, which needs
    every node to be dark.
    """
    if not bus.stalled:
        return False
    results = await asyncio.gather(
        *(motor.get_error_code() for motor in arm.motors.values()),
        return_exceptions=True,
    )
    # A powered motor answers this read with its status. One that never
    # replies raises MotorError; once the stalled proxy has exited, the bus
    # itself refuses the send (CanOperationError). Either way nothing on the
    # arm answered, so an all-failure sweep is a dead bus.
    return bool(results) and all(
        isinstance(result, (MotorError, can.CanOperationError)) for result in results
    )


def _wanted_firmware(jc: object) -> dict[str, float]:
    """The firmware parameters a bring-up should put on this joint's motor.

    ``planner_accel`` only when the joint actually runs on the 0xA4 loop
    (``wire_mode`` ``a4``): the 0xA4 stream needs it at 0 or 60000, but on an
    impedance joint the planner shapes nothing the core sends — and every
    single-target position move the tuners make (``tune.friction`` /
    ``tune.breakaway`` homing, one 0xA4 target at 14 deg/s) relies on it. The
    jelly robot's right arm, pinned to 0 by every impedance replay, went wild
    in ``tune.breakaway``'s homing (2026-09-24): its X8 shoulders (firmware
    2026042403) refuse a deceleration of 0 and sat at 0 / 10 dps/s.
    """
    firmware = getattr(jc, "firmware", None)
    wanted = firmware.as_dict() if firmware is not None else {}
    if str(getattr(jc, "wire_mode", "mit")).lower() != "a4":
        wanted.pop("planner_accel", None)
    return wanted


async def _stock_current_gains(
    driver: object, side: str, joint: Joint
) -> dict[str, float]:
    """The current-loop gains ``joint``'s MyActuator firmware ships with.

    Empty for another vendor, for a model or firmware with no known set
    (``MyActuatorMotor.stock_current_gains``), and when the motor does not
    answer the model or version read, which is logged: the joint then keeps
    the current-loop gains it holds.
    """
    if not isinstance(driver, MyActuatorMotor):
        return {}
    try:
        return await driver.stock_current_gains() or {}
    except MotorError as exc:
        _logger.warning(
            "%s.%s: could not read the motor's model and firmware (%s). Its "
            "current-loop gains were not checked.",
            side,
            joint.value,
            exc,
        )
        return {}


async def apply_firmware_gains(arm: "AxolArm", joints: Iterable[Joint]) -> None:
    """Write the configured firmware loop gains of ``joints`` to their motors' ROM.

    For each joint whose :class:`~almond_axol.robot.config.JointConfig`
    carries set :class:`~almond_axol.robot.config.FirmwareGains`, the
    MyActuator driver compares them with the motor's stored gains and writes
    the ones that differ (see ``MyActuatorMotor.ensure_rom_gains``). Meant for
    the *cold* joints of a bring-up, called while they are still disabled and
    the bus is quiet: a MyActuator commits a ROM write only when disabled,
    and joints found holding from a previous session are never touched.

    Every MyActuator joint also gets the current-loop gains its firmware
    ships with (``MyActuatorMotor.stock_current_gains``), whatever its
    ``wire_mode``: the current loop runs under the impedance frame too, and a
    motor holding another firmware's set jittered with a payload gripped.
    A model or firmware with no known set is left as it is.

    A motor that took a write is **reset** afterwards (0x76, ~2 s): on the
    X6-P20's 2025070202 firmware a ROM gain write does not reach the running
    loop until the motor reboots — the right elbow provisioned here and then
    streamed to on the firmware loop held its pose for a whole replay
    (2026-09-21). The reset costs nothing on a provisioned motor (no write,
    no reset) and only happens while the joint is already disabled. Callers
    that derive anything from the motor's post-reset state (multi-turn
    offsets) must do so after this returns.

    A joint that will not take the write (pre-V4.2 firmware, no answer, or a
    read-back mismatch) keeps its stored gains and is logged as a warning —
    it tracks with whatever the motor holds, which is safe, just not the
    tuned set — so one joint's firmware cannot fail the whole enable.
    """
    arm_config = getattr(arm, "_arm_config", None)
    if arm_config is None:
        # A bench or test arm built without a config carries no firmware
        # gains to apply; there is nothing to compare the motors against.
        return
    side = "left" if getattr(arm, "_is_left", True) else "right"
    for joint in joints:
        jc = getattr(arm_config, joint.value, None)
        driver = getattr(arm.motors.get(joint), "_driver", None)
        wanted = {
            **await _stock_current_gains(driver, side, joint),
            **_wanted_firmware(jc),
        }
        if not wanted:
            continue
        if not isinstance(driver, (MyActuatorMotor, DamiaoMotor)):
            _logger.warning(
                "%s.%s: firmware loop gains configured but the joint has no "
                "firmware position loop; ignored",
                side,
                joint.value,
            )
            continue
        try:
            changed = await driver.ensure_rom_gains(wanted)
        except MotorError as exc:
            _logger.warning(
                "%s.%s: could not apply firmware loop gains %s (%s); the motor "
                "keeps its stored gains",
                side,
                joint.value,
                wanted,
                exc,
            )
            continue
        if changed and isinstance(driver, MyActuatorMotor):
            _logger.info(
                "%s.%s: firmware loop gains written to ROM: %s — resetting the "
                "motor so the loop loads them",
                side,
                joint.value,
                ", ".join(f"{n} {b:g} -> {a:g}" for n, (b, a) in changed.items()),
            )
            await driver.reset()
        elif changed:
            # Damiao registers take effect on write; the store persisted them.
            _logger.info(
                "%s.%s: firmware loop gains written and stored: %s",
                side,
                joint.value,
                ", ".join(f"{n} {b:g} -> {a:g}" for n, (b, a) in changed.items()),
            )


async def _warn_held_current_gains(driver: object, side: str, joint: Joint) -> None:
    """Log a held joint whose current-loop gains are not its firmware's.

    A holding motor cannot take the ROM write, and this is no reason to
    refuse the run: the joint keeps the gains it has been holding with, and
    :func:`apply_firmware_gains` writes them once it starts from disabled.
    """
    stock = await _stock_current_gains(driver, side, joint)
    if not stock or not isinstance(driver, MyActuatorMotor):
        return
    try:
        differs = await driver.firmware_gain_mismatches(stock)
    except MotorError:
        return
    if differs:
        _logger.warning(
            "%s.%s is holding with current-loop gains that do not match its "
            "firmware: %s. They are corrected the next time the arm starts "
            "from disabled.",
            side,
            joint.value,
            ", ".join(
                f"{n} {have:g} (expected {want:g})"
                for n, (have, want) in differs.items()
            ),
        )


async def held_firmware_gain_mismatches(
    arm: "AxolArm", joints: Iterable[Joint]
) -> list[str]:
    """Why the *held* ``joints`` would not run the firmware gains configured.

    :func:`apply_firmware_gains` writes only cold joints: a MyActuator takes
    a ROM write only while disabled, and a joint found holding from a
    previous session is attached to, never reset. Such a joint keeps running
    whatever it holds — a cut run's test gains included — so a run that
    changed a gain would silently not test it (right shoulder_1 kept its
    previous speed_kp through a speed_kp sweep, 2026-09-22). This reads each
    held joint's running gains (reads work while holding) and returns one
    line per joint that differs; empty means every held joint matches. A
    joint whose gains cannot be read is skipped with a warning.

    Only the configured gains count here. A held MyActuator joint whose
    current-loop gains are not its firmware's is logged, not returned.
    """
    arm_config = getattr(arm, "_arm_config", None)
    if arm_config is None:
        return []
    side = "left" if getattr(arm, "_is_left", True) else "right"
    out: list[str] = []
    for joint in joints:
        wanted = _wanted_firmware(getattr(arm_config, joint.value, None))
        driver = getattr(arm.motors.get(joint), "_driver", None)
        await _warn_held_current_gains(driver, side, joint)
        if not wanted or not isinstance(driver, (MyActuatorMotor, DamiaoMotor)):
            continue
        try:
            differs = await driver.firmware_gain_mismatches(wanted)
        except MotorError as exc:
            _logger.warning(
                "%s.%s: held joint's firmware gains could not be read (%s); "
                "cannot confirm it runs the configured set",
                side,
                joint.value,
                exc,
            )
            continue
        if differs:
            out.append(
                f"{side}.{joint.value}: "
                + ", ".join(
                    f"{n} {have:g} (wanted {want:g})"
                    for n, (have, want) in differs.items()
                )
            )
    return out


async def _rollback_newly_enabled_motors(
    motors: list[tuple[str, Motor]], setup_error: BaseException
) -> list[tuple[str, Motor, BaseException]]:
    """Disable every motor in one failed startup transaction.

    Returns the motors that failed to confirm torque-off. The original startup
    error is retained and marked as uncertain so ownership-aware callers do
    not release or reacquire the hardware behind it.
    """
    cleanup_results = await asyncio.gather(
        *(motor.disable() for _, motor in motors),
        return_exceptions=True,
    )
    cleanup_failures = [
        (label, motor, result)
        for (label, motor), result in zip(motors, cleanup_results)
        if isinstance(result, BaseException)
    ]
    if not cleanup_failures:
        return []

    first_label, _, first_failure = cleanup_failures[0]
    setup_error.add_note(
        f"Newly enabled motor {first_label} did not confirm torque-off "
        "during startup rollback"
    )
    mark_hardware_cleanup_uncertain(setup_error, first_failure)
    for label, _, failure in cleanup_failures[1:]:
        setup_error.add_note(
            "Additional startup rollback failure for newly enabled motor "
            f"{label}: {type(failure).__name__}: {failure}"
        )
    return cleanup_failures


def _validated_motion_target(q: np.ndarray, *, label: str) -> np.ndarray:
    """Return one finite, exact-shape joint target before hardware is touched."""
    try:
        target = np.asarray(q, dtype=float)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} target must be numeric") from exc
    expected = len(Joint)
    if target.shape != (expected,):
        raise ValueError(f"{label} target must have shape ({expected},)")
    if not np.all(np.isfinite(target)):
        raise ValueError(f"{label} target contains a non-finite position")
    return target


def _save_gripper_calibration(is_left: bool, open_pos: float, close_pos: float) -> None:
    """Persist one gripper's calibrated end stops (raw motor rad).

    A write failure only costs the ability to reconnect to a holding gripper
    later, so it is logged rather than failing the enable that produced the
    calibration.
    """
    side = "left" if is_left else "right"
    data: dict = {}
    try:
        existing = json.loads(secure_read_text(_GRIPPER_CALIB_PATH))
        if isinstance(existing, dict):
            data = existing
    except (OSError, ValueError):
        # Missing or corrupt file — overwrite it with a fresh calibration
        # rather than losing the one we just measured.
        pass
    data[side] = {"open_pos": open_pos, "close_pos": close_pos, "saved_at": time.time()}
    try:
        secure_atomic_write_json(_GRIPPER_CALIB_PATH, data)
    except OSError as exc:
        _logger.warning(
            "Could not persist %s gripper calibration to %s: %s",
            side,
            _GRIPPER_CALIB_PATH,
            exc,
        )


def _load_gripper_calibration(is_left: bool) -> tuple[float, float]:
    """Return the persisted ``(open_pos, close_pos)`` (raw motor rad) for one gripper.

    Raises:
        MotorError: If no calibration has been persisted for this arm, or the
            file predates the two-stop calibration (open stop only).
    """
    side = "left" if is_left else "right"
    try:
        data = json.loads(secure_read_text(_GRIPPER_CALIB_PATH))
        entry = data[side]
        return float(entry["open_pos"]), float(entry["close_pos"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MotorError(
            f"No persisted two-stop gripper calibration for the {side} arm in "
            f"{_GRIPPER_CALIB_PATH} — a holding gripper cannot be reconnected "
            f"to without it; empty the gripper, then disable() and enable() "
            f"to calibrate"
        ) from exc


async def unload_gripper_target(motor: Motor) -> None:
    """Re-target the calibration impedance hold at the shaft's actual position.

    Called before a failed sweep raises, so the motor is not left leaning
    on whatever it stalled against with the wound-up target.
    """
    current = await motor.get_position()
    await motor.set_impedance(current, 0.0, _GRIPPER_CALIB_KP, _GRIPPER_CALIB_KD, 0.0)


async def seek_gripper_stop(
    motor: Motor,
    direction: int,
    threshold: float = _GRIPPER_TORQUE_THRESHOLD,
    *,
    side: str,
    nominal_stroke: float,
) -> float:
    """Step a gripper in ``direction`` (±1) until it stalls on a hard stop.

    Each step nudges the impedance target ``_GRIPPER_CALIB_STEP`` further
    and reads the motor torque; the stop is reached once the torque
    pushing *along* the sweep exceeds ``threshold`` (Nm) with
    the shaft no longer following the target (``_GRIPPER_STALL_READS``
    reads in a row advancing under ``_GRIPPER_STALL_FRACTION`` of a
    step) — a torque spike on a jaw still moving is not a stop. The
    signed test matters for the second sweep of a calibration, which
    starts pressed against the stop the first one found: that torque
    points the other way and must not end the sweep early — nor does
    the hold braking the jaw as it springs off that stop ahead of the
    target, which reads against the sweep too.

    Shared by :class:`AxolArm` and the Mantis
    (:mod:`almond_axol.robot.mantis`), whose grippers are the same Damiao
    unit. ``side`` only labels errors; ``nominal_stroke`` (rad) bounds the
    sweep at ``_GRIPPER_CALIB_MAX_SWEEP_STROKES`` times it.

    Returns:
        The measured shaft position at the stop (raw motor rad).

    Raises:
        MotorError: If torque builds up *against* the sweep while the
            shaft lags the target (the motor reports pushing opposite to
            its commanded motion — an inverted torque sign), or no stop
            is met within the sweep budget.
    """
    target = await motor.get_position()
    pressed_at: float | None = None
    stalled = 0
    against = 0
    max_sweep = _GRIPPER_CALIB_MAX_SWEEP_STROKES * nominal_stroke

    for _ in range(math.ceil(max_sweep / _GRIPPER_CALIB_STEP)):
        target += direction * _GRIPPER_CALIB_STEP
        await motor.set_impedance(
            target, 0.0, _GRIPPER_CALIB_KP, _GRIPPER_CALIB_KD, 0.0
        )
        await asyncio.sleep(_GRIPPER_CALIB_SETTLE)
        torque = await motor.get_torque()
        along = torque * direction
        if along >= threshold:
            against = 0
            position = await motor.get_position()
            if pressed_at is not None and (
                (position - pressed_at) * direction
                < _GRIPPER_STALL_FRACTION * _GRIPPER_CALIB_STEP
            ):
                stalled += 1
                if stalled >= _GRIPPER_STALL_READS:
                    return position
            else:
                stalled = 0
            pressed_at = position
            continue
        pressed_at = None
        stalled = 0
        if along > -_GRIPPER_CALIB_TORQUE_ABORT:
            against = 0
            continue
        lag = (target - await motor.get_position()) * direction
        if lag < 0.5 * _GRIPPER_CALIB_TORQUE_ABORT / _GRIPPER_CALIB_KP:
            against = 0
            continue
        against += 1
        if against >= _GRIPPER_STALL_READS:
            await unload_gripper_target(motor)
            raise MotorError(
                f"{side} gripper calibration: torque {torque:+.2f} Nm builds "
                f"up against the sweep (direction {direction:+d}) — the motor "
                f"reports pushing opposite to its commanded motion while the "
                f"shaft lags {math.degrees(lag):.1f}° behind it — its torque "
                f"sign looks inverted, or the jaw is held back"
            )

    await unload_gripper_target(motor)
    raise MotorError(
        f"{side} gripper calibration: no hard stop met within "
        f"{math.degrees(max_sweep):.0f}° sweeping in direction "
        f"{direction:+d} — is the gripper attached and the jaw free to move?"
    )


async def measure_gripper_stops(
    motor: Motor, close_direction: int, *, side: str, nominal_stroke: float
) -> tuple[float, float]:
    """Measure a gripper's open and closed hard stops; leave the jaw open.

    Sweeps the jaw closed first (toward ``close_direction``, ±1) until it
    stalls on the closed stop, then back the other way until it stalls on
    the open stop (:func:`seek_gripper_stop`), so the gripper finishes
    open. A pair closer than ``_GRIPPER_MIN_TRAVEL`` (a jaw stuck on the
    stop it rests on) is retried at each of ``_GRIPPER_BREAKAWAY_THRESHOLDS``.

    Must be called with the motor already enabled and in IMPEDANCE mode.

    Returns:
        ``(open_pos, close_pos)`` in raw motor rad.

    Raises:
        MotorError: If a stop is not found (see :func:`seek_gripper_stop`)
            or the two stops are closer together than ``_GRIPPER_MIN_TRAVEL``
            at every threshold.
    """
    for threshold in _GRIPPER_BREAKAWAY_THRESHOLDS:
        close_pos = await seek_gripper_stop(
            motor, close_direction, threshold, side=side, nominal_stroke=nominal_stroke
        )
        open_pos = await seek_gripper_stop(
            motor, -close_direction, threshold, side=side, nominal_stroke=nominal_stroke
        )
        travel = abs(open_pos - close_pos)
        if travel >= _GRIPPER_MIN_TRAVEL:
            break
        _logger.warning(
            "%s gripper calibration: stops only %.1f° apart at %.1f Nm — "
            "the jaw may be stuck on the stop it rests on",
            side,
            math.degrees(travel),
            threshold,
        )
    else:
        raise MotorError(
            f"{side} gripper calibration: stops only {math.degrees(travel):.1f}° "
            f"apart (closed {close_pos:.3f} rad, open {open_pos:.3f} rad) up to "
            f"{_GRIPPER_BREAKAWAY_THRESHOLDS[-1]:.1f} Nm — the jaw is jammed or "
            f"met an obstruction"
        )
    _logger.info(
        "%s gripper calibrated: closed %.3f rad, open %.3f rad (stroke %.1f°)",
        side,
        close_pos,
        open_pos,
        math.degrees(travel),
    )
    return open_pos, close_pos


def arm_limits(
    joint: Joint, is_left: bool, model: AxolModel | str | None = None
) -> tuple[float, float]:
    """Return (min, max) position limits for a joint on the given arm.

    Arm joints are in radians.  The gripper returns the normalised API range
    (0.0, 1.0) since gripper positions are always exposed as [0 = closed,
    1 = open] — the raw motor limits vary per unit and are calibrated at
    runtime by AxolArm._calibrate_gripper().

    ``model`` is the Axol version. Only the elbow depends on it: on every
    version but the legacy one it bends :data:`ELBOW_HYPEREXTENSION` past
    straight, matching that version's URDF. ``None`` (the default) and
    ``AxolModel.CLASSIC`` give the legacy range, which stops at straight.
    """
    if joint == Joint.SHOULDER_1:
        return SHOULDER_1_LEFT_LIMITS if is_left else SHOULDER_1_RIGHT_LIMITS
    if joint == Joint.SHOULDER_2:
        return SHOULDER_2_LEFT_LIMITS if is_left else SHOULDER_2_RIGHT_LIMITS
    if joint == Joint.ELBOW:
        lo, hi = ELBOW_LEFT_LIMITS if is_left else ELBOW_RIGHT_LIMITS
        if model is not None and AxolModel(model) is not AxolModel.CLASSIC:
            if is_left:
                lo -= ELBOW_HYPEREXTENSION
            else:
                hi += ELBOW_HYPEREXTENSION
        return lo, hi
    if joint == Joint.GRIPPER:
        return (0.0, 1.0)
    return LIMITS.get(joint, (-math.inf, math.inf))


# Joints whose joint frame is kinematically mirrored across arms but whose
# limits are symmetric (equidistant from 0).  For these the calibration end
# stop on the right arm is the upper bound rather than the lower (the
# physical end stop closer to rest is at +X on the right arm and -X on the
# left).  Joints with already-asymmetric per-arm limits (s1, s2, elbow) are
# disambiguated by their range and don't need to be listed here.
_MIRRORED_SYMMETRIC_JOINTS: frozenset[Joint] = frozenset({Joint.WRIST_2, Joint.WRIST_3})

# Joints that may be zeroed at EITHER of their two end stops.  The wrist_2 /
# wrist_3 stops are the only ones that are not laser-aligned, so per unit one
# stop can be better placed than the other; the guided zeroing flow therefore
# accepts whichever stop the operator brings the joint to.  Which stop a
# given robot was zeroed at is detected at runtime from the encoder reading
# itself (see end_stop_offset_from_position) — no per-robot file is needed,
# and robots zeroed by the old forced-side flow resolve to the offsets they
# have always had.
EITHER_STOP_JOINTS: frozenset[Joint] = frozenset({Joint.WRIST_2, Joint.WRIST_3})

# A motor-frame reading within this band of 0 means the joint is parked at
# (or pressed against) its calibration end stop — the one position where the
# two zeroing conventions cannot be told apart.  The reading at the
# calibration stop is ~0 by construction regardless of the stop's placement
# error, so only backlash/compliance widens the band; 3° is generous.
_STOP_SIDE_AMBIGUOUS_RAD = math.radians(3.0)

# Slack past the nominal end-to-end travel when sanity-checking a reading in
# end_stop_offset_from_position, covering stop placement error on both ends.
_STOP_SIDE_RANGE_SLACK_RAD = math.radians(15.0)


def end_stop_offset_from_position(joint: Joint, motor_pos: float) -> float:
    """Infer an either-stop joint's motor→joint offset from one encoder reading.

    Joints in :data:`EITHER_STOP_JOINTS` have symmetric limits ``(-L, +L)``
    and are zeroed at one of the two physical end stops.  The zero location
    fixes the sign of every reachable motor-frame reading, so a single read
    reveals which stop was used:

    - zeroed at the upper stop (``+L``): readings span ``[-2L, 0]`` → offset ``+L``
    - zeroed at the lower stop (``-L``): readings span ``[0, +2L]`` → offset ``-L``

    Args:
        joint:     Joint to resolve; must be in :data:`EITHER_STOP_JOINTS`.
        motor_pos: Current motor-frame position (rad).

    Returns:
        The offset such that ``joint_angle = motor_angle + offset``.

    Raises:
        MotorError: If the reading is too close to 0 (parked at the
            calibration stop — ambiguous), too close to the far stop (a
            single-turn boot reading past ±180° wraps by 360° and mimics the
            other side — also ambiguous), or outside the joint's physical
            travel (the encoder zero is not at either stop; re-zero).
    """
    if joint not in EITHER_STOP_JOINTS:
        raise ValueError(f"{joint} is not zeroed at a variable end stop")
    lo, hi = LIMITS[joint]
    travel = hi - lo
    if abs(motor_pos) < _STOP_SIDE_AMBIGUOUS_RAD:
        raise MotorError(
            f"Cannot tell which end stop {joint.name} was zeroed at: the "
            f"joint is at/near an end stop (motor frame "
            f"{math.degrees(motor_pos):+.1f}°). Move it away from the end "
            f"stops and retry."
        )
    if abs(motor_pos) > travel + _STOP_SIDE_RANGE_SLACK_RAD:
        raise MotorError(
            f"{joint.name} reads {math.degrees(motor_pos):+.1f}° in the motor "
            f"frame — outside its physical travel, so its encoder zero is not "
            f"at an end stop. Re-run `axol motor.set-zero-pos --guided`."
        )
    # These joints span exactly 180° of travel, and after a power cycle the
    # single-turn encoder re-reads position within ±180° of zero — so a
    # joint pressed slightly PAST the far stop wraps by 360° and reads like a
    # small excursion past the OPPOSITE stop, flipping the detected side.
    # Readings within the stop-placement slack of the far stop are therefore
    # genuinely ambiguous and must not be trusted.
    if abs(motor_pos) > travel - _STOP_SIDE_RANGE_SLACK_RAD:
        raise MotorError(
            f"Cannot tell which end stop {joint.name} was zeroed at: the "
            f"joint is at/near the far end stop (motor frame "
            f"{math.degrees(motor_pos):+.1f}°), where a reading can also be "
            f"a 360° single-turn wrap from just past the opposite stop. Move "
            f"it away from the end stops and retry."
        )
    return hi if motor_pos < 0 else lo


def fixed_stop_wrap_correction(joint: Joint, is_left: bool, motor_pos: float) -> float:
    """Return the ±2π unwrap a fixed-stop joint's reading needs (0.0 if none).

    Joints outside :data:`EITHER_STOP_JOINTS` are always zeroed at
    :func:`closer_end_stop`, so the encoder zero coincides with that stop and
    every reachable motor-frame position lies between the two stops:
    ``lo - offset`` to ``hi - offset`` (one of which is 0).

    Both motor families track multi-turn position only in RAM; the persistent
    zero lives in a single-turn absolute encoder on the output shaft.  After a
    power cycle — or a MyActuator 0x76 reset, issued by ``set_control_mode``
    and ``set_zero_position`` — the position is re-read within ±180° of the
    stored zero, so a joint parked more than 180° from its calibration stop
    comes back reading exactly 360° off.  Every fixed-stop joint's travel plus
    slack is under 360° (the widest is 270° + 2·15°), so at most one of
    ``{reading, reading ± 360°}`` lands in the expected band: that candidate
    is the true position, and the returned correction folds into the joint's
    motor→joint offset (``joint = motor + offset + correction``; commands
    apply the inverse) so the wrapped motor frame is handled transparently.

    The check is necessarily one-sided: an unset zero that happens to land
    inside the band (directly or after unwrapping) cannot be told apart from
    a valid calibration by a position read alone.

    Args:
        joint:     Joint to check; must not be in :data:`EITHER_STOP_JOINTS`
                   (nor the gripper, which has no zero to set).
        is_left:   Which arm the joint is on (limits are mirrored).
        motor_pos: Current motor-frame position (rad).

    Returns:
        The wrap correction in radians: ``0.0``, ``+2π``, or ``-2π``.

    Raises:
        MotorError: If neither the reading nor a ±360° unwrap of it falls
            inside the joint's physical travel measured from its calibration
            end stop — the zero was never set, or is stale.
    """
    if joint in EITHER_STOP_JOINTS or joint == Joint.GRIPPER:
        raise ValueError(f"{joint} is not zeroed at a fixed end stop")
    offset, _ = closer_end_stop(joint, is_left)
    # The widest travel any Axol version has: an elbow that can bend past
    # straight may power on there.
    lo, hi = arm_limits(joint, is_left, AxolModel.MOBILE)
    band_lo = lo - offset - _STOP_SIDE_RANGE_SLACK_RAD
    band_hi = hi - offset + _STOP_SIDE_RANGE_SLACK_RAD
    for correction in (0.0, math.tau, -math.tau):
        if band_lo <= motor_pos + correction <= band_hi:
            return correction
    raise MotorError(
        f"{joint.name} reads {math.degrees(motor_pos):+.1f}° in the motor "
        f"frame — neither it nor a ±360° single-turn wrap of it falls in "
        f"the [{math.degrees(lo - offset):+.1f}°, "
        f"{math.degrees(hi - offset):+.1f}°] band expected when its "
        f"encoder zero is at the calibration end stop, so the zero has "
        f"not been set (or is stale). "
        f"Re-run `axol motor.set-zero-pos --guided`."
    )


def _robot_model(config: AxolConfig) -> AxolModel:
    """The Axol version whose joint limits the arms run under.

    ``config.robot_model`` when set. Otherwise inferred the way the IK picks
    its URDF (:func:`almond_axol.settings.resolve_robot_model`), falling back
    to the legacy version, whose limits are the narrowest, if the settings
    can't be read.
    """
    if config.robot_model is not None:
        return AxolModel(config.robot_model)
    from ..settings import resolve_robot_model

    try:
        return resolve_robot_model()
    except Exception as exc:  # noqa: BLE001 - fall back to the safe range
        _logger.warning(
            "Could not tell which Axol version this is (%s); using the legacy "
            "joint limits",
            exc,
        )
        return AxolModel.CLASSIC


def closer_end_stop(joint: Joint, is_left: bool) -> tuple[float, int]:
    """Return ``(target_rad, expected_motion_sign)`` for the joint's calibration end stop.

    Picks the limit with the smallest absolute value, except when that limit
    is exactly 0 (it coincides with the rest position, so direction detection
    is unreliable) — in that case the *other* limit is used instead.  When
    both limits are equidistant the lower bound wins, except for joints in
    :data:`_MIRRORED_SYMMETRIC_JOINTS` on the right arm, which default to
    the upper bound to follow the kinematic mirror.

    ``expected_motion_sign`` is the sign of motion when the user starts inside
    the joint range and moves toward the chosen end stop:

    - target == lower bound  → range extends positively → motion is negative
    - target == upper bound  → range extends negatively → motion is positive

    Used by the guided ``set-zero-pos`` flow and by :class:`AxolArm` to derive
    the per-joint offset between motor frame (zero at end stop) and joint
    frame (zero at rest).  For joints in :data:`EITHER_STOP_JOINTS` this is
    only the historical/default side: those may be zeroed at either stop, and
    the side actually used is detected at runtime from the encoder reading
    (:func:`end_stop_offset_from_position`).  Not defined for
    ``Joint.GRIPPER``.
    """
    if joint == Joint.GRIPPER:
        raise ValueError("closer_end_stop is undefined for the gripper")
    # The legacy limits on purpose: the zero reference is the same on every
    # Axol version. With the elbow's past-straight travel the rule below
    # would pick that end instead of the fully bent stop the elbow is zeroed
    # at, and every elbow would read 174° off.
    lo, hi = arm_limits(joint, is_left)
    if lo == 0.0:
        return hi, +1
    if hi == 0.0:
        return lo, -1
    if abs(hi) < abs(lo):
        return hi, +1
    if abs(lo) < abs(hi):
        return lo, -1
    # Equidistant: default to lo, except mirrored joints on the right arm.
    if not is_left and joint in _MIRRORED_SYMMETRIC_JOINTS:
        return hi, +1
    return lo, -1


class AxolArm:
    """Controls one 7-DOF + gripper arm over a single CAN bus.

    Not instantiated directly — access via ``axol.left`` or ``axol.right``.

    On the gripperless SKU (``AxolConfig.has_gripper = False``) no gripper
    motor is constructed: gripper commands (the last element of every
    ``(8,)`` array) are ignored and gripper reads report ``0.0``.

    ``joints`` restricts the arm to a subset of its motors for a bench setup
    that has only some of them on the bus (a wrist assembly under a ROM
    test, say). Absent joints are treated like the absent gripper: never
    constructed or brought up, their commands ignored, their reads ``0.0``
    (the rest pose). Every public array keeps its ``(8,)`` Joint-enum shape.
    """

    def __init__(
        self,
        bus: CanBus,
        config: AxolConfig,
        gravity_comp: GravityCompensator,
        is_left: bool = True,
        joints: Iterable[Joint] | None = None,
    ) -> None:
        """Construct an AxolArm.

        Args:
            bus:          Shared CAN bus for this arm (one per physical interface).
            config:       Full dual-arm gains config; the correct side is selected via ``is_left``.
            gravity_comp: Shared MuJoCo-based gravity compensator (one per AxolHardware).
            is_left:      ``True`` for the left arm, ``False`` for the right.
            joints:       The joints whose motors are on the bus; ``None``
                          (the default) is the full arm. The gripper is only
                          ever constructed when ``config.has_gripper`` is set.
        """
        self._config = config
        self._arm_config = config.left if is_left else config.right
        self._gravity_comp = gravity_comp
        self._is_left = is_left
        present = set(Joint) if joints is None else set(joints)
        if not present:
            raise ValueError("an arm needs at least one joint")
        if not config.has_gripper:
            present.discard(Joint.GRIPPER)
        self._has_gripper = Joint.GRIPPER in present
        # Gripperless SKU / partial bench arm: an absent motor is simply never
        # constructed, so every loop over ``self.motors`` skips it
        # automatically.
        self.motors: dict[Joint, Motor] = {
            joint: Motor(bus, joint) for joint in Joint if joint in present
        }
        # The impedance-command encodings clamp kd to the firmware range
        # silently, and there is no host-side fallback for the excess — an
        # oversized kd is a config/calibration error, so shout once here
        # rather than ship less damping than the tuner thinks they have.
        for joint, motor in self.motors.items():
            if joint == Joint.GRIPPER:
                continue
            jc = getattr(self._arm_config, joint.value)
            if jc.kd > motor.kd_max:
                _logger.warning(
                    "%s %s: configured kd=%.2f exceeds the firmware max %.1f "
                    "and will be clamped — lower kd, or add damping via "
                    "kd_host where it is phase-safe",
                    "left" if is_left else "right",
                    joint.value,
                    jc.kd,
                    motor.kd_max,
                )
        # q_des → v_des → a_des (commanded), and q_meas → v_meas. v_des feeds
        # the impedance-control velocity FF and the friction model; a_des
        # feeds inertia FF (``j_eff``); v_meas feeds host-side damping
        # (``kd_host``, needed on the shoulders where firmware kd can't damp
        # the low-frequency resonance) — all in :class:`JointConfig`.
        #
        # v_meas differentiates the positions cached from impedance feedback
        # frames against the frames' own CAN receive timestamps (see
        # ``Differentiator.differentiate``): wall-clock differentiation turns
        # scheduling jitter into velocity noise proportional to joint speed,
        # which kd_host amplifies into torque chatter (measured ±1.3 Nm at
        # 1 rad/s with kd_host=40). The motor-*reported* velocity is not
        # used: MyActuator's firmware estimate lags too much to damp the
        # shoulders' ~2.3 Hz resonance — feeding it to kd_host measured
        # violently unstable (the same lag is why firmware kd underdelivers).
        #
        # Motor-facing paths (v_des impedance target, friction FF, a_des →
        # j_eff FF) keep the slow pole. The host damping term instead gets
        # its own chain — fast differentiators on both commanded and measured
        # positions feeding a band-pass centred on each joint's own
        # structural mode (``kd_host_hz``: ~3 Hz shoulders, 9.5 Hz elbow) —
        # so kd_host arrives in phase at the mode it must damp without
        # passing the delayed, anti-phase gain that excites 25-35 Hz
        # structural modes (see the BandPass docstring in .control for the
        # measured trade).
        n_j = len(list(Joint))
        self._vel_diff = Differentiator(n=n_j)
        self._accel_diff = Differentiator(n=n_j)
        self._vel_fast_diff = Differentiator(n=n_j, cutoff=VEL_CUTOFF_FREQ)
        self._meas_vel_diff = Differentiator(n=n_j, cutoff=VEL_CUTOFF_FREQ)
        # Host-damping band-pass centres: joints with an explicit kd_host_hz
        # (structural modes — the elbow) keep it fixed; joints with None get
        # pose-tracked centres each cycle (see motion_control: the shoulders'
        # impedance mode ωn = √(kp/J(q)) moves 2.2 → 5.4 Hz between rest and
        # raised-to-the-side, and a fixed rest centre delivered only ~14% of
        # the damping in the 4.3-8.6 Hz teleop burst band). Config carries
        # Hz (the operator-facing unit); the control math wants rad/s, so
        # convert exactly once here.
        self._damp_w0 = [
            2 * math.pi * getattr(self._arm_config, j.value).kd_host_hz
            if j != Joint.GRIPPER
            and getattr(self._arm_config, j.value).kd_host_hz is not None
            else DAMP_BP_W0
            for j in Joint
        ]
        self._damp_w0_tracked = [
            j != Joint.GRIPPER and getattr(self._arm_config, j.value).kd_host_hz is None
            for j in Joint
        ]
        # Per-joint band-pass Q: the 0.8 default suits pose-tracked centres
        # (an estimate deserves a wide net); a joint pinned on a measured
        # ring can run narrower (higher q) so the damping stops reaching
        # into the <1.5 Hz intentional-motion band and dragging the final
        # approach.
        self._damp_q = [
            getattr(self._arm_config, j.value).kd_host_q
            if j != Joint.GRIPPER
            and getattr(self._arm_config, j.value).kd_host_q is not None
            else DAMP_BP_Q
            for j in Joint
        ]
        self._damp_bp = BandPass(n=n_j, w0=self._damp_w0, q=self._damp_q)
        self._dither = TorqueDither(len(ARM_JOINTS))
        self._last_q_commanded: np.ndarray | None = None
        self._gc_hold_q: np.ndarray | None = None
        self._gc_hold_free: frozenset[Joint] | None = None

        # Reference reflected inertia normalizing the per-cycle kd_host
        # schedule in motion_control(): per joint, the *maximum* over a
        # coarse grid of arm shapes (shoulder/elbow combinations). Host
        # damping is fully applied only near a joint's max-inertia pose,
        # where its mode is slowest and the ~100 Hz host loop is safest,
        # and tapers as J(q) drops and the mode speeds up. For every joint
        # except shoulder_3 the max is at (or equal to) the rest pose, so
        # this matches the previous rest-pose anchor exactly; shoulder_3 is
        # inverted — at rest the forearm lies along its axis (J ≈ 3% of
        # max, fast mode, host damping unstable) and the arm extended with
        # the elbow bent is its max — so its schedule must anchor there.
        j_link_rest = gravity_comp.gravity_and_inertia_arm(
            np.zeros(len(ARM_JOINTS), dtype=np.float32), is_left=is_left
        )[1].astype(np.float64)
        self._inertia_ref = j_link_rest.copy()
        for s1 in (0.0, 1.57, -1.57):
            for s2 in (0.0, -1.57):
                for s3 in (0.0, 1.57, -1.57):
                    for el in (0.0, 1.2, -1.2):
                        q = np.array([s1, s2, s3, el, 0.0, 0.0, 0.0], dtype=np.float32)
                        ine = gravity_comp.gravity_and_inertia_arm(q, is_left=is_left)[
                            1
                        ].astype(np.float64)
                        np.maximum(self._inertia_ref, ine, out=self._inertia_ref)

        # Inertia-FF pose schedule. The tuned ``j_eff`` (fit at the rest
        # pose) is the sum of two physically different terms: the reflected
        # rotor inertia (motor rotor × gear², pose-independent — dominant on
        # shoulder_3 and the elbow, whose tuned values exceed their link
        # inertia severalfold) and the link-chain inertia J_link(q), which
        # varies strongly with arm shape (shoulder_1: 1.06 kg·m² at rest →
        # 0.81 elbow bent → ~0.02 raised to the side). Feeding a constant
        # j_eff over-torques every acceleration transient away from the rest
        # pose — measured as whole-arm jitter when shoulder_1 launches or
        # stops with the arm reaching in front — so motion_control() scales
        # the FF by (J_rotor + J_link(q)) / (J_rotor + J_link(0)): exactly
        # the tuned value at the rest pose, tracking the true inertia
        # elsewhere. The rotor term is anchored to the construction-time
        # (calibrated, pre-blend) j_eff; runtime stiffness blending still
        # applies multiplicatively through ``gains.j_eff``.
        j_eff_cfg = np.array(
            [getattr(self._arm_config, j.value).j_eff for j in ARM_JOINTS],
            dtype=np.float64,
        )
        self._j_rotor = np.maximum(j_eff_cfg - j_link_rest, 0.0)
        denom = self._j_rotor + j_link_rest
        # Joints with no tuned j_eff and negligible link inertia (wrists):
        # the scale multiplies j_eff = 0 anyway, so just avoid dividing by ~0.
        self._j_ff_denom = np.where(denom > 1e-9, denom, 1.0)

        # Clipping arrays.  Arm joints are in joint frame (0 = rest position,
        # matching the URDF and ``arm_limits``); gripper entries are in raw
        # motor radians (``arm_limits`` returns normalised [0, 1] for the
        # gripper, so the gripper bounds are seeded with raw defaults here
        # and ``_calibrate_gripper()`` overwrites them on enable).
        # The limits follow the Axol version (see ``AxolConfig.robot_model``)
        # so they match the URDF the IK solves against: an elbow the IK
        # bends past straight is sent there, not clipped back to straight.
        joints = list(Joint)
        self._gripper_i: int = joints.index(Joint.GRIPPER)
        self._robot_model = _robot_model(config)
        model = self._robot_model
        self._limits_lo = np.array(
            [
                0.0 if j == Joint.GRIPPER else arm_limits(j, is_left, model)[0]
                for j in joints
            ],
            dtype=float,
        )
        self._limits_hi = np.array(
            [
                0.0 if j == Joint.GRIPPER else arm_limits(j, is_left, model)[1]
                for j in joints
            ],
            dtype=float,
        )
        # Raw motor angles of the gripper's two hard stops. The jaw closes in
        # ``_close_direction`` (set by the fitted gripper type and the side),
        # so which of the two is the numerically larger angle depends on it —
        # the [0 = closed, 1 = open] normalisation goes through
        # ``_gripper_to_raw`` / ``_gripper_from_raw`` and never assumes an
        # order. Pre-calibration placeholders assume zero is closed and a
        # nominal stroke — do not rely on for actual motion.
        self._close_direction = gripper_close_direction(config.gripper, is_left)
        self._gripper_open: float = 0.0
        self._gripper_close: float = 0.0
        self._set_gripper_range(
            open_pos=-self._close_direction * _gripper_nominal_stroke(config.gripper),
            close_pos=0.0,
        )

        # Per-joint offset between motor frame and joint frame:
        #   joint_angle (rad) = motor_angle (rad) + offset
        # After end-stop calibration the motor's encoder zero coincides with
        # an end stop, so motor 0 → joint angle = that stop's limit.  Most
        # joints are always zeroed at closer_end_stop(); EITHER_STOP_JOINTS
        # (wrist_2/wrist_3) may be zeroed at either stop, so their offsets
        # start as NaN and are detected from the first encoder reading by
        # resolve_joint_offsets().  Fixed-stop offsets may additionally gain
        # a ±2π term when the motor booted with a single-turn wrap (parked
        # >180° from zero at power-up/reset — see
        # fixed_stop_wrap_correction), applied during zero verification.
        # The gripper offset is 0 because the gripper uses its own [0, 1]
        # normalisation between its two torque-detected hard stops.
        # An absent joint has no motor frame to offset: it reads and is
        # commanded at 0.0 (the rest pose) in both frames.
        self._joint_offsets = np.array(
            [
                0.0
                if j == Joint.GRIPPER or j not in present
                else math.nan
                if j in EITHER_STOP_JOINTS
                else closer_end_stop(j, is_left)[0]
                for j in joints
            ],
            dtype=float,
        )
        self._unresolved_offsets: set[Joint] = set(EITHER_STOP_JOINTS) & present
        # Fixed-stop joints whose encoder zero has not been sanity-checked
        # yet.  resolve_joint_offsets() verifies each one's reading is
        # plausible for a zero at its calibration stop (an unset zero would
        # make every joint-frame value garbage), folds any ±360° single-turn
        # boot wrap into the joint's offset, and removes it from the set.
        self._unverified_zeros: set[Joint] = self._fixed_stop_joints()
        self._offset_lock = asyncio.Lock()
        # Realtime-core hook: production motion_control and
        # gravity_compensate hand their per-joint RT_TARGET_FIELDS-float
        # tuples (p_des motor-frame, mode, kp, kd, gravity t_ff, the
        # pose-scheduled damping coefficients kd_host/w0/q, the pose-scaled
        # j_eff, and the per-command spring cap) to this callable instead of
        # sending on the CAN bus — the Rust core owns the wire and computes
        # the velocity/friction/inertia/damping terms itself each tick from
        # its own tracker and feedback states.
        # Joint Tracker sends from a thread of its own (see
        # _send_motion_target_now), so composing a target, which updates the
        # send state below, and handing it to the sink happen under this lock.
        self._send_lock = threading.Lock()
        self._command_sink: (
            Callable[
                [list[tuple[float, ...]]],
                None,
            ]
            | None
        ) = None
        # Session-scoped spring-torque caps (Nm) per arm joint, on top of the
        # configured ``JointConfig.torque_limit``: rides every tracked
        # command as its tau_cap field (see set_spring_caps). Empty = none.
        self._spring_caps: dict[Joint, float] = {}
        # Realtime-core mode: the arm joints of the last command actually
        # sent (joint frame, after the clip and the spring-cap back-off) and
        # of the target before that back-off, which is the caller's command
        # or, with Joint Tracker on, its compensated output. The core rejects a
        # target stepping more than max_step_rad from the last one it took,
        # and holds; a caller that keeps sending its target then never gets
        # through, and the arm stays frozen. See _settle_sent_step.
        self._last_sent_arm: np.ndarray | None = None
        self._last_unbacked_arm: np.ndarray | None = None
        # How far the back-off held each arm joint short of the caller's
        # target when the caps were lifted (joint frame, rad), still applied
        # to the command and worn away as the caller's target moves.
        self._release_offset: np.ndarray | None = None
        self._kp_vector = np.array(
            [float(getattr(self._arm_config, j.value).kp) for j in ARM_JOINTS],
            dtype=np.float64,
        )

        # Extra feedforward torque (Nm, 7 arm joints) added to the gravity
        # t_ff of every motion_control — set per tick by a controller acting
        # on a sensor this class does not own (tune.motion --imu-damp: the
        # wrist IMU's vertical damping). ``None`` = nothing added. The core
        # reads the joint's load from t_ff (fl, the Stribeck load term), so
        # keep it to a fraction of a newton-metre.
        self.extra_torque: np.ndarray | None = None
        # Joint Tracker, off unless ArmConfig.joint_tracker_model_dir is set.
        # Opened here so a bad model fails at construction.
        self._joint_tracker: JointTrackerShaper | None = None
        self.open_joint_tracker()

    @property
    def kp(self) -> np.ndarray:
        """Impedance stiffness per arm joint (Nm/rad, ``(7,)``, :data:`ARM_JOINTS` order).

        The configured ``JointConfig.kp`` after the stiffness blend — what
        the motors' position springs run at. Box mode's squeeze lean
        (``almond_axol.teleop.box.squeeze_lean``) reads it to know the
        clamp force a run-ahead produces.
        """
        return self._kp_vector.copy()

    @property
    def gripper_type(self) -> str:
        """The fitted gripper type (``AxolConfig.gripper``)."""
        return self._config.gripper

    @property
    def present_joints(self) -> frozenset[Joint]:
        """The joints with a motor on this arm's bus (see ``joints`` in ``__init__``)."""
        return frozenset(self.motors)

    def _fixed_stop_joints(self) -> set[Joint]:
        """Present arm joints whose zero is verified against a fixed end stop."""
        return (set(ARM_JOINTS) - EITHER_STOP_JOINTS) & set(self.motors)

    def _pad_absent(self, values: list) -> list:
        """Insert a ``0.0`` placeholder for every absent motor.

        Per-motor reads iterate ``self.motors`` (7 entries on the gripperless
        SKU, fewer on a partial bench arm); this restores the public ``(8,)``
        Joint-enum-order shape.
        """
        if len(self.motors) == len(list(Joint)):
            return values
        values = iter(values)
        return [next(values) if j in self.motors else 0.0 for j in Joint]

    # ------------------------------------------------------------------ #
    # Joint-offset resolution                                              #
    # ------------------------------------------------------------------ #

    async def resolve_joint_offsets(self, joints: set[Joint] | None = None) -> None:
        """Detect either-stop zeros and reject joints whose zero was never set.

        Two one-shot bring-up gates, both driven by a single encoder read per
        joint:

        - :data:`EITHER_STOP_JOINTS`: derive the motor→joint offset from the
          sign of the reading (see :func:`end_stop_offset_from_position`),
          which also rejects readings outside the joint's physical travel.
        - Every other arm joint: verify the reading is plausible for an
          encoder zero at the calibration stop and detect a ±360°
          single-turn boot wrap (:func:`fixed_stop_wrap_correction`) — the
          wrap is folded into the joint's offset so positions and commands
          stay correct, while an unset zero (nothing lands in the band)
          fails bring-up.

        Idempotent and near-free once resolved/verified, so every ``AxolArm``
        entry point that uses joint-frame values calls it; diagnostics that
        enable motors directly and then read ``_joint_offsets`` must call it
        themselves.

        Args:
            joints: Restrict resolution to this subset (for flows where only
                some motors are on the bus).  ``None`` resolves all.

        Raises:
            MotorError: If a joint cannot be read, is parked at an end stop
                (ambiguous), or reads outside its physical travel — meaning
                its encoder zero has not been set (or is stale).
        """
        if not self._unresolved_offsets and not self._unverified_zeros:
            return
        async with self._offset_lock:
            pending = (
                set(self._unresolved_offsets)
                if joints is None
                else self._unresolved_offsets & set(joints)
            )
            pending_verify = (
                set(self._unverified_zeros)
                if joints is None
                else self._unverified_zeros & set(joints)
            )
            if not pending and not pending_verify:
                return
            joint_index = {j: i for i, j in enumerate(Joint)}
            side = "left" if self._is_left else "right"
            for joint in pending:
                offset, pos = await self._detect_stop_side(joint, side)
                self._joint_offsets[joint_index[joint]] = offset
                self._unresolved_offsets.discard(joint)
                _logger.info(
                    "%s %s zero detected at the %+.0f° end stop "
                    "(motor %+.3f rad → joint offset %+.3f rad)",
                    side,
                    joint.name,
                    math.degrees(offset),
                    pos,
                    offset,
                )
            for joint in pending_verify:
                correction = await self._verify_fixed_stop_zero(joint, side)
                self._joint_offsets[joint_index[joint]] = (
                    closer_end_stop(joint, self._is_left)[0] + correction
                )
                self._unverified_zeros.discard(joint)
                if correction:
                    _logger.warning(
                        "%s %s reads 360° off its zero (single-turn encoder "
                        "wrap after a power cycle/reset) — compensating with "
                        "a %+.0f° offset",
                        side,
                        joint.name,
                        math.degrees(correction),
                    )

    async def _read_motor_position(self, joint: Joint, use_cache: bool) -> float:
        """Read one joint's motor-frame position, telemetry-aware.

        ``use_cache=True`` accepts an already-cached telemetry sample;
        otherwise a direct read is made — or, while telemetry is polling
        (direct reads are rejected then), a sample is awaited.
        """
        motor = self.motors[joint]
        if use_cache and motor.has_position:
            return motor.position
        if not motor.telemetry_active:
            return await motor.get_position()
        loop = asyncio.get_event_loop()
        deadline = loop.time() + 5.0
        while not motor.has_position:
            if loop.time() >= deadline:
                raise MotorError("no telemetry sample within 5 s")
            await asyncio.sleep(0.01)
        return motor.position

    async def _detect_stop_side(self, joint: Joint, side: str) -> tuple[float, float]:
        """Read one joint's position and detect its zeroed end stop.

        Retries once on an implausible reading: detection is a one-shot gate
        at bring-up, and a single poisoned frame (e.g. a command ack decoded
        as feedback) must not abort the whole enable when a fresh read
        settles it.  Returns ``(offset, motor_pos)``.
        """
        last_exc: MotorError | None = None
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(0.05)
            try:
                pos = await self._read_motor_position(joint, use_cache=attempt == 0)
            except MotorError as exc:
                raise MotorError(
                    f"Could not read {side} {joint.name} to detect its "
                    f"zeroed end stop: {exc}"
                ) from exc
            try:
                return end_stop_offset_from_position(joint, pos), pos
            except MotorError as exc:
                last_exc = exc
        raise MotorError(f"{side} arm: {last_exc}") from last_exc

    async def _verify_fixed_stop_zero(self, joint: Joint, side: str) -> float:
        """Verify one fixed-stop joint's zero; return its ±2π wrap correction.

        Rejects a joint whose reading implies an unset zero (see
        :func:`fixed_stop_wrap_correction`).  Same retry rationale as
        :meth:`_detect_stop_side`: the check is a one-shot gate at bring-up,
        and a single poisoned frame must not fail the whole enable when a
        fresh read settles it.
        """
        last_exc: MotorError | None = None
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(0.05)
            try:
                pos = await self._read_motor_position(joint, use_cache=attempt == 0)
            except MotorError as exc:
                raise MotorError(
                    f"Could not read {side} {joint.name} to verify its "
                    f"encoder zero: {exc}"
                ) from exc
            try:
                return fixed_stop_wrap_correction(joint, self._is_left, pos)
            except MotorError as exc:
                last_exc = exc
        raise MotorError(f"{side} arm: {last_exc}") from last_exc

    def _require_offsets_resolved(self) -> None:
        """Raise if any arm joint's zero is still undetected or unverified."""
        pending = self._unresolved_offsets | self._unverified_zeros
        if pending:
            names = ", ".join(j.name for j in Joint if j in pending)
            raise MotorError(
                f"The encoder zero of {names} has not been detected/verified "
                f"yet — enable(), start_telemetry(), or get_positions() first "
                f"(each resolves it automatically)"
            )

    # ------------------------------------------------------------------ #
    # Polling                                                              #
    # ------------------------------------------------------------------ #

    async def start_telemetry(self, hz: float, *, torque: bool = False) -> None:
        """Start background telemetry polling on all motors at the given frequency.

        Args:
            hz:     Poll frequency in Hz.
            torque: If True, also fetch and cache torque each cycle.
        """
        # Resolve before polling starts: direct position reads are rejected
        # while telemetry runs, and the ``positions`` property needs the
        # offsets as soon as the cache fills.
        await self.resolve_joint_offsets()
        await _await_all_hardware_actions(
            *[m.start_telemetry(hz, torque=torque) for m in self.motors.values()]
        )

    async def stop_telemetry(self) -> None:
        """Stop the background telemetry polling loop on all motors."""
        await _await_all_hardware_actions(
            *[m.stop_telemetry() for m in self.motors.values()]
        )

    async def wait_for_telemetry(self, timeout: float = 5.0) -> None:
        """Block until every motor has reported at least one position.

        Call after :meth:`start_telemetry` and before the first read of
        :attr:`positions`. Motors can take a while to answer their first
        poll (MyActuator motors reboot during ``set_control_mode`` and may
        still be coming back up), so a fixed sleep is not reliable.

        Args:
            timeout: Maximum time to wait (s) before raising MotorError.
        """
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        while True:
            missing = [j.name for j, m in self.motors.items() if not m.has_position]
            if not missing:
                return
            if loop.time() >= deadline:
                raise MotorError(
                    f"No telemetry from {', '.join(missing)} after {timeout:.1f}s — "
                    f"check power and CAN wiring"
                )
            await asyncio.sleep(0.01)

    @property
    def positions(self) -> np.ndarray:
        """Latest cached joint positions. Requires start_telemetry().

        Returns shape (8,) array in Joint enum order. Arm joints are in
        radians in the joint frame (0 = rest position); the gripper is
        normalized to [0, 1] (0.0 = closed, 1.0 = fully open), consistent
        with set_position_velocity and motion_control. On the gripperless
        SKU the gripper element is 0.0.
        """
        self._require_offsets_resolved()
        values = self._pad_absent([self.motors[j].position for j in self.motors])
        gripper_i = self._gripper_i
        if self._has_gripper:
            values[gripper_i] = self._gripper_from_raw(values[gripper_i])
        arr = np.array(values, dtype=np.float32)
        return arr + self._joint_offsets.astype(np.float32)

    @property
    def velocities(self) -> np.ndarray:
        """Latest cached joint velocities. Requires start_telemetry().

        Returns shape (8,) array in Joint enum order: arm joints in rad/s, the
        gripper in normalized opening per second (the rate of
        :attr:`positions`' gripper entry). A motor that has not reported a
        velocity yet reads NaN; on the gripperless SKU the gripper element is
        0.0. These are the motors' own (filtered) estimates.
        """
        values = self._pad_absent(
            [
                np.nan if m._velocity is None else float(m._velocity)
                for m in self.motors.values()
            ]
        )
        if self._has_gripper:
            span = self._gripper_open - self._gripper_close
            gripper_i = self._gripper_i
            values[gripper_i] = values[gripper_i] / span if span else np.nan
        return np.array(values, dtype=np.float32)

    @property
    def torques(self) -> np.ndarray:
        """Latest cached joint torques (Nm / A). Requires start_telemetry().

        Returns shape (8,) array in Joint enum order (gripper element 0.0 on
        the gripperless SKU).
        """
        values = self._pad_absent([m.torque for m in self.motors.values()])
        return np.array(values, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Arm-wide commands                                                    #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Gripper range                                                        #
    # ------------------------------------------------------------------ #

    @property
    def gripper_travel(self) -> float:
        """Calibrated open-to-close stroke of the gripper (rad, always positive).

        The nominal placeholder until :meth:`enable` has measured the stops.
        """
        return abs(self._gripper_open - self._gripper_close)

    def _set_gripper_range(self, open_pos: float, close_pos: float) -> None:
        """Adopt a pair of gripper hard stops (raw motor rad).

        Records them for the [0, 1] normalisation and seeds the raw clipping
        bounds with the ordered pair — ``np.clip`` needs ``lo <= hi``, which
        the open/closed pair does not guarantee on a mirrored gripper.
        """
        self._gripper_open = float(open_pos)
        self._gripper_close = float(close_pos)
        gripper_i = self._gripper_i
        self._limits_lo[gripper_i] = min(open_pos, close_pos)
        self._limits_hi[gripper_i] = max(open_pos, close_pos)

    def _gripper_to_raw(self, opening: float) -> float:
        """Normalised opening (0.0 = closed, 1.0 = open) → raw motor rad."""
        return self._gripper_close + opening * (
            self._gripper_open - self._gripper_close
        )

    def _gripper_from_raw(self, raw: float) -> float:
        """Raw motor rad → normalised opening (0.0 = closed, 1.0 = open)."""
        return (raw - self._gripper_close) / (self._gripper_open - self._gripper_close)

    async def _seek_gripper_stop(
        self, direction: int, threshold: float = _GRIPPER_TORQUE_THRESHOLD
    ) -> float:
        """Sweep this arm's gripper to a hard stop (see :func:`seek_gripper_stop`)."""
        return await seek_gripper_stop(
            self.motors[Joint.GRIPPER],
            direction,
            threshold,
            side="left" if self._is_left else "right",
            nominal_stroke=_gripper_nominal_stroke(self._config.gripper),
        )

    async def _unload_gripper_target(self) -> None:
        """Re-target the calibration hold at the shaft (see :func:`unload_gripper_target`)."""
        await unload_gripper_target(self.motors[Joint.GRIPPER])

    async def _calibrate_gripper(self) -> None:
        """Measure both gripper hard stops and leave the jaw open.

        Runs :func:`measure_gripper_stops` in the fitted gripper's close
        direction (:func:`~almond_axol.robot.config.gripper_close_direction`),
        checks the stroke for which ``AxolConfig.gripper`` type it looks like
        (:meth:`_check_gripper_stroke`), adopts the pair for the [0, 1]
        normalisation and raw clipping (see :meth:`_set_gripper_range`) and
        persists it so a later reconnecting :meth:`enable` can restore it
        without moving the gripper.

        Must be called with the gripper motor already enabled and in IMPEDANCE mode.

        Raises:
            MotorError: If calibration fails (see :func:`measure_gripper_stops`)
                or the stroke is the other gripper type's.
        """
        open_pos, close_pos = await measure_gripper_stops(
            self.motors[Joint.GRIPPER],
            self._close_direction,
            side="left" if self._is_left else "right",
            nominal_stroke=_gripper_nominal_stroke(self._config.gripper),
        )
        try:
            self._check_gripper_stroke(abs(open_pos - close_pos))
        except MotorError:
            await self._unload_gripper_target()
            raise
        self._set_gripper_range(open_pos, close_pos)
        _save_gripper_calibration(self._is_left, open_pos, close_pos)

    def _check_gripper_stroke(self, travel: float) -> None:
        """Refuse a measured stroke that belongs to the other gripper design.

        Only a stroke within ``_GRIPPER_STROKE_TOLERANCE`` of the other
        design's nominal stroke (``_GRIPPER_NOMINAL_STROKE``) and not of the
        configured ``AxolConfig.gripper``'s is refused; one that matches
        neither is logged and accepted. The two parcel versions have the
        same stroke, so either passes as the other.

        Raises:
            MotorError: If ``travel`` (rad) matches the other design's stroke.
        """
        configured = _gripper_design(self._config.gripper)
        side = "left" if self._is_left else "right"

        def matches(kind: str) -> bool:
            return (
                abs(_GRIPPER_NOMINAL_STROKE[kind] - travel) <= _GRIPPER_STROKE_TOLERANCE
            )

        if matches(configured):
            return
        other = next(
            (
                kind
                for kind in _GRIPPER_NOMINAL_STROKE
                if kind != configured and matches(kind)
            ),
            None,
        )
        if other is None:
            _logger.warning(
                "%s gripper measured a %.0f° stroke, off the %s gripper's "
                "~%.0f° — an object in the jaws or a sticky stop? Empty the "
                "gripper and enable again to recalibrate if it misbehaves",
                side,
                math.degrees(travel),
                configured,
                math.degrees(_GRIPPER_NOMINAL_STROKE[configured]),
            )
            return
        choices = " or ".join(g for g in GRIPPER_TYPES if _gripper_design(g) == other)
        raise MotorError(
            f"{side} gripper measured a {math.degrees(travel):.0f}° stroke, which "
            f"matches the {other} gripper "
            f"(~{math.degrees(_GRIPPER_NOMINAL_STROKE[other]):.0f}°), but the "
            f"robot is configured for the {configured} gripper "
            f"(~{math.degrees(_GRIPPER_NOMINAL_STROKE[configured]):.0f}°). Empty "
            f"the gripper and enable again; if the {other} gripper really is "
            f"fitted, set the gripper type to {choices} (--axol.gripper, "
            f"control panel Robot → Gripper)"
        )

    async def enable(self, hold: bool = True) -> None:
        """Enable all arm motors in IMPEDANCE mode and the gripper in POSITION_FORCE mode.

        Idempotent per motor: joints that are already enabled and holding
        torque (a previous session died or disconnected while live) are
        attached to with reads only — never reset, so they keep holding their
        pose — while the rest get the full bring-up (the mode switch reboots
        MyActuator motors, which is why it must never reach a holding joint).
        A holding gripper keeps its grasp: its end-stop calibration is
        restored from the values persisted by the last full bring-up instead
        of being re-measured (the calibration sweep would close then open
        the jaw). To force a fresh bring-up of a live robot, call
        :meth:`disable` first.

        With ``hold=True`` (the default) the arm finishes actively holding
        its measured pose: one :meth:`motion_control` command is issued at
        the measured positions (configured gains + gravity feedforward — the
        arm is already there, so nothing moves). Enabled therefore *means*
        holding, and the command history is seeded so the ``max_step_rad``
        safety check applies from the very first caller command.

        Pass ``hold=False`` to leave freshly brought-up joints enabled but
        limp (no torque until the first command) — for callers that manage
        control modes themselves via :meth:`set_control_mode` and would only
        tear the hold down again. Joints kept holding from a previous
        session still hold (their previous command stays active), and the
        command history is still seeded when any exist.

        On the gripperless SKU the gripper calibration and mode switch are
        skipped (there is no gripper motor).

        This is the motor-level half of :meth:`AxolHardware.enable`: it does **not**
        open the CAN bus. Callers driving arms individually must have
        awaited :meth:`AxolHardware.connect` (or :meth:`AxolHardware.enable`) first;
        otherwise the first motor read fails with a ``CanOperationError``
        saying the bus is unopened or still starting.

        Raises:
            can.CanOperationError: If the arm's CAN bus is not open — never
                started, still starting, closed, or its ``axol-rt proxy``
                child exited. The message names which.
            MotorError: If a holding motor is unreachable or in an unexpected
                control mode (reconnecting targets the impedance workflow —
                a session that died in another control mode needs
                :meth:`disable` then re-enable), or if a holding gripper has
                no valid persisted calibration (re-measuring would drop
                whatever it grips — empty the gripper, then :meth:`disable`
                and re-enable), or if any arm joint's encoder reading is
                implausible for a zero at its calibration end stop — the
                zero was never set (or is stale), and the robot must not be
                brought up on garbage joint-frame values; run
                ``axol motor.set-zero-pos --guided`` first.
        """
        held, cold = await self._prepare_enable_state()

        try:
            await self._enable_from_holding_state(held, cold, hold=hold)
        except BaseException as setup_error:
            # A failed __aenter__ is not followed by __aexit__. Every motor we
            # may have enabled during this attempt therefore has to confirm
            # torque-off here. Motors that were already holding before this
            # call are deliberately excluded so a failed cold bring-up cannot
            # drop an existing pose or grasp.
            await _rollback_newly_enabled_motors(
                [(joint.value, self.motors[joint]) for joint in cold],
                setup_error,
            )
            raise

    async def _prepare_enable_state(self) -> tuple[list[Joint], list[Joint]]:
        """Validate encoder zeros and snapshot held versus cold motors."""
        # Gate bring-up on plausible encoder zeros BEFORE anything is
        # actuated (position reads work on disabled motors): detect which
        # end stop the either-stop joints were zeroed at, and refuse to
        # enable a robot whose zeros were never set.
        await self.resolve_joint_offsets()
        flags = dict(zip(self.motors.keys(), await self.get_holding()))
        held = [joint for joint, holding in flags.items() if holding]
        cold = [joint for joint, holding in flags.items() if not holding]
        return held, cold

    async def _enable_from_holding_state(
        self, held: list[Joint], cold: list[Joint], *, hold: bool
    ) -> None:
        """Attach held motors and bring cold motors up after state is sampled."""
        # Firmware loop gains go to ROM first, while the cold motors are still
        # disabled — the only state a MyActuator commits a 0x32 write in.
        await apply_firmware_gains(self, cold)
        await _await_all_hardware_actions(
            *[
                self.motors[j].attach(
                    ControlMode.POSITION_FORCE
                    if j == Joint.GRIPPER
                    else ControlMode.IMPEDANCE
                )
                for j in held
            ],
            *[self.motors[j].enable() for j in cold],
        )
        await _await_all_hardware_actions(
            *[self.motors[j].set_control_mode(ControlMode.IMPEDANCE) for j in cold]
        )

        # The mode switch reboots MyActuator motors, which re-derive their
        # multi-turn position from the single-turn absolute encoder (within
        # ±180° of zero) — a joint parked past 180° from its calibration stop
        # comes back reading 360° off, invalidating the wrap correction
        # detected by the resolve above.  Re-verify the freshly brought-up
        # fixed-stop joints against the post-reset frame.  (Either-stop
        # joints are Damiao, whose mode switch is a register write — no
        # reboot, no re-detection needed.)
        recheck = set(cold) & self._fixed_stop_joints()
        if recheck:
            self._unverified_zeros |= recheck
            await self.resolve_joint_offsets(recheck)

        if self._has_gripper:
            if Joint.GRIPPER in held:
                await self._restore_gripper_calibration()
            else:
                await self._calibrate_gripper()
                await self.motors[Joint.GRIPPER].set_control_mode(
                    ControlMode.POSITION_FORCE
                )

        if held or hold:
            q = (await self.get_positions()).astype(float)
        if held:
            # Seed the max-step safety check from the measured pose so the
            # first motion_control cannot yank the joints that kept holding.
            self._last_q_commanded = q
            self._last_sent_arm = None
            self._last_unbacked_arm = None
            self._release_offset = None
            if self._joint_tracker is not None:
                # Stop a shaper still sending its old target over the measured pose.
                self._joint_tracker.reset()
        if hold:
            # Servo on: command the measured pose once so "enabled" means
            # "holding" — without this, freshly brought-up joints stay limp
            # until the caller's first motion_control.
            # Open Joint Tracker first so its model load does not delay the hold.
            self.open_joint_tracker()
            await self.motion_control(q)

    async def _restore_gripper_calibration(self) -> None:
        """Restore the gripper limits persisted by the last full bring-up.

        The no-motion alternative to :meth:`_calibrate_gripper`, used when
        the idempotent :meth:`enable` finds the gripper already live and
        holding: re-measuring the stops would sweep the jaw closed and open
        and drop anything held.

        Raises:
            MotorError: If no calibration was persisted, it was measured for
                the other gripper type (opposite close direction or the other
                type's stroke), or it no longer matches the encoder (motor
                re-zeroed or power-cycled).
        """
        side = "left" if self._is_left else "right"
        open_pos, close_pos = _load_gripper_calibration(self._is_left)
        close_direction = self._close_direction
        if (close_pos - open_pos) * close_direction <= 0:
            raise MotorError(
                f"Persisted {side} gripper calibration (open {open_pos:.2f} rad, "
                f"closed {close_pos:.2f} rad) was measured closing the opposite "
                f"way to the configured {self._config.gripper} gripper "
                f"({close_direction:+d}) — empty the gripper, then disable() and "
                f"enable() to recalibrate"
            )
        self._check_gripper_stroke(abs(close_pos - open_pos))
        lo = min(open_pos, close_pos)
        hi = max(open_pos, close_pos)
        current = await self.motors[Joint.GRIPPER].get_position()
        if not (lo - _GRIPPER_CALIB_MARGIN <= current <= hi + _GRIPPER_CALIB_MARGIN):
            raise MotorError(
                f"Persisted {side} gripper calibration does not match the "
                f"motor: current position {current:.2f} rad is outside the "
                f"calibrated range [{lo:.2f}, {hi:.2f}] rad (motor re-zeroed or "
                f"power-cycled?) — empty the gripper, then disable() and "
                f"enable() to recalibrate"
            )
        self._set_gripper_range(open_pos, close_pos)

    async def disable(self) -> None:
        """Disable all motors (the arms go limp)."""
        # Stop Joint Tracker first, so no compensated target goes out after torque-off.
        await self.close_joint_tracker()
        results = await asyncio.gather(
            *(m.disable() for m in self.motors.values()), return_exceptions=True
        )
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            raise failures[0]

    async def clear_errors(self) -> None:
        """Clear latched error flags on all motors."""
        await asyncio.gather(*[m.clear_errors() for m in self.motors.values()])

    async def set_control_mode(self, mode: ControlMode) -> None:
        """Set the control mode on all motors.

        WARNING: MyActuator motors reboot to switch modes (torque off ~2 s)
        — never call this while the arm is holding a load; it will fall.

        Args:
            mode: Desired control mode.
        """
        await asyncio.gather(*[m.set_control_mode(mode) for m in self.motors.values()])
        # The reboot re-derives each MyActuator's multi-turn position from
        # its single-turn absolute encoder (within ±180° of zero), so any
        # ±360° wrap correction detected earlier may be stale.  Mark the
        # fixed-stop joints (all MyActuator) for re-verification; the next
        # joint-frame entry point resolves them.
        self._unverified_zeros |= self._fixed_stop_joints()

    # ------------------------------------------------------------------ #
    # Getters                                                              #
    # ------------------------------------------------------------------ #

    async def get_positions(self) -> np.ndarray:
        """Return joint positions for every joint, fetched concurrently.

        Returns shape (8,) array in Joint enum order. Arm joints are in
        radians in the joint frame (0 = rest position); the gripper is
        normalized to [0, 1] (0.0 = closed, 1.0 = fully open), consistent
        with set_position_velocity and motion_control. On the gripperless
        SKU the gripper element is 0.0.
        """
        await self.resolve_joint_offsets()
        values = self._pad_absent(
            list(
                await asyncio.gather(
                    *[self.motors[j].get_position() for j in self.motors]
                )
            )
        )
        gripper_i = self._gripper_i
        if self._has_gripper:
            values[gripper_i] = self._gripper_from_raw(values[gripper_i])
        arr = np.array(values, dtype=np.float32)
        return arr + self._joint_offsets.astype(np.float32)

    async def get_velocities(self) -> np.ndarray:
        """Return shaft velocity (rad/s) for every joint, fetched concurrently.

        Returns shape (8,) array in Joint enum order (gripper element 0.0 on
        the gripperless SKU).
        """
        values = await asyncio.gather(
            *[self.motors[j].get_velocity() for j in self.motors]
        )
        return np.array(self._pad_absent(list(values)), dtype=np.float32)

    async def get_torques(self) -> np.ndarray:
        """Return torque estimate for every joint, fetched concurrently.

        Damiao: Nm. MyActuator: phase current in A.
        Returns shape (8,) array in Joint enum order (gripper element 0.0 on
        the gripperless SKU).
        """
        values = await asyncio.gather(*[m.get_torque() for m in self.motors.values()])
        return np.array(self._pad_absent(list(values)), dtype=np.float32)

    async def get_temperatures(self) -> np.ndarray:
        """Return motor temperature (°C) for every joint, fetched concurrently.

        Returns shape (8,) array in Joint enum order (gripper element 0.0 on
        the gripperless SKU).
        """
        values = await asyncio.gather(
            *[m.get_temperature() for m in self.motors.values()]
        )
        return np.array(self._pad_absent(list(values)), dtype=np.float32)

    async def get_voltages(self) -> np.ndarray:
        """Return bus voltage (V) for every joint, fetched concurrently.

        Returns shape (8,) array in Joint enum order (gripper element 0.0 on
        the gripperless SKU).
        """
        values = await asyncio.gather(*[m.get_voltage() for m in self.motors.values()])
        return np.array(self._pad_absent(list(values)), dtype=np.float32)

    async def get_error_codes(self) -> list[MotorStatus]:
        """Return MotorStatus for every joint, fetched concurrently.

        Returns a list in Joint enum order. On the gripperless SKU the
        gripper entry is omitted (7 entries).
        """
        values = await asyncio.gather(
            *[self.motors[j].get_error_code() for j in self.motors]
        )
        return list(values)

    async def get_holding(self) -> list[bool]:
        """Return each motor's enabled-and-holding state, fetched concurrently.

        Read-only — safe on a robot of unknown state (pairs with
        :meth:`AxolHardware.connect` for inspecting before acting). See
        :meth:`Motor.is_holding` for what "holding" means per motor family.
        Returns a list in Joint enum order. On the gripperless SKU the
        gripper entry is omitted (7 entries).
        """
        values = await asyncio.gather(
            *[self.motors[j].is_holding() for j in self.motors]
        )
        return list(values)

    async def get_gains(self) -> list[MotorGains]:
        """Return PID gains for every joint, fetched concurrently.

        Returns a list in Joint enum order. On the gripperless SKU the
        gripper entry is omitted (7 entries).
        """
        values = await asyncio.gather(
            *[self.motors[j].get_gains() for j in self.motors]
        )
        return list(values)

    # ------------------------------------------------------------------ #
    # Setters                                                              #
    # ------------------------------------------------------------------ #

    async def set_gains(self, gains: dict[Joint, MotorGains]) -> None:
        """Write PID gains to the specified motors.

        Changes are persisted to non-volatile memory.
        """
        await asyncio.gather(*[self.motors[j].set_gains(g) for j, g in gains.items()])

    async def set_zero_position(self, joints: list[Joint]) -> None:
        """Save the current shaft position as the encoder zero for the specified joints.

        The encoder zero is calibrated at one of the joint's mechanical end
        stops, not at the rest position; ``AxolArm`` applies a per-joint
        offset so the public API stays in joint frame (``0`` = rest).

        Args:
            joints: List of joints to zero.

        Each zeroing is added to the robot's joint zeroing record
        (:mod:`almond_axol.robot.joint_zero`).
        """
        before: dict[Joint, float | None] = {}
        for j in joints:
            try:
                before[j] = float(await self.motors[j].get_position())
            except Exception:  # noqa: BLE001 - the record notes it as unknown
                before[j] = None
        await asyncio.gather(*[self.motors[j].set_zero_position() for j in joints])
        from . import joint_zero

        joint_zero.record_quietly(
            "left" if self._is_left else "right",
            {
                j.value: {
                    "motor_id": getattr(self.motors[j], "motor_id", None),
                    "end_stop_deg": None,
                    "reading_before_rad": (
                        round(before[j], 6) if before[j] is not None else None
                    ),
                }
                for j in joints
            },
            joint_zero.METHOD_SDK,
        )
        # A re-zeroed joint's encoder moved under us: an either-stop joint's
        # detected offset no longer describes it (Damiao applies the new zero
        # after a power cycle, but the old detection is stale either way),
        # and a fixed-stop joint's plausibility check must run again.
        joint_index = {j: i for i, j in enumerate(Joint)}
        for j in joints:
            if j in EITHER_STOP_JOINTS:
                self._joint_offsets[joint_index[j]] = math.nan
                self._unresolved_offsets.add(j)
            elif j != Joint.GRIPPER:
                self._unverified_zeros.add(j)

    async def set_acceleration(self, accelerations: dict[Joint, float]) -> None:
        """Set the acceleration ramp per joint. Deceleration matches acceleration.

        Args:
            accelerations: Mapping of joint → acceleration ramp (rad/s²).
                           Joints not in the dict are unchanged.
        """
        await asyncio.gather(
            *[self.motors[j].set_acceleration(a) for j, a in accelerations.items()]
        )

    async def set_position_velocity(
        self, positions: np.ndarray, max_speed: float
    ) -> None:
        """Move joints to absolute positions using each motor's built-in controller.

        Positions are clipped to the arm's joint limits before being sent.
        Arm joints are in joint frame (0 = rest position); the gripper value
        is normalized: 0.0 = closed, 1.0 = fully open.

        Args:
            positions: Shape (8,) array of target positions (rad) in Joint enum order,
                       except gripper which is [0, 1] (ignored on the
                       gripperless SKU).
            max_speed: Maximum speed for all joints (rad/s).
        """
        if self._joint_tracker is not None:
            # A target the tracker has not sent yet must not go out after this one.
            self._joint_tracker.reset()
        await self.resolve_joint_offsets()
        positions = positions.copy()
        gripper_i = self._gripper_i
        if self._has_gripper:
            positions[gripper_i] = self._gripper_to_raw(float(positions[gripper_i]))
        else:
            positions[gripper_i] = 0.0
        clipped = np.clip(positions, self._limits_lo, self._limits_hi)
        # Convert arm joints from joint frame to motor frame before sending.
        # Gripper offset is 0, so its raw motor value is unchanged.
        motor_targets = clipped - self._joint_offsets
        await asyncio.gather(
            *[
                self.motors[j].set_position_velocity(float(motor_targets[i]), max_speed)
                for i, j in enumerate(Joint)
                if j in self.motors
            ]
        )

    async def set_velocity(self, velocities: np.ndarray) -> None:
        """Command target velocities using each motor's built-in speed controller.

        Args:
            velocities: Shape (8,) array of target velocities (rad/s) in Joint
                        enum order (gripper element ignored on the gripperless
                        SKU).
        """
        if self._joint_tracker is not None:
            # A target the tracker has not sent yet must not go out after this one.
            self._joint_tracker.reset()
        await asyncio.gather(
            *[
                self.motors[j].set_velocity(float(velocities[i]))
                for i, j in enumerate(Joint)
                if j in self.motors
            ]
        )

    def set_spring_caps(self, caps: Mapping[Joint, float] | None) -> None:
        """Cap the impedance *spring* torque of chosen arm joints, live.

        ``caps`` maps arm joints to a torque (Nm); joints absent from it (or
        all of them, with ``None`` / ``{}``) keep only their configured
        ``JointConfig.torque_limit``. Two layers enforce a cap. Here, each
        :meth:`motion_control` first backs the whole arm's command off toward
        the measured pose until every capped joint's spring torque
        (``kp`` × run-ahead) is within its cap, keeping the arm's shape (see
        :meth:`_back_off_to_spring_caps`). The cap then also rides the
        command to the realtime core, which clamps that joint's wire
        position to within ``cap / kp`` of measured (``filter::cap_spring``)
        — the hard guarantee, per joint. So a joint blocked by whatever it
        is pressing on leans with at most ``cap`` — the tighter of this and
        the configured cap. Gravity feedforward is outside it. Box mode uses
        this on the shoulder joints that carry the lateral squeeze while the
        arms clamp a box.

        Applies from the next :meth:`motion_control`; realtime-core mode
        only (the classic CAN path has no spring cap). Non-positive or
        non-finite values are treated as "no cap".
        """
        clean: dict[Joint, float] = {}
        for joint, cap in (caps or {}).items():
            if joint == Joint.GRIPPER:
                raise ValueError("spring caps apply to arm joints, not the gripper")
            value = float(cap)
            if math.isfinite(value) and value > 0.0:
                clean[joint] = value
        loosened = any(
            joint not in clean or clean[joint] > cap
            for joint, cap in self._spring_caps.items()
        )
        if (
            loosened
            and self._last_sent_arm is not None
            and self._last_unbacked_arm is not None
        ):
            # Lifting the caps would hand the core the caller's target as is:
            # with a box held that is the squeeze target, centimetres past
            # where the arm stopped. That is a step the core rejects (and the
            # arm then holds there for good), or, within max_step_rad, a
            # lunge into the box at full stiffness. Keep the command where the
            # back-off had it instead; the offset wears away as the caller's
            # target moves (see motion_control).
            offset = self._last_unbacked_arm - self._last_sent_arm
            if self._release_offset is not None:
                offset = offset + self._release_offset
            self._release_offset = offset if np.any(np.abs(offset) > 1e-6) else None
        self._spring_caps = clean

    @property
    def spring_caps(self) -> dict[Joint, float]:
        """The live per-joint spring-torque caps (see :meth:`set_spring_caps`)."""
        return dict(self._spring_caps)

    def _back_off_to_spring_caps(self, q_cmd: np.ndarray) -> np.ndarray:
        """Pull the *whole arm's* command back toward measured until every
        capped joint's spring torque is within its cap.

        ``q_cmd`` is the joint-frame target (gripper slot included, and left
        alone). A capped joint's spring torque is ``kp`` times its run-ahead
        (command minus measured); where that exceeds the cap, the run-ahead
        of every arm joint is scaled by the same factor, so the command moves
        along the joint-space line from the measured pose toward the target
        and the arm keeps the *shape* the target had. Clamping the capped
        joints alone — which is all the realtime core can do, per joint —
        would leave the others driving to a pose the capped ones never
        reach: with a box held between the grippers, the two shoulders give
        while the elbow and wrists don't, and the gripper rolls and yaws by
        the shoulders' deficit (several degrees for a few centimetres of
        width jogged past contact), so a flat contact face ends up pressing
        along one edge. Backed off as a whole, the arm presses with the
        bounded force at the orientation the target asked for, deflected
        only by its ordinary compliance. The core's per-joint clamp stays
        underneath as the hard guarantee.

        With nothing pressing back the run-ahead is servo lag, well inside
        the caps at box-mode speeds; a fast move that does exceed one is
        slowed uniformly rather than distorted. Measured positions come from
        the impedance feedback caches; until they are available the command
        passes through untouched.
        """
        try:
            measured = self.positions
        except MotorError:
            return q_cmd
        n_arm = len(ARM_JOINTS)
        run_ahead = q_cmd[:n_arm] - measured[:n_arm]
        if not np.all(np.isfinite(run_ahead)):
            return q_cmd
        scale = 1.0
        for joint, cap in self._spring_caps.items():
            i = ARM_JOINTS.index(joint)
            kp = float(getattr(self._arm_config, joint.value).kp)
            if kp <= 0.0:
                continue
            excess = abs(float(run_ahead[i])) * kp
            if excess > cap:
                scale = min(scale, cap / excess)
        if scale >= 1.0:
            return q_cmd
        out = q_cmd.copy()
        out[:n_arm] = measured[:n_arm] + scale * run_ahead
        return out

    def _shape_sink_command(self, clipped: np.ndarray) -> np.ndarray:
        """The realtime-core command for the caller's clipped target.

        Applies the spring-cap back-off (:meth:`_back_off_to_spring_caps`),
        then any offset left from lifting the caps (see
        :meth:`set_spring_caps`), worn away joint by joint by as much as the
        caller's target moved since the last command, so a held target keeps
        the arm where it stopped and a moving one takes over within its own
        motion. Last, :meth:`_settle_sent_step` keeps the step from the last
        sent command inside what the core accepts.
        """
        n_arm = len(ARM_JOINTS)
        unbacked = clipped[:n_arm].astype(np.float64)
        out = self._back_off_to_spring_caps(clipped) if self._spring_caps else clipped
        offset = self._release_offset
        if offset is not None:
            prev = self._last_unbacked_arm
            if prev is not None:
                moved = np.abs(unbacked - prev)
                offset = np.sign(offset) * np.maximum(np.abs(offset) - moved, 0.0)
            if np.all(np.abs(offset) <= 1e-6):
                self._release_offset = None
            else:
                self._release_offset = offset
                out = out.copy()
                out[:n_arm] = out[:n_arm] - offset
                out[:n_arm] = np.clip(
                    out[:n_arm], self._limits_lo[:n_arm], self._limits_hi[:n_arm]
                )
        self._last_unbacked_arm = unbacked
        return self._settle_sent_step(out)

    def _settle_sent_step(self, out: np.ndarray) -> np.ndarray:
        """Keep the sent command's step within the core's ``max_step_rad``.

        The caller's command is checked against the caller's previous one
        (:meth:`motion_control`), but what reaches the core has been through
        the back-off, whose pull can change faster than the caller's target.
        The core measures each target against the last one it accepted and
        rejects (holding the arm) a step over ``max_step_rad``; every later
        target from a caller still at its own target is rejected too, so the
        arm stays frozen. A sent step over 80 % of the limit is shortened
        along the same joint-space line instead, and the next commands close
        the rest.
        """
        prev = self._last_sent_arm
        max_step = self._config.max_step_rad
        if prev is None or not math.isfinite(max_step):
            return out
        n_arm = len(ARM_JOINTS)
        step = out[:n_arm].astype(np.float64) - prev
        worst = float(np.max(np.abs(step))) if np.all(np.isfinite(step)) else 0.0
        limit = 0.8 * max_step
        if worst <= limit:
            return out
        settled = out.copy()
        settled[:n_arm] = prev + step * (limit / worst)
        return settled

    def _extra_torque(self) -> np.ndarray:
        """:attr:`extra_torque`, validated (finite, 7 long) or zeros."""
        extra = self.extra_torque
        if extra is None:
            return np.zeros(len(ARM_JOINTS))
        extra = np.asarray(extra, dtype=float).reshape(-1)[: len(ARM_JOINTS)]
        if len(extra) != len(ARM_JOINTS) or not np.all(np.isfinite(extra)):
            return np.zeros(len(ARM_JOINTS))
        return extra

    def _open_joint_tracker(self, model_dir: str) -> JointTrackerShaper:
        """Open this arm's Joint Tracker shaper from ``model_dir``.

        Errors from the shaper are not wrapped. Callers pass a folder only when
        ``ArmConfig.joint_tracker_model_dir`` is set.

        Args:
            model_dir: The model folder, ``ArmConfig.joint_tracker_model_dir``.

        Returns:
            A new shaper for this arm. It loads the models and opens its stream.
        """
        return JointTrackerShaper(
            model_dir,
            # The shaper takes its time step in seconds; the config is in Hz.
            1.0 / self._arm_config.joint_tracker_hz,
            self._send_motion_target,
            label="left" if self._is_left else "right",
            batch_size=self._arm_config.joint_tracker_batch_size,
            # With the realtime core, the shaper's thread sends each point
            # itself, on time, however busy the event loop is.
            send_now=self._send_motion_target_now,
        )

    def open_joint_tracker(self) -> JointTrackerShaper | None:
        """Open this arm's Joint Tracker shaper if it is closed.

        ``disable()`` and ``disconnect()`` close the shaper, and ``motion_control``
        reopens it, so no target goes out uncompensated. Loading the models blocks
        the calling thread, and a load error propagates.

        Returns:
            The open shaper, or ``None`` when the arm has no model folder.
        """
        model_dir = self._arm_config.joint_tracker_model_dir
        if model_dir is not None and self._joint_tracker is None:
            self._joint_tracker = self._open_joint_tracker(model_dir)
        return self._joint_tracker

    async def close_joint_tracker(self) -> None:
        """Stop the Joint Tracker worker and close its stream, if one is open.

        The arm keeps the shaper until the close finishes, so a motion_control
        during the close raises. After that, the next motion_control opens a new
        shaper, so a configured arm never sends an uncompensated target. A failure
        is logged, not raised, so torque-off and the bus close still run.
        """
        tracker = self._joint_tracker
        if tracker is None:
            return
        try:
            await tracker.aclose()
        except Exception:  # noqa: BLE001 - teardown goes on; worker is stopped
            _logger.exception(
                "%s arm: Joint Tracker did not close cleanly.",
                "left" if self._is_left else "right",
            )
        finally:
            if self._joint_tracker is tracker:
                self._joint_tracker = None

    async def motion_control(self, q: np.ndarray) -> None:
        """Send control commands to all joints concurrently.

        The 7 arm joints use IMPEDANCE control: gains (kp, kd) and friction
        parameters come from ArmConfig; feedforward torque is computed as
        gravity + friction compensation.

        The gripper uses POSITION_FORCE control: it tracks the target position
        at up to ``ArmConfig.gripper.max_speed`` (rad/s) with torque capped
        at ``ArmConfig.gripper.torque_limit`` (Nm). On the gripperless SKU
        the gripper element is ignored.

        All positions are clipped to joint limits before being sent.

        With Joint Tracker on (``ArmConfig.joint_tracker_model_dir``), the
        target is queued and this call returns before anything is sent. A
        worker then sends compensated targets ``1 / joint_tracker_hz`` seconds
        apart, whatever the call rate: the motion interpolated on that schedule,
        or, with ``ArmConfig.joint_tracker_batch_size`` above 1, in batches.

        Args:
            q: Shape (8,) array of desired positions in Joint enum order.
               Arm joints are in radians in the joint frame (0 = rest);
               gripper is normalized to [0, 1] (0.0 = closed, 1.0 = fully open).
        """
        side = "left" if self._is_left else "right"
        q = _validated_motion_target(q, label=f"{side} arm").copy()
        await self.resolve_joint_offsets()

        # Safety: reject commands with arm-joint deltas that exceed max_step_rad.
        # Deltas are frame-invariant (constant offset), so compute in joint frame.
        # The reference is the caller's last accepted command as given, before
        # the joint-limit clip and the spring-cap back-off below: those pull
        # the sent command toward the measured pose while a capped joint is
        # pressed (a box held in box mode), by up to the whole run-ahead.
        # Measured against the backed-off command, the caller's next command
        # (still at its target) read as a jump of that run-ahead, was dropped,
        # and every one after it too, since a dropped command leaves the
        # reference where it was: the arm froze until teleop restarted.
        max_step = self._config.max_step_rad
        if self._last_q_commanded is not None and max_step < float("inf"):
            gripper_i = self._gripper_i
            arm_mask = np.ones(len(q), dtype=bool)
            arm_mask[gripper_i] = False
            deltas = np.abs(q[arm_mask] - self._last_q_commanded[arm_mask])
            worst_i = int(np.argmax(deltas))
            worst_delta = float(deltas[worst_i])
            if worst_delta > max_step:
                arm_joints = [j for j in Joint if j != Joint.GRIPPER]
                joint_name = (
                    arm_joints[worst_i].name
                    if worst_i < len(arm_joints)
                    else str(worst_i)
                )
                _logger.warning(
                    "motion_control: command dropped — joint %s delta %.3f rad exceeds "
                    "max_step_rad %.3f rad",
                    joint_name,
                    worst_delta,
                    max_step,
                )
                return

        tracker = self.open_joint_tracker()
        if tracker is not None:
            # The shaper sends later, at its own rate, with a compensated target.
            # The max-step reference stays the caller's target, recorded once the
            # shaper has taken it.
            tracker.submit(q)
            self._last_q_commanded = q
            return
        await self._send_motion_target(q)
        self._last_q_commanded = q

    async def _send_motion_target(self, q: np.ndarray) -> None:
        """Convert, clip, feed forward and send one target.

        ``motion_control`` calls this directly when Joint Tracker is off. With
        Joint Tracker on, the tracker calls it with each compensated target
        whenever :meth:`_send_motion_target_now` can't send it.

        Args:
            q: Shape (8,) target in the frame and units ``motion_control`` takes.
               Not modified.
        """
        with self._send_lock:
            actions = self._compose_motion_target(q)
        if actions:
            await _await_all_hardware_actions(*actions)

    def _send_motion_target_now(self, q: np.ndarray) -> bool:
        """Send one target from any thread, if the realtime core takes it.

        In realtime-core mode the target goes out at once, without the event
        loop: Joint Tracker's own thread sends this way, on its schedule,
        while the loop is busy. Without the core, sending awaits the motors on
        the loop, so nothing is sent.

        Args:
            q: Shape (8,) target in the frame and units ``motion_control`` takes.
               Not modified.

        Returns:
            True when the target was sent; False when it must go through
            :meth:`_send_motion_target` on the event loop.
        """
        with self._send_lock:
            if self._command_sink is None:
                return False
            self._compose_motion_target(q)
        return True

    def _compose_motion_target(self, q: np.ndarray) -> list[Any] | None:
        """Convert, clip and feed forward one target, and send it to the core.

        Synchronous: in realtime-core mode the target goes to the command sink
        here and None is returned. Otherwise the motor commands are returned
        for the caller to await. The caller holds ``_send_lock``.

        Args:
            q: Shape (8,) target in the frame and units ``motion_control`` takes.
               Not modified.

        Returns:
            The motor commands to await, or None when the core took the target.
        """
        q = q.copy()
        gripper_i = self._gripper_i
        if self._has_gripper:
            q[gripper_i] = self._gripper_to_raw(float(q[gripper_i]))
        else:
            q[gripper_i] = 0.0
        clipped = np.clip(q, self._limits_lo, self._limits_hi)

        sink_mode = self._command_sink is not None
        if sink_mode:
            clipped = self._shape_sink_command(clipped)

        # Velocity feedforward via differentiation of commanded positions (rad/s),
        # and acceleration feedforward via a second pass for inertia FF (rad/s²).
        # Velocities/accelerations are frame-invariant under a constant offset,
        # so we differentiate the joint-frame ``clipped`` array directly.
        # Classic mode only: in realtime-core mode the trajectory the wire
        # carries is rendered by the core's own tracker at 240 Hz, and the
        # velocity/friction/inertia terms are computed there by applying
        # these same low-pass derivative chains to the executed tracker
        # position (this loop's 120 Hz differentiation of the pre-tracker
        # target would be out of phase with the executed motion).
        if not sink_mode:
            velocities = self._vel_diff.differentiate(list(clipped))
            accelerations = self._accel_diff.differentiate(velocities)

        # Gravity feedforward (Nm) for the seven arm joints, computed from the
        # full URDF chain so child links contribute to each parent joint's load.
        # ``arm_q`` is in joint frame, which matches the URDF convention.
        arm_q = clipped[: len(ARM_JOINTS)].astype(np.float32)
        gravity, inertia = self._gravity_comp.gravity_and_inertia_arm(
            arm_q, is_left=self._is_left
        )

        # kd_host schedule: host-side damping is only stable — and only
        # needed — where the joint's reflected inertia is high. High inertia
        # means a slow natural mode (ωn = √(kp/J), ~2.3 Hz for a hanging
        # shoulder) that the motor's lagged internal velocity estimate can't
        # damp but a ~100 Hz host loop can. As the pose moves mass onto a
        # joint's axis, J collapses, ωn rises toward the host loop rate, and
        # the one-cycle-stale host torque arrives out of phase — measured as
        # sustained jitter on shoulder_1 with the arm raised to the side
        # (kd_host=15 rang at 0.57° RMS; kd_host=0 was clean, firmware kd
        # alone handles the fast mode fine). Scale each joint's kd_host by
        # J(q)/J_ref (J_ref = per-joint max over arm shapes, see __init__),
        # capped at 1 so the configured values are never exceeded. Constant
        # damping *ratio* would only need √(J/J_ref), but the binding
        # constraint at low J is phase-lag stability, not ζ — the linear
        # taper reaches ~0 at the measured-unstable raised pose (J ratio
        # 0.02) where √ would still deliver 14% — and the two rules differ
        # by <25% at the moderate poses where damping matters.
        host_scale = np.clip(inertia.astype(np.float64) / self._inertia_ref, 0.0, 1.0)

        # Inertia-FF schedule (see __init__): rotor term constant, link term
        # tracking J(q), normalized to 1 at the rest pose where j_eff was
        # tuned. Unclipped above 1 on purpose — shoulder_3's link inertia
        # peaks with the arm extended (up to ~1.6× its rest anchor), exactly
        # where its acceleration FF is needed most.
        j_scale = (self._j_rotor + inertia.astype(np.float64)) / self._j_ff_denom

        # Host-damping band-pass centres for this cycle. Tracked joints (see
        # __init__) follow their pose-dependent impedance mode by scaling the
        # hardware-anchored rest centre by √(J_rest/J(q)) — j_scale is exactly
        # (J_rotor + J(q))/(J_rotor + J_rest). Clamped: below ~12 rad/s the
        # band starts dragging intentional motion, above 50 rad/s (~8 Hz) the
        # loop's phase budget is spent and more centre only points the damper
        # at modes it would excite.
        damp_w0 = list(self._damp_w0)
        for i in range(len(ARM_JOINTS)):
            if self._damp_w0_tracked[i]:
                damp_w0[i] = float(
                    np.clip(DAMP_BP_W0 / math.sqrt(max(j_scale[i], 1e-6)), 12.0, 50.0)
                )

        # Host damping input: fast-differentiated commanded and measured
        # velocities, band-passed at each joint's resonance (damp_w0 above).
        # The measured side differentiates the positions cached from
        # impedance feedback frames against the frames' own CAN receive
        # timestamps (jitter-free — see ``Differentiator.differentiate``).
        # Falls back to a zero damping input until every cache is filled by
        # the first set_impedance replies.
        #
        # In realtime-core mode the damping *torque* is not computed here at
        # all: damping is a phase race, and this loop's ~120 Hz sample plus
        # the socket transport put the counter-torque ~14 ms behind the
        # velocity it acts on — enough to push the shoulder burst band past
        # 90° of loop phase, where the damper pumps the mode instead of
        # damping it (the rt-teleop shaking of 2026-08-27). The core runs
        # the identical filter chain (see rust/axol-rt/src/filter.rs,
        # golden-tested against this module) at 240 Hz on the latest feedback,
        # applying the result within one core tick; this side only *schedules*
        # it, shipping the pose-scaled gain and band-pass centre/q per command.
        if not sink_mode:
            v_des_fast = self._vel_fast_diff.differentiate(list(clipped))
            try:
                pos_list: list[float] = []
                ts_list: list[float] = []
                for j in Joint:
                    motor = self.motors.get(j)
                    if motor is not None:
                        pos_list.append(motor.position)
                        ts_list.append(motor.feedback_ts)
                    else:
                        pos_list.append(0.0)
                        ts_list.append(0.0)
                v_meas_fast = self._meas_vel_diff.differentiate(pos_list, ts_list)
            except MotorError:
                v_meas_fast = list(v_des_fast)
            v_damp = self._damp_bp.update(
                [d - m for d, m in zip(v_des_fast, v_meas_fast)], w0=damp_w0
            )

        # Convert arm joints to motor frame for the impedance command.  Gripper
        # offset is 0, so its raw motor value is unchanged.
        motor_targets = clipped - self._joint_offsets

        if sink_mode:
            # Production realtime-core mode: ship RT_TARGET_FIELDS-float
            # tuples to the sink — which streams them to the Rust core that
            # owns the CAN bus. mode=1 (tracked): the core's own trapezoid
            # tracker renders the trajectory toward p_des at 240 Hz and
            # computes the velocity, friction, and inertia terms from its
            # states — t_ff here carries *gravity only* (the slow, pose-shaped
            # term this side owns). The damping coefficients and the
            # pose-scaled inertia gain are the schedule the core applies each
            # tick against its own fresh feedback (see the sink_mode comment
            # above). The last field is the per-command spring-torque cap
            # (see set_spring_caps; 0 = only the configured cap). Slot 7
            # carries the gripper's POSITION_FORCE command (motor-frame
            # target, speed limit, torque limit); zeros on the gripperless
            # SKU (the core has no gripper configured and ignores the slot).
            sink_cmds: list[tuple[float, ...]] = []
            extra = self._extra_torque()
            for i, j in enumerate(ARM_JOINTS):
                gains = getattr(self._arm_config, j.value)
                sink_cmds.append(
                    (
                        float(motor_targets[i]),
                        1.0,
                        gains.kp,
                        gains.kd,
                        float(gravity[i]) + extra[i],
                        float(host_scale[i]) * gains.kd_host,
                        damp_w0[i],
                        self._damp_q[i],
                        gains.j_eff * float(j_scale[i]),
                        self._spring_caps.get(j, 0.0),
                    )
                )
            if self._has_gripper:
                gripper_cmd = (
                    float(motor_targets[gripper_i]),
                    self._arm_config.gripper.max_speed,
                    self._arm_config.gripper.torque_limit,
                )
                sink_cmds.append(
                    gripper_cmd + (0.0,) * (RT_TARGET_FIELDS - len(gripper_cmd))
                )
            else:
                sink_cmds.append((0.0,) * RT_TARGET_FIELDS)
            self._command_sink(sink_cmds)
            self._last_sent_arm = clipped[: len(ARM_JOINTS)].astype(np.float64)
            return None

        arm_cmds: list[tuple[float, float, float, float, float]] = []
        extra = self._extra_torque()
        dither = self._dither.update(
            [getattr(self._arm_config, j.value).dither_nm for j in ARM_JOINTS],
            [getattr(self._arm_config, j.value).dither_hz for j in ARM_JOINTS],
        )
        for i, j in enumerate(ARM_JOINTS):
            gains = getattr(self._arm_config, j.value)
            f = gains.friction
            # Host damping is exactly the configured kd_host, pose-scheduled.
            # A kd beyond the firmware's range is clamped by the command
            # encoding (and warned about at construction) — it is *not*
            # rerouted into host damping: the delayed host torque is only
            # phase-safe on the slow shoulder modes, so silently converting
            # excess firmware damping into it could excite the very
            # oscillation the oversized kd was meant to kill.
            # Stiction compensation acts on the measured error (motor frame
            # on both sides); zero until the first feedback frame is cached.
            stiction = 0.0
            if gains.stiction_gain != 0.0 or gains.stiction_load_gain != 0.0:
                motor = self.motors.get(j)
                try:
                    q_meas = motor.position if motor is not None else None
                    v_meas = motor.velocity if motor is not None else 0.0
                except MotorError:
                    q_meas = None
                    v_meas = 0.0
                if q_meas is not None:
                    stiction = stiction_compensation(
                        float(motor_targets[i]) - q_meas,
                        v_meas,
                        stiction_amplitude(
                            f.fc,
                            gains.stiction_gain,
                            gains.stiction_load_gain,
                            float(gravity[i]),
                        ),
                        math.radians(gains.stiction_err_deg),
                    )
            stribeck = 0.0
            if gains.stribeck_gain != 0.0:
                motor = self.motors.get(j)
                try:
                    v_now = motor.velocity if motor is not None else 0.0
                except MotorError:
                    v_now = 0.0
                stribeck = stribeck_excess(
                    v_now,
                    stribeck_amplitude(
                        gains.stribeck_gain,
                        gains.stribeck_dfs,
                        gains.stribeck_load_gain,
                        float(gravity[i]),
                    ),
                    gains.stribeck_vs,
                )
            t_ff = (
                float(gravity[i])
                + extra[i]
                + compute_friction(
                    velocities[i], f.fc + f.fl * abs(float(gravity[i])), f.k, f.fv, f.fo
                )
                + stiction
                + stribeck
                + dither[i]
                + gains.j_eff * float(j_scale[i]) * accelerations[i]
                + float(host_scale[i]) * gains.kd_host * v_damp[i]
            )
            arm_cmds.append(
                (float(motor_targets[i]), velocities[i], gains.kp, gains.kd, t_ff)
            )

        tasks = [
            self.motors[j].set_impedance(*arm_cmds[i])
            for i, j in enumerate(ARM_JOINTS)
            if j in self.motors
        ]
        if self._has_gripper:
            tasks.append(
                self.motors[Joint.GRIPPER].set_position_force(
                    float(motor_targets[gripper_i]),
                    self._arm_config.gripper.max_speed,
                    self._arm_config.gripper.torque_limit,
                )
            )
        return tasks

    async def gravity_compensate(
        self,
        kd: float = 0.5,
        free_joints: set[Joint] | None = None,
        gripper_target: float | None = None,
    ) -> None:
        """Apply one cycle of gravity compensation.

        For each joint in ``free_joints``: send ``set_impedance(p_des=current,
        v_des=0, kp=0, kd=kd, t_ff=gravity)``. Gravity is supported by the
        feedforward torque, and ``kd`` provides a small velocity-damping term so
        motion does not feel twitchy. These joints are free to be moved by hand.

        For each arm joint *not* in ``free_joints``: send ``set_impedance``
        with the joint's configured ``kp``/``kd`` from :class:`ArmConfig` to
        hold it rigidly at the position it had at the *first* call (or at the
        moment the free-joint set last changed), with gravity feedforward.
        This lets the operator isolate one joint at a time — everything else
        stays put for testing. To re-snapshot the hold position (e.g. after
        repositioning the arm), call :meth:`reset_gravity_hold` between calls.

        The gripper is softly held at its current position regardless of
        ``free_joints`` (skipped on the gripperless SKU), unless
        ``gripper_target`` asks for a different opening.

        Requires :meth:`start_telemetry` to be active so cached positions are
        fresh.

        Args:
            kd: Velocity damping for *free* joints (Nm·s/rad). 0 lets the arm
                coast freely (may feel underdamped); 0.5 is a good starting
                point. Tune to taste.
            free_joints: Set of arm joints to gravity-compensate. ``None`` (the
                default) frees all 7 arm joints. Joints not in this set are
                held rigidly at their initial position. ``Joint.GRIPPER`` is
                ignored if present.
            gripper_target: Normalised gripper opening to drive to
                (0.0 = closed, 1.0 = fully open) at the configured torque
                limit, for flows that operate the gripper while the arm is
                hand-guided (``axol waypoints``). ``None`` (the default) holds
                wherever the gripper currently is, softly.
        """
        if self._joint_tracker is not None:
            # A target the tracker has not sent yet must not go out over the hold.
            self._joint_tracker.reset()
        await self.resolve_joint_offsets()
        free_set: frozenset[Joint] = (
            frozenset(ARM_JOINTS) if free_joints is None else frozenset(free_joints)
        )

        positions = self.positions
        arm_q = positions[: len(ARM_JOINTS)].astype(np.float32)
        gravity = self._gravity_comp.gravity_arm(arm_q, is_left=self._is_left)

        # Snapshot held positions on first call or whenever the free-joint set
        # changes; otherwise keep the original setpoint so kp can produce a
        # real restoring torque.
        if self._gc_hold_q is None or self._gc_hold_free != free_set:
            self._gc_hold_q = arm_q.copy()
            self._gc_hold_free = free_set

        # ``arm_q`` and ``_gc_hold_q`` are in joint frame; convert to motor
        # frame before sending to the impedance controller.
        arm_offsets = self._joint_offsets[: len(ARM_JOINTS)]

        arm_tuples: list[tuple[float, float, float, float, float]] = []
        for i, j in enumerate(ARM_JOINTS):
            if j in free_set:
                p_des = float(arm_q[i] - arm_offsets[i])
                kp_cmd = 0.0
                kd_cmd = kd
            else:
                p_des = float(self._gc_hold_q[i] - arm_offsets[i])
                gains = getattr(self._arm_config, j.value)
                kp_cmd = gains.kp
                kd_cmd = gains.kd
            arm_tuples.append((p_des, 0.0, kp_cmd, kd_cmd, float(gravity[i])))
        # Hold the gripper softly so it does not drift open/closed — or drive
        # it to the requested opening, at the full configured torque so it can
        # actually grasp while the arm stays hand-guidable.
        gripper_cmd: tuple[float, float, float] | None = None
        if self._has_gripper:
            gripper_i = self._gripper_i
            if gripper_target is None:
                gripper_pos = float(positions[gripper_i])
                torque = 0.5
            else:
                gripper_pos = float(np.clip(gripper_target, 0.0, 1.0))
                torque = self._arm_config.gripper.torque_limit
            gripper_pos_raw = self._gripper_to_raw(gripper_pos)
            gripper_cmd = (
                gripper_pos_raw,
                self._arm_config.gripper.max_speed,
                torque,
            )

        if self._command_sink is not None:
            # Realtime-core mode: the same tuples stream through the core
            # (which owns the bus) instead of onto the wire from here. The
            # arm tuples' second field is 0.0 = passthrough mode — p_des
            # goes to the wire as-is with v_des = 0, no tracker and no
            # friction/inertia terms (a hand-guided limp arm wants gravity
            # feedforward only), and no damping coefficients (classic
            # gravity comp runs firmware gains only), and no per-command
            # spring cap (the held joints sit on their snapshot at config
            # gains; the free ones have no spring to cap).
            sink_cmds = [t + (0.0,) * (RT_TARGET_FIELDS - len(t)) for t in arm_tuples]
            sink_cmds.append(
                gripper_cmd + (0.0,) * (RT_TARGET_FIELDS - len(gripper_cmd))
                if gripper_cmd is not None
                else (0.0,) * RT_TARGET_FIELDS
            )
            with self._send_lock:  # in order with Joint Tracker's thread
                self._command_sink(sink_cmds)
                # The core now holds this snapshot, not a teleop command: the
                # next motion_control starts the sent-command history afresh.
                self._last_sent_arm = None
                self._last_unbacked_arm = None
                self._release_offset = None
            return

        tasks = [
            self.motors[j].set_impedance(*arm_tuples[i])
            for i, j in enumerate(ARM_JOINTS)
            if j in self.motors
        ]
        if gripper_cmd is not None:
            tasks.append(self.motors[Joint.GRIPPER].set_position_force(*gripper_cmd))
        await asyncio.gather(*tasks)

    def reset_gravity_hold(self) -> None:
        """Forget the cached hold setpoint used by :meth:`gravity_compensate`.

        The next call to ``gravity_compensate`` will re-snapshot the held
        joints' positions from the current telemetry. Use this if you have
        manually repositioned the arm and want the held joints to lock in
        their new pose.
        """
        self._gc_hold_q = None
        self._gc_hold_free = None

    def reset_command_state(self) -> None:
        """Forget cached command history after an out-of-band move.

        When the arm is moved without going through :meth:`motion_control`
        (e.g. hand-guided while under :meth:`gravity_compensate`), the cached
        ``_last_q_commanded`` and the velocity/accel differentiators no longer
        reflect the real pose. Left stale, the next ``motion_control`` command
        would be measured against the old setpoint: the max-step safety check
        could reject the first waypoint, and the velocity/accel feedforward
        would spike on a phantom jump.

        Calling this clears that history so the next ``motion_control`` is
        treated like the first command after :meth:`connect` — the max-step
        check is skipped and the differentiators restart from zero. Pair it
        with :meth:`reset_gravity_hold` when handing control back after a
        manual reposition.
        """
        self._last_q_commanded = None
        self._last_sent_arm = None
        self._last_unbacked_arm = None
        self._release_offset = None
        if self._joint_tracker is not None:
            self._joint_tracker.reset()
        n = len(list(Joint))
        self._vel_diff = Differentiator(n=n)
        self._accel_diff = Differentiator(n=n)
        self._vel_fast_diff = Differentiator(n=n, cutoff=VEL_CUTOFF_FREQ)
        self._meas_vel_diff = Differentiator(n=n, cutoff=VEL_CUTOFF_FREQ)
        self._damp_bp = BandPass(n=n, w0=self._damp_w0, q=self._damp_q)
        self._dither = TorqueDither(len(ARM_JOINTS))

    def torque_residuals(self) -> np.ndarray:
        """Measured minus model-gravity torque per arm joint, shape (7,).

        Both terms are evaluated at the cached measured positions, so during
        slow, quasi-static moves the residual background is just friction
        plus tracking effort; unexpected contact (a gripper still hooked on
        the scene, an operator grabbing the arm) shows up as a residual well
        above that background. Units are the motor's reported torque units
        (Nm on Damiao). Entries are in :data:`ARM_JOINTS` order; the gripper
        is excluded (position-force mode — its torque tracks grasp effort,
        not contact). Requires fresh feedback (telemetry or streaming
        commands, whose replies refresh the position/torque cache).
        """
        positions = self.positions
        arm_q = positions[: len(ARM_JOINTS)].astype(np.float32)
        gravity = self._gravity_comp.gravity_arm(arm_q, is_left=self._is_left)
        tau = self.torques[: len(ARM_JOINTS)].astype(np.float32)
        return tau - gravity


class AxolHardware(RobotBase):
    """Dual-arm Axol hardware interface, driven directly from Python.

    Internal — the public robot object is :class:`almond_axol.robot.Axol`,
    which owns one of these and exposes the same methods. Use this class
    directly only from package tooling that must send CAN from Python on a
    quiet bus (calibration, register-level diagnostics).

    Opens one CAN bus per arm and constructs all 16 motor drivers on entry
    (14 on the gripperless SKU, ``config.has_gripper = False``).
    Use as an async context manager to ensure the buses are cleanly shut down.

        async with AxolHardware() as axol:
            await axol.enable()
            await axol.start_telemetry(500)  # 500 Hz

            # control loop — instant, no await
            pos_l, pos_r = axol.left.positions, axol.right.positions

            await axol.motion_control(left=np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]))

    Startup code never needs to know the robot's state: ``enable()`` is
    idempotent per motor — joints still holding from a previous session (it
    died or disconnected while live) are kept holding with reads only, and
    everything else gets the full bring-up, finishing with the arms actively
    holding their measured pose. :meth:`connect` opens the buses without
    touching motor state, for inspecting a robot of unknown state first
    (:meth:`get_holding`, :meth:`get_positions`, ...):

        axol = AxolHardware()
        await axol.connect()      # open buses; inspect freely, nothing actuated
        await axol.enable()       # holding joints kept holding; cold joints brought up
        pos_l, pos_r = await axol.get_positions()
        # ... resume motion_control from the measured pose ...
        await axol.disconnect()   # exit, leaving torque as-is

    Pass ``enable(hold=False)`` to leave freshly brought-up joints limp, for
    flows that manage control modes themselves (:meth:`set_control_mode` —
    note it reboots MyActuator motors, so never switch modes on a loaded
    arm). A process that must not actuate anything can ``connect()``, check
    :meth:`get_holding`, and only proceed to ``enable()`` when every joint
    is already holding.

    Attributes:
        left:  AxolArm for the left arm.
        right: AxolArm for the right arm.

    Args:
        config:        Dual-arm gains config. Left and right arm gains are specified
                       independently; the right arm defaults to the left with gravity
                       mirrored for shoulder_2 and elbow. ``None`` (default)
                       loads the robot's shared settings — the same
                       ``~/.almond/settings.json`` the control panel and CLI
                       use — over the calibrated defaults.
        left_channel:  SocketCAN interface name for the left arm.
        right_channel: SocketCAN interface name for the right arm.
        left_joints:   Joints with a motor on the left bus (default: the full arm).
        right_joints:  Joints with a motor on the right bus (default: the full arm).
    """

    def __init__(
        self,
        config: AxolConfig | None = None,
        left_channel: str | None = SHARED,
        right_channel: str | None = SHARED,
        left_joints: Iterable[Joint] | None = None,
        right_joints: Iterable[Joint] | None = None,
    ) -> None:
        """Construct the dual-arm interface.

        CAN buses and motors are created but not started; call ``enable()``
        or use the class as an async context manager to bring up hardware.

        With no arguments the robot is configured exactly as the control
        panel and the ``axol`` CLI would configure it: ``config`` and the
        channels come from the shared settings file
        (``~/.almond/settings.json``; see :mod:`almond_axol.settings`), so
        stiffness, per-joint gains, link masses and CAN adapters saved once
        apply here too. Pass any argument explicitly to override it.

        Args:
            config:        Per-joint gains, friction parameters, and gripper
                           config. ``None`` loads the shared settings over the
                           calibrated defaults (:func:`almond_axol.settings.
                           shared_axol_config`); ``AxolConfig()`` is the bare
                           calibrated defaults.
            left_channel:  SocketCAN interface name for the left arm, or ``None``
                           to omit it. Defaults to the shared
                           ``robot.left_channel`` setting.
            right_channel: SocketCAN interface name for the right arm, or ``None``
                           to omit it. Defaults to the shared
                           ``robot.right_channel`` setting.
            left_joints:   Restrict the left arm to the joints actually on its
                           bus (a partial bench arm); ``None`` is the full arm.
                           See :class:`AxolArm`.
            right_joints:  Same for the right arm.
        """
        if config is None or left_channel is SHARED or right_channel is SHARED:
            from ..settings import load_store, shared_axol_config

            store = load_store()
            if config is None:
                config = shared_axol_config(store)
            if left_channel is SHARED or right_channel is SHARED:
                shared_left, shared_right = store.can_channels()
                if left_channel is SHARED:
                    left_channel = shared_left
                if right_channel is SHARED:
                    right_channel = shared_right
        if left_channel is None and right_channel is None:
            raise ValueError(
                "At least one of left_channel or right_channel must be specified."
            )
        if (
            left_channel is not None
            and right_channel is not None
            and left_channel == right_channel
        ):
            raise ValueError(
                "left_channel and right_channel must name different CAN "
                "interfaces; both arms reuse the same motor IDs"
            )

        # Bake stiffness into the per-joint gains exactly once, here at the
        # single robot-construction boundary. ``resolved()`` is idempotent,
        # so this is safe even if the caller already resolved the config.
        config = config.resolved()

        self._gravity_comp = GravityCompensator(config)

        if left_channel is not None:
            self._left_bus = CanBus(left_channel)
            self.left = AxolArm(
                self._left_bus,
                config,
                self._gravity_comp,
                is_left=True,
                joints=left_joints,
            )
        else:
            self.left = None

        if right_channel is not None:
            self._right_bus = CanBus(right_channel)
            self.right = AxolArm(
                self._right_bus,
                config,
                self._gravity_comp,
                is_left=False,
                joints=right_joints,
            )
        else:
            self.right = None

        # A failed torque-off or bus close must remain retryable.  In
        # particular, never close either bus after an unverified motor disable:
        # retaining both transports is the only way to retry safely.
        self._shutdown_pending = False
        # True only after disable() has verified an arm-wide torque-off. A
        # failed enable() never sets it: its rollback covers only the motors
        # that transaction brought up, while disable() is the documented
        # torque-off for every motor on both arms — including joints left
        # holding by a previous session that the failed enable() attached to.
        self._motors_disabled = False
        # Entry-cold motors of a failed coordinated enable that did not
        # confirm rollback. While set, the robot is in shutdown-pending state:
        # connect()/enable()/disconnect() refuse until disable() verifies
        # torque-off (arm-wide, which covers these motors) and clears it.
        self._startup_rollback_pending: list[tuple[str, Motor]] | None = None

    # ------------------------------------------------------------------ #
    # Polling                                                              #
    # ------------------------------------------------------------------ #

    async def start_telemetry(self, hz: float, *, torque: bool = False) -> None:
        """Start background telemetry polling on both arms at the given frequency.

        Args:
            hz:     Poll frequency in Hz.
            torque: If True, also fetch and cache torque each cycle.
        """
        tasks = []
        if self.left is not None:
            tasks.append(self.left.start_telemetry(hz, torque=torque))
        if self.right is not None:
            tasks.append(self.right.start_telemetry(hz, torque=torque))
        await asyncio.gather(*tasks)

    async def stop_telemetry(self) -> None:
        """Stop the background telemetry polling loop on both arms."""
        tasks = []
        if self.left is not None:
            tasks.append(self.left.stop_telemetry())
        if self.right is not None:
            tasks.append(self.right.stop_telemetry())
        await asyncio.gather(*tasks)

    async def wait_for_telemetry(self, timeout: float = 5.0) -> None:
        """Block until every motor on both arms has reported at least one position.

        Call after :meth:`start_telemetry` and before the first read of the
        cached ``positions``.

        Args:
            timeout: Maximum time to wait (s) before raising MotorError.
        """
        tasks = []
        if self.left is not None:
            tasks.append(self.left.wait_for_telemetry(timeout))
        if self.right is not None:
            tasks.append(self.right.wait_for_telemetry(timeout))
        await asyncio.gather(*tasks)

    # ------------------------------------------------------------------ #
    # Arm-wide commands                                                    #
    # ------------------------------------------------------------------ #

    async def connect(self, *, purge_stale: bool = True) -> None:
        """Open the CAN buses without touching motor state.

        Purely the transport step: after this, every read API works —
        :meth:`get_holding`, :meth:`get_positions`, :meth:`get_error_codes`,
        temperatures, … — so a process that starts with no knowledge of the
        robot's state can inspect it before deciding to act. Nothing is
        actuated and no frame that could affect torque is sent.

        The typical startup is ``connect()``, optional inspection, then
        :meth:`enable` — which is idempotent and never drops joints that are
        already holding. Calling ``connect()`` first is optional:
        :meth:`enable` opens the buses itself.

        Each bus is an ``axol-rt proxy`` child process of *this* Python
        process — not a system daemon. It is spawned here and reaped by
        :meth:`disconnect` / :meth:`disable`; ``axol-rt`` absent from ``ps``
        just means no bus is open. Startup spawns the process and waits for
        its ready handshake, so it takes a moment: motor I/O issued from
        another task before this coroutine has returned fails with a
        "CAN bus ... is still starting" error. Only the ``AxolHardware``-level
        methods open buses; the per-arm :meth:`AxolArm.enable` /
        :meth:`AxolArm.disable` assume the bus is already open, so a
        controller that toggles arms individually must await ``connect()``
        (idempotent — safe to call again) before its first per-arm call.

        Args:
            purge_stale: Whether to prepare the interfaces before opening:
                         update the arm hub's firmware if it is outdated and
                         clear frames a dead bus left queued (see
                         :meth:`_prepare_can_interfaces`). Pass ``False``
                         only when the interfaces are not this call's to
                         flap — the realtime core owns them, or a caller
                         purged already before handing them over — which is
                         what ``almond_axol.rt.robot.Axol`` does around the
                         core's bring-up and startup rollback.
        """
        if self._shutdown_pending:
            raise MotorError(
                "robot shutdown is incomplete; retry disable before reconnecting"
            )
        if purge_stale:
            await self._prepare_can_interfaces()
        bus_tasks = []
        if self.left is not None:
            bus_tasks.append(self._left_bus.start())
        if self.right is not None:
            bus_tasks.append(self._right_bus.start())
        await _await_all_hardware_actions(*bus_tasks)

    def _can_channels(self) -> list[str]:
        """The interfaces of the arms this robot drives."""
        return [
            bus.channel
            for arm, bus in (
                (self.left, getattr(self, "_left_bus", None)),
                (self.right, getattr(self, "_right_bus", None)),
            )
            if arm is not None and bus is not None
        ]

    async def _prepare_can_interfaces(self) -> None:
        """Ready the arm interfaces for a bring-up while nobody owns them.

        Two steps that both need the interfaces free, in order:

        1. :func:`almond_axol.hub.ensure_hub_firmware` — reflash the arm hub
           when it runs older firmware than this package ships. Its firmware
           decides whether a command parked behind a dead bus can reach the
           motors when they are powered back on, so a robot must not keep
           running an old build. Normally one sysfs read per hub.
        2. :meth:`_purge_stale_can_queues`.

        Raises:
            MotorError: A hub flash left the buses unusable, or a poisoned
                queue could not be cleared.
        """
        from ..hub import HubFirmwareError, ensure_hub_firmware

        channels = self._can_channels()
        if channels:
            try:
                await asyncio.to_thread(ensure_hub_firmware, channels)
            except HubFirmwareError as exc:
                raise MotorError(f"Axol hub firmware update failed: {exc}") from exc
        await self._purge_stale_can_queues()

    async def _purge_stale_can_queues(self) -> None:
        """Drop frames a dead bus left queued, before anything can enable motors.

        Losing motor power mid-command (the e-stop) fills the kernel TX queue:
        nothing ACKs, so up to ``txqueuelen`` position commands pile up on the
        interface instead of reaching the wire. They outlive the session that
        sent them — the queue belongs to the interface, not to the socket or
        the process — and the instant the motors are powered back up and
        enabled the kernel flushes the lot. The arm snaps to whatever those
        frames encode: the target it was *commanded* as power died, not the
        pose it sagged to afterwards, which is why the jerk goes somewhere the
        operator never left the robot.

        Must run on a bus nobody owns: it flaps the interface. That is why
        :meth:`connect` takes ``purge_stale``, and why the realtime path
        (``almond_axol.rt.robot.Axol._enable``) calls this itself *before*
        handing the interfaces to the core rather than relying on the
        ``connect()`` it performs afterwards.

        The realtime core purges the queue as soon as it declares a stall
        (``purge_tx_queue`` in ``rust/axol-rt/src/safety.rs``), so this is
        normally a no-op costing one ``tc`` read per bus. It catches what that
        cannot: a purge that could not escalate, a session killed before the
        stall was declared, or the host losing the robot's whole supply.

        Raises:
            MotorError: If a poisoned queue could not be cleared. Enabling
                into it is precisely the failure being prevented, so the
                connection fails instead.
        """
        from ..cli.can.setup import purge_stale_tx

        channels = self._can_channels()
        if not channels:
            return
        try:
            purged = await asyncio.to_thread(purge_stale_tx, channels)
        except RuntimeError as exc:
            raise MotorError(str(exc)) from exc
        if purged:
            _logger.warning(
                "purged stale CAN frames queued on %s before bring-up — motor "
                "power was cut while commands were in flight (e-stop?); they "
                "would have replayed on enable",
                ", ".join(purged),
            )

    async def enable(self, hold: bool = True) -> None:
        """Start CAN buses and bring every motor up, never dropping held joints.

        Idempotent per motor: joints still enabled and holding from a
        previous session (it died or disconnected while live) are attached to
        with reads only and keep holding their pose — including a gripper
        keeping its grasp — while cold motors get the full bring-up. Startup
        code therefore doesn't need to know the robot's state; ``enable()``
        converges holding, torque-off, and mixed robots alike. To force a
        fresh bring-up of a live robot, call :meth:`disable` first.

        With ``hold=True`` (the default) the robot finishes actively holding
        its measured pose ("enabled" means holding). Pass ``hold=False`` to
        leave freshly brought-up joints enabled but limp, for flows that
        manage control modes themselves. See :meth:`AxolArm.enable` for
        details and failure modes.
        """
        await self.connect()
        # From here on motor state is no longer known to be off: the robot may
        # already be holding from a previous session and this call may bring
        # more joints up. Only a verified disable() sets the flag again.
        self._motors_disabled = False

        arms = [
            (side, arm)
            for side, arm in (("left", self.left), ("right", self.right))
            if arm is not None
        ]
        # Snapshot both arms before either can actuate. These exact snapshots
        # define the transaction: a peer failure rolls back every motor that
        # was cold at entry while never dropping a pre-existing hold.
        prepared_results = await asyncio.gather(
            *(arm._prepare_enable_state() for _, arm in arms),
            return_exceptions=True,
        )
        prepared: list[tuple[str, AxolArm, list[Joint], list[Joint]]] = []
        for (side, arm), result in zip(arms, prepared_results):
            if isinstance(result, BaseException):
                # No arm has actuated yet, so there is nothing to roll back.
                # Motor state is left exactly as found: disconnect() keeps any
                # pre-existing hold, while disable() still torques off every
                # motor on both arms as documented.
                raise result
            held, cold = result
            prepared.append((side, arm, held, cold))

        try:
            await _await_all_hardware_actions(
                *(
                    arm._enable_from_holding_state(held, cold, hold=hold)
                    for _, arm, held, cold in prepared
                )
            )
        except BaseException as setup_error:
            rollback_motors = [
                (f"{side}.{joint.value}", arm.motors[joint])
                for side, arm, _, cold in prepared
                for joint in cold
            ]
            cleanup_failures = await _rollback_newly_enabled_motors(
                rollback_motors, setup_error
            )
            for side, arm, _, cold in prepared:
                if cold:
                    try:
                        arm.reset_command_state()
                    except BaseException as state_error:
                        setup_error.add_note(
                            f"Could not reset {side} arm command history after "
                            "startup rollback: "
                            f"{type(state_error).__name__}: {state_error}"
                        )
            if cleanup_failures:
                # Retain both buses and block another enable/disconnect until
                # disable() verifies torque-off for the uncertain motor set.
                self._startup_rollback_pending = [
                    (label, motor) for label, motor, _ in cleanup_failures
                ]
                self._shutdown_pending = True
            else:
                # All entry-cold motors are off; the pre-held motors keep
                # holding. Nothing is marked disabled: only this transaction's
                # own motors were rolled back, so a caller's disable() must
                # still torque off both arms in full rather than merely close
                # the buses and abandon the held joints.
                self._startup_rollback_pending = None
            raise
        self._startup_rollback_pending = None

    async def disconnect(self) -> None:
        """Close the CAN buses, leaving motor torque exactly as it is.

        The counterpart to :meth:`connect` — ends this process's session
        without torquing off, so holding arms keep holding their pose and a
        later process can reconnect and :meth:`enable` again. Telemetry is
        stopped first. Use :meth:`disable` instead to torque off.
        """
        if self._shutdown_pending:
            raise MotorError(
                "robot shutdown is incomplete; retry disable before disconnecting"
            )
        tasks = []
        if self.left is not None:
            tasks.append(self.left.stop_telemetry())
            tasks.append(self.left.close_joint_tracker())
        if self.right is not None:
            tasks.append(self.right.stop_telemetry())
            tasks.append(self.right.close_joint_tracker())
        stop_error: BaseException | None = None
        try:
            await _await_all_hardware_actions(*tasks)
        except BaseException as exc:
            stop_error = exc

        close_tasks = []
        if self.left is not None:
            close_tasks.append(self._left_bus.close())
        if self.right is not None:
            close_tasks.append(self._right_bus.close())
        try:
            await _await_all_hardware_actions(*close_tasks)
        except BaseException as close_error:
            if stop_error is not None:
                close_error.add_note(
                    "telemetry shutdown also failed: "
                    f"{type(stop_error).__name__}: {stop_error}"
                )
            raise
        if stop_error is not None:
            raise stop_error

    async def disable(self) -> None:
        """Disable every motor, then close both CAN buses.

        This is the torque-off for every motor on both arms, unconditionally —
        including joints that were already holding from a previous session
        and joints whose bring-up failed part-way through :meth:`enable`. A
        failed ``enable()`` only rolls back the motors it brought up itself,
        so a caller's cleanup must reach here to leave no arm torqued with
        nobody supervising it. Use :meth:`disconnect` to keep a hold instead.

        If any arm cannot verify torque-off, both buses remain open so the
        caller can retry.  Once torque-off has been verified, a close failure
        is likewise retained and retryable without sending motor commands over
        a bus that may already have closed successfully.

        An arm whose motors have all gone silent is the one unconfirmed
        torque-off that is not uncertain: its power is off (the e-stop), so
        there is no torque left to own.  That arm is logged as unpowered and
        the buses close normally; an arm with a motor still answering keeps
        raising, so a live motor refusing to disable still locks the hardware.
        """
        self._shutdown_pending = True
        telemetry_tasks = []
        if self.left is not None:
            telemetry_tasks.append(self.left.stop_telemetry())
        if self.right is not None:
            telemetry_tasks.append(self.right.stop_telemetry())
        telemetry_results = await asyncio.gather(
            *telemetry_tasks, return_exceptions=True
        )
        telemetry_failures = [
            result for result in telemetry_results if isinstance(result, BaseException)
        ]

        motor_failures: list[BaseException] = []
        if not self._motors_disabled:
            # Arm-wide torque-off. This also covers the entry-cold motors of a
            # failed enable() whose rollback did not confirm
            # (_startup_rollback_pending): every motor on each arm is
            # commanded, so a verified pass here settles them too.
            arms: list[tuple[str, AxolArm, CanBus]] = []
            if self.left is not None:
                arms.append(("left", self.left, self._left_bus))
            if self.right is not None:
                arms.append(("right", self.right, self._right_bus))
            results = await asyncio.gather(
                *(arm.disable() for _, arm, _ in arms), return_exceptions=True
            )
            motor_failures = []
            for (side, arm, bus), result in zip(arms, results):
                if not isinstance(result, BaseException):
                    continue
                if await _arm_is_unpowered(arm, bus):
                    _logger.warning(
                        "%s arm did not confirm torque-off and no motor answers "
                        "on its bus — the arm is unpowered (e-stop?), so its "
                        "torque is already gone: %s",
                        side,
                        result,
                    )
                    continue
                motor_failures.append(result)
            if not motor_failures:
                self._motors_disabled = True
                self._startup_rollback_pending = None
            else:
                startup_pending = getattr(self, "_startup_rollback_pending", None)
                if startup_pending:
                    labels = ", ".join(label for label, _ in startup_pending)
                    motor_failures[0].add_note(
                        f"startup rollback is still unconfirmed for: {labels}"
                    )

        if motor_failures:
            if telemetry_failures:
                motor_failures[0].add_note(
                    "telemetry shutdown also failed: "
                    f"{type(telemetry_failures[0]).__name__}: "
                    f"{telemetry_failures[0]}"
                )
            raise motor_failures[0]
        if telemetry_failures:
            raise telemetry_failures[0]

        close_tasks = []
        if self.left is not None:
            close_tasks.append(self._left_bus.close())
        if self.right is not None:
            close_tasks.append(self._right_bus.close())
        closed = await asyncio.gather(*close_tasks, return_exceptions=True)
        close_failures = [
            result for result in closed if isinstance(result, BaseException)
        ]
        if close_failures:
            raise close_failures[0]
        self._motors_disabled = False
        self._shutdown_pending = False

    async def clear_errors(self) -> None:
        """Clear latched error flags on both arms."""
        tasks = []
        if self.left is not None:
            tasks.append(self.left.clear_errors())
        if self.right is not None:
            tasks.append(self.right.clear_errors())
        await asyncio.gather(*tasks)

    async def set_control_mode(self, mode: ControlMode) -> None:
        """Set the control mode on all motors on both arms.

        WARNING: MyActuator motors reboot to switch modes (torque off ~2 s)
        — never call this while the arms are holding a load; they will fall.
        Bring the robot to rest first (or use ``enable(hold=False)`` in
        flows that manage modes themselves).

        Args:
            mode: Desired control mode.
        """
        tasks = []
        if self.left is not None:
            tasks.append(self.left.set_control_mode(mode))
        if self.right is not None:
            tasks.append(self.right.set_control_mode(mode))
        await asyncio.gather(*tasks)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    async def _gather_pair(left_coro, right_coro) -> tuple:
        """Run up to two coroutines concurrently; pass ``None`` to skip an arm."""
        coros = [c for c in (left_coro, right_coro) if c is not None]
        results = list(await asyncio.gather(*coros))
        left = results.pop(0) if left_coro is not None else None
        right = results.pop(0) if right_coro is not None else None
        return left, right

    # ------------------------------------------------------------------ #
    # Getters                                                              #
    # ------------------------------------------------------------------ #

    async def get_positions(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return joint positions (rad) for both arms as (left, right).

        Each array is shape (8,) in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_positions() if self.left is not None else None,
            self.right.get_positions() if self.right is not None else None,
        )

    async def get_velocities(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return shaft velocity (rad/s) for both arms as (left, right).

        Each array is shape (8,) in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_velocities() if self.left is not None else None,
            self.right.get_velocities() if self.right is not None else None,
        )

    async def get_torques(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return torque estimates for both arms as (left, right).

        Each array is shape (8,) in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_torques() if self.left is not None else None,
            self.right.get_torques() if self.right is not None else None,
        )

    async def get_temperatures(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return motor temperatures (°C) for both arms as (left, right).

        Each array is shape (8,) in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_temperatures() if self.left is not None else None,
            self.right.get_temperatures() if self.right is not None else None,
        )

    async def get_voltages(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return bus voltages (V) for both arms as (left, right).

        Each array is shape (8,) in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_voltages() if self.left is not None else None,
            self.right.get_voltages() if self.right is not None else None,
        )

    async def get_error_codes(
        self,
    ) -> tuple[list[MotorStatus] | None, list[MotorStatus] | None]:
        """Return MotorStatus for both arms as (left, right).

        Each list is in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_error_codes() if self.left is not None else None,
            self.right.get_error_codes() if self.right is not None else None,
        )

    async def get_holding(self) -> tuple[list[bool] | None, list[bool] | None]:
        """Return each motor's enabled-and-holding state as (left, right).

        Read-only — safe on a robot of unknown state, e.g. right after
        :meth:`connect`, to inspect before deciding to act. Each list is in
        Joint enum order (gripper entry omitted on the gripperless SKU), or
        ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_holding() if self.left is not None else None,
            self.right.get_holding() if self.right is not None else None,
        )

    async def get_gains(
        self,
    ) -> tuple[list[MotorGains] | None, list[MotorGains] | None]:
        """Return PID gains for both arms as (left, right).

        Each list is in Joint enum order, or ``None`` if that arm is absent.
        """
        return await self._gather_pair(
            self.left.get_gains() if self.left is not None else None,
            self.right.get_gains() if self.right is not None else None,
        )

    # ------------------------------------------------------------------ #
    # Setters                                                              #
    # ------------------------------------------------------------------ #

    async def set_gains(
        self,
        left: dict[Joint, MotorGains] = {},
        right: dict[Joint, MotorGains] = {},
    ) -> None:
        """Write PID gains to the specified joints on both arms."""
        tasks = []
        if left and self.left is not None:
            tasks.append(self.left.set_gains(left))
        if right and self.right is not None:
            tasks.append(self.right.set_gains(right))
        if tasks:
            await asyncio.gather(*tasks)

    async def set_zero_position(
        self,
        left: list[Joint] | None = None,
        right: list[Joint] | None = None,
    ) -> None:
        """Save the current shaft position as the encoder zero for the specified joints.

        The encoder zero is calibrated at each joint's mechanical end stop, not
        at the rest position; per-joint offsets keep the public API in joint
        frame (``0`` = rest).

        Args:
            left:  Joints on the left arm to zero. ``None`` skips the arm.
            right: Joints on the right arm to zero. ``None`` skips the arm.
        """
        tasks = []
        if left is not None and self.left is not None:
            tasks.append(self.left.set_zero_position(left))
        if right is not None and self.right is not None:
            tasks.append(self.right.set_zero_position(right))
        if tasks:
            await asyncio.gather(*tasks)

    async def set_acceleration(
        self,
        left: dict[Joint, float] = {},
        right: dict[Joint, float] = {},
    ) -> None:
        """Set per-joint acceleration ramps (rad/s²) on both arms.

        Args:
            left:  Joint → acceleration (rad/s²) for the left arm. ``None`` skips.
            right: Same for the right arm.
        """
        tasks = []
        if left and self.left is not None:
            tasks.append(self.left.set_acceleration(left))
        if right and self.right is not None:
            tasks.append(self.right.set_acceleration(right))
        if tasks:
            await asyncio.gather(*tasks)

    async def set_positions_velocity(
        self,
        left: np.ndarray | None = None,
        right: np.ndarray | None = None,
        max_speed: float = 0.0,
    ) -> None:
        """Command joint positions (rad) via the motor's built-in position controller.

        Args:
            left:      Shape (8,) array of target positions (rad) in Joint enum order.
                       ``None`` skips the arm.
            right:     Same for the right arm.
            max_speed: Maximum speed (rad/s). 0.0 uses the motor's default.
        """
        tasks = []
        if left is not None and self.left is not None:
            tasks.append(self.left.set_position_velocity(left, max_speed))
        if right is not None and self.right is not None:
            tasks.append(self.right.set_position_velocity(right, max_speed))
        if tasks:
            await asyncio.gather(*tasks)

    async def set_velocity(
        self,
        left: np.ndarray | None = None,
        right: np.ndarray | None = None,
    ) -> None:
        """Command target velocities (rad/s) on both arms concurrently.

        Args:
            left:  Shape (8,) array of target velocities (rad/s). ``None`` skips the arm.
            right: Same for the right arm.
        """
        tasks = []
        if left is not None and self.left is not None:
            tasks.append(self.left.set_velocity(left))
        if right is not None and self.right is not None:
            tasks.append(self.right.set_velocity(right))
        if tasks:
            await asyncio.gather(*tasks)

    async def motion_control(
        self,
        left: np.ndarray | None = None,
        right: np.ndarray | None = None,
    ) -> None:
        """Send control commands to both arms concurrently.

        Arm joints use IMPEDANCE control; the gripper uses POSITION_FORCE control.
        See ``AxolArm.motion_control`` for full details.

        Args:
            left:  Shape (8,) array of target positions for the left arm
                   (arm joints in rad, gripper in [0, 1]).  ``None`` skips.
            right: Same for the right arm.
        """
        targets: list[tuple[AxolArm, np.ndarray]] = []
        if left is not None and self.left is not None:
            targets.append(
                (self.left, _validated_motion_target(left, label="left arm"))
            )
        if right is not None and self.right is not None:
            targets.append(
                (self.right, _validated_motion_target(right, label="right arm"))
            )
        if targets:
            await _await_all_hardware_actions(
                *(arm.motion_control(q) for arm, q in targets)
            )

    async def gravity_compensate(
        self,
        kd: float = 0.5,
        free_joints: set[Joint] | None = None,
        gripper_targets: tuple[float | None, float | None] | None = None,
    ) -> None:
        """Put both arms into gravity-compensation mode for one cycle.

        Joints in ``free_joints`` are sent ``set_impedance`` with ``kp=0``,
        ``kd=kd``, and a feedforward torque equal to the model-predicted
        gravity (free to move by hand). Joints *not* in ``free_joints`` are
        held rigidly at their current position using their configured
        ``ArmConfig`` gains, with gravity feedforward. ``free_joints=None``
        frees all 7 arm joints on each side. The grippers are softly held at
        their current positions unless ``gripper_targets`` asks otherwise.

        Telemetry must be active (positions are read from the cache) — call
        :meth:`start_telemetry` before driving this in a loop.

        Args:
            kd: Velocity damping coefficient for *free* joints (Nm·s/rad).
                Tune to taste; ``0.5`` is a reasonable starting point.
            free_joints: Set of arm joints to gravity-compensate. ``None`` (the
                default) frees every arm joint. Joints not in this set are
                held in place. The same filter is applied to both arms.
            gripper_targets: ``(left, right)`` normalised openings (0.0 =
                closed, 1.0 = open) to drive each gripper to instead of
                holding it where it is; ``None`` for either side holds that
                one. Lets a flow grasp with one arm while the other stays
                free (``axol waypoints``).
        """
        left_target, right_target = gripper_targets or (None, None)
        tasks = []
        if self.left is not None:
            tasks.append(self.left.gravity_compensate(kd, free_joints, left_target))
        if self.right is not None:
            tasks.append(self.right.gravity_compensate(kd, free_joints, right_target))
        if tasks:
            await asyncio.gather(*tasks)

    def reset_gravity_hold(self) -> None:
        """Re-snapshot the held setpoint on both arms' :meth:`gravity_compensate`."""
        if self.left is not None:
            self.left.reset_gravity_hold()
        if self.right is not None:
            self.right.reset_gravity_hold()

    def set_payload(
        self,
        side: PayloadSide,
        mass: float,
        com: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Tell the gravity model what the gripper is holding.

        See :meth:`almond_axol.robot.Axol.set_payload` for the full contract.
        Pure model state — no CAN traffic — so it is safe at any time,
        enabled or not; it takes effect on the next control cycle.
        """
        for is_left in payload_sides(side):
            self._gravity_comp.set_payload(mass, com, is_left=is_left)

    def payload(self, side: PayloadSide) -> tuple[float, np.ndarray]:
        """The payload set on one arm: ``(mass_kg, com_m)`` in the gripper frame."""
        if side == "both":
            raise ValueError("payload() reads one arm: pass 'left' or 'right'")
        (is_left,) = payload_sides(side)
        return self._gravity_comp.payload(is_left=is_left)

    def reset_command_state(self) -> None:
        """Clear cached command history on both arms after an out-of-band move.

        See :meth:`AxolArm.reset_command_state`. Call this after hand-guiding
        the arms (e.g. under :meth:`gravity_compensate`) and before resuming
        :meth:`motion_control`, so the return-to-pose command is not rejected
        by the max-step safety check.
        """
        if self.left is not None:
            self.left.reset_command_state()
        if self.right is not None:
            self.right.reset_command_state()

    def set_spring_caps(self, caps: Mapping[Joint, float] | None) -> None:
        """Set the live per-joint spring-torque caps on both arms.

        See :meth:`AxolArm.set_spring_caps`; ``None`` clears them.
        """
        before = {
            side: dict(arm.spring_caps)
            for side, arm in (("left", self.left), ("right", self.right))
            if arm is not None
        }
        for arm in (self.left, self.right):
            if arm is not None:
                arm.set_spring_caps(caps)
        after = {
            side: dict(arm.spring_caps)
            for side, arm in (("left", self.left), ("right", self.right))
            if arm is not None
        }
        if after != before:
            shown = next(iter(after.values()), {})
            _logger.info(
                "spring caps: %s",
                ", ".join(f"{j.name.lower()} {c:g} Nm" for j, c in shown.items())
                or "none",
            )

    def torque_residuals(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Per-arm measured-minus-gravity torques, ``(left, right)``.

        Each present arm contributes a shape ``(7,)`` array in
        :data:`ARM_JOINTS` order (``None`` for an absent arm). See
        :meth:`AxolArm.torque_residuals` for semantics; reads only the
        telemetry cache, so it costs no CAN traffic.
        """
        left = self.left.torque_residuals() if self.left is not None else None
        right = self.right.torque_residuals() if self.right is not None else None
        return left, right
