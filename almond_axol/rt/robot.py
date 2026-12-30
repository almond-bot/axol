"""``Axol`` — the Axol robot, with its control loop in the Rust realtime core.

This is the production robot object (re-exported as
:class:`almond_axol.robot.Axol`). Its public surface is the classic one —
``connect`` / ``enable`` / ``disable`` / ``disconnect``, the ``get_*`` /
``set_*`` register calls, telemetry, ``motion_control`` — and it owns the
low-level :class:`~almond_axol.robot.axol.AxolHardware` (buses, motors,
model math) as an implementation detail. What changed is behind the scenes:
while enabled, the CAN buses are owned by the ``axol-rt`` subprocess:

- ``enable()`` runs the split bring-up: the core resets the *cold* motors
  (prep — joints already enabled and holding are left untouched, exactly
  as the classic idempotent enable attaches to them), then Python resolves
  joint offsets and MyActuator decode ranges through a Rust maintenance
  proxy. That proxy exits before the realtime core enables
  and holds, making the core the sole CAN owner while armed. ``Motor`` caches
  fill from the core's per-tick telemetry packets — ~480 packet decodes/s
  replacing ~7,700 Python frame dispatches/s on this CPU-starved Jetson.
- ``motion_control()`` runs the slow model math from
  ``AxolArm.motion_control`` (limits, gravity, the pose *scheduling* of the
  fast terms) and a command sink ships per-joint tuples to the core instead
  of sending CAN from Python.

- The gripper is brought up by Python before the core arms (the classic
  enable/calibrate or attach/restore flow — it needs the quiet bus), then
  driven by the core: ``motion_control``'s slot-7 tuple carries its
  POSITION_FORCE command (motor-frame target, speed limit, torque limit).
- The *fast* physics all run in the core, per 240 Hz tick, from its own
  trajectory and feedback states: a golden-ported trapezoid tracker chases
  the latest target (replacing linear interpolation) — carried forward along
  the stream's own velocity for up to 80 ms when this side's tick is late,
  so a Python stall renders as smooth motion rather than a stop-then-lunge
  (``filter::Holdover``) —, the classic 20 rad/s
  command-derivative chain computes smooth friction/inertia feedforwards
  from that executed trajectory (friction params ride the config; the
  pose-scaled ``j_eff`` rides each target), and band-passed velocity damping
  applies the streamed pose-scheduled coefficients against the latest
  feedback within one core tick.
  Computing the damping torque in Python put it ~14 ms behind the motion —
  past 90° of loop phase in the shoulder burst band, where a damper pumps
  instead of damps (the rt-teleop shaking of 2026-08-27; see
  rust/axol-rt/src/filter.rs). Python's own trapezoid (with the engage
  velocity ramp and the output guard) still shapes the 120 Hz target
  stream; the core's tracker re-renders it at wire rate with 1.5x headroom
  on the limits.

Guarded return works exactly as in classic mode: ``torque_residuals`` and
``reset_command_state`` only touch the telemetry-filled caches and local
state, and ``gravity_compensate`` streams its tuples through the same
command sink, so the contact watchdog, the limp contact hold, and the
replanned reset all run against the core.

Faults never drop the arms. When the core loses trust in a motor (silent
for a second) it goes *limp* — every arm joint at kp = 0 with the streamed
gravity feedforward, still serving — and reports ``limp: ...``. Bad control
timing never does: it only degrades (host damping off, logged). ``motion_control`` then streams gravity comp instead
of tracking, so the arms stay weightless and hand-guidable while the
operator moves them to rest and stops the session; ``disable`` leaves them
limp rather than torquing off. A hard fault (dead bus, protocol error) or a
core that cannot ack the disarm leaves the motors holding their last
command instead. See the Safety notes in ``rust/axol-rt/src/serve.rs``.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Self

import numpy as np

from ..constants import ARM_JOINTS
from ..motor import ControlMode, Joint, Motor, MotorError, MotorGains, MotorStatus
from ..motor.bus import CanBus
from ..motor.motor import _JOINT_CONFIG
from ..motor.myactuator import MyActuatorMotor
from ..robot.axol import (
    AxolArm,
    AxolHardware,
    _rollback_newly_enabled_motors,
    apply_firmware_gains,
    held_firmware_gain_mismatches,
)
from ..robot.base import (
    HardwareCleanupError,
    RobotBase,
    mark_hardware_cleanup_uncertain,
)
from ..robot.calibration import (
    factory_calibration_missing,
    joint_calibration,
    load_motor_corrections,
    save_factory_calibration,
)
from ..robot.calibration_cloud import fetch_calibration
from ..robot.config import (
    AxolConfig,
    JointConfig,
    check_loop_hz,
    without_motor_corrections,
)
from ..robot.gravity import PayloadSide
from ..robot.identity import hub_serial
from ..robot.motor_correction import MotorCorrection, MotorIdentity
from ..robot.motor_models import note_motor_models
from ..robot.robot_id import note_robot, read_arm_motors
from ..settings import SHARED
from .link import FeedbackSlot, RtLink, config_header

_logger = logging.getLogger(__name__)

_N_ARM = len(ARM_JOINTS)

# Firmware damping streamed for the limp fallback. The core enforces its own
# `LIMP_KD` on the wire regardless; this only has to be a sane value for the
# gravity-comp tuples Python keeps streaming. Matches
# ``VRTeleopConfig.reset_gravity_comp_kd`` (the classic contact hold).
_LIMP_KD = 0.25

# How long the core carries a late target forward along the stream's
# velocity, gliding to rest (``HOLDOVER_MAX`` in rust/axol-rt/src/serve.rs).
# Only the default tracking profile carries; ``mink`` holds the last target.
HOLDOVER_MAX_S = 0.080

# Wire-mode tokens the core understands (``bringup::WireMode::parse``).
_WIRE_MODES = frozenset({"mit", "a4", "pv"})
#: The firmware-position-loop tokens and the motor ids they are valid for:
#: ``a4`` is a MyActuator command (ids 1-5), ``pv`` a Damiao one (the
#: wrists, 6-7). The core would refuse neither on the wire — the motor would
#: simply ignore the frame — so the mismatch is caught here.
_WIRE_VENDOR_IDS = {"a4": range(1, 6), "pv": range(6, 8)}


#: Longest the download of a robot's calibration may hold up its bring-up.
_DOWNLOAD_S = 3.0


def _download_calibration(hub: str) -> None:
    document = fetch_calibration(hub, timeout=_DOWNLOAD_S)
    save_factory_calibration(document or {"version": 1}, hub_serial=hub)


async def read_motor_identity(driver: MyActuatorMotor) -> MotorIdentity:
    """What a motor's correction is tied to; the bus must be open and quiet."""
    firmware = await driver.get_firmware_version()
    built, calibration, direction, counts = await driver.get_factory_data()
    zero = await driver.get_encoder_zero()
    return MotorIdentity(firmware or 0, built, calibration, direction, zero, counts)


def tf_nm_per_pct(joint: Joint, gains: JointConfig) -> float:
    """The 0x73 feedforward scale the core takes for a joint: output-shaft Nm
    per 1% of rated current — its torque constant times
    ``firmware.tf_rated_current_a`` over 100 — or 0 (plain 0xA4) when the
    rated current is unset or the joint is not a MyActuator motor."""
    cfg = _JOINT_CONFIG[joint]
    rated = gains.firmware.tf_rated_current_a
    if rated is None or cfg.motor_id > 5:
        return 0.0
    return float(cfg.kt) * float(rated) / 100.0


class Axol(RobotBase):
    """Dual-arm Axol robot interface.

    Opens one CAN bus per arm and constructs all 16 motor drivers on entry
    (14 on the gripperless SKU, ``config.has_gripper = False``). Use as an
    async context manager to ensure the buses are cleanly shut down::

        async with Axol() as axol:
            pos_l, pos_r = await axol.get_positions()
            await axol.motion_control(left=pos_l, right=pos_r)

    ``enable()`` brings the motors up and hands both CAN buses to the
    ``axol-rt`` subprocess, which paces the 240 Hz loop; Python keeps the
    model math and streams targets. While the core owns the bus, reads of
    position / velocity / torque come from its per-tick telemetry (no CAN is
    sent from Python) and the register-level calls (``get_temperatures``,
    ``set_gains``, ``set_control_mode``, ...) are unavailable — use them on a
    :meth:`connect`-ed robot before :meth:`enable`, or after :meth:`disable`.
    """

    # The core's tracker limits get headroom over the Python shaper's caps:
    # the in-core trapezoid exists to render a smooth 240 Hz trajectory and
    # bound corruption, not to be the binding constraint — Python's
    # trapezoid (engage ramps included) already enforces the real teleop
    # limits, so a core tracker at exactly those limits would ride its
    # ceiling during full-speed moves and add avoidable lag.
    _TRACKER_HEADROOM = 1.5

    def __init__(
        self,
        config: AxolConfig | None = None,
        left_channel: str | None = SHARED,
        right_channel: str | None = SHARED,
        left_joints: Iterable[Joint] | None = None,
        right_joints: Iterable[Joint] | None = None,
        *,
        loop_hz: float | None = None,
        watchdog_ms: float = 150.0,
        max_vel: float = 2.0 * math.pi,
        max_accel: float = 3.0 * math.pi,
        tracking_profile: str = "default",
        record: str | None = None,
    ) -> None:
        """Construct the dual-arm interface.

        CAN buses and motors are created but not started; call ``enable()``
        or use the class as an async context manager to bring up hardware.

        With no arguments the robot is configured exactly as the control
        panel and ``axol teleop`` configure it: ``config`` and the CAN
        channels come from the robot's shared settings file
        (``~/.almond/settings.json``, see :mod:`almond_axol.settings`).
        Every argument passed explicitly overrides its setting.

        Args:
            config:        Per-joint gains, friction parameters, and gripper
                           config. ``None`` (default) builds it from the
                           shared settings over the calibrated defaults;
                           ``AxolConfig()`` is the bare defaults.
            left_channel:  SocketCAN interface for the left arm; ``SHARED``
                           (default) reads the saved channel, ``None``
                           operates without the arm.
            right_channel: Same for the right arm.
            left_joints:   Joints physically present on the left arm (a
                           partial bench arm); ``None`` means the full arm.
            right_joints:  Same for the right arm.

        The keyword-only arguments tune the realtime core and rarely need
        changing:

        Args:
            loop_hz: Core tick rate. ``None`` (default) follows
                ``config.controller``: 240 Hz on the impedance controller,
                400 Hz on the firmware position controller
                (:data:`almond_axol.robot.config.CONTROLLER_LOOP_HZ`).
            watchdog_ms: Core watchdog — how long it holds the last target
                without a fresh one before treating the host as gone.
            max_vel: Teleop joint-velocity cap (rad/s) — the core's tracker
                runs at ``_TRACKER_HEADROOM`` times this. Defaults match
                ``VRTeleopConfig.teleop_max_vel`` / ``teleop_max_accel``.
            max_accel: Teleop joint-acceleration cap (rad/s²), same
                treatment.
            tracking_profile: ``default`` keeps target holdover and overrun
                smoothing. ``mink`` selects literal targets,
                measured-time tracking and uninterrupted
                command derivatives; all core safety checks remain active.
            record: Teleop flight-recorder prefix. When set, measured
                position/torque is captured from the core's feedback packets
                at its native ``loop_hz`` instead of the Python target rate.
        """
        self._init_core(
            AxolHardware(
                config=config,
                left_channel=left_channel,
                right_channel=right_channel,
                left_joints=left_joints,
                right_joints=right_joints,
            ),
            loop_hz=loop_hz,
            watchdog_ms=watchdog_ms,
            max_vel=max_vel,
            max_accel=max_accel,
            tracking_profile=tracking_profile,
            record=record,
        )

    @classmethod
    def _wrap(
        cls,
        hardware: AxolHardware,
        *,
        loop_hz: float | None = None,
        watchdog_ms: float = 150.0,
        max_vel: float = 2.0 * math.pi,
        max_accel: float = 3.0 * math.pi,
        tracking_profile: str = "default",
        record: str | None = None,
    ) -> Self:
        """Build the robot around an already-constructed low-level object.

        Internal: lets tests and bench tooling substitute a hand-built
        :class:`~almond_axol.robot.axol.AxolHardware` (fake buses, partial
        arms) for the one :meth:`__init__` would construct.
        """
        self = cls.__new__(cls)
        self._init_core(
            hardware,
            loop_hz=loop_hz,
            watchdog_ms=watchdog_ms,
            max_vel=max_vel,
            max_accel=max_accel,
            tracking_profile=tracking_profile,
            record=record,
        )
        return self

    def _init_core(
        self,
        hardware: AxolHardware,
        *,
        loop_hz: float | None,
        watchdog_ms: float,
        max_vel: float,
        max_accel: float,
        tracking_profile: str,
        record: str | None,
    ) -> None:
        if tracking_profile not in {"default", "mink"}:
            raise ValueError(f"Unknown realtime tracking profile: {tracking_profile!r}")
        self._tracking_profile = tracking_profile
        self._robot = hardware
        if loop_hz is None:
            loop_hz = self._axol_config().loop_hz
        # Impedance (MIT) joints run at 240 Hz only, whoever asked otherwise.
        check_loop_hz(self._axol_config(), loop_hz)
        # ``_core_started``: an ``axol-rt`` process exists for this session
        # (from ``enable`` until teardown) — teardown must go through the
        # core. ``_armed``: the core holds the buses (from its ``arm`` ack
        # until ``disable`` / ``disconnect``) and Python must not send CAN.
        self._core_started = False
        self._armed = False
        self._preserve_disconnect_pending = False
        # The motors the in-flight ``enable()`` is bringing up itself — its
        # rollback set. ``None`` until the post-prep holding snapshot: before
        # it nothing has been enabled, after it the joints *not* listed were
        # found holding and must survive a failed bring-up untouched.
        self._enable_cold: list[tuple[str, Motor]] | None = None
        # ``{side: {"arm": ..., "gripper": ...}}``: each arm's motor models,
        # firmware and Damiao IDs, read at the last bring-up (see
        # almond_axol.robot.hardware_ids); empty until then.
        self.hardware_ids: dict[str, Any] = {}
        # Whether ``enable`` reads them. It adds register reads to every
        # bring-up, so only a session that records them (an MCAP recording)
        # turns it on.
        self.read_hardware_ids = False
        # ``{(side, joint): MotorCorrection}`` to run instead of this robot's
        # calibration (``tune.motor``'s trials); ``None`` uses the calibration.
        self.motor_corrections: dict[tuple[str, str], MotorCorrection] | None = None
        # The ``(side, joint)`` motors the last bring-up sent a correction for.
        self.corrected_motors: set[tuple[str, str]] = set()
        self._loop_hz = loop_hz
        self._watchdog_ms = watchdog_ms
        self._max_vel = max_vel
        self._max_accel = max_accel
        self._seq = 0
        # The seq of the newest target sent to each side (0 = left, 1 = right).
        self._sent_seq: dict[int, int] = {}
        self._limp_announced = False
        # Telemetry packets received per side since arm.
        self._fb_packets = [0, 0]
        # Pair independently arriving left/right core feedback packets into
        # one 16-DOF flight-recorder row at the native 240 Hz rate. Import the
        # recorder lazily so low-level RT users do not initialize teleop.
        self._rec = None
        self._record_prefix: str | None = None
        if record:
            from ..teleop.recorder import make as make_recorder
            from ..teleop.recorder import resolve_prefix

            self._record_prefix = resolve_prefix(record)
            self._rec = make_recorder(self._record_prefix, "meas", {"qm": 16, "tq": 16})
        self._link = RtLink(trace_prefix=self._record_prefix)
        self._record_qm = np.full(16, np.nan, dtype=np.float32)
        self._record_tq = np.full(16, np.nan, dtype=np.float32)
        self._record_sides: set[int] = set()
        self._record_side_ts: dict[int, float] = {}
        self._recording_engaged = False
        # A short, timestamped 240 Hz state history for policy observations.
        # Camera exposure timestamps use perf_counter; feedback packets carry
        # reconstructed wall-clock receive timestamps, converted at publication
        # with the same per-sample wall→perf mapping as the ZED SDK path.
        self._state_history: deque[
            tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = deque(maxlen=512)
        self._state_cond = threading.Condition()
        self._state_sides: set[int] = set()
        self._state_side_ts: dict[int, float] = {}
        # Callbacks given every complete 240 Hz state sample (see
        # add_state_listener): the MCAP recorder's joint ring.
        self._state_listeners: list[Callable[..., None]] = []

    @property
    def left(self) -> AxolArm | None:
        """The left :class:`~almond_axol.robot.axol.AxolArm`, or ``None``."""
        return self._robot.left

    @property
    def right(self) -> AxolArm | None:
        """The right :class:`~almond_axol.robot.axol.AxolArm`, or ``None``."""
        return self._robot.right

    def _require_quiet_bus(self, what: str) -> None:
        """Refuse register-level CAN traffic while the core owns the bus."""
        if self._armed:
            raise MotorError(
                f"{what} is unavailable while the robot is enabled: the realtime "
                "core owns the CAN bus. Use it on a connect()-ed robot before "
                "enable(), or after disable()."
            )

    def _axol_config(self) -> AxolConfig:
        """The (resolved) robot config the arms were built from."""
        return self._arms()[0][1]._config

    def _arms(self) -> list[tuple[int, AxolArm]]:
        out = []
        if self._robot.left is not None:
            out.append((0, self._robot.left))
        if self._robot.right is not None:
            out.append((1, self._robot.right))
        return out

    def _config_text(self) -> str:
        """The core's config."""

        def _wire_token(mode: str, joint: Joint, motor_id: int) -> str:
            token = str(mode).lower()
            if token not in _WIRE_MODES:
                raise ValueError(
                    f"wire_mode {mode!r} is not one of {sorted(_WIRE_MODES)}"
                )
            ids = _WIRE_VENDOR_IDS.get(token)
            if ids is not None and motor_id not in ids:
                vendor = "MyActuator" if token == "a4" else "Damiao"
                raise ValueError(
                    f"wire_mode {token!r} is the {vendor} position loop; "
                    f"{joint.value} (motor {motor_id}) is not a {vendor} motor — "
                    f"use {'pv' if token == 'a4' else 'a4'}, or "
                    "AxolConfig.controller = 'position' to pick per vendor"
                )
            return token

        max_step = self._axol_config().max_step_rad
        lines = [
            *config_header(),
            f"loop_hz {self._loop_hz}",
            f"impedance_hz {self._axol_config().impedance_hz}",
            f"watchdog_ms {self._watchdog_ms}",
            # Corruption defense on the core side; the Python max-step gate
            # in motion_control is the real per-command limit.
            f"max_step_rad {max_step}",
        ]
        # Omit the default so existing clients retain identical wire config.
        # A pre-proto-19 core refuses the config (proto mismatch) before
        # opening CAN.
        profile = getattr(self, "_tracking_profile", "default")
        if profile != "default":
            lines.append(f"tracking_profile {profile}")
        # The Damiao wrists' temperature limit (always sent, so the core runs
        # exactly what this package configured).
        lines.append(self._axol_config().wrist_thermal.config_line())
        trk_vel = self._TRACKER_HEADROOM * self._max_vel
        trk_acc = self._TRACKER_HEADROOM * self._max_accel
        for side, arm in self._arms():
            # The bus channel lives on the CanBus (same package internals).
            bus = self._robot._left_bus if side == 0 else self._robot._right_bus
            iface = bus._channel
            # Only the motors actually on the bus (a partial bench arm lists
            # fewer than seven); the core slots each by its motor id.
            for j in ARM_JOINTS:
                if j not in arm.motors:
                    continue
                gains = getattr(arm._arm_config, j.value)
                f = gains.friction
                motor_id = _JOINT_CONFIG[j].motor_id
                # torque_limit formats as "inf" when unset; Rust's f64 parser
                # reads that as +infinity, i.e. no cap.
                lines.append(
                    f"joint {side} {iface} {j.value} {motor_id} "
                    f"{gains.kp} {gains.kd} {trk_vel} {trk_acc} "
                    f"{f.fc} {f.k} {f.fv} {f.fo} "
                    f"{gains.stiction_gain} {math.radians(gains.stiction_err_deg)} "
                    f"{gains.stiction_load_gain} {gains.dither_nm} {gains.dither_hz} "
                    f"{_wire_token(gains.wire_mode, j, motor_id)} "
                    f"{gains.stribeck_gain} {gains.stribeck_dfs} "
                    f"{gains.stribeck_load_gain} {gains.stribeck_vs} {f.fl} "
                    f"{gains.stribeck_pole} "
                    # 0xA4 speed-cap tracking (the planner's; 0 = fixed cap),
                    # target lead (ms), and the 0x73 feedforward scale (0 =
                    # plain 0xA4).
                    f"{gains.firmware.cap_track or 0.0} "
                    f"{gains.firmware.planner_lead_ms or 0.0} "
                    f"{tf_nm_per_pct(j, gains)} "
                    # This joint's impedance rate (0 = the config-wide one).
                    f"{gains.impedance_hz or 0.0} "
                    # Spring-torque cap (Nm; "inf" = none).
                    f"{gains.torque_limit}"
                )
            if arm._has_gripper:
                lines.append(
                    f"gripper {side} {iface} {_JOINT_CONFIG[Joint.GRIPPER].motor_id}"
                )
        return "\n".join(lines) + "\n"

    def _warn_wire_modes(self) -> None:
        firmware = [
            f"{'left' if side == 0 else 'right'}.{j.value}"
            for side, arm in self._arms()
            for j in ARM_JOINTS
            if j in arm.motors
            and str(getattr(arm._arm_config, j.value).wire_mode).lower() in ("a4", "pv")
        ]
        if not firmware:
            return
        controller = self._axol_config().controller
        if controller == "position":
            _logger.warning(
                "rt: position controller — %s on the firmware position loop "
                "at %.0f Hz: no compliance, no host feedforward, torque telemetry "
                "NaN on the a4 joints — the contact watchdog cannot see them",
                ", ".join(firmware),
                self._loop_hz,
            )
            return
        _logger.warning(
            "rt: %s on the firmware position loop (wire_mode a4 / pv): no "
            "compliance, no host feedforward, torque telemetry NaN on a4 joints "
            "— the contact watchdog cannot see these joints",
            ", ".join(firmware),
        )

    async def enable(self, hold: bool = True) -> None:
        """Bring every motor up.

        Idempotent per motor: joints already holding from a previous session
        are attached to with reads only (never reset), a holding gripper
        keeps its grasp, and cold joints get the full bring-up including
        gripper calibration.

        With ``hold=True`` (the default) the realtime core then takes the
        buses and the robot finishes actively holding its measured pose —
        gravity feedforward and damping included — ready for
        :meth:`motion_control`.

        Pass ``hold=False`` to leave freshly brought-up joints enabled but
        limp, with Python keeping the bus and no core started: for flows that
        pick their own ``ControlMode`` and drive the motors' built-in
        controllers (:meth:`set_control_mode`, :meth:`set_positions_velocity`,
        :meth:`set_velocity`). :meth:`motion_control` is unavailable in that
        state; :meth:`disable` is the classic torque-off.
        """
        if not hold:
            self._require_quiet_bus("enable(hold=False)")
            await self._robot.enable(hold=False)
            return
        self._warn_wire_modes()
        try:
            await self._enable()
        except BaseException as setup_error:
            # A failed/cancelled __aenter__ has no __aexit__. Run teardown in
            # its own shielded task so every resource acquired by _enable is
            # rolled back before the original failure reaches the caller.
            # The rollback is the classic transaction, not disable(): only
            # the motors this call brought up are torqued off, joints found
            # holding at entry keep holding.
            cleanup = asyncio.create_task(
                self._rollback_enable(setup_error), name="rt-startup-rollback"
            )
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except BaseException:  # noqa: BLE001 - preserve original cause
                    # Keep joining after repeated cancellation/interruption.
                    # Otherwise caller can close the loop while this safety
                    # cleanup is merely an unreferenced background task.
                    continue
            if not cleanup.cancelled():
                cleanup_exc = cleanup.exception()
                if cleanup_exc is not None:
                    _logger.error(
                        "rt: startup rollback failed",
                        exc_info=cleanup_exc,
                    )
            else:
                _logger.error("rt: startup rollback was unexpectedly cancelled")
            raise
        self._enable_cold = None

    async def _enable(self) -> None:
        """Bring up the realtime core; :meth:`enable` owns rollback."""
        self._fb_packets = [0, 0]
        self._limp_announced = False
        self._enable_cold = None
        # Hand the interfaces to the core quiet: a robot that was
        # ``connect()``-ed (or enabled with ``hold=False``) still has Python's
        # maintenance proxies open and possibly a telemetry poll running. The
        # core's prep must run with no other frames on the wire, and Python
        # must not cache a pre-reset frame; torque is untouched by this.
        if any(bus.is_open for bus in self._buses()):
            await self._robot.disconnect()
        # Nothing owns the interfaces at this instant, which is the only
        # point in a bring-up where they can be flapped: update the arm hub's
        # firmware if it is outdated, and drop anything a dead bus left queued
        # (an e-stop's in-flight position commands, which the kernel holds on
        # the interface and replays the moment the motors answer again)
        # before the core takes them. Doing it here rather than in the
        # `connect()` below is the whole point — by then the core has
        # started, prepped, and already flushed the queue into the motors.
        await self._robot._prepare_can_interfaces()
        await self._link.start()
        self._core_started = True
        await self._link.configure(self._config_text())
        # The core's prep resets the cold MyActuator motors (multi-turn wrap
        # state changes) — it must complete before Python resolves offsets,
        # and before Python's buses open so no pre-reset frame is ever
        # cached. Joints found already enabled and holding are skipped by
        # the core (the 0x76 reset reboots the motor and drops torque for
        # ~2 s), so reconnecting to a live robot keeps it holding — the same
        # per-motor idempotency as the classic AxolHardware.enable().
        await self._link.prep()

        # The core owns the interfaces now, so this must not flap them; the
        # purge above already ran while they were free.
        await self._robot.connect(purge_stale=False)
        # The transaction snapshot, taken before anything is enabled: after
        # prep a cold joint has just been reset (not running) and a held one
        # is still holding, so this is exactly the classic held/cold split.
        # Only the cold set is rolled back if the bring-up fails from here.
        cold: list[tuple[str, Motor]] = []
        cold_joints: dict[int, list[Joint]] = {}
        for side, arm in self._arms():
            label = "left" if side == 0 else "right"
            flags = await arm.get_holding()
            for joint, holding in zip(arm.motors, flags):
                if not holding:
                    cold.append((f"{label}.{joint.value}", arm.motors[joint]))
                    cold_joints.setdefault(side, []).append(joint)
        self._enable_cold = cold

        # A held joint is never reset, so apply_firmware_gains cannot reach
        # it: refuse a run whose held joints do not already run the firmware
        # gains it asks for, rather than silently test the old ones.
        stale: list[str] = []
        for side, arm in self._arms():
            held = [j for j in arm.motors if j not in cold_joints.get(side, [])]
            stale += await held_firmware_gain_mismatches(arm, held)
        if stale:
            raise MotorError(
                "joints found holding from an earlier session run different firmware "
                "gains than this run wants — a holding motor cannot take a ROM write: "
                + "; ".join(stale)
                + ". Power-cycle the arm (or disable it) and run again."
            )

        for side, arm in self._arms():
            # The configured firmware loop gains (wire_mode a4's controller)
            # go to ROM now: the cold joints have just been reset by prep and
            # are disabled, which is the only state a MyActuator commits a
            # ROM write in, and the bus is quiet. Held joints are skipped. A
            # motor that took a write is reset again so its loop loads the
            # new gains — hence this runs *before* the offsets are resolved
            # from the (post-reset) multi-turn reading.
            await apply_firmware_gains(arm, cold_joints.get(side, []))
            await arm.recheck_joint_wraps(cold_joints.get(side, []))
            await arm.resolve_joint_offsets()
            # Python never calls Motor.enable() in production control, so run the
            # MyActuator capability detection (position/torque decode ranges)
            # and undervoltage provisioning explicitly. Otherwise passive
            # feedback would use legacy scaling on V4.4 firmware and a fresh
            # motor could retain the factory voltage threshold.
            for j in ARM_JOINTS:
                if j in arm.motors and _JOINT_CONFIG[j].motor_id <= 5:
                    driver = arm.motors[j]._driver
                    await driver._detect_capabilities()
                    await driver._apply_low_voltage_threshold()
            # The drivers have just read each motor's model: keep it for the
            # next config, whose shoulder defaults depend on it.
            note_motor_models("left" if side == 0 else "right", arm.motors)

        await self._identify_robot()
        await self._send_motor_corrections()

        # Each part's hardware ID and firmware, read while the bus is still
        # quiet when the session records them. Never fails the bring-up.
        self.hardware_ids = (
            await self._read_hardware_ids() if self.read_hardware_ids else {}
        )

        # Gripper bring-up runs from Python while the bus is still quiet —
        # the exact classic flow (enable/calibrate or attach/restore) the
        # core can't do. The core then streams its POSITION_FORCE commands.
        for _side, arm in self._arms():
            await self._bring_up_gripper(arm)

        # Direct position reads before the core starts streaming: primes
        # every feedback cache (the gripper norm now uses the freshly
        # calibrated limits).
        await self._robot.get_positions()

        for side, arm in self._arms():
            arm._command_sink = self._make_sink(side)
            # Load Joint Tracker before the core takes the bus. Otherwise the
            # priming motion loads it while the arm sags on the core's hold.
            arm.open_joint_tracker()
        self._link.on_feedback = self._make_feedback_feed()

        # Hand the interfaces over completely: the maintenance proxy exits
        # before the realtime bus threads open their SocketCAN sockets.
        await asyncio.gather(*(bus.close() for bus in self._buses()))
        await self._link.arm()
        self._armed = True
        await self._wait_for_caches()
        # Prime one full hold target at the measured pose: the core's own
        # bring-up hold has no gravity feedforward (t_ff = 0) and no damping
        # coefficients, so a gravity-loaded joint would sag by ~gravity/kp —
        # and ring on firmware kd alone if disturbed — until the caller's
        # first command, which for teleop is minutes away (JAX compile).
        # One motion_control at the measured pose ships gravity plus the
        # pose-scheduled fast-term coefficients; the watchdog then holds it,
        # damping included.
        pos_l, pos_r = await self.get_positions()
        await self.motion_control(left=pos_l, right=pos_r)
        _logger.info(
            "rt: armed — axol-rt owns the bus at %.0f Hz; Python streams targets",
            self._loop_hz,
        )

    async def _send_motor_corrections(self) -> None:
        """Give the core the correction of each motor that has one.

        Only to the motor it was measured on: a replaced, moved or
        reflashed one runs without, and the operator is told.
        """
        corrections = getattr(self, "motor_corrections", None)
        self.corrected_motors = set()
        saved = corrections is None
        if saved:
            try:
                hub = hub_serial()
            except (OSError, RuntimeError):
                hub = None  # no single hub: the calibration isn't loaded either
            corrections = load_motor_corrections(hub)
        text = ""
        for side, arm in self._arms():
            name = "left" if side == 0 else "right"
            for i, joint in enumerate(Joint):
                correction = corrections.get((name, joint.value))
                if correction is None or joint not in arm.motors:
                    continue
                driver = arm.motors[joint]._driver
                if not isinstance(driver, MyActuatorMotor):
                    continue
                try:
                    motor = await read_motor_identity(driver)
                except (MotorError, asyncio.TimeoutError) as exc:
                    self._drop_correction_gains(arm, name, joint, correction)
                    _logger.warning(
                        "Could not check the %s arm's %s motor (%s), so it runs "
                        "without its correction and may vibrate.",
                        name,
                        joint.value,
                        exc,
                    )
                    continue
                moved = motor.zero_moved(correction.motor)
                if motor != correction.motor or moved is None:
                    self._drop_correction_gains(arm, name, joint, correction)
                    _logger.warning(
                        "The %s arm's %s motor was replaced, moved or updated "
                        "since its correction was measured, so it runs without one "
                        "and may vibrate. Run `axol tune.motor --%s --joint %s`.",
                        name,
                        joint.value,
                        name[0],
                        joint.value,
                    )
                    continue
                offset = float(arm._joint_offsets[i]) + moved
                if saved:
                    self._apply_correction_gains(arm, name, joint, correction)
                self.corrected_motors.add((name, joint.value))
                text += correction.message(side, _JOINT_CONFIG[joint].motor_id, offset)
        if text:
            await self._link.correct(text)

    async def _identify_robot(self) -> None:
        """Read which robot this is, and download its calibration if this
        computer has none. Never fails a bring-up.

        The config was built before the motors could be asked, for the robot
        last seen on this hub. Its motor corrections are only sent now, so
        they always are this robot's; the rest needs another start.
        """
        try:
            hub = hub_serial()
            if not hub:
                return
            motors: dict[str, str] = {}
            for side, arm in self._arms():
                motors |= await read_arm_motors(
                    "left" if side == 0 else "right", arm.motors
                )
            before = self._saved_calibration(hub)
            if note_robot(motors, hub) and factory_calibration_missing(hub):
                await asyncio.wait_for(
                    asyncio.to_thread(_download_calibration, hub), _DOWNLOAD_S + 1.0
                )
        except Exception as exc:  # noqa: BLE001 - informational until it worked
            _logger.debug("rt: robot not identified (%s)", exc)
            return
        after = self._saved_calibration(hub)
        if self.motor_corrections is None:
            for side, arm in self._arms():
                name = "left" if side == 0 else "right"
                for joint in (Joint.SHOULDER_1, Joint.SHOULDER_2):
                    old = before[1].get((name, joint.value))
                    if old and joint in arm.motors:
                        self._drop_correction_gains(arm, name, joint, old)
        if before[0] != after[0]:
            _logger.warning(
                "The calibration of this Axol was loaded after it started. Start "
                "it again to use all of it."
            )

    @staticmethod
    def _saved_calibration(hub: str) -> tuple[dict[Any, Any], dict[Any, Any]]:
        """This robot's calibration without, and only, its motor corrections."""
        rest: dict[Any, Any] = {}
        for name in ("left", "right"):
            for joint in ARM_JOINTS:
                entry = joint_calibration(name, joint.value, hub)
                entry.pop("motor_correction", None)
                if entry:
                    rest[name, joint.value] = entry
        return rest, load_motor_corrections(hub)

    @staticmethod
    def _apply_correction_gains(
        arm: AxolArm, side: str, joint: Joint, correction: MotorCorrection
    ) -> None:
        """Put the damping a correction was measured with on its joint, for a
        config that was built without it. A value set by hand stays."""
        with without_motor_corrections():
            plain = getattr(getattr(AxolConfig(), side), joint.value)
        gains = getattr(arm._arm_config, joint.value)
        for name, value in correction.gains.items():
            if getattr(gains, name) == getattr(plain, name):
                setattr(gains, name, value)

    @staticmethod
    def _drop_correction_gains(
        arm: AxolArm, side: str, joint: Joint, correction: MotorCorrection
    ) -> None:
        """Give a joint back the damping it has without ``correction``.

        The damping goes out with every target, so changing it here, before
        the first one, is in time. A value set by hand stays.
        """
        with without_motor_corrections():
            plain = getattr(getattr(AxolConfig(), side), joint.value)
        gains = getattr(arm._arm_config, joint.value)
        for name, value in correction.gains.items():
            if getattr(gains, name) == value:
                setattr(gains, name, getattr(plain, name))

    async def _rollback_enable(self, setup_error: BaseException) -> None:
        """Undo a failed :meth:`enable`, torquing off only what it brought up.

        The classic ``AxolHardware.enable`` transaction: motors that were
        cold at entry (``_enable_cold``) are disabled, motors found holding
        keep holding — a failed reconnect must not drop the arm it was
        attaching to. Before the holding snapshot nothing has been enabled
        (prep's resets are torque-neutral on a cold motor), so the robot is
        left exactly as found.

        The core is stopped *without* a disarm: ``D`` is the operator's
        torque-off and would disable every motor the core prepared, held
        joints included. On the closed link it exits leaving each motor at
        its last command (the bring-up hold), and the cold set is then
        disabled from Python over the reopened maintenance proxies.
        Failures to confirm are attached to ``setup_error`` and mark the
        hardware cleanup uncertain, as in classic mode.
        """
        cold = self._enable_cold
        self._enable_cold = None
        for _side, arm in self._arms():
            arm._command_sink = None
            await arm.close_joint_tracker()
        self._link.on_feedback = None
        self._armed = False
        if self._core_started:
            try:
                await self._link.close()
            except Exception:  # noqa: BLE001 - the motors hold either way
                _logger.exception("rt: core teardown failed during startup rollback")
            self._core_started = False

        if cold is None:
            _logger.info(
                "rt: startup rollback — no motor was brought up; the robot is "
                "left exactly as it was found"
            )
        elif not cold:
            _logger.info(
                "rt: startup rollback — every joint was already holding and "
                "keeps holding; nothing to torque off"
            )
        else:
            labels = ", ".join(label for label, _ in cold)
            _logger.warning(
                "rt: startup rollback — torquing off the joints this enable() "
                "brought up (%s); joints found holding keep holding",
                labels,
            )
            # The core has exited (close() reaped it), so the interfaces are
            # free for the maintenance proxies again. Without them the cold
            # motors cannot be reached: report that as an uncertain cleanup
            # rather than pretend they are off.
            try:
                # No purge on a cleanup path: this exists to reach the cold
                # motors and torque them off, and must not fail (or flap a
                # bus) on the way there.
                await self._robot.connect(purge_stale=False)
            except BaseException as bus_error:  # noqa: BLE001 - reported below
                setup_error.add_note(
                    "Startup rollback could not reopen the CAN buses to torque "
                    f"off the newly enabled motors ({labels}): "
                    f"{type(bus_error).__name__}: {bus_error}"
                )
                mark_hardware_cleanup_uncertain(setup_error, bus_error)
                return
            await _rollback_newly_enabled_motors(cold, setup_error)
            cold_motors = [motor for _, motor in cold]
            for _side, arm in self._arms():
                if any(motor in cold_motors for motor in arm.motors.values()):
                    try:
                        arm.reset_command_state()
                    except BaseException as state_error:  # noqa: BLE001
                        setup_error.add_note(
                            "Could not reset arm command history after startup "
                            f"rollback: {type(state_error).__name__}: {state_error}"
                        )

        if any(bus.is_open for bus in self._buses()):
            try:
                await self._robot.disconnect()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                _logger.exception("rt: python-side disconnect failed after rollback")

    async def connect(self) -> None:
        """Open the CAN buses only — nothing is actuated.

        Every read API (``get_holding()``, ``get_positions()``, ...) becomes
        usable for inspecting a robot of unknown state; :meth:`enable` opens
        the buses itself, so this is optional. Not valid while enabled (the
        core owns the bus).
        """
        self._require_quiet_bus("connect()")
        await self._robot.connect()

    async def start_telemetry(self, hz: float, *, torque: bool = False) -> None:
        """Begin background polling of every motor (classic, on a quiet bus).

        While enabled this is a no-op: positions, velocities, and torques
        for every slot already arrive in the core's per-tick ``F`` packets
        regardless of ``hz`` / ``torque``, and a poll loop would need the
        bus, which the core owns.
        """
        if self._armed:
            _logger.debug(
                "rt: start_telemetry(%s) ignored — core streams at %.0f Hz",
                hz,
                self._loop_hz,
            )
            return
        await self._robot.start_telemetry(hz, torque=torque)

    async def stop_telemetry(self) -> None:
        """Stop background polling (no-op while the core streams)."""
        if self._armed:
            return
        await self._robot.stop_telemetry()

    async def wait_for_telemetry(self, timeout: float = 5.0) -> None:
        """Block until every motor has reported a position.

        While enabled this waits on the core's telemetry stream (``enable``
        already waited once, so it returns immediately after a successful
        bring-up); otherwise on the classic poll loop.
        """
        if not self._armed:
            await self._robot.wait_for_telemetry(timeout)
            return
        deadline = time.monotonic() + timeout
        arms = self._arms()

        def ready() -> bool:
            return all(
                self._fb_packets[side] > 0
                and all(
                    motor.has_position
                    for joint, motor in arm.motors.items()
                    if joint != Joint.GRIPPER
                )
                for side, arm in arms
            )

        while not ready():
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"rt: incomplete arm telemetry from the core after {timeout:.1f} s"
                )
            await asyncio.sleep(0.02)

    async def _read_hardware_ids(self) -> dict[str, Any]:
        """Each arm's motor models, firmware and Damiao IDs (the gripper's
        among them), from Python's drivers on the quiet bus."""
        from ..robot import hardware_ids

        out: dict[str, Any] = {}
        for side, arm in self._arms():
            label = "left" if side == 0 else "right"
            try:
                out[label] = await hardware_ids.read_arm(arm)
            except Exception:  # noqa: BLE001 - IDs are informational
                _logger.exception("rt: could not read the %s arm's hardware IDs", label)
        return out

    async def _bring_up_gripper(self, arm: AxolArm) -> None:
        """The classic gripper bring-up (see ``AxolArm.enable``), standalone.

        Cold gripper: enable, calibrate the open stop in IMPEDANCE mode
        (torque-seek sweep), then switch to POSITION_FORCE. A gripper still
        holding from a previous session: attach without disturbing torque and
        restore the persisted calibration (re-measuring would drop whatever
        it grips). Must run before the core arms — this sends CAN.
        """
        if not arm._has_gripper:
            return
        motor = arm.motors[Joint.GRIPPER]
        if await motor.is_holding():
            await motor.attach(ControlMode.POSITION_FORCE)
            await arm._restore_gripper_calibration()
        else:
            await motor.enable()
            await motor.set_control_mode(ControlMode.IMPEDANCE)
            await arm._calibrate_gripper()
            await motor.set_control_mode(ControlMode.POSITION_FORCE)

    def _buses(self) -> list[CanBus]:
        out = []
        for side, _arm in self._arms():
            bus = self._robot._left_bus if side == 0 else self._robot._right_bus
            if bus is not None:
                out.append(bus)
        return out

    def _make_feedback_feed(self):
        """Build the telemetry handler that fills the Motor caches.

        Writes the same four fields the passive listener path caches
        (position, velocity, torque, receive timestamp), in the same motor
        frame — the core's decode is a bit-for-bit port of the drivers' —
        so every downstream consumer (``arm.positions``, ``torque_residuals``,
        the recorder) is source-agnostic.
        """
        arms = dict(self._arms())
        joints = list(ARM_JOINTS)
        expected_sides = set(arms)

        def feed(side: int, slots: dict[int, FeedbackSlot]) -> None:
            arm = arms.get(side)
            if arm is None:
                return
            self._fb_packets[side] += 1
            for i, (pos, vel, tau, ts) in slots.items():
                # Slot i is joint i (the core slots motors by id); a slot
                # for a joint this arm does not carry is ignored.
                motor = arm.motors.get(joints[i] if i < _N_ARM else Joint.GRIPPER)
                if motor is None:
                    continue
                motor._position = pos
                motor._velocity = vel
                motor._torque = tau
                motor._feedback_ts = ts
                if self._rec is not None and self._recording_engaged:
                    self._record_qm[side * 8 + i] = pos
                    self._record_tq[side * 8 + i] = tau
            self._state_sides.add(side)
            if slots:
                self._state_side_ts[side] = max(value[3] for value in slots.values())
            if self._state_sides >= expected_sides:
                try:
                    left = arms[0]
                    right = arms[1]
                    wall_ts = sum(self._state_side_ts[s] for s in expected_sides) / len(
                        expected_sides
                    )
                    recv_wall = time.time()
                    recv_perf = time.perf_counter()
                    perf_ts = recv_perf - (recv_wall - wall_ts)
                    snapshot = (
                        perf_ts,
                        left.positions.copy(),
                        right.positions.copy(),
                        left.torques.copy(),
                        right.torques.copy(),
                    )
                except (KeyError, MotorError, RuntimeError, TypeError, ValueError):
                    # Early enable packets can arrive before all cached fields
                    # and calibration offsets exist; the next complete pair
                    # will publish once the robot is ready.
                    snapshot = None
                if snapshot is not None:
                    fresh = False
                    with self._state_cond:
                        if (
                            not self._state_history
                            or snapshot[0] > self._state_history[-1][0]
                        ):
                            self._state_history.append(snapshot)
                            self._state_cond.notify_all()
                            fresh = True
                    if fresh and self._state_listeners:
                        self._notify_state_listeners(snapshot, (left, right))
                elif len(arms) == 1 and self._state_listeners:
                    self._notify_one_arm(side, arm)
                self._state_sides.clear()
                self._state_side_ts.clear()
            if self._rec is not None and self._recording_engaged:
                self._record_sides.add(side)
                if slots:
                    self._record_side_ts[side] = max(
                        value[3] for value in slots.values()
                    )
                if self._record_sides >= expected_sides:
                    # The core packets carry motor-frame positions. Standard
                    # `_meas.npz` files carry joint-frame positions (zero at
                    # rest, normalized gripper), so convert through the same
                    # AxolArm properties the classic recorder uses. Constant
                    # motor offsets do not affect vibration spectra, but raw
                    # values make pose attribution and replay incorrect.
                    for record_side, record_arm in arms.items():
                        base = record_side * 8
                        self._record_qm[base : base + 8] = record_arm.positions
                        self._record_tq[base : base + 8] = record_arm.torques
                    # FeedbackSlot timestamps use time.time() (reconstructed
                    # from the core's per-frame age). Convert their mean to
                    # the recorder's monotonic epoch at the instant of use;
                    # this preserves the real 240 Hz sample grid even when
                    # Python receives several socket packets in a burst.
                    wall_ts = sum(
                        self._record_side_ts[s] for s in expected_sides
                    ) / len(expected_sides)
                    mono_ts = wall_ts + (time.monotonic() - time.time())
                    self._rec.record(
                        timestamp=mono_ts,
                        qm=self._record_qm,
                        tq=self._record_tq,
                    )
                    self._record_sides.clear()
                    self._record_side_ts.clear()

        return feed

    @property
    def last_target_seqs(self) -> tuple[int | None, int | None]:
        """``(left, right)``: the seq of the newest target sent to each arm.

        Every :meth:`motion_control` (and gravity comp) sends each arm one
        target with its own seq; the core reports when it started applying
        it (see :meth:`add_state_listener`). ``None`` before the first send.
        """
        return self._sent_seq.get(0), self._sent_seq.get(1)

    def add_state_listener(self, listener: Callable[..., None]) -> None:
        """Call ``listener`` with every complete 240 Hz state sample.

        Called as ``listener(perf_ts, positions, velocities, torques,
        applied)`` on the telemetry thread, where each array is ``(16,)``: the
        left arm's 8 joints then the right arm's, in Joint order and the units
        of :attr:`AxolArm.positions`, :attr:`AxolArm.velocities` and
        :attr:`AxolArm.torques`. ``applied`` is ``(left_seq, left_ts,
        right_seq, right_ts)``: per arm, the seq of the newest target the core
        has started sending to the motors and when (``perf_counter``), NaN
        before the first. An arm this robot doesn't have reads NaN.
        It must be quick and must not block; an exception is logged once and
        the listener is dropped.
        """
        self._state_listeners.append(listener)

    def remove_state_listener(self, listener: Callable[..., None]) -> None:
        """Stop calling a listener added with :meth:`add_state_listener`."""
        with contextlib.suppress(ValueError):
            self._state_listeners.remove(listener)

    def _notify_one_arm(self, side: int, arm: AxolArm) -> None:
        """A one-arm robot's sample for the listeners, the other arm's half NaN."""
        none = np.full(len(Joint), np.nan, dtype=np.float32)
        try:
            pos, trq = arm.positions.copy(), arm.torques.copy()
        except (KeyError, MotorError, RuntimeError, TypeError, ValueError):
            return
        perf_ts = time.perf_counter() - (time.time() - self._state_side_ts[side])
        halves = (pos, none, trq, none) if side == 0 else (none, pos, none, trq)
        arms = (arm, None) if side == 0 else (None, arm)
        self._notify_state_listeners((perf_ts, *halves), arms)

    def _notify_state_listeners(
        self, snapshot: tuple, arms: tuple[AxolArm | None, AxolArm | None]
    ) -> None:
        perf_ts, left_pos, right_pos, left_trq, right_trq = snapshot
        none = np.full(len(left_pos), np.nan, dtype=np.float32)
        try:
            velocities = np.concatenate(
                [none if arm is None else arm.velocities for arm in arms]
            )
        except (KeyError, MotorError, RuntimeError, TypeError, ValueError):
            velocities = np.full(2 * len(left_pos), np.nan, dtype=np.float32)
        positions = np.concatenate([left_pos, right_pos])
        torques = np.concatenate([left_trq, right_trq])
        applied = self._applied_targets()
        for listener in list(self._state_listeners):
            try:
                listener(perf_ts, positions, velocities, torques, applied)
            except Exception:  # noqa: BLE001 - never break the telemetry feed
                _logger.exception("rt: state listener failed; removing it")
                self.remove_state_listener(listener)

    def _applied_targets(self) -> tuple[float, float, float, float]:
        """``(left_seq, left_ts, right_seq, right_ts)`` from the link, NaN-filled."""
        out = [math.nan] * 4
        wall_minus_perf = time.time() - time.perf_counter()
        for side in (0, 1):
            applied = self._link.applied.get(side)
            if applied is not None:
                seq, wall_ts = applied
                out[2 * side] = float(seq)
                out[2 * side + 1] = wall_ts - wall_minus_perf
        return out[0], out[1], out[2], out[3]

    def state_nearest(
        self, target_perf_ts: float, timeout: float = 0.1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
        """Return the telemetry snapshot nearest a camera exposure timestamp.

        Waits briefly for the upper bracket because a camera frame can become
        visible just before the next 240 Hz feedback packet reaches Python.
        Targets older than retained history fail rather than clamping to stale
        state. Returned arrays are independent copies of the retained sample.
        """
        deadline = time.perf_counter() + timeout
        with self._state_cond:
            while True:
                if self._state_history:
                    oldest_ts = self._state_history[0][0]
                    newest_ts = self._state_history[-1][0]
                    if target_perf_ts < oldest_ts:
                        return None
                    if target_perf_ts <= newest_ts:
                        history = list(self._state_history)
                        timestamps = [entry[0] for entry in history]
                        upper = bisect.bisect_left(timestamps, target_perf_ts)
                        if upper == 0:
                            chosen = history[0]
                        elif upper == len(history):
                            chosen = history[-1]
                        else:
                            before = history[upper - 1]
                            after = history[upper]
                            # Exact ties choose the later sample, matching the
                            # collection snapshot ring.
                            chosen = (
                                after
                                if after[0] - target_perf_ts
                                <= target_perf_ts - before[0]
                                else before
                            )
                        ts, left_pos, right_pos, left_trq, right_trq = chosen
                        return (
                            left_pos.copy(),
                            right_pos.copy(),
                            left_trq.copy(),
                            right_trq.copy(),
                            ts,
                        )
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._state_cond.wait(remaining)

    @property
    def holdover_s(self) -> float:
        """How long a late target glides to rest before the arms hold (s).

        :data:`HOLDOVER_MAX_S` on the default tracking profile, ``0`` on
        ``mink``, which holds the last target as soon as it is late.
        """
        profile = getattr(self, "_tracking_profile", "default")
        return HOLDOVER_MAX_S if profile == "default" else 0.0

    @property
    def records_measurements_at_control_rate(self) -> bool:
        """Whether this wrapper owns the standard ``_meas`` recording."""
        return self._rec is not None

    def set_recording_engaged(self, engaged: bool) -> None:
        """Gate measured and Rust-internal traces to the VR engaged segment."""
        if engaged == self._recording_engaged:
            return
        if self._rec is None:
            return
        if engaged:
            self._link.set_recording_engaged(engaged)
            self._recording_engaged = True
            self._rec.set_engaged(True)
            return

        # Clear local state before touching a faulted core: RtLink._send may
        # reject the trace packet, but teardown and recorder finalization must
        # still proceed. Disengagement is deliberately best-effort.
        self._recording_engaged = False
        self._record_sides.clear()
        self._record_side_ts.clear()
        try:
            self._link.set_recording_engaged(False)
        except Exception as exc:  # noqa: BLE001 - core may already be faulted
            _logger.warning("rt: could not disengage the core trace (%s)", exc)
        try:
            self._rec.set_engaged(False)
        except Exception:  # noqa: BLE001 - do not abort hardware teardown
            _logger.exception("rt: could not disengage the measurement trace")

    async def _wait_for_caches(self) -> None:
        """Block until the core's telemetry stream is flowing for every arm.

        The caches were already primed by the pre-arm direct reads; this
        confirms the core's own feedback path (MIT replies -> `F` packets)
        is live before the caller starts streaming against it.
        """
        await self.wait_for_telemetry(timeout=2.0)

    def _make_sink(self, side: int):
        def sink(cmds: list[tuple[float, ...]]) -> None:
            self._seq += 1
            self._link.send_target(side, self._seq, cmds)
            self._sent_seq[side] = self._seq

        return sink

    @property
    def fault(self) -> str | None:
        """The core's latched ``fault: ...``, or ``None`` while healthy.

        After a fault the core has stopped streaming and the motors hold
        their last command; :meth:`disable` deliberately leaves them that
        way. Flows that must *prove* a torque-off (diagnostics) check this
        before trusting a disable.
        """
        return self._link.fault

    @property
    def limp(self) -> str | None:
        """Why the core went limp (``limp: ...``), or ``None`` while healthy.

        Once set, the arms are at kp = 0 with gravity feedforward for the
        rest of the session and :meth:`motion_control` streams gravity comp
        instead of tracking. Flows may check this to end their loop; leaving
        it running is safe — the arms just stay hand-guidable.
        """
        return self._link.limp

    async def motion_control(
        self, left: np.ndarray | None = None, right: np.ndarray | None = None
    ) -> None:
        """Production motion_control math; the sink ships the result.

        While the core is limp (see :attr:`limp`), this streams one
        gravity-comp cycle instead: the core ignores stiffness anyway, and
        what it needs from Python is gravity evaluated at the *measured*
        (hand-guided) pose, not at a target the arm can no longer follow.
        Every control loop keeps its cadence, the arms stay weightless, and
        the         operator guides them to rest and stops the session.
        """
        self._require_enabled("motion_control()")
        limp = self._link.limp
        if limp is not None:
            if not self._limp_announced:
                self._limp_announced = True
                _logger.warning(
                    "rt: core is limp (%s) — arms are in gravity comp and will "
                    "not track; hand-guide them to rest, then stop and restart "
                    "the session",
                    limp,
                )
            await self.gravity_compensate(kd=_LIMP_KD)
            return
        tasks = []
        if left is not None and self._robot.left is not None:
            tasks.append(self._robot.left.motion_control(left))
        if right is not None and self._robot.right is not None:
            tasks.append(self._robot.right.motion_control(right))
        if tasks:
            await asyncio.gather(*tasks)

    async def gravity_compensate(
        self,
        kd: float = 0.5,
        free_joints: set[Joint] | None = None,
        gripper_targets: tuple[float | None, float | None] | None = None,
    ) -> None:
        """One gravity-comp cycle, streamed through the core's command sink.

        Backs the guarded-return contact hold (limp arms, gravity held by
        feedforward). With the sinks installed, ``AxolArm.gravity_compensate``
        ships its tuples to the core instead of the bus — Python never
        touches the wire.
        """
        self._require_enabled("gravity_compensate()")
        await self._robot.gravity_compensate(kd, free_joints, gripper_targets)

    def _require_enabled(self, what: str) -> None:
        if not self._armed:
            raise MotorError(
                f"{what} requires the realtime core: call enable() (with the "
                "default hold=True) first"
            )

    def torque_residuals(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Per-arm measured-minus-gravity torques from the telemetry caches.

        The core's telemetry refreshes measured torque every tick, so this
        needs no CAN traffic.
        """
        return self._robot.torque_residuals()

    def reset_command_state(self) -> None:
        """Clear command history on both arms (pure Python state)."""
        self._robot.reset_command_state()

    def set_spring_caps(self, caps: Mapping[Joint, float] | None) -> None:
        """Live per-joint spring-torque caps on both arms (see ``AxolArm.set_spring_caps``).

        Each tracked command carries its cap to the core, which clamps the
        wire position to within ``cap / kp`` of measured for that joint —
        the tighter of this and the configured ``torque_limit``. Applies
        from the next :meth:`motion_control`.
        """
        self._robot.set_spring_caps(caps)

    def reset_gravity_hold(self) -> None:
        """Re-snapshot the gravity-comp hold setpoint (pure Python state)."""
        self._robot.reset_gravity_hold()

    def set_payload(
        self,
        side: PayloadSide,
        mass: float,
        com: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Tell the gravity model what the gripper is holding.

        The payload is added to the gravity feedforward every joint gets, so
        an arm carrying it holds its commanded pose instead of sagging by
        ``unmodelled torque / kp`` — and gravity-comp hand-guiding stays
        weightless, and contact detection (:meth:`torque_residuals`) does not
        read the load as a collision. It is modelled as a point mass rigidly
        attached to the gripper, on top of the calibrated link masses.

        Call it when a grasp closes on the object, and ``set_payload(side, 0.0)``
        when it lets go: the feedforward changes on the next control cycle,
        so setting a payload the gripper is not yet carrying lifts the arm
        slightly (by the same ``torque / kp``) until it is.

        Pure model state — no CAN traffic — so it can be called at any time,
        enabled or not. It is not persisted: a permanently heavier
        end-effector belongs in the calibration instead
        (``axol tune.factory --mass wrist_3=<kg>``).

        Args:
            side: The arm holding it: ``"left"``, ``"right"``, or ``"both"``
                for one object carried between the two grippers (give each
                arm its share of the mass).
            mass: Payload mass in kg, ``0`` to
                :data:`~almond_axol.robot.gravity.MAX_PAYLOAD_KG`. ``0``
                removes the payload.
            com: Payload centre of mass in metres, in the gripper link frame —
                the end-effector frame forward kinematics reports. Where the
                fingers close is
                :data:`~almond_axol.constants.GRIPPER_TIP_OFFSET`.

        Raises:
            ValueError: An out-of-range mass, a CoM that is not three finite
                numbers within 0.5 m of the gripper, or an unknown side.
        """
        self._robot.set_payload(side, mass, com)

    def payload(self, side: PayloadSide) -> tuple[float, np.ndarray]:
        """The payload set on one arm: ``(mass_kg, com_m)`` in the gripper frame."""
        return self._robot.payload(side)

    # -- State reads ------------------------------------------------------------
    #
    # While enabled, position / velocity / torque come from the caches the
    # core's per-tick telemetry fills (no CAN sent from Python). Everything
    # else needs the bus and is only available on a quiet one.

    def _cached_pair(
        self, per_arm: Callable[[AxolArm], np.ndarray]
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        def one(arm: AxolArm | None) -> np.ndarray | None:
            return per_arm(arm) if arm is not None else None

        return one(self._robot.left), one(self._robot.right)

    async def get_positions(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Joint positions (rad; gripper ``[0, 1]``) for both arms.

        While enabled, from the telemetry-filled caches — every joint,
        gripper included, refreshes from the core's per-tick packets.
        """
        if not self._armed:
            return await self._robot.get_positions()
        return self._cached_pair(lambda arm: arm.positions.copy())

    async def get_velocities(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Joint velocities (rad/s) for both arms."""
        if not self._armed:
            return await self._robot.get_velocities()
        return self._cached_pair(
            lambda arm: np.array(
                arm._pad_absent([m.velocity for m in arm.motors.values()]),
                dtype=np.float32,
            )
        )

    async def get_torques(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Joint torques (Nm on Damiao, A on MyActuator) for both arms."""
        if not self._armed:
            return await self._robot.get_torques()
        return self._cached_pair(lambda arm: arm.torques.copy())

    async def get_temperatures(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Motor temperatures (°C). Quiet bus only."""
        self._require_quiet_bus("get_temperatures()")
        return await self._robot.get_temperatures()

    async def get_voltages(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Bus voltages (V). Quiet bus only."""
        self._require_quiet_bus("get_voltages()")
        return await self._robot.get_voltages()

    async def get_error_codes(
        self,
    ) -> tuple[list[MotorStatus] | None, list[MotorStatus] | None]:
        """Per-motor status flags. Quiet bus only."""
        self._require_quiet_bus("get_error_codes()")
        return await self._robot.get_error_codes()

    async def get_holding(self) -> tuple[list[bool] | None, list[bool] | None]:
        """Enabled-and-holding per motor (usable right after :meth:`connect`).

        Quiet bus only; while enabled every motor is holding by definition.
        """
        self._require_quiet_bus("get_holding()")
        return await self._robot.get_holding()

    async def get_gains(
        self,
    ) -> tuple[list[MotorGains] | None, list[MotorGains] | None]:
        """Per-motor gains. Quiet bus only."""
        self._require_quiet_bus("get_gains()")
        return await self._robot.get_gains()

    # -- State writes (quiet bus only) ------------------------------------------

    async def clear_errors(self) -> None:
        """Clear latched error flags on all motors."""
        self._require_quiet_bus("clear_errors()")
        await self._robot.clear_errors()

    async def set_control_mode(self, mode: ControlMode) -> None:
        """Set ``ControlMode`` on all motors (MyActuator motors reboot)."""
        self._require_quiet_bus("set_control_mode()")
        await self._robot.set_control_mode(mode)

    async def set_gains(
        self,
        left: dict[Joint, MotorGains] | None = None,
        right: dict[Joint, MotorGains] | None = None,
    ) -> None:
        """Write motor gains per joint (persisted to non-volatile memory)."""
        self._require_quiet_bus("set_gains()")
        await self._robot.set_gains(left or {}, right or {})

    async def set_zero_position(
        self,
        left: list[Joint] | None = None,
        right: list[Joint] | None = None,
    ) -> None:
        """Zero the given joints at their current position."""
        self._require_quiet_bus("set_zero_position()")
        await self._robot.set_zero_position(left, right)

    async def set_acceleration(
        self,
        left: dict[Joint, float] | None = None,
        right: dict[Joint, float] | None = None,
    ) -> None:
        """Set per-joint acceleration ramps (rad/s²)."""
        self._require_quiet_bus("set_acceleration()")
        await self._robot.set_acceleration(left or {}, right or {})

    async def set_positions_velocity(
        self,
        left: np.ndarray | None = None,
        right: np.ndarray | None = None,
        max_speed: float = 0.0,
    ) -> None:
        """Position command with a speed limit per arm."""
        self._require_quiet_bus("set_positions_velocity()")
        await self._robot.set_positions_velocity(left, right, max_speed)

    async def set_velocity(
        self,
        left: np.ndarray | None = None,
        right: np.ndarray | None = None,
    ) -> None:
        """Velocity command per arm."""
        self._require_quiet_bus("set_velocity()")
        await self._robot.set_velocity(left, right)

    # -- Teardown ---------------------------------------------------------------

    async def disconnect(self) -> None:
        """Close the CAN buses leaving motor torque exactly as it is.

        While enabled: release the bus with every motor left holding its
        last command, for flows that hand a still-energized robot to a later
        process (``diag.arm-cycle`` leaves the grippers clamped on the item
        for ``diag.arm-cycle-release`` to release; ``diag.lift-cycle`` must never
        torque off arms that are out of their clearance pose). No disarm is
        sent — the core exits on the closed link and, as on every exit that
        is not an explicit ``D``, leaves each motor holding its last MIT
        command on firmware gains, gravity feedforward included. Host
        damping stops with the core, exactly as when a classic session
        closed its buses without disabling. A later ``enable()`` picks the
        robot up from there.

        After :meth:`connect` only: closes the maintenance proxies.
        """
        self._preserve_disconnect_pending = True
        if not self._armed and not self._core_started:
            await self._robot.disconnect()
            self._preserve_disconnect_pending = False
            return
        if self._rec is not None:
            self.set_recording_engaged(False)
        for _side, arm in self._arms():
            arm._command_sink = None
            await arm.close_joint_tracker()
        self._link.on_feedback = None
        original_process = self._link._proc
        try:
            await self._link.close()
        except BaseException as exc:
            # Retain the runtime and its ownership flags for a preserving
            # retry. A failed close must never fall back to torque-off or
            # let another process take over a possibly live core's buses.
            if self._link._proc is None and original_process is not None:
                self._link._proc = original_process
            raise HardwareCleanupError(
                "rt: preserving disconnect failed; core ownership is uncertain"
            ) from exc
        try:
            core_stopped = all(
                process is None or process.poll() is not None
                for process in (original_process, self._link._proc)
            )
        except BaseException as exc:
            if self._link._proc is None and original_process is not None:
                self._link._proc = original_process
            raise HardwareCleanupError(
                "rt: cannot verify core exit; hardware ownership is uncertain"
            ) from exc
        if not core_stopped:
            if self._link._proc is None and original_process is not None:
                self._link._proc = original_process
            raise HardwareCleanupError(
                "rt: core is still running after disconnect; "
                "hardware ownership is uncertain"
            )
        self._armed = False
        self._core_started = False
        self._preserve_disconnect_pending = False
        if self._rec is not None:
            try:
                self._rec.dump()
            except Exception:  # noqa: BLE001 - continue trace finalization
                _logger.exception("rt: could not dump the measurement trace")
        _logger.info("rt: disconnected — motors left holding their last command")

    async def disable(self) -> None:
        """Disarm the core and tear the link down.

        On a healthy session this is the operator's deliberate stop: the core
        disables the motors on ``D`` and Python repeats the disable once the
        bus is free.

        After a core ``fault:`` — or when the core is gone and cannot ack the
        disarm — the arms are deliberately *left holding* their last command.
        After a ``limp:`` they are left limp (kp = 0, last gravity
        feedforward). The core never disables on either, and neither does
        this teardown: a disabled arm falls; a holding or limp arm waits for
        the operator. Matches the classic controller, where a session dying
        mid-command left the motors holding for the next ``enable()``.

        Without a core for this session (after :meth:`connect` only) this is
        the classic torque-off over the maintenance proxies.

        Before any bus has ever been opened there is nothing to torque off:
        no frame has left this process, so the motors are exactly as they
        were found. That is the ``disable()`` a context manager or teleop
        teardown issues after an :meth:`enable` that failed before its core
        started (``axol-rt`` missing or stale, config rejected). The classic
        torque-off could only raise over the unopened bus there, turning a
        startup error into a false "hardware ownership uncertain" lockout
        upstream. (A failed ``enable()`` rolls itself back through
        :meth:`_rollback_enable`, which torques off only the motors it
        brought up.)
        """
        if getattr(self, "_preserve_disconnect_pending", False):
            await self.disconnect()
            return
        if not self._core_started:
            buses = self._buses()
            if all(bus.never_opened for bus in buses):
                _logger.info(
                    "rt: disable() before any CAN bus was opened — no motor "
                    "traffic was sent, nothing to torque off"
                )
                return
            if not all(bus.is_open for bus in buses):
                # A rolled-back enable() closes the buses it used, leaving
                # the joints it found holding still holding: the torque-off
                # needs them reopened, but never under a live core.
                core_process = self._link._proc
                if core_process is not None and core_process.poll() is None:
                    raise HardwareCleanupError(
                        "rt: core process is still running; refusing to reopen "
                        "maintenance proxies for the torque-off"
                    )
                await self._robot.connect(purge_stale=False)
            await self._robot.disable()
            return
        if self._rec is not None:
            self.set_recording_engaged(False)
        for _side, arm in self._arms():
            arm._command_sink = None
            await arm.close_joint_tracker()
        self._link.on_feedback = None
        fault = self._link.fault
        if fault is not None:
            _logger.warning(
                "rt: core reported %s — leaving the motors holding their last "
                "command (not disabling); the arms are still energized",
                fault,
            )
        elif self._link.limp is not None:
            fault = self._link.limp
            _logger.warning(
                "rt: core is limp (%s) — leaving the motors at kp = 0 with their "
                "last gravity feedforward (not disabling); the arms are still "
                "energized and hand-guidable",
                fault,
            )
        try:
            await self._link.disarm()
        except Exception as exc:  # noqa: BLE001 - core may already be gone
            # No ack means the core did not run its disable — it faulted,
            # crashed, or the link is gone. Treat it like a fault below: the
            # motors are holding whatever they last received, and dropping
            # them from here would turn a host-side failure into a fall.
            _logger.warning(
                "rt: disarm failed (%s); leaving the motors holding, core "
                "teardown continues",
                exc,
            )
            if fault is None:
                fault = f"disarm failed: {exc}"
        try:
            await self._link.close()
        except Exception:  # noqa: BLE001 - continue with maintenance disable
            _logger.exception("rt: core link teardown failed")
        self._armed = False
        self._core_started = False
        # Reopen Rust maintenance proxies only after proving that the core's
        # bus-owning process has exited.
        buses = self._buses()
        core_process = self._link._proc
        core_stopped = core_process is None or core_process.poll() is not None
        if core_stopped:
            results = await asyncio.gather(
                *(bus.start() for bus in buses), return_exceptions=True
            )
        else:
            # Never contend for SocketCAN with a core whose teardown failed.
            # Its own watchdog/exit guard remains the only safe motor owner.
            _logger.error(
                "rt: core process is still running; refusing to reopen "
                "maintenance proxies"
            )
            results = [RuntimeError("realtime core still owns the bus")] * len(buses)
        for bus, result in zip(buses, results):
            if isinstance(result, BaseException):
                _logger.warning(
                    "rt: could not reopen maintenance proxy on %s (%s)",
                    bus._channel,
                    result,
                )
        if fault is not None:
            # Fault/limp path: close the Python buses without touching
            # torque. The core left the motors holding (or limp) on purpose;
            # a Python-side disable here would drop the arms it just kept up.
            try:
                await self._robot.disconnect()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                _logger.exception("rt: python-side disconnect failed")
        else:
            # Deliberate stop, acked by the core: it already disabled the
            # motors on disarm; repeating the shutdown from Python is
            # harmless (the bus is free again) and covers a partial disable.
            # Also closes the Python buses.
            try:
                await self._robot.disable()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                _logger.exception("rt: python-side disable failed")
        if self._rec is not None:
            # Join any disengage writer before teardown returns.
            try:
                self._rec.dump()
            except Exception:  # noqa: BLE001 - continue trace finalization
                _logger.exception("rt: could not dump the measurement trace")
        if self._record_prefix is not None and core_stopped:
            # Rust deliberately writes its high-volume trace outside Python
            # while armed. The bus is down now, so compacting cannot perturb
            # control timing and the operator gets one coherent recording.
            from ..teleop.recorder import compact_rt_trace

            try:
                await asyncio.to_thread(compact_rt_trace, self._record_prefix)
            except Exception:  # noqa: BLE001 - retain raw CSVs for recovery
                _logger.exception("rt: could not compact the control trace")
        elif self._record_prefix is not None:
            _logger.warning(
                "rt: retaining raw control trace because the core is still running"
            )
