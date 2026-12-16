"""Per-joint and per-arm configuration dataclasses.

A single :class:`JointConfig` carries everything needed to drive one arm
joint: impedance gains (``kp``, ``kd``), the friction-compensation model
(:class:`FrictionParams`), and the inertial of the body that joint drives
(``mass`` and ``com`` — the latter expressed in the body's URDF link frame,
used by :class:`almond_axol.robot.gravity.GravityCompensator` to compute
gravity feedforward).

:class:`ArmConfig` bundles the seven per-joint configs and a
:class:`PositionForceConfig` for the gripper. :class:`AxolConfig` holds the
left and right :class:`ArmConfig` plus a few global knobs. Defaults encode
the production-tuned values; override individual fields at construction or
via :func:`dataclasses.replace`::

    from almond_axol.robot.config import AxolConfig, FrictionParams
    from almond_axol.robot import Axol

    config = AxolConfig()
    config.left.elbow.kp = 200
    config.left.elbow.mass = 0.6
    config.left.elbow.com = (-0.025, 0.0, -0.07)
    config.left.elbow.friction = FrictionParams(fc=0.4, k=10.0, fv=0.05, fo=0.0)
    async with Axol(config=config) as axol: ...
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

from ..constants import (
    ARM_JOINTS,
    GRIPPER_MAX_TORQUE,
    GRIPPER_TYPES,
    AxolModel,
    Joint,
    is_parcel_gripper,
    normalize_gripper,
    normalize_wrist_camera,
)
from ..motor.motor import _JOINT_CONFIG
from .calibration import (
    CALIBRATION_PATH,
    FACTORY_CALIBRATION_PATH,
    load_calibration,
    load_factory_calibration,
)
from .identity import hub_serial
from .motor_models import (
    MOTOR_MODELS_PATH,
    X8_150,
    load_motor_models,
    shoulder_variant,
)

_logger = logging.getLogger(__name__)
_warned_calibration_identity = False


@dataclass
class FrictionParams:
    """tanh-Coulomb + viscous friction model.

    ``τ_friction = (fc + fl · |τ_gravity|) · tanh(k · v) + fv · v + fo``

    where ``v`` is the joint velocity (rad/s) and ``τ_gravity`` the gravity
    feedforward the joint is carrying.

    Attributes:
        fc: Coulomb friction magnitude (Nm) at zero gravity load.
        k:  Tanh sharpness factor — larger is closer to a sign() function.
        fv: Viscous friction coefficient (Nm·s/rad).
        fo: Constant friction offset (Nm). Captures direction-independent
            biases such as imperfect gravity compensation or motor cogging.
        fl: Load-proportional Coulomb friction, Nm per Nm of gravity
            feedforward. Planetary gear friction grows with the torque the
            meshes carry: right shoulder_1's sliding friction measured
            ~0.6 Nm at rest and ~1.5 Nm under 12 Nm of load (slope ≈ 0.08),
            and its breakaway 0.66 Nm at rest against 2.4–3.3 Nm loaded. A
            constant ``fc`` fitted at moderate load therefore over-compensates
            at rest (kicking the joint at every reversal) and under-compensates
            at reach. ``0`` (default) keeps the constant model; ``tune.friction``
            fits it when its sweep spans enough load.
    """

    fc: float
    k: float
    fv: float
    fo: float
    fl: float = 0.0


@dataclass
class FirmwareGains:
    """MyActuator firmware loop gains, written to the motor's ROM at enable.

    These are the gains of the motor's own cascaded controller — position
    PI → speed PI → current PI — which is the loop a joint runs on when its
    ``wire_mode`` is ``a4``. Under the MIT impedance frame (``wire_mode``
    ``mit``, the production law) the firmware ignores the position and speed
    gains; ``kp`` / ``kd`` on :class:`JointConfig` are the impedance gains
    and travel with every command. The current loop runs under both, and is
    not set here: bring-up keeps it at the set the motor's firmware ships
    with (``almond_axol.motor.myactuator.stock_current_gains``).
    Each field is ``None`` by default, meaning "leave whatever the
    motor holds". A set value is compared against the motor's stored gain
    while the joint is still disabled at enable (the only state a MyActuator
    accepts a ROM write in) and written only if it differs, so the flash is
    touched once per change, not once per bring-up. Identified with
    ``axol tune.a4``; protocol V4.2+ firmware only.

    Attributes:
        position_kp: Position loop proportional gain: position error →
                  speed setpoint. Sets the loop bandwidth. Stock 0.008 on the
                  X8-P20 shoulders (~0.3 Hz), which stick-slips at creep
                  speed; 0.2 removes the stairs and 0.3 is the knee before
                  the loop's ~5 Hz mode and a speed-loop buzz appear.
        position_ki: Position loop integral gain. Leave at the stock 0: on
                  top of the speed integrator it hunts around the target.
        position_kd: Position loop derivative gain (protocol V4.2+ index
                  0x09). Stored and read back by the firmware but measured
                  inert in the 0xA4 loop on the X8-P20 — 0.1, 0.3 and 0.6
                  produced identical traces — so it is carried for
                  completeness, not as a damping knob.
        speed_kp: Speed loop proportional gain: velocity error → current.
                  The only damping term the 0xA4 loop has; also the buzz
                  knob (0.15 doubled the >20 Hz current on shoulder_1).
        speed_ki: Speed loop integral gain. Lower is smoother on a geared
                  joint: the integrator winds up while the joint is stuck and
                  dumps it at release, so the stock 1e-4 feeds the surge
                  (2e-4 limit-cycled at 5 Hz); 1e-5 halves the mode's current.
        profile_acc: **Damiao only.** The position-velocity mode's profiler
                  ramp, rad/s² — written to both ACC and (negated) DEC. Every
                  streamed target is reached along a trapezoid under this
                  acceleration, so it caps how fast the wrist can follow: the
                  wrists ship at 2 rad/s² (115 deg/s²), which cannot keep up
                  with a 200 Hz stream — the loop hunts at ~5 Hz, 3x the
                  impedance frame's 3-15 Hz error — and would take half a
                  second to reach teleop speed. 50 is above the core
                  tracker's 33 rad/s² limit (the profile never binds) while
                  still rounding each 5 ms step; 50 and 200 scored alike in
                  ``tune.a4``. A MyActuator joint uses ``planner_accel``.
        planner_accel: **MyActuator only.** The 0xA4 position planner's stored
                  acceleration and deceleration, dps/s (0x43), written at
                  enable like the gains. Only two values follow a stream:
                  ``0`` is direct PI tracking of each target, ``60000`` (the
                  protocol maximum) makes the planner finish each step within
                  the tick — anything between re-plans every target and the
                  joint barely moves. On the X6-P20 elbow ``tune.a4`` tracked a
                  3 deg/s triangle to 0.02° RMS with 4 ms lag at 60000 against
                  0.23° / 74 ms direct. 60000 wants ``cap_track`` too.
        cap_track: **Host side, 0xA4 joints with the planner on.** Each tick's
                  0xA4 speed cap as this multiple of the commanded speed
                  (floor 1 dps) instead of the fixed tracker limit: at a fixed
                  cap the planner bursts through each step and idles the rest
                  of the tick (4x the current spread on the elbow); 1.1-1.2
                  moved it continuously. Leave unset under direct tracking —
                  there the cap is a hard limit on the PI output and a tight
                  one never lets the loop catch up. Not a motor parameter:
                  carried to the realtime core, never written to the motor.
        planner_lead_ms: **Host side, 0xA4 joints on the planner.** Each
                  tick's 0xA4 target is sent this far ahead along the core
                  tracker's velocity. The planner reaches a target that is
                  exactly on the trajectory before its step ends and stops for
                  the rest of it — a speed ripple at the step rate (half the
                  right elbow's speed error at 60-120 Hz on the 240 Hz lane);
                  a few ms ahead keeps it cruising. 0-50; not written to the
                  motor.
        tf_rated_current_a: **Host side, MyActuator 0xA4 joints.** The motor's
                  rated current (A, from its datasheet, or estimated with
                  ``tune.a4 --tf-probe``). Set, the realtime core sends the
                  joint's position command as **0x73** (protocol V4.4:
                  position control with torque feedforward) carrying the host
                  feedforward — gravity and inertia — in the int8 1%-of-rated-current unit the firmware takes,
                  scaled with the joint's torque constant; faded in over a
                  second so the speed integrator can hand the load over. Only
                  on firmware that implements 0x73 (VersionDate 2026042402 or
                  later: the X8-P20 shoulders, not the X6-P20 elbow's
                  2025070202) — elsewhere the joint stays on plain 0xA4 and
                  the core logs why. Unset (default): plain 0xA4. Direct
                  tracking only (``planner_accel`` 0): with the planner on the
                  firmware ignores the feedforward. Not written to the motor.
    """

    position_kp: float | None = None
    position_ki: float | None = None
    position_kd: float | None = None
    speed_kp: float | None = None
    speed_ki: float | None = None
    profile_acc: float | None = None
    planner_accel: float | None = None
    cap_track: float | None = None
    planner_lead_ms: float | None = None
    tf_rated_current_a: float | None = None

    def __post_init__(self) -> None:
        check_firmware_extras(self.planner_accel, self.cap_track, self.planner_lead_ms)
        if self.tf_rated_current_a is not None and not (
            math.isfinite(self.tf_rated_current_a) and self.tf_rated_current_a > 0.0
        ):
            raise ValueError(
                f"tf_rated_current_a {self.tf_rated_current_a:g}: the motor's rated "
                "current in amps (> 0), or unset for plain 0xA4"
            )

    def as_dict(self) -> dict[str, float]:
        """The set motor parameters, keyed by name (``cap_track``,
        ``planner_lead_ms`` and ``tf_rated_current_a`` excluded: they are the
        realtime core's, not the motor's)."""
        return {
            f.name: float(v)
            for f in fields(self)
            if f.name not in _HOST_FIRMWARE_FIELDS
            and (v := getattr(self, f.name)) is not None
        }


#: ``FirmwareGains`` fields the realtime core uses; never written to a motor.
_HOST_FIRMWARE_FIELDS = frozenset(
    {"cap_track", "planner_lead_ms", "tf_rated_current_a"}
)


def check_firmware_extras(
    planner_accel: float | None,
    cap_track: float | None,
    planner_lead_ms: float | None = None,
) -> None:
    """Refuse a planner acceleration or cap tracking that cannot follow a stream.

    Raises:
        ValueError: ``planner_accel`` not 0 / 60000, ``cap_track`` below 1
            (a cap under the commanded speed can never keep up), or
            ``planner_lead_ms`` outside 0..50.
    """
    if planner_accel is not None and float(planner_accel) not in (0.0, 60000.0):
        raise ValueError(
            f"planner_accel {planner_accel:g}: only 0 (direct tracking) or 60000 "
            "(the planner finishing each step within the tick) follow a stream — "
            "values in between re-plan every target and the joint barely moves"
        )
    if cap_track is not None and not (cap_track == 0.0 or cap_track >= 1.0):
        raise ValueError(
            f"cap_track {cap_track:g}: a cap under the commanded speed never keeps "
            "up — use >= 1 (1.1-1.2 tested), or 0 / unset for the fixed cap"
        )
    if planner_lead_ms is not None and not 0.0 <= planner_lead_ms <= 50.0:
        raise ValueError(f"planner_lead_ms {planner_lead_ms:g}: must be within 0..50")


@dataclass
class JointConfig:
    """Full per-joint configuration: gains + friction + driven body inertial.

    Each arm joint drives exactly one URDF body; ``mass`` and ``com`` describe
    that body in its own link frame. The gravity compensator (see
    :class:`almond_axol.robot.gravity.GravityCompensator`) reads these to
    overwrite the placeholder inertials in the bundled URDF.

    Attributes:
        kp:       Position stiffness for impedance control [0, 500].
        kd:       Velocity damping for impedance control, encoded against
                  [0, 5] on every motor family and firmware. (The MyActuator
                  V4.4 changelog claims a widened 0-50 range, but hardware
                  decodes the 12-bit field against 0-5 on all versions; the
                  historical defaults here were tuned under the wrong 0-50
                  encoding and have been divided by 10, preserving the exact
                  wire bits and therefore the tuned behavior.)
        friction: Parameters of the friction-compensation model.
        mass:     Mass of the body driven by this joint (kg). For ``wrist_3``
                  this includes the gripper assembly (fixed-jointed to
                  ``*_w2``) and the Camera Kit wrist camera and mount.
        com:      Centre of mass of the same body, in the body's URDF link
                  frame (m).
        j_eff:    Effective scalar inertia (kg·m²) for acceleration
                  feedforward: ``τ = j_eff · q̈_des`` is added to ``t_ff``
                  so inertia is not driven through tracking error.
        kd_host:  Host-side velocity damping (Nm·s/rad):
                  ``τ = kd_host · (v_des − v_meas)`` is added to ``t_ff``,
                  with ``v_meas`` differentiated from measured positions at
                  the command rate. Needed on the high-inertia shoulders,
                  where the motor firmware's internal velocity estimate is
                  too filtered to damp the ~2 Hz closed-loop resonance —
                  measured on left shoulder_2 at kp=250: firmware kd=3.5
                  (tuned as "35" under the old 0-50 encoding) alone left a
                  62%-overshoot ring; kd_host=30 on top damped it
                  critically. The elbow needs its own dose for the same
                  reason, band-passed at its own mode (see ``kd_host_hz``).
                  Leave at 0 for joints whose firmware kd works (the wrists)
                  — and beware the failure mode that took shoulder_3's and
                  wrist_2's dampers away: past ~90 deg of loop phase lag the
                  "damping" torque arrives with the motion instead of
                  against it, and a damper whose band leaks onto a
                  structural mode above its centre *powers* that mode (see
                  the shoulder_3 comment below).
                  This value is the *max-inertia-pose* anchor: at runtime
                  the controller scales it by J(q)/J_ref, where J_ref is
                  the per-joint maximum reflected inertia over arm shapes
                  (URDF mass matrix), tapering it toward 0 in poses where
                  the joint's reflected inertia collapses (e.g. shoulder_1
                  with the arm raised to the side, or shoulder_3 at rest) —
                  there the mode is fast, the stale host torque arrives out
                  of phase, and un-scheduled kd_host measurably sustains
                  jitter (see ``AxolArm.motion_control``).
                  Never raise a joint's value past the highest verified
                  stable on its hardware without a step/teleop check —
                  the shipped shoulder 45s *are* that ceiling (60
                  re-sustained shoulder_2's ring): host damping runs at
                  the command rate on a one-cycle-stale velocity, so it
                  only works on modes well below that rate, and broadband
                  host damping at the old 120 Hz rate *fed* the elbow's
                  ~11 Hz mode (host-kd 39 there diverged violently; even
                  10 sustained a limit cycle on a full-size step).
        kd_host_hz: Centre frequency (Hz) of the band-pass confining this
                  joint's host damping to its resonance band (see ``BandPass``
                  in :mod:`almond_axol.robot.control`; the control math
                  works in rad/s internally — converted once at arm
                  construction). A damper centred on the wrong mode is
                  rolled off and phase-shifted exactly where the joint needs
                  it: with a fixed centre at the shoulders' 3.2 Hz *rest*
                  resonance, teleop bursts at 4.3-8.6 Hz (jit14/15 surveys)
                  saw only ~14% of the damping (-47° band-pass phase, -23°
                  differentiator, -12° loop delay). ``None`` (the default)
                  makes the centre *track the pose*: the shoulders' mode is
                  the impedance mode ωn = √(kp/J(q)) — validated against
                  hardware (2.2 Hz predicted at rest vs ~2-3 measured;
                  5.4 Hz raised to the side vs the 4.3-8.6 Hz burst band) —
                  so motion_control scales the hardware-anchored rest centre
                  (``DAMP_BP_W0``, 3.2 Hz) by √(J_rest/J(q)) each cycle.
                  Set an explicit value for joints whose ringing is
                  *structural* rather than the impedance mode (the elbow
                  rings at 6.7 Hz under load where √(kp/J) predicts 2.3 Hz —
                  transmission compliance, not reflected inertia).
        kd_host_q: Quality factor of that band-pass (bandwidth = centre/q).
                  ``None`` uses the shared default (``DAMP_BP_Q``, 0.8),
                  which keeps the band about an octave wide either side —
                  right for a pose-tracked centre that only *estimates* the
                  mode. The wide band is also the mechanism behind the
                  damping↔accuracy trade-off: centred low it reaches into
                  the <1.5 Hz intentional-motion band and drags the final
                  approach (measured on shoulder_1 as a step that never
                  enters the 5% settle band — a 0.2° RMS sub-Hz wander, not
                  a ring). When ``kd_host_hz`` is pinned on a *measured*
                  ring frequency, set q ≈ 2-3 to confine the damping to the
                  ring and release the approach. Production shoulder_1 uses
                  q=3 on both arms even with its pose-tracked centre: hardware
                  traces found a separate 12.5-13.6 Hz mast/forearm mode that
                  the old wide band could feed.
        torque_limit: Cap (Nm) on the impedance *spring* torque the joint may
                  develop against whatever blocks it. Enforced in the
                  realtime core each tick by clamping the position error the
                  wire carries: the commanded position is never sent more
                  than ``torque_limit / kp`` from the measured position, so
                  ``kp · error`` is bounded at ``torque_limit`` however far
                  the operator's target runs ahead of a blocked joint. Gravity
                  feedforward is on top of the cap (holding the arm's own
                  weight is not "pressing"); friction/inertia feedforwards
                  fall to zero on their own once the sent command stops
                  moving. ``inf`` (the default, on every joint) disables
                  it. A flow can tighten any joint's cap for a while on top
                  of this (``AxolArm.set_spring_caps``, carried per
                  command): box mode caps the wrists at
                  ``VRTeleopConfig.box_wrist_torque`` and, optionally, the
                  squeeze-carrying shoulders at
                  ``VRTeleopConfig.box_squeeze_torque``. The tighter of the
                  two applies. Impedance (``wire_mode`` ``"mit"``) joints
                  only: a firmware-loop joint (``"a4"`` / ``"pv"``) has no
                  spring to cap.
        stiction_gain: Error-sign Coulomb compensation, as a fraction of
                  ``friction.fc`` (see
                  :func:`almond_axol.robot.control.stiction_compensation`).
                  ``0`` (default) is the production law. Pushes up to
                  ``gain·fc`` toward the target while the joint is stuck and
                  the velocity feedforward has switched itself off, fading
                  out as that feedforward saturates — the lever for the
                  slow-motion stick-slip stairs of the high-ratio X8-P20
                  shoulders (0.3-0.6° at 2 Hz on right shoulder_1, where
                  breakaway is ~2.3× the fitted sliding ``fc``). Keep it
                  below the breakaway/``fc`` ratio ``axol tune.breakaway``
                  measures, or the term hunts around the target at rest.
        stiction_load_gain: Load-proportional part of that push, in Nm per
                  Nm of the joint's gravity feedforward: the peak push is
                  ``stiction_gain·fc + stiction_load_gain·|gravity|``.
                  Gear friction follows the transmitted torque — right
                  shoulder_1 broke away at 0.66 Nm at rest but at 2-3.3 Nm
                  under 10-15 Nm of gravity load — so a constant push
                  either hunts at rest or does nothing extended. Size it
                  from ``tune.breakaway --poses`` at loaded poses, or from
                  the excess torque at release in a slow replay trace.
        stiction_err_deg: Position error (degrees) at which that term
                  saturates. Smaller is a stiffer push-off; 0.1° is a few
                  encoder LSBs above the feedback noise floor.
        dither_nm: Peak amplitude (Nm) of a sinusoidal torque dither on the
                  feedforward (see :func:`almond_axol.robot.control.dither_step`);
                  ``0`` (default) off. Keeps a geared joint's meshes sliding
                  so its velocity-weakening friction cannot re-stick between
                  cycles — the lever for the X8-P20 shoulders' 2 Hz
                  stick-slip once feedforward and stiction compensation
                  have shrunk the stairs as far as they can. Start at 1-2 Nm
                  on a shoulder; it is audible.
        dither_hz: Dither frequency; above the arm's structural modes
                  (~35 Hz), below the core's 120 Hz Nyquist.
        wire_mode: Which frame the realtime core commands this joint with
                  (the gripper, gravity comp and the limp fallback always
                  use MIT). ``"mit"`` (default) is the impedance frame and
                  the production law. ``"a4"`` hands a **MyActuator** joint
                  to the firmware's own position loop (0xA4 absolute
                  position closed-loop, speed-capped at the tracker's
                  velocity limit) from its first frame, holds included —
                  the X6-P20's 2025070202 firmware ignores 0xA4 after an
                  MIT frame until the motor is reset, so an a4 joint
                  hand-guided in gravity comp needs a re-enable before it
                  tracks again. Its position/speed PI on the motor-side
                  encoder is the candidate for creeping through the
                  X8-P20's stick-slip; its gains are the ``firmware`` block
                  below and its stored planner acceleration must be 0 or
                  60000 (see ``tune.a4``). ``"pv"`` is the same thing for a
                  **Damiao** wrist: its position-velocity mode (0x100+ID,
                  control-mode register 2, which the core sets at bring-up
                  and toggles back to MIT for limp / gravity comp), gains
                  ``firmware.position_kp`` etc. in the KP_APR/KP_ASR
                  registers. Costs of either: no compliance (the joint
                  holds position with integral action and pushes back up to
                  motor torque), no host feedforward (gravity, friction,
                  stiction, dither and damping are all inert), and on a4 no
                  torque telemetry — the reply carries q-axis current, so
                  measured torque reads NaN and the contact watchdog is
                  blind on that joint (a pv wrist keeps its torque channel).
                  Position stays 0.01° on a4 via a paired 0x92 read.
                  ``AxolConfig.controller`` ``"position"`` sets every
                  joint's position wire mode at once (and runs the core at
                  400 Hz); this field is the per-joint override.
        stribeck_gain: Friction cancellation on *measured* velocity (see
                  :func:`almond_axol.robot.control.stribeck_excess`), as a
                  fraction of the measured static-minus-sliding excess.
                  ``0`` (default) off. The one feedforward that acts on the
                  velocity-weakening slope behind the X8-P20 shoulders'
                  2 Hz stick-slip; sweep 0.5 → 0.7 → 0.9 and stop when the
                  arm's 3 Hz mode starts to grow (over-cancellation).
        stribeck_dfs: Static-minus-sliding friction excess (Nm) at zero
                  gravity load; right shoulder_1 measured ~0.3.
        stribeck_load_gain: Its growth per Nm of gravity feedforward
                  (~0.1 on right shoulder_1: excess ≈ 1.5 Nm under 12 Nm).
        stribeck_vs: Speed (rad/s) at which the excess has fallen to 1/e
                  (~0.1 on the X8 shoulders).
        stribeck_pole: Low-pass pole (rad/s) of the measured-velocity
                  estimate the term follows. 20 rad/s (3.2 Hz) is smooth at
                  0.05 rad/s but ~40° behind the 2.6 Hz ring, which halved
                  the cancellation in the first A/B; 40-80 rad/s follows the
                  surge more closely at the cost of encoder-step noise in
                  the torque (a 16-bit count at 240 Hz is 0.09 rad/s).
        firmware: :class:`FirmwareGains` written to the motor's ROM at
                  enable — the position/speed loop gains behind
                  ``wire_mode`` ``a4``. All ``None`` (the default) leaves the
                  motor's stored gains alone; MyActuator joints only.
        impedance_hz: This joint's impedance command rate: ``480.0`` commands
                  it every tick of a 480 Hz core loop (its host feedforward,
                  damping and tracker stepped at 480), ``240.0`` keeps it on
                  the verified 240 Hz lane, ``None`` (default) follows
                  ``AxolConfig.impedance_hz`` (which at 480 covers the
                  MyActuator joints only). Any joint at 480 runs the core
                  at 480 Hz. ``tune.motion --fast-impedance right.shoulder_1``.
    """

    kp: float
    kd: float
    friction: FrictionParams
    mass: float
    com: tuple[float, float, float]
    j_eff: float = 0.0
    kd_host: float = 0.0
    kd_host_hz: float | None = None
    kd_host_q: float | None = None
    torque_limit: float = math.inf
    stiction_gain: float = 0.0
    stiction_load_gain: float = 0.0
    stiction_err_deg: float = 0.1
    dither_nm: float = 0.0
    dither_hz: float = 60.0
    wire_mode: str = "mit"
    stribeck_gain: float = 0.0
    stribeck_dfs: float = 0.3
    stribeck_load_gain: float = 0.1
    stribeck_vs: float = 0.1
    stribeck_pole: float = 20.0
    firmware: FirmwareGains = field(default_factory=FirmwareGains)
    impedance_hz: float | None = None

    def __post_init__(self) -> None:
        # The per-type defaults (_X8_FIRMWARE_GAINS, _ZERO_FRICTION, ...) are
        # module-level instances every matching joint is built from; each
        # joint keeps its own copy so setting a field on one joint — a
        # tune.motion override, a calibration overlay, a test — can never
        # reach another joint or the next config built.
        self.friction = replace(self.friction)
        self.firmware = replace(self.firmware)


@dataclass
class PositionForceConfig:
    """Position-force control parameters.

    Attributes:
        torque_limit: Peak output torque (Nm), at most ``GRIPPER_MAX_TORQUE``.
        max_speed:    Maximum joint speed (rad/s).
    """

    torque_limit: float
    max_speed: float

    def __post_init__(self) -> None:
        if not self.torque_limit <= GRIPPER_MAX_TORQUE:
            raise ValueError(
                f"Gripper torque limit {self.torque_limit} Nm is above the "
                f"{GRIPPER_MAX_TORQUE:g} Nm maximum. Set it to "
                f"{GRIPPER_MAX_TORQUE:g} or lower."
            )


#: The values ``AxolConfig.gripper`` takes (:data:`GRIPPER_TYPES`), plus
#: ``"parcel"``, the earlier name for ``"parcel_v1"``: it still parses and is
#: stored as ``"parcel_v1"``.
GripperType = Literal["parallel", "parcel_v1", "parcel_v2", "parcel"]
WristCameraType = Literal["zed_x_one_s", "zed_x_nano"]

#: wrist_3's default mass (kg, gripper included) with a parcel gripper
#: fitted, in place of the stock gripper's ``ArmConfig().wrist_3.mass``.
PARCEL_WRIST_3_MASS = 0.6

# Which way (left jaw, right jaw) each gripper's motors turn to close.
_CLOSE_DIRECTIONS: dict[str, tuple[int, int]] = {
    "parallel": (1, 1),
    "parcel_v1": (1, -1),
    "parcel_v2": (-1, 1),
}
assert set(_CLOSE_DIRECTIONS) == set(GRIPPER_TYPES)


def gripper_close_direction(gripper: str, is_left: bool) -> int:
    """Sign of the motor rotation that closes one arm's jaw.

    ``+1`` closes toward positive motor angles, ``-1`` toward negative. Both
    jaws of the stock parallel gripper close toward positive angles. On the
    parcel gripper the two motors are mirrored: on ``parcel_v1`` the left jaw
    closes toward positive angles and the right toward negative, and on
    ``parcel_v2`` each motor is mounted the other way round, so it is the
    reverse. The end-stop calibration at enable time sweeps in this direction
    first to find the closed stop, then back to the open stop — so a wrong
    sign swaps open/closed and leaves the jaw closed after bring-up. The two
    parcel grippers have the same stroke, so nothing measured tells them
    apart: jaws that rest closed after bring-up are the sign of the wrong
    version.
    """
    left, right = _CLOSE_DIRECTIONS[normalize_gripper(gripper)]
    return left if is_left else right


# Placeholder used in :class:`ArmConfig` defaults. Real per-arm friction
# values are injected by :class:`AxolConfig` via the ``_LEFT_FRICTION`` /
# ``_RIGHT_FRICTION`` maps below.
_ZERO_FRICTION = FrictionParams(fc=0.0, k=1.0, fv=0.0, fo=0.0)


# Firmware loop gains for the X8-P20 shoulders (shoulder_1 / shoulder_2),
# from the 2026-09-21 ``tune.a4`` sweeps on right shoulder_1 — the 400 Hz
# stream the realtime core is moving to, 12 deg/s triangle and 40 deg/s
# sine at -45°, checked at -10° and -70°. Stiffness: the stick-slip stairs
# are gone by position_kp 0.2 and tracking keeps improving (0.44° / 36 ms
# at 0.3 → 0.17° / 12 ms at 1.0 → 0.13° / 9 ms at 1.4); at 400 Hz the
# >10 Hz position buzz no longer moves with it. Damping: speed_kp is the
# speed loop's own ~100 Hz resonance knob, not a damper — it did nothing
# for the 5 Hz reversal mode (2.2 A at 0.13 and 0.16 alike) while the
# 100 Hz current tone went 0.07 → 0.30 → 0.41 → 1.0 A (unstable, 32 A
# abort) at 0.1 / 0.13 / 0.16 / 0.2. Lowering it to 0.07 puts the tone at
# the stock floor (0.04 A) with the tracking intact; 1.4 / 0.07 was also
# clean, so 1.0 / 0.07 carries margin. speed_ki 1e-5: 1e-6 was identical.
_X8_FIRMWARE_GAINS = FirmwareGains(
    position_kp=1.0,
    position_kd=0.1,
    speed_kp=0.07,
    speed_ki=1e-5,
    # Direct tracking, pinned: a planner left at 60000 by a test run must
    # not carry into the next session (see FirmwareGains.planner_accel).
    planner_accel=0.0,
)

# The X6-P20 elbow's set (stock position_kp 0.15, speed_kp 0.01 on firmware
# 2025070202), from the same 2026-09-21 400 Hz sweeps on right elbow (12 deg/s
# triangle and 40 deg/s sine at -75°, checked at -30° and -120°). Same law
# as the shoulders with the speed loop's resonance at ~135 Hz: at speed_kp
# 0.1 it grew 0.04 → 0.21 A from position_kp 0.5 → 1.0 and went unstable at
# 1.5 (34 A abort); at 0.05 it stays at 0.05-0.08 A through 1.4 and even
# 1.8. 1.4 / 0.05: 0.098° RMS, 8 ms lag, velocity ripple 0.13, current
# spread 0.41 A — 1.8 was still clean, so this carries margin.
_X6_ELBOW_FIRMWARE_GAINS = FirmwareGains(
    position_kp=1.4,
    position_kd=0.1,
    speed_kp=0.05,
    speed_ki=1e-5,
    # Direct tracking, pinned: a planner left at 60000 by a test run must
    # not carry into the next session (see FirmwareGains.planner_accel).
    planner_accel=0.0,
)

# shoulder_3 and wrist_1 (both RMD-X6-P20 on the same firmware, identical
# stock gains: position_kp 0.06, speed_kp 0.01, position_kd 0.5). At stock
# they are near-limp under a4: shoulder_3 held at rest during a shoulder_2
# sweep with the arm extended wobbled 1° peak-to-peak at ~3 Hz whenever the
# arm moved, and wrist_1 tracked a 12 deg/s triangle 124 ms late (2026-09-22).
# 1.0 / 0.05 — the elbow's speed gain, one stiffness step below the elbow —
# is the knee on both at the 400 Hz stream: shoulder_3 0.04° RMS / 9 ms at
# 3 deg/s with the tone at 0.06 A (1.4 doubled it); wrist_1 0.12° / 10 ms at
# 12 deg/s, tone 0.04 A (0.025 → 0.071 A from 0.7 → 1.4), sine ripple 0.05.
# The Damiao DM-J4310 wrists (wrist_2 / wrist_3): their position-velocity
# loop's KP_APR. Stock 54 trails a 12 deg/s stream by 150 ms (2.0° RMS);
# 400 gives 0.35° / 26 ms on both, 800 buzzes wrist_2 (0.12° >10 Hz, guard
# abort). The velocity-loop gains (KP_ASR 0.0037, KI_ASR 0.002) and the
# profiler ramps changed nothing at 12 deg/s and stay stock; there is no kd.
# Registers take effect on write and are stored — no reset (2026-09-22).
_DM_WRIST_FIRMWARE_GAINS = FirmwareGains(position_kp=400.0, profile_acc=50.0)

_X6_ROLL_FIRMWARE_GAINS = FirmwareGains(
    position_kp=1.0,
    position_kd=0.5,
    speed_kp=0.05,
    speed_ki=1e-5,
    # Direct tracking, pinned: a planner left at 60000 by a test run must
    # not carry into the next session (see FirmwareGains.planner_accel).
    planner_accel=0.0,
)


@dataclass
class ArmConfig:
    """Per-joint configuration for a single arm.

    Each ``shoulder_*`` / ``elbow`` / ``wrist_*`` field is a
    :class:`JointConfig` carrying gains, friction model, and the inertial of
    the URDF body that joint drives. ``gripper`` is a
    :class:`PositionForceConfig` (gripper mass is already lumped into
    ``wrist_3.mass``).

    Defaults encode the gains, masses, and CoMs that are common to both
    arms. **Friction defaults to zero** — the real per-arm friction values
    are supplied by :class:`AxolConfig` at construction (left and right
    motors differ enough that there is no meaningful "shared" default).
    Per-link masses come from the Onshape CAD geometry but are tuned in
    place against measured joint torques — typically lower than the CAD
    values because Onshape often over-assigns aluminum-class densities to
    parts that are hollow / 3D-printed.

    These ``kp`` / ``kd`` are the **top** of the
    :attr:`AxolConfig.left_stiffness` / :attr:`AxolConfig.right_stiffness`
    blend (``s=1.0``, the production default) — they are hardware-tuned
    optima that are also measured ceilings, so the slider only *adds
    compliance*, softening toward :data:`_SOFT_GAINS` as ``s`` drops
    toward 0.
    """

    # Gains below were identified on the reference robot (both arms, which
    # converged on the same values) with ``axol tune.pid``: kp from the knee
    # of the sine-tracking error curve, kd (+ kd_host where firmware kd
    # can't deliver, see the :class:`JointConfig` docstring) from step
    # response (<2% overshoot, minimal settling), j_eff from minimizing
    # sine RMS at fixed gains. ``axol tune.pid --save`` / ``axol
    # tune.friction --save`` store per-robot values that override these.
    shoulder_1: JointConfig = field(
        default_factory=lambda: JointConfig(
            # The long-standing set. The stiffer slow-motion set (kp 450,
            # see _SLOW_FRICTION_GAINS) is only safe on a joint whose own
            # friction has been calibrated: it is applied in _build_arm.
            kp=250.0,
            kd=3.5,
            friction=_ZERO_FRICTION,
            mass=1.8,
            com=(0.0652231, 0.0, 0.0),
            j_eff=1.27,
            # Pose-tracked band-pass centre (kd_host_hz None): the shoulder
            # mode is the impedance mode, moving with reflected inertia.
            kd_host=40.0,
            # Both sides couple shoulder-1 into a ~13 Hz mast/forearm
            # structural mode. With the old wide Q=0.8 shoulder damper, its
            # high-side leakage became phase-positive at that mode: an RT
            # control-term trace measured 0.551 Nm / +0.0255 W and a
            # whole-arm right-side shudder (47/87/99 mdeg RMS at shoulder-1 /
            # elbow / wrist-3); repeated left-side traces expose the same
            # 12.5-12.9 Hz mode. Q=3 keeps unity gain at the intended,
            # pose-tracked ~3.2 Hz shoulder mode while confining it enough to
            # cut the right-side figures to 6/10/9 mdeg in an
            # otherwise-identical hardware A/B.
            kd_host_q=3.0,
        )
    )
    shoulder_2: JointConfig = field(
        default_factory=lambda: JointConfig(
            # The long-standing set; kp 500 with its host damper and the
            # Stribeck cancellation needs this joint's friction calibrated
            # (see _SLOW_FRICTION_GAINS).
            kp=250.0,
            kd=3.5,
            friction=_ZERO_FRICTION,
            mass=1.0,
            com=(0.0, 0.0115864, -0.0302711),
            j_eff=1.1,
            kd_host=35.0,
        )
    )
    shoulder_3: JointConfig = field(
        default_factory=lambda: JointConfig(
            kp=180.0,
            # Firmware damping is phase-safe. The synchronized Rust trace
            # caught a load-dependent 3.5 Hz mode at 0.52° RMS versus only
            # 0.13° commanded with kd=4, while the motor torque remained
            # dissipative. Use the firmware maximum to add damping without
            # reviving the delayed host-torque failure below.
            kd=5.0,
            friction=_ZERO_FRICTION,
            mass=3.75,
            com=(0.0, 0.00286547, -0.164964),
            j_eff=0.25,
            # No host damping. Earlier jit18/19 power measurements showed
            # kd_host pumping the coupled 11 Hz mast mode, and kd_host=0
            # killed it. The 240 Hz rust_damping captures reproduce the same
            # failure at 8.7 Hz: shoulder_3 and wrist_2 ring together even
            # though wrist_2 has no host damping. Narrowing shoulder_3 from
            # Q=0.8 to Q=3 did not remove it. Keep damping on the motor side;
            # do not chase the coupled wrist symptom with another host term.
        )
    )
    elbow: JointConfig = field(
        default_factory=lambda: JointConfig(
            # The long-standing set; the slow-motion kp 200 / host damper /
            # Stribeck set needs this joint's friction calibrated (see
            # _SLOW_FRICTION_GAINS).
            kp=130.0,
            # The motor-side maximum is the phase-safe lever for the loaded
            # 6.7-12.5 Hz transmission mode.
            kd=5.0,
            friction=_ZERO_FRICTION,
            mass=0.25,
            com=(-0.0256064, 0.0, -0.072044),
            j_eff=0.6,
            # No host damping. The far-forward rust_damping event sits at
            # 8.7-11.3 Hz while this joint's old host band was nearly fully
            # active at 9.55 Hz. Hardware step/replay A/Bs found that term
            # increased overshoot without removing a ring; firmware kd=5
            # settled the joint without the host-loop phase risk.
        )
    )
    wrist_1: JointConfig = field(
        default_factory=lambda: JointConfig(
            kp=180.0,
            kd=1.7,
            friction=_ZERO_FRICTION,
            mass=0.25,
            com=(0.0, 0.0, -0.0614121),
        )
    )
    wrist_2: JointConfig = field(
        default_factory=lambda: JointConfig(
            kp=130.0,
            # The same trace measured 0.36° RMS at the coupled 3.5 Hz mode
            # versus 0.08° commanded, with materially weaker motor damping
            # than shoulder_3. The bracket above is firm: kd=5 produced a
            # unit-dependent 110 Hz buzz, so never go back up.
            # 2.25 (was 3.5): 3.5 was replay-verified clean when it was set,
            # but a wrist buzz then showed up in the field at those gains —
            # intermittent, latching at a static hold as well as mid-sweep,
            # on both the ROM soak and teleop, with and without a gripped
            # payload. The ring was never captured spectrally, so which mode
            # it is remains open; this backs the joint off the damping edge
            # while that is measured (``axol teleop --teleop.record`` +
            # ``axol diag.teleop-jitter`` prints the line). If the ring gets
            # *worse* here it was kp-driven, not kd-driven, and this should
            # be reverted in favour of lowering kp.
            kd=2.25,
            friction=_ZERO_FRICTION,
            mass=0.65,
            com=(0.0, 0.0285, -0.0285),
        )
    )
    wrist_3: JointConfig = field(
        default_factory=lambda: JointConfig(
            kp=130.0,
            kd=2.0,
            friction=_ZERO_FRICTION,
            mass=0.75,
            com=(-0.0285, 0.0, -0.089453),
        )
    )
    gripper: PositionForceConfig = field(
        default_factory=lambda: PositionForceConfig(torque_limit=0.5, max_speed=10.0)
    )
    # Folder with this arm's Joint Tracker models. Unset turns Joint Tracker off.
    joint_tracker_model_dir: str | None = None
    # Rate [Hz] that Joint Tracker assumes between commands, so its time step is
    # 1 / joint_tracker_hz seconds. It is also the most often Joint Tracker solves
    # and sends a command, whatever rate commands come in at. Each solve costs
    # CPU time (about 6 ms per arm on an Orin NX), so a higher rate takes more.
    joint_tracker_hz: float = 30.0
    # Commands Joint Tracker solves and sends together. `1` solves one command at a
    # time. A larger batch solves less often, but waits for each batch to fill. Set
    # it at startup. It cannot be larger than the model allows.
    joint_tracker_batch_size: int = 1

    def __post_init__(self) -> None:
        if (
            self.joint_tracker_model_dir is not None
            and not self.joint_tracker_model_dir.strip()
        ):
            raise ValueError(
                "joint_tracker_model_dir is empty. Give the model folder, or leave it "
                "unset to turn Joint Tracker off."
            )
        if not (math.isfinite(self.joint_tracker_hz) and self.joint_tracker_hz > 0.0):
            raise ValueError(
                "joint_tracker_hz must be a finite number above zero, got "
                f"{self.joint_tracker_hz:g}. This sets the control rate in Hz."
            )
        if (
            isinstance(self.joint_tracker_batch_size, bool)
            or not isinstance(self.joint_tracker_batch_size, int)
            or self.joint_tracker_batch_size < 1
        ):
            raise ValueError(
                "joint_tracker_batch_size must be a whole number of 1 or more, got "
                f"{self.joint_tracker_batch_size!r}. Use 1 to send one command at a "
                "time."
            )

    def mirror_to_right(self) -> "ArmConfig":
        """Return a copy with link CoMs mirrored across the X axis.

        Gains, friction, and mass are unchanged. ``com.x`` is sign-flipped on
        every joint, and ``com.y`` is additionally sign-flipped on
        ``wrist_2`` (because the CAD models the wrist-2 link asymmetrically
        per side rather than as a true mirror — see the URDF for details).
        """
        out = replace(
            self,
            # Each arm has its own Joint Tracker models, so the copy has none.
            joint_tracker_model_dir=None,
            shoulder_1=replace(self.shoulder_1, com=_flip_x(self.shoulder_1.com)),
            shoulder_2=replace(self.shoulder_2, com=_flip_x(self.shoulder_2.com)),
            shoulder_3=replace(self.shoulder_3, com=_flip_x(self.shoulder_3.com)),
            elbow=replace(self.elbow, com=_flip_x(self.elbow.com)),
            wrist_1=replace(self.wrist_1, com=_flip_x(self.wrist_1.com)),
            wrist_2=replace(self.wrist_2, com=_flip_x_y(self.wrist_2.com)),
            wrist_3=replace(self.wrist_3, com=_flip_x(self.wrist_3.com)),
        )
        return out


def _flip_x(com: tuple[float, float, float]) -> tuple[float, float, float]:
    return (-com[0], com[1], com[2])


def _flip_x_y(com: tuple[float, float, float]) -> tuple[float, float, float]:
    return (-com[0], -com[1], com[2])


@dataclass(frozen=True)
class _ArmFriction:
    """Per-joint friction values for one physical arm. Field names mirror
    :class:`ArmConfig` so values are injected by attribute (not string key).
    """

    shoulder_1: FrictionParams
    shoulder_2: FrictionParams
    shoulder_3: FrictionParams
    elbow: FrictionParams
    wrist_1: FrictionParams
    wrist_2: FrictionParams
    wrist_3: FrictionParams


# Per-joint friction values measured with ``axol tune.friction`` on the
# reference robot. The two arms share gains, masses, and (after mirroring)
# CoMs, but motor-by-motor friction differs enough to be worth identifying
# per side — and per robot: these are only the *fallback* for machines that
# have not been calibrated. Run ``axol tune.friction --save`` on each new
# Axol to write its own values to ``~/.almond/calibration.json``, which
# overrides these defaults (see :mod:`almond_axol.robot.calibration`).
#
# Shoulders were swept at 0.13–0.38 rad/s only: above ~0.5 rad/s the
# MyActuator torque telemetry on the heavy joints degrades (apparent
# friction *decreases* with speed, scatter grows to ±10 Nm), which is what
# produced the large phantom viscous terms in earlier fits — every joint is
# in fact Coulomb-dominated (fv ≈ 0) except a small real viscous drag on
# wrist_1 and right shoulder_3.
#
# The jelly robot's slow-profile fits (load-dependent ``fl`` and the Stribeck
# excess, #317) briefly replaced these and are deliberately *not* fallbacks:
# with the slow-motion gains they made uncalibrated robots oscillate. A
# robot's slow-profile values come only from its own calibration.
_LEFT_FRICTION = _ArmFriction(
    shoulder_1=FrictionParams(fc=0.9091, k=799.59, fv=0.0, fo=0.37),
    shoulder_2=FrictionParams(fc=1.1378, k=756.76, fv=0.0, fo=-0.3969),
    shoulder_3=FrictionParams(fc=0.3599, k=835.51, fv=0.0, fo=-0.0133),
    elbow=FrictionParams(fc=0.6023, k=855.95, fv=0.0, fo=-0.072),
    wrist_1=FrictionParams(fc=0.3765, k=88.91, fv=0.0298, fo=-0.0115),
    wrist_2=FrictionParams(fc=0.1521, k=780.31, fv=0.0, fo=-0.0152),
    wrist_3=FrictionParams(fc=0.0714, k=927.26, fv=0.0, fo=0.0042),
)

_RIGHT_FRICTION = _ArmFriction(
    shoulder_1=FrictionParams(fc=1.2972, k=742.11, fv=0.0, fo=-0.1557),
    shoulder_2=FrictionParams(fc=1.3950, k=768.06, fv=0.0, fo=0.2082),
    shoulder_3=FrictionParams(fc=0.4377, k=107.94, fv=0.0853, fo=-0.0147),
    elbow=FrictionParams(fc=0.6066, k=784.78, fv=0.0, fo=0.049),
    wrist_1=FrictionParams(fc=0.5245, k=98.58, fv=0.3062, fo=-0.0097),
    wrist_2=FrictionParams(fc=0.1092, k=899.67, fv=0.0, fo=0.0021),
    wrist_3=FrictionParams(fc=0.1172, k=204.46, fv=0.0, fo=0.0042),
)

# The RMD-X8-P20-150 shoulders (firmware 2026083101). The X8-P20-120 sets
# above and below put more ripple into the arm on these: the gearbox has a
# position-locked ripple at about 36, 44 and 53 cycles per joint revolution,
# which lands at 3-9 Hz at teleop speeds, and the arm sees it in proportion
# to the joint's control stiffness there. The joint's own encoder does not
# show it (it reads the same or better on the stiffer sets); the motor's
# torque ripple and the held wrist and elbow do. Measured at ROM-test speed
# (2026-11-13/14, interleaved, live-guarded), shoulder_2 on four arms of two
# robots and shoulder_1 on two arms of one: the swept joint's torque ripple
# (cNm, 2-13 Hz), then the reaction of a held joint (mdeg; wrist_2 under
# shoulder_2, the elbow under shoulder_1):
#
#   shoulder_2  X8-P20-120 calibrated gains (500/5/70)   232-496   94-251
#               X8-P20-120 defaults (250/3.5/35, Q 0.8)  117-275   40-123
#               this set                                  39-99    11-33
#   shoulder_1  X8-P20-120 calibrated gains (450/5/110)  204-249   77-120
#               X8-P20-120 defaults (250/3.5/40, Q 3)    104-106   22-33
#               host damper 20                             73-74    15-22
#               this set                                   58-60    11-20
#
# with tracking lag and the 1-4 Hz ring after a stop unchanged against the
# X8-P20-120 defaults. A lower spring (kp 180) was no better on shoulder_2,
# and a damper pinned at the ripple's 5.4 Hz swung the arm at 2 Hz at rest.
# Selected per joint by the motor's model (see :mod:`.motor_models`).
_X8_150_GAINS: dict[str, dict[str, Any]] = {
    joint: {
        "kp": 250.0,
        "kd": 3.5,
        "kd_host": 10.0,
        "kd_host_hz": None,
        "kd_host_q": 3.0,
    }
    for joint in ("shoulder_1", "shoulder_2")
}

# What a slow-profile friction calibration changes on an X8-P20-150 shoulder:
# nothing in the gains. The stiffer X8-P20-120 slow-motion set is the worst
# row of the table above, and the Stribeck cancellation is untested on this
# motor at kp 250 (on the X8-P20-120 it raised shoulder_2's slow ripple 30%
# there), so ``tune.friction`` saves it off for these joints. Calibration
# still replaces the fallback friction below with the joint's own fit.
_X8_150_SLOW_FRICTION_GAINS: dict[str, dict[str, Any]] = {
    "shoulder_1": {},
    "shoulder_2": {},
}

# Fallback friction for an uncalibrated X8-P20-150 shoulder, the same on
# both arms: the mean of the slow-profile fits of the arms measured so far
# (``tune.friction --profile slow``, 2026-11-13/14), as sliding friction at
# no load ``fc`` (Nm) and its growth with gravity load ``fl`` (Nm per Nm):
#
#   shoulder_1  0.81 / 0.038   0.69 / 0.031
#   shoulder_2  0.51 / 0.041   0.58 / 0.045   0.08 / 0.052   0.59 / 0.032
#
# The last two shoulder_2 fits swept 1-30°/s, the others 2-8°/s. At the
# runtime law's ``k``, and with no Stribeck values: as on the X8-P20-120,
# those come only from a robot's own calibration. ``fo`` is 0, because the
# fitted offsets (-0.75 to +0.17 Nm) share no sign or size between arms.
_X8_150_FRICTION: dict[str, FrictionParams] = {
    "shoulder_1": FrictionParams(fc=0.75, k=100.0, fv=0.0, fo=0.0, fl=0.034),
    "shoulder_2": FrictionParams(fc=0.44, k=100.0, fv=0.0, fo=0.0, fl=0.042),
}

# The slow-motion gains (#317), applied per joint over the ArmConfig defaults
# only where that joint carries its own slow-profile friction calibration
# (``tune.factory`` or ``tune.friction --profile slow --save``; see
# :func:`slow_friction_calibrated`). Stiffer springs, wider host dampers and
# the Stribeck cancellation were tuned against the jelly robot's measured
# friction; on a robot still running the coded fallback friction they
# oscillate, so an uncalibrated joint keeps the long-standing set.
_SLOW_FRICTION_GAINS: dict[str, dict[str, float]] = {
    # Slow-motion tuning on the jelly robot's right arm (2026-09-24 to 09-28,
    # s1_creep and slow_osc through the realtime core at 240 Hz): the notchy
    # slow motion was a ~2 Hz spring-mass ringing on velocity-weakening
    # friction. Stiffer (kp 450, from 250), the firmware kd at its maximum,
    # the host damper pinned on the measured loop mode with a wider band, and
    # the Stribeck cancellation on — with the slow_osc wrist shake down 44%
    # and shoulder_1's ripple down 66% from the untuned 250/3.5/40 set. 480 Hz
    # on the joint made no difference once friction was calibrated
    # (same-session A/B, 2026-09-29). The host damper then moved to 2.6 Hz at
    # 110 (from 3.2 Hz at 70) after the overnight per-joint sweep
    # (2026-10-06): s1_creep ripple -29% at 3°/s and -17% at 6°/s over
    # interleaved repeats, and slow_osc's 1-3 Hz wrist sway -15% on its own
    # (the joint's creep error peaks at 1.2-1.6 Hz, below the old centre;
    # 2.2 Hz and 140 were no better). Q 1.0 (the band ±1.3 Hz around 2.6):
    # at Q 1.0 the band is down to 0.26 at the ~13 Hz mast/forearm mode
    # (Q=3: 0.09); the jelly robot ran it with no buzz on either joint —
    # re-check on a robot that shudders.
    "shoulder_1": {
        "kp": 450.0,
        "kd": 5.0,
        "kd_host": 110.0,
        "kd_host_hz": 2.6,
        "kd_host_q": 1.0,
        "stribeck_gain": 0.8,
        "stribeck_pole": 40.0,
    },
    # Overnight per-joint sweep on the jelly robot's right arm (2026-10-06,
    # s2_creep, interleaved repeats): shoulder_2 carries the arm's largest
    # friction (2.1-2.6 Nm at creep speeds) and was the roughest joint
    # (190 mdeg p2p at 3°/s) and the second source of the tool's 1-3 Hz sway
    # in slow_osc. Stiffest kp (the encoding's 500), firmware kd at its
    # maximum, more host damping on the pose-tracked band and the Stribeck
    # cancellation: creep ripple -57% at 3°/s and -28% at 6°/s. At the tool
    # it is small (slow_osc's 1-3 Hz wrist sway -4%, acceleration -5%,
    # alone); with shoulder_1's damper change the sway is about -10% over
    # three interleaved slow_osc rounds.
    "shoulder_2": {
        "kp": 500.0,
        "kd": 5.0,
        "kd_host": 70.0,
        "stribeck_gain": 0.8,
        "stribeck_pole": 40.0,
    },
    # Slow-motion tuning on the jelly robot's right arm (2026-09-24 to 09-28,
    # el_creep and slow_osc): stiffer (kp 200, from 130), the Stribeck
    # cancellation on, and a gentle host damper on the elbow's own
    # ~1.3-1.6 Hz slow-motion mode — the elbow's slow_osc ripple down 48% and
    # its 3°/s creep ripple down 56%. Host damping only low and narrow: at
    # 1.6 Hz / Q 1.5 the band is down to ~0.15 at the 9.5 Hz rust_damping
    # event.
    "elbow": {
        "kp": 200.0,
        "kd_host": 10.0,
        "kd_host_hz": 1.6,
        "kd_host_q": 1.5,
        "stribeck_gain": 0.8,
        "stribeck_pole": 40.0,
    },
}


def slow_friction_calibrated(entry: dict[str, Any]) -> bool:
    """Whether a joint's calibration entry holds a slow-profile friction fit.

    ``tune.factory`` (slow profile, the default) and ``tune.friction
    --profile slow --save`` write the fitted Stribeck curve next to the
    friction; the standard-profile sweep and pre-#317 factory runs do not.
    A joint with it runs :data:`_SLOW_FRICTION_GAINS`.
    """
    return "stribeck_dfs" in entry


def _calibrated_joint(jc: JointConfig, entry: dict[str, Any]) -> JointConfig:
    """Overlay one joint's calibration-file entry onto its config."""
    overrides: dict[str, Any] = {
        f: entry[f]
        for f in (
            "kp",
            "kd",
            "j_eff",
            "kd_host",
            "kd_host_hz",
            "kd_host_q",
            "stribeck_gain",
            "stribeck_dfs",
            "stribeck_load_gain",
            "stribeck_vs",
            "stribeck_pole",
        )
        if f in entry
    }
    friction = entry.get("friction")
    if friction is not None:
        overrides["friction"] = FrictionParams(**friction)
    com = entry.get("com")
    if com is not None:
        # Fitted by ``axol tune.gravity --save``; already per-side (measured
        # on this arm), so it replaces the mirrored CAD value as-is.
        overrides["com"] = tuple(com)
    mass = entry.get("mass")
    if mass is not None:
        # The link mass the CoM was fitted against (custom end-effectors
        # change wrist_3's); mass is not mirrored, so it applies as-is.
        overrides["mass"] = mass
    return replace(jc, **overrides) if overrides else jc


def _build_arm(friction: _ArmFriction, *, is_left: bool) -> ArmConfig:
    """Build an :class:`ArmConfig` for one side: shared gains + masses, with
    per-side CoMs (mirrored on the right) and per-motor friction injected.

    Values saved by ``axol tune.friction --save`` / ``axol tune.pid --save``
    to this machine's calibration file (see
    :mod:`almond_axol.robot.calibration`) are then overlaid per joint, so a
    calibrated robot uses its own measured friction and gains as the
    defaults. A joint whose entry holds a slow-profile friction fit also
    takes :data:`_SLOW_FRICTION_GAINS` (under the entry's own values); every
    other joint keeps the :class:`ArmConfig` gains. Explicit overrides at construction (draccus dotted flags, the
    panel's Advanced settings) apply on top of the built defaults and
    therefore still win.

    A shoulder this hub's arm was last seen with as an RMD-X8-P20-150 (see
    :mod:`.motor_models`) starts from :data:`_X8_150_GAINS` and
    :data:`_X8_150_FRICTION` in place of the X8-P20-120 defaults, and takes
    :data:`_X8_150_SLOW_FRICTION_GAINS` once it is calibrated.

    Each :class:`FrictionParams` is copied (``replace()`` with no field
    overrides) so that mutating one config's friction — e.g.
    ``config.left.shoulder_1.friction.fc = 0.5`` — does not aliasing-leak
    back into :data:`_LEFT_FRICTION` / :data:`_RIGHT_FRICTION` and corrupt
    every subsequent :class:`AxolConfig` in the process.
    """
    arm = ArmConfig() if is_left else ArmConfig().mirror_to_right()
    arm = replace(
        arm,
        shoulder_1=replace(arm.shoulder_1, friction=replace(friction.shoulder_1)),
        shoulder_2=replace(arm.shoulder_2, friction=replace(friction.shoulder_2)),
        shoulder_3=replace(arm.shoulder_3, friction=replace(friction.shoulder_3)),
        elbow=replace(arm.elbow, friction=replace(friction.elbow)),
        wrist_1=replace(arm.wrist_1, friction=replace(friction.wrist_1)),
        wrist_2=replace(arm.wrist_2, friction=replace(friction.wrist_2)),
        wrist_3=replace(arm.wrist_3, friction=replace(friction.wrist_3)),
    )
    # Override order: coded defaults ← this robot's factory calibration
    # (fetched from the cloud by ``axol calibration.pull``) ← the local
    # calibration file. A joint present in both merges field-by-field with
    # local values winning, so a locally retuned friction fit shadows the
    # factory's while the factory's com (say) still applies.
    side = "left" if is_left else "right"
    if not (
        CALIBRATION_PATH.is_file()
        or FACTORY_CALIBRATION_PATH.is_file()
        or MOTOR_MODELS_PATH.is_file()
    ):
        return arm
    try:
        current_hub_serial = hub_serial()
    except (OSError, RuntimeError) as exc:
        global _warned_calibration_identity
        if not _warned_calibration_identity:
            _warned_calibration_identity = True
            _logger.warning(
                "Ignoring per-robot calibration because the attached Axol hub "
                "identity is ambiguous: %s",
                exc,
            )
        return arm
    if current_hub_serial is None:
        return arm
    # The motors this hub's arm was last seen with pick each shoulder's
    # default set, under everything the robot's calibration then overlays.
    models = load_motor_models(expected_hub_serial=current_hub_serial)[side]
    slow_gains = dict(_SLOW_FRICTION_GAINS)
    variant: dict[str, JointConfig] = {}
    for joint in _X8_150_GAINS:
        if shoulder_variant(models.get(joint)) == X8_150:
            variant[joint] = replace(
                getattr(arm, joint),
                friction=replace(_X8_150_FRICTION[joint]),
                **_X8_150_GAINS[joint],
            )
            slow_gains[joint] = _X8_150_SLOW_FRICTION_GAINS[joint]
    if variant:
        arm = replace(arm, **variant)
    factory = load_factory_calibration(expected_hub_serial=current_hub_serial)[side]
    local = load_calibration(expected_hub_serial=current_hub_serial)[side]
    if not factory and not local:
        return arm
    overrides: dict[str, JointConfig] = {}
    for joint in ARM_JOINTS:
        if joint.value not in factory and joint.value not in local:
            continue
        entry = {**factory.get(joint.value, {}), **local.get(joint.value, {})}
        jc = getattr(arm, joint.value)
        # The slow-motion gains go under the entry, so gains the entry
        # itself carries (tune.pid --save, its stribeck_gain) still win.
        if slow_friction_calibrated(entry) and joint.value in slow_gains:
            jc = replace(jc, **slow_gains[joint.value])
        overrides[joint.value] = _calibrated_joint(jc, entry)
    return replace(arm, **overrides)


@dataclass(frozen=True)
class _ArmGains:
    """Per-joint ``(kp, kd)`` tuples for one arm. Field names mirror
    :class:`ArmConfig` so values are looked up by attribute (not string key).
    """

    shoulder_1: tuple[float, float]
    shoulder_2: tuple[float, float]
    shoulder_3: tuple[float, float]
    elbow: tuple[float, float]
    wrist_1: tuple[float, float]
    wrist_2: tuple[float, float]
    wrist_3: tuple[float, float]


# There is deliberately no "stiffer than tuned" endpoint: the tuned
# :class:`JointConfig` gains ARE the ``s=1.0`` top of the stiffness slider
# (2026-08-26; the previous scale put them at ``s=0.5`` with a higher-kp
# "industrial" endpoint above). The headroom above them was measured to be
# illusory, joint by joint:
#
# - Shoulders: kp past 350 buys torque chatter, not speed — at kp=500 each
#   shoulder injected ~1.5 Nm RMS of cycle-to-cycle torque noise (vs 0.96
#   at kp=250); with both arms driven that excited a structural torso
#   vibration in the full-robot ROM test, while settling only marginally
#   faster than 350 (466 vs 544 ms on a 3° step, both 0% overshoot).
# - wrist_2: with Damiao kd hardware-clamped at 5, kp=250 sat at the edge
#   of a bistable ~35 Hz limit cycle (±0.55°, ±1.4 Nm sustained, latching
#   even at rest on the unit with less mechanical margin). Host damping
#   can't reach a 35 Hz mode; staying at the tuned kp keeps the loop
#   bandwidth (∝ √kp) below the phase-lagged region.
# - wrist_1: kp past ~200 pumps a ~27 Hz forearm mode whose amplitude
#   scales with kp, not kd (kp=300: 0.24–0.27 Nm RMS on both arms) with
#   identical gravity-hold accuracy — no stiffness actually gained, and a
#   gripped payload would lower the mode's frequency and amplify it.
# - Universal: firmware kd decodes against [0, 5] on every motor family,
#   so damping-ratio-consistent kd for higher kp simply doesn't exist
#   (elbow at kp 200 already needs 4.96).

# Soft "hand-guidable" gains used as the ``s=0.0`` endpoint of the blend.
# ``kp`` values are the pre-retune compliant defaults (the soft feel users
# know from earlier releases); ``kd`` is damping-ratio-consistent with the
# tuned gains (``kd_soft = kd · sqrt(kp_soft / kp)``, tuned values), so the
# geometric blend in :func:`_blend_joint` holds the damping ratio at every
# ``s`` (verified on left wrist_3: 100/0.8 overshot 23.8% on a 10° step,
# the consistent 100/1.6 overshot 0.5%).
#
# wrist_2 is currently the one exception: its tuned kd came down to 2.25
# (see the joint) without its soft endpoint following, so the consistent
# value here would be 2.25·sqrt(25/130) = 0.99 rather than 1.5. The blend
# therefore carries ~1.5x the tuned damping ratio at s=0, tapering to the
# tuned one at s=1 — i.e. soft sessions are over-damped rather than
# under-damped, which is the safe direction but no longer the documented
# invariant. Re-derive this once the tuned kd settles.
_SOFT_GAINS = _ArmGains(
    shoulder_1=(40.0, 1.4),
    shoulder_2=(50.0, 1.57),
    shoulder_3=(45.0, 1.0),
    elbow=(40.0, 2.22),
    wrist_1=(30.0, 0.69),
    wrist_2=(25.0, 1.5),
    wrist_3=(25.0, 0.9),
)


def _blend_joint(
    jc: JointConfig,
    kp_soft: float,
    kd_soft: float,
    s: float,
) -> JointConfig:
    """Blend one joint's gains along the soft ↔ tuned slider.

    The joint's own ``kp`` / ``kd`` (the hardware-tuned optimum, also the
    measured ceiling — see the retired-stiff-endpoint note above
    :data:`_SOFT_GAINS`) sit at ``s=1.0``, the production default; lower
    ``s`` only *adds compliance*, blending toward the soft hand-guidable
    endpoint (:data:`_SOFT_GAINS`) at ``s=0``.

    ``kp`` and ``kd`` interpolate geometrically (log-space — matches how
    stiffness is perceived); with a damping-ratio-consistent soft endpoint
    the blend then holds the damping ratio at every ``s``. ``kd_host``
    scales down with ``√(kp(s)/kp)`` — critical damping grows with the
    square root of stiffness. ``j_eff`` stays constant: it compensates
    real inertia, which matters most at low ``kp``.
    """
    u = 1.0 - s  # 1 at the soft endpoint, 0 at the tuned top
    kp_factor = (kp_soft / jc.kp) ** u
    return replace(
        jc,
        kp=jc.kp * kp_factor,
        kd=jc.kd * (kd_soft / jc.kd) ** u,
        kd_host=jc.kd_host * math.sqrt(kp_factor),
    )


def _normalize_stiffness(s: float | Sequence[float]) -> tuple[float, ...]:
    """Coerce ``s`` to a 7-tuple of per-joint blend factors in ``[0, 1]``.

    Accepts a scalar (broadcast to all 7 joints) or a sequence of length
    ``len(ARM_JOINTS)`` in :data:`almond_axol.constants.ARM_JOINTS` order.
    """
    if isinstance(s, (int, float)):
        if not 0.0 <= float(s) <= 1.0:
            raise ValueError(f"stiffness must be in [0, 1], got {s}")
        return (float(s),) * len(ARM_JOINTS)
    seq = tuple(float(x) for x in s)
    if len(seq) != len(ARM_JOINTS):
        raise ValueError(
            f"per-joint stiffness must have {len(ARM_JOINTS)} values (one "
            f"per joint, excluding the gripper), got {len(seq)}"
        )
    for i, x in enumerate(seq):
        if not 0.0 <= x <= 1.0:
            raise ValueError(
                f"stiffness[{i}] ({ARM_JOINTS[i].value}) must be in [0, 1], got {x}"
            )
    return seq


def _apply_stiffness(arm: ArmConfig, s: float | Sequence[float]) -> ArmConfig:
    """Blend each of ``arm``'s 7 joints along the soft ↔ tuned slider.

    ``s`` is either a scalar or a 7-tuple in
    :data:`almond_axol.constants.ARM_JOINTS` order (see
    :func:`_normalize_stiffness`). ``1.0`` is the tuned gains and returns
    ``arm`` unchanged; lower values blend toward :data:`_SOFT_GAINS` (see
    :func:`_blend_joint`).
    """
    factors = _normalize_stiffness(s)
    if all(f == 1.0 for f in factors):
        return arm
    return replace(
        arm,
        **{
            j.value: _blend_joint(
                getattr(arm, j.value),
                *getattr(_SOFT_GAINS, j.value),
                factors[i],
            )
            for i, j in enumerate(ARM_JOINTS)
        },
    )


#: The two control laws the realtime core can run the arms on
#: (:attr:`AxolConfig.controller`).
#:
#: ``"impedance"`` is the production MIT frame: host gravity / friction /
#: inertia feedforward and host damping around the firmware PD, compliant,
#: at 240 Hz. ``"position"`` hands every joint to its motor's own position
#: loop — 0xA4 on the MyActuator joints, position-velocity on the Damiao
#: wrists, gains from each joint's ``firmware`` block — streamed at 400 Hz,
#: where the loop's target staircase (audible at 200 Hz) is gone. It is
#: stiff: no compliance, no host feedforward, the contact watchdog blind on
#: the MyActuator joints. The bus cannot carry every motor every tick at
#: 400 Hz, so the core thins its schedule (wrists commanded on alternate
#: ticks, one a4 fine-position read per tick round-robin, gripper in that
#: rotation); the MyActuator commands themselves go out every tick.
CONTROLLERS: tuple[str, ...] = ("impedance", "position")

#: Realtime-core tick rate under each controller (see :data:`CONTROLLERS`).
CONTROLLER_LOOP_HZ: dict[str, float] = {"impedance": 240.0, "position": 400.0}

#: The only rate the impedance (MIT) frame is commanded at. Its gains, host
#: feedforward and damping filters were tuned and verified at 240 Hz; at
#: 400 Hz with the firmware-loop joints beside it, right shoulder_3 / wrist_1
#: on impedance shook the arm hard enough to stop the run (2026-09-22).
IMPEDANCE_LOOP_HZ: float = CONTROLLER_LOOP_HZ["impedance"]

#: The core loop of an arm that mixes impedance joints with firmware-loop
#: ones (``wire_mode`` ``a4`` / ``pv`` on some joints only): twice
#: :data:`IMPEDANCE_LOOP_HZ`. The core commands each impedance joint on
#: alternate ticks — exactly 240 Hz, its whole host pipeline stepped at that
#: rate — and the firmware-loop joints every tick, above the position
#: controller's 400 Hz (see ``Thinning`` in ``rust/axol-rt/src/serve.rs``).
MIXED_LOOP_HZ: float = 2.0 * IMPEDANCE_LOOP_HZ

#: ``AxolConfig.impedance_hz`` values: the verified 240 Hz, or 480 Hz on the
#: MyActuator impedance joints — commanded every tick of a 480 Hz loop, their
#: host pipeline stepped at 480, while the Damiao wrists stay at 240 Hz on
#: alternate ticks. 480 is an experiment (the gains were tuned at 240) and is
#: never the default.
IMPEDANCE_RATES: tuple[float, ...] = (IMPEDANCE_LOOP_HZ, 2.0 * IMPEDANCE_LOOP_HZ)

#: The fast impedance rate (see :data:`IMPEDANCE_RATES`).
FAST_IMPEDANCE_HZ: float = IMPEDANCE_RATES[1]


def position_wire_mode(joint: Joint) -> str:
    """The firmware-position-loop wire token for an arm joint's vendor.

    ``"a4"`` for the MyActuator joints (ids 1-5), ``"pv"`` for the Damiao
    wrists.
    """
    return "pv" if _JOINT_CONFIG[joint].motor_id >= 6 else "a4"


def impedance_joints(config: "AxolConfig") -> list[str]:
    """``side.joint`` for every arm joint the config runs on the MIT frame.

    Resolved first, so ``controller`` ``"position"`` counts as it runs. The
    gripper is not an arm joint: it is always MIT and is not what the rate
    rule protects.
    """
    resolved = config.resolved()
    return [
        f"{side}.{j.value}"
        for side in ("left", "right")
        for j in ARM_JOINTS
        if str(getattr(getattr(resolved, side), j.value).wire_mode).lower() == "mit"
    ]


def fast_impedance_joints(config: "AxolConfig") -> list[str]:
    """``side.joint`` of every impedance joint that runs at
    :data:`FAST_IMPEDANCE_HZ`: its own ``impedance_hz`` 480, or (none of its
    own) the config-wide 480 on a MyActuator joint — the rule
    ``fast_mit`` in ``rust/axol-rt/src/serve.rs`` applies."""
    resolved = config.resolved()
    out = []
    for side in ("left", "right"):
        for j in ARM_JOINTS:
            jc = getattr(getattr(resolved, side), j.value)
            if str(jc.wire_mode).lower() != "mit":
                continue
            own = jc.impedance_hz
            if own is not None and abs(own - FAST_IMPEDANCE_HZ) < 1e-6:
                out.append(f"{side}.{j.value}")
            elif (
                own is None
                and _JOINT_CONFIG[j].motor_id <= 5
                and abs(config.impedance_hz - FAST_IMPEDANCE_HZ) < 1e-6
            ):
                out.append(f"{side}.{j.value}")
    return out


def check_loop_hz(config: "AxolConfig", loop_hz: float) -> None:
    """Refuse a core rate that would command an MIT joint off its rate.

    With any arm joint on the impedance frame the core runs at
    :data:`IMPEDANCE_LOOP_HZ`, or at :data:`MIXED_LOOP_HZ` with the impedance
    joints on alternate ticks — or, at ``impedance_hz``
    :data:`FAST_IMPEDANCE_HZ`, at exactly that rate (MyActuator impedance
    joints every tick, wrists on alternate ticks). Without an impedance
    joint, any rate goes.

    Raises:
        ValueError: If ``loop_hz`` is not one of those while an arm joint is
            on the impedance frame — e.g. ``tune.motion --loop-hz 400`` with
            ``--a4`` putting only some joints on their firmware loops.
    """
    fast = fast_impedance_joints(config)
    allowed = (FAST_IMPEDANCE_HZ,) if fast else (IMPEDANCE_LOOP_HZ, MIXED_LOOP_HZ)
    if any(abs(loop_hz - hz) < 1e-6 for hz in allowed):
        return
    mit = impedance_joints(config)
    if mit:
        shown = ", ".join(mit[:4]) + (
            f" and {len(mit) - 4} more" if len(mit) > 4 else ""
        )
        if fast:
            raise ValueError(
                f"a {loop_hz:g} Hz core loop with {fast[0]} running impedance at "
                f"{FAST_IMPEDANCE_HZ:g} Hz: the loop is {FAST_IMPEDANCE_HZ:g} Hz only "
                "then. Drop the loop-rate override."
            )
        raise ValueError(
            f"a {loop_hz:g} Hz core loop with {shown} on the impedance frame: "
            f"impedance runs at {IMPEDANCE_LOOP_HZ:g} Hz only — a "
            f"{IMPEDANCE_LOOP_HZ:g} Hz loop, or {MIXED_LOOP_HZ:g} Hz with it on "
            "alternate ticks (the default when some joints are on their "
            "firmware loops). Drop the loop-rate override."
        )


def _on_position_loops(arm: ArmConfig) -> ArmConfig:
    """Every arm joint on its vendor's firmware position loop."""
    return replace(
        arm,
        **{
            j.value: replace(getattr(arm, j.value), wire_mode=position_wire_mode(j))
            for j in ARM_JOINTS
        },
    )


@dataclass
class WristThermalConfig:
    """Temperature limit for the Damiao wrists (``wrist_2`` and ``wrist_3``).

    The DM-J4310 is rated for 3.5 Nm continuous. Held past that (leaning on a
    box, pressing on something), its coil heats until the motor's own
    over-temperature protection (``OT_VALUE``, 100 °C on Axol) or the
    driver's 120 °C cutoff turns it off and the wrist goes limp. The
    realtime core reads the coil and driver temperatures every Damiao
    feedback frame carries and, once either reaches its limit, ramps that
    wrist's spring-torque cap down over ``ramp_s`` to ``cool_torque_nm`` and
    holds it there until both have cooled to their resume temperatures. The
    cap then ramps back up over ``ramp_s`` and lifts. Gravity feedforward is
    outside the cap, so the wrist still carries the gripper. Box mode's
    ``box_wrist_torque`` and a joint's ``torque_limit`` still apply; the
    lowest cap wins. Impedance (``wire_mode`` ``"mit"``) wrists only.

    Attributes:
        enabled:          ``False`` turns the limit off.
        coil_limit_c:     Coil temperature (°C) that starts the cool-down.
        coil_resume_c:    Coil temperature (°C) the cool-down waits for.
        driver_limit_c:   Driver (MOSFET) temperature (°C) that starts it.
        driver_resume_c:  Driver temperature (°C) the cool-down waits for.
        cool_torque_nm:   Spring-torque cap (Nm) while cooling: well under
                          the rated 3.5 Nm, so the motor sheds heat.
        ramp_s:           Seconds over which the cap ramps down at the limit
                          and back up after the cool-down.
    """

    enabled: bool = True
    # A wrist stalled near its peak torque heats its coil ~5 °C/s: 85 °C and
    # a 2 s ramp let it reach 95 °C before the cap was down, and the motor's
    # own 100 °C cutoff soon after. 75 °C and 0.25 s leave ~25 °C of margin.
    coil_limit_c: float = 75.0
    coil_resume_c: float = 65.0
    driver_limit_c: float = 105.0
    driver_resume_c: float = 95.0
    cool_torque_nm: float = 1.5
    ramp_s: float = 0.25

    def __post_init__(self) -> None:
        values = (
            self.coil_limit_c,
            self.coil_resume_c,
            self.driver_limit_c,
            self.driver_resume_c,
            self.cool_torque_nm,
            self.ramp_s,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"wrist_thermal values must be finite, got {values}")
        if self.coil_resume_c >= self.coil_limit_c:
            raise ValueError(
                f"wrist_thermal.coil_resume_c ({self.coil_resume_c:g}) must be "
                f"below coil_limit_c ({self.coil_limit_c:g})"
            )
        if self.driver_resume_c >= self.driver_limit_c:
            raise ValueError(
                f"wrist_thermal.driver_resume_c ({self.driver_resume_c:g}) must be "
                f"below driver_limit_c ({self.driver_limit_c:g})"
            )
        if self.cool_torque_nm <= 0.0:
            raise ValueError("wrist_thermal.cool_torque_nm must be positive")
        if self.ramp_s < 0.0:
            raise ValueError("wrist_thermal.ramp_s must not be negative")

    def config_line(self) -> str:
        """The realtime core's ``thermal`` config line."""
        if not self.enabled:
            return "thermal off"
        return (
            f"thermal {self.coil_limit_c} {self.coil_resume_c} "
            f"{self.driver_limit_c} {self.driver_resume_c} "
            f"{self.cool_torque_nm} {self.ramp_s}"
        )


@dataclass
class AxolConfig:
    """Top-level configuration for both arms and grippers.

    Each arm is built from the shared :class:`ArmConfig` defaults (gains,
    masses, link CoMs) with side-specific friction values
    (:data:`_LEFT_FRICTION` / :data:`_RIGHT_FRICTION`, both
    :class:`_ArmFriction` instances) injected, and CoMs mirrored across X
    for the right arm. Pass an explicit ``left=`` / ``right=`` argument to
    bypass either default.

    Attributes:
        left:            Per-joint config for the left arm.
        right:           Per-joint config for the right arm.
        has_gripper:     Whether this robot is a gripper-equipped SKU. Set to
                         ``False`` for the gripperless SKU: the gripper motor
                         is never constructed or calibrated, gripper commands
                         (the last element of every ``(8,)`` joint array) are
                         ignored, and gripper reads report ``0.0``. The array
                         shapes of the public API are unchanged.
        gripper:         Which gripper is fitted to both arms: ``"parallel"``
                         (the default — the stock two-finger gripper, ~290°
                         of motor stroke, both jaws closing toward positive
                         motor angles), or ``"parcel_v1"`` or ``"parcel_v2"``
                         (the hinged-plate parcel gripper, ~185° of stroke;
                         the two versions' jaw motors turn opposite ways to
                         close — see :func:`gripper_close_direction`).
                         ``"parcel"``, the earlier name for ``"parcel_v1"``,
                         is read as it. The enable-time end-stop calibration
                         checks the stroke it measures against this and
                         refuses to bring up a parallel gripper set as a
                         parcel one, or the reverse. It cannot tell the two
                         parcel versions apart: with the wrong one the jaws
                         rest closed after bring-up. Teleop's box mode is
                         only available with a parcel gripper.
        wrist_camera:    Which camera rides on each parallel gripper:
                         ``"zed_x_one_s"`` (the default, the Camera Kit's ZED
                         X One S on its mount) or ``"zed_x_nano"`` (a ZED X
                         Nano on its own mount). Selects the URDF
                         (:func:`almond_axol.constants.urdf_path`): where the
                         wrist camera's frame is, what IK keeps clear and
                         what the 3D views draw. Only a Nano's depth goes
                         into the 3D scene.
        max_step_rad:    Maximum allowed change in any arm joint (rad)
                         between consecutive ``motion_control`` calls.
                         Commands that exceed this are dropped and a warning
                         is logged. Set to ``float('inf')`` to disable.
        left_stiffness:  Compliance blend for the **left** arm in
                         ``[0, 1]``. Either a scalar (applied to every
                         joint) or 7 values in
                         :data:`almond_axol.constants.ARM_JOINTS` order
                         (gripper excluded). ``1.0`` (default) runs the
                         hardware-tuned per-joint gains — the stiffest the
                         hardware was measured to support (see the
                         retired-stiff-endpoint note above
                         :data:`_SOFT_GAINS`); lower values only *add
                         compliance*, down to the hand-guidable
                         :data:`_SOFT_GAINS` at ``0``. ``kp`` / ``kd``
                         interpolate geometrically (log-space); ``j_eff``
                         is unchanged by the blend. The blend is baked
                         into the ``left`` / ``right`` gains by
                         :meth:`resolved`, which is called once at the
                         robot-construction boundary (``Axol.__init__``).
                         The stiffness fields are left untouched on the
                         config itself, so a serialized :class:`AxolConfig`
                         round-trips cleanly (loading a dumped config and
                         resolving it again is idempotent).
        right_stiffness: Same, for the **right** arm.
        controller:      Which control law the realtime core runs the arms
                         on — see :data:`CONTROLLERS`. ``"impedance"``
                         (default) is the production MIT frame at 240 Hz.
                         ``"position"`` puts every joint on its firmware
                         position loop (``wire_mode`` ``a4`` / ``pv``, the
                         ``firmware`` gains) at 400 Hz. Like stiffness it is
                         baked into the per-joint ``wire_mode`` fields by
                         :meth:`resolved`; a per-joint ``wire_mode`` set
                         explicitly under ``"impedance"`` is kept, so one
                         joint can still be tried on its firmware loop
                         inside the impedance controller (``tune.motion
                         --a4``).
        impedance_hz:    Command rate of the MyActuator impedance joints —
                         see :data:`IMPEDANCE_RATES`. ``240.0`` (default) is
                         the verified rate. ``480.0`` runs them every tick of
                         a 480 Hz core loop with the Damiao wrists at 240 Hz
                         on alternate ticks (``tune.motion --impedance-hz
                         480``) — an experiment: their gains, host damping
                         and feedforward were tuned at 240.
        wrist_thermal:   Temperature limit for the Damiao wrists — see
                         :class:`WristThermalConfig`. On by default.
        robot_model:     Which Axol version this is (an
                         :class:`~almond_axol.constants.AxolModel` value).
                         It sets the joint limits commands are clipped to,
                         so they match the URDF the IK uses: on every
                         version but ``"classic"`` the elbow bends 24° past
                         straight. Teleop and data collection set it from
                         the version their IK runs. ``None`` (the default)
                         infers it like the IK does
                         (:func:`almond_axol.settings.resolve_robot_model`).
    """

    left: ArmConfig = field(
        default_factory=lambda: _build_arm(_LEFT_FRICTION, is_left=True)
    )
    right: ArmConfig = field(
        default_factory=lambda: _build_arm(_RIGHT_FRICTION, is_left=False)
    )
    has_gripper: bool = True
    gripper: GripperType = "parallel"
    wrist_camera: WristCameraType = "zed_x_one_s"
    max_step_rad: float = 0.5
    left_stiffness: float | list[float] = 1.0
    right_stiffness: float | list[float] = 1.0
    controller: str = "impedance"
    impedance_hz: float = IMPEDANCE_LOOP_HZ
    wrist_thermal: WristThermalConfig = field(default_factory=WristThermalConfig)
    robot_model: str | None = None

    @property
    def loop_hz(self) -> float:
        """The realtime-core tick rate this config runs at.

        :data:`CONTROLLER_LOOP_HZ` for a uniform arm — 240 Hz all on
        impedance, 400 Hz all on firmware loops (``controller``
        ``"position"``) — and :data:`MIXED_LOOP_HZ` when some arm joints are
        on their firmware loops and some on impedance, so the impedance ones
        keep exactly 240 Hz on alternate ticks. At ``impedance_hz``
        :data:`FAST_IMPEDANCE_HZ` any impedance joint makes it that rate.
        """
        mit = impedance_joints(self)
        if not mit:
            return CONTROLLER_LOOP_HZ["position"]
        if fast_impedance_joints(self):
            return FAST_IMPEDANCE_HZ
        if len(mit) < 2 * len(ARM_JOINTS):
            return MIXED_LOOP_HZ
        return CONTROLLER_LOOP_HZ["impedance"]

    def __post_init__(self) -> None:
        self.gripper = normalize_gripper(self.gripper)  # type: ignore[assignment]
        self.wrist_camera = normalize_wrist_camera(self.wrist_camera)  # type: ignore[assignment]
        if self.robot_model is not None:
            self.robot_model = AxolModel(str(self.robot_model).strip().lower()).value
        if is_parcel_gripper(self.gripper) and self.has_gripper:
            # wrist_3's mass lumps in the gripper. The coded default is the
            # stock (parallel) gripper's; a wrist_3 still on it runs the
            # parcel gripper's instead. Any other mass was set on purpose
            # (panel, calibration.json, a flag) and is kept.
            stock = ArmConfig().wrist_3.mass
            for side in ("left", "right"):
                arm = getattr(self, side)
                if math.isclose(arm.wrist_3.mass, stock, abs_tol=1e-9):
                    setattr(
                        self,
                        side,
                        replace(
                            arm,
                            wrist_3=replace(arm.wrist_3, mass=PARCEL_WRIST_3_MASS),
                        ),
                    )

    def resolved(self) -> "AxolConfig":
        """Return a copy with stiffness baked into the ``left``/``right`` gains.

        Blends each arm along the soft ↔ tuned slider by its stiffness
        factor (see :func:`_apply_stiffness`) and resets
        ``left_stiffness`` / ``right_stiffness`` to ``1.0`` — the tuned
        gains, where the blend is the identity — so the result is
        **idempotent**: calling :meth:`resolved` again is a no-op. This is
        applied once at the single robot-construction boundary
        (``Axol.__init__``) so every consumer sees consistent gains while
        the unresolved config stays safe to serialize and reload.

        The ``controller`` is baked in the same way: ``"position"`` sets
        every joint's ``wire_mode`` to its vendor's firmware position loop
        (:func:`position_wire_mode`); ``"impedance"`` leaves the per-joint
        fields as configured. The field itself is kept (the core reads its
        loop rate from it).
        """
        if self.controller not in CONTROLLERS:
            raise ValueError(
                f"controller {self.controller!r} is not one of {list(CONTROLLERS)}"
            )
        if not any(abs(self.impedance_hz - hz) < 1e-6 for hz in IMPEDANCE_RATES):
            raise ValueError(
                f"impedance_hz {self.impedance_hz:g} is not one of "
                f"{[f'{hz:g}' for hz in IMPEDANCE_RATES]}"
            )
        for side in ("left", "right"):
            for j in ARM_JOINTS:
                own = getattr(getattr(self, side), j.value).impedance_hz
                if own is not None and not any(
                    abs(own - hz) < 1e-6 for hz in IMPEDANCE_RATES
                ):
                    raise ValueError(
                        f"{side}.{j.value}.impedance_hz {own:g} is not one of "
                        f"{[f'{hz:g}' for hz in IMPEDANCE_RATES]}"
                    )
        left = _apply_stiffness(self.left, self.left_stiffness)
        right = _apply_stiffness(self.right, self.right_stiffness)
        if self.controller == "position":
            left = _on_position_loops(left)
            right = _on_position_loops(right)
        return replace(
            self,
            left=left,
            right=right,
            left_stiffness=1.0,
            right_stiffness=1.0,
        )


#: What a gripperless robot still on the stock gripper's gravity is told.
STOCK_GRAVITY_WARNING = (
    "{sides}: no gripper, but wrist_3 still has the stock gripper's mass "
    "({mass:g} kg) — this robot's own gravity comp (link mass / CoM for its "
    "end-effector) isn't in the panel settings or calibration.json, so gravity "
    "compensation, calibration fits and the contact watchdog use the wrong load."
)


def stock_gravity_sides(config: AxolConfig) -> list[str]:
    """The arms of a gripperless robot (``has_gripper`` false) whose wrist_3
    still has the coded default mass — the stock gripper's, lumped into the
    link. Such a robot's gravity comp for its own end-effector (or none)
    belongs in the panel settings or ``calibration.json``; the gravity fits
    never change a mass, so a default one means nobody set it."""
    if config.has_gripper:
        return []
    stock = ArmConfig().wrist_3.mass
    return [
        side
        for side in ("left", "right")
        if math.isclose(getattr(config, side).wrist_3.mass, stock, abs_tol=1e-9)
    ]
