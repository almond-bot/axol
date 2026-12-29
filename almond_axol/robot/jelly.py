"""Jelly: x-drive omni-wheel base + telescoping lift.

Jelly has four omni wheels mounted at 45° on the corners (an
x-drive), each driven by a Damiao motor in VELOCITY mode on a dedicated
CAN bus, plus a telescoping lift driven by the jelly_legs board — either on
its own chest CAN bus or sharing the wheel bus; ``axol can.setup`` detects
which, and the lift driver follows (see :mod:`almond_axol.robot.lift`).
Wheel CAN IDs are fixed by convention:

    id 1  front-left      id 2  front-right
    id 3  back-left       id 4  back-right

:class:`Jelly` exposes a latched command interface: any thread calls
:meth:`Jelly.set_command` with a normalized body velocity + lift direction.
The Rust ``axol-rt jelly`` service applies slew limiting, x-drive mixing,
heading hold, the watchdog, and park/unpark at ``JellyConfig.frequency``:

- While the command is non-zero the wheels track it in VELOCITY mode.
- When the slew-limited command reaches zero (and the wheels are measured
  slow), the wheels are parked in MIT mode. Normally that is a position hold
  (``hold_kp``/``hold_kd``) at their current positions, so the base does not
  roll under load. When a wheel's position can't be trusted (see below) it is
  a braking-only hold instead (``hold_kd`` damping, no target), which resists
  rolling but can creep on a slope. A parked wheel that moves off its anchor
  or spins up is treated as a runaway: the core disables the wheels and parks
  no more that session.
- Every wheel is armed with the Damiao loss-of-comms alarm
  (``JellyConfig.can_timeout_ms``, RAM only, readback-verified at enable):
  a wheel that goes that long without a command frame faults ``LOST_COMM``
  and torques off by itself, whether or not the host is still running. That
  motor-side timeout — not any host watchdog — is the runaway safety layer,
  and the Rust core's job is to never feed it with anything but a live
  motion command.
- If no fresh command arrives within ``command_timeout`` while driving, the
  core stops the base itself: it ramps the command to zero at ``stop_slew``
  (never re-sending the stale command) and parks the wheels, which stay
  enabled and keep receiving frames. A headset or Wi-Fi gap shorter than
  ``link_timeout`` therefore costs a stop, not a torque-off, and a fresh
  command resumes from there with the normal ``slew``.
- Only after ``link_timeout`` without a fresh command is the source treated
  as lost. Wheels that are not parked by then (parking off or failed) get
  one zero-velocity frame and then **silence** — no keepalive — so the alarm
  trips and torques them off; once that has certainly happened and the
  wheels have stopped rolling they are re-enabled straight into the park
  hold. Parked wheels keep their hold (an anchor or a brake, not a motion).
- The lift gets one STOP as soon as the command goes stale and then nothing
  on its bus, so the jelly_legs board's own 300 ms jog deadman is the safety
  layer for the legs. The legs just stop; the next fresh command moves them
  again straight away.
- When the source returns after the link was lost, wheels the alarm tripped
  are cleared and re-enabled (mode switch before enable, so no stale target
  replays) and the ramp restarts from rest. Other faults (over-current,
  thermal) are reported but never cleared blindly.
- The alarm still covers a dead host: if this process stops feeding targets
  they age out like a headset gap, if its socket to the core closes the core
  disables the wheels and exits, and if the core itself dies or wedges no
  frame reaches the wheels and they torque off within ``can_timeout_ms``.

Damiao feedback folds positions into ±PMAX (raised to 400 rad in RAM at
startup) while the motor keeps counting its own multi-turn position, and the
0xFE re-zero only applies after a power cycle. A position hold anchored at
the reported value after a few minutes of driving one way targeted hundreds
of radians from the wheel and drove the base at full torque. So the Rust
core only uses the position hold when each motor's own position register is
inside the range and agrees with the report, and brakes otherwise.

Body-frame convention: +x forward, +y left, +wz counter-clockwise. The
mixing assumes each wheel's positive spin has a forward (+x) component;
if a wheel runs backwards on Jelly, flip its entry in
:data:`WHEEL_SIGNS`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import struct
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..constants import CAN_BASE, normalize_jelly_design
from ..rt.link import find_binary
from .battery import BatteryStatus
from .lift import (
    DOWN,
    JOG_DEADMAN_S,
    JOG_SPEED,
    STOP,
    UP,
    Lift,
    LiftStatus,
    resolve_lift_channel,
)

_logger = logging.getLogger(__name__)

# Jelly's wheels ride their own CAN interface, separate from the arm buses.
# ``axol can.setup`` names Jelly's adapter to this and includes it in the
# @reboot bring-up alongside the arm channels.
DEFAULT_CHANNEL = CAN_BASE

# Where SocketCAN interfaces appear; a pinned Jelly bus existing here is how
# detect_jelly() tells that the hardware is plugged in.
_SYS_NET = Path("/sys/class/net")

# Per-wheel spin-direction calibration: flip an entry to -1 if that wheel
# drives the wrong way with everything else correct.
WHEEL_SIGNS: dict[int, float] = {1: 1.0, 2: -1.0, 3: 1.0, 4: -1.0}

# Rate of the per-cycle heading-hold trace line (JellyConfig.yaw_log). The
# hold's dynamics are ~1 s, so this resolves them without flooding a console
# the 50 Hz command loop has to keep up with.
_YAW_TRACE_HZ = 10.0

# Wheel speed (rad/s) above which the wheels count as a load on the battery
# rail, so the battery estimate holds its resting value while driving.
_WHEEL_LOAD_RAD_S = 0.5

# Rust core status packet: b"U", 10 doubles and a flag byte, then optionally
# a wheel sample: 4 positions, 4 measured speeds and its time (an older core
# omits it).
_STATUS_SIZE = 1 + 10 * 8 + 1
_STATUS_SIZE_WITH_WHEELS = _STATUS_SIZE + 9 * 8

# Seconds of driving with the IMU requested but no yaw sample ever fed
# before Jelly says the heading hold is dead.
_YAW_SILENT_WARN_S = 3.0


@dataclass(frozen=True)
class WheelSample:
    """One reading of Jelly's four wheels (ids 1-4), from the Rust core.

    ``positions`` are measured angles in rad, continuous across the
    feedback's ±PMAX fold and zero at the session's first reading.
    ``velocities`` are the measured speeds in rad/s. ``at`` is when the
    wheels answered, on the :func:`time.monotonic` clock, or 0 when they
    haven't answered a full round yet.
    """

    positions: tuple[float, float, float, float]
    velocities: tuple[float, float, float, float]
    at: float


@dataclass(frozen=True)
class _Wheel:
    """One wheel's CAN ID and its x-drive mixing coefficients.

    Wheel speed = ``mx·vx + my·vy + mw·wz`` (body frame: +x forward, +y
    left, +wz CCW), with each wheel's positive drive direction chosen to
    have a forward component. The common √2/2 translation factor is folded
    into the normalization in :func:`mix`.
    """

    name: str
    motor_id: int
    mx: float
    my: float
    mw: float


WHEELS: tuple[_Wheel, ...] = (
    _Wheel("front_left", 1, +1.0, -1.0, -1.0),
    _Wheel("front_right", 2, +1.0, +1.0, +1.0),
    _Wheel("back_left", 3, +1.0, +1.0, -1.0),
    _Wheel("back_right", 4, +1.0, -1.0, +1.0),
)


def deadzone(value: float, threshold: float) -> float:
    """Zero the stick inside the deadzone and rescale the rest to [-1, 1]."""
    if abs(value) < threshold:
        return 0.0
    scaled = (abs(value) - threshold) / (1.0 - threshold)
    return scaled if value > 0 else -scaled


def stick_curve(value: float, expo: float) -> float:
    """Shape a deadzoned stick axis ([-1, 1]) for fine control near centre.

    The usual RC "expo": a blend ``(1 - expo) * x + expo * x**3`` of the
    linear response and a cubic, so small deflections give a fraction of
    the speed a linear map would while full deflection still gives full
    speed. ``expo`` 0 is linear; it is clamped to [0, 1] (above 1 the
    curve would turn back on itself).
    """
    e = min(max(float(expo), 0.0), 1.0)
    return (1.0 - e) * value + e * value**3


def stick_command(
    lx: float, ly: float, rx: float, deadzone_: float, expo: float
) -> tuple[float, float, float]:
    """Normalized ``(vx, vy, wz)`` from raw thumbstick axes.

    ``lx`` / ``ly`` / ``rx``: the left stick's x and y and the right
    stick's x, gamepad convention (+x right, +y pulled back). Each axis is
    deadzoned (:func:`deadzone`), then shaped by :func:`stick_curve` — the
    translation by its *magnitude*, so a diagonal keeps its heading, and the
    rotation on its own. Shared by every stick frontend (the headset's
    :meth:`Jelly.apply_vr_frame`, the gamepad drive tool) so they feel the
    same.
    """
    # +x right, +y pulled back → body frame +x forward, +y left, +wz CCW.
    vx = -deadzone(ly, deadzone_)
    vy = -deadzone(lx, deadzone_)
    wz = -deadzone(rx, deadzone_)
    mag = math.hypot(vx, vy)
    if mag > 0.0:
        k = stick_curve(min(mag, 1.0), expo) / mag
        vx, vy = vx * k, vy * k
    return vx, vy, stick_curve(wz, expo)


# Outside box mode the right stick's forward/back runs the lift, once pushed
# at least this far (fraction of full deflection). The lift has one jog speed,
# so a half push is a deliberate request rather than a drift off centre.
LIFT_STICK_THRESHOLD = 0.5

# RightStickLock: a push's job is chosen once the stick is this far out
# (fraction of full deflection), not at the deadzone's edge, where a thumb
# heading sideways often still reads more forward/back than sideways. The lift
# takes only a push within this angle (deg) of straight forward/back; every
# other push turns.
STICK_DECIDE_RADIUS = 0.35
LIFT_STICK_MAX_ANGLE_DEG = 30.0
_LIFT_STICK_SLOPE = math.tan(math.radians(90.0 - LIFT_STICK_MAX_ANGLE_DEG))


class RightStickLock:
    """Lock the headset's right stick to one job per push: turn or lift.

    The right stick turns Jelly (left/right) and runs the lift (forward/back).
    A push rarely stays on one axis, so its job is chosen once, when the
    stick first reaches :data:`STICK_DECIDE_RADIUS`, and kept until the stick
    returns to centre: a push for the lift never turns the base, and a turn
    never bumps the lift. Only a push within :data:`LIFT_STICK_MAX_ANGLE_DEG`
    of straight forward/back is a lift; a diagonal turns. Until the push has
    a job it does nothing. :meth:`block` makes the stick do nothing until it
    next centres, for a push that started while the stick meant something
    else (box mode's grip width, a reset).
    """

    def __init__(self) -> None:
        self.axis: str | None = None  # None (centred), "turn", "lift", "blocked"

    def update(self, rx: float, ry: float, deadzone_: float) -> str | None:
        """The job this frame's push does: ``"turn"``, ``"lift"`` or ``None``."""
        if abs(rx) < deadzone_ and abs(ry) < deadzone_:
            self.axis = None
        elif self.axis is None and math.hypot(rx, ry) >= max(
            STICK_DECIDE_RADIUS, deadzone_
        ):
            self.axis = "lift" if abs(ry) >= _LIFT_STICK_SLOPE * abs(rx) else "turn"
        return None if self.axis == "blocked" else self.axis

    def block(self, rx: float, ry: float, deadzone_: float) -> None:
        """Ignore the current push, if any, until the stick centres."""
        centred = abs(rx) < deadzone_ and abs(ry) < deadzone_
        self.axis = None if centred else "blocked"


def snap_to_axes(vx: float, vy: float, degrees: float) -> tuple[float, float]:
    """Snap a translation within ``degrees`` of an axis onto it (``jelly.rs``).

    The same snap the Rust core applies with ``axis_snap_deg``, for a caller
    that opens Jelly with the core's snap off and snaps some commands itself.
    """
    if degrees > 0.0 and (vx != 0.0 or vy != 0.0):
        heading = math.atan2(vy, vx)
        quarter = math.pi / 2.0
        near = round(heading / quarter) * quarter
        if abs(heading - near) <= math.radians(degrees):
            magnitude = math.hypot(vx, vy)
            vx = magnitude * math.cos(near)
            vy = magnitude * math.sin(near)
    return vx, vy


def mix(
    vx: float, vy: float, wz: float, max_speed: float, turn_scale: float
) -> list[float]:
    """Map normalized body command ([-1, 1] each) to per-wheel rad/s.

    The raw mix can exceed 1 when translation and rotation combine, so the
    whole set is scaled down together to preserve the motion direction while
    keeping every wheel within ``max_speed``.
    """
    wz *= turn_scale
    raw = [
        WHEEL_SIGNS[w.motor_id] * (w.mx * vx + w.my * vy + w.mw * wz) for w in WHEELS
    ]
    scale = max(1.0, max(abs(r) for r in raw))
    return [r / scale * max_speed for r in raw]


@dataclass
class JellyConfig:
    """Configuration for Jelly.

    Attributes:
        design:          Which Jelly this is: ``"v1"`` or ``"v2"`` (the
                         smaller Jelly v2; ``"standard"`` and ``"parcel"`` are
                         their earlier names). Selects the mobile Axol's URDF
                         (:func:`almond_axol.constants.urdf_path`): the body
                         IK keeps the arms clear of and the 3D views draw.
                         Nothing on the bus tells the two apart.
        wheels:          Use the wheels when their bus is attached. Whether a
                         robot *has* Jelly is not configured anywhere: entry
                         points (``axol teleop``, data collection) call
                         :func:`detect_jelly`, which uses the wheels when this
                         is on and ``channel`` exists as a SocketCAN interface,
                         and the lift when ``lift`` is on and its bus exists.
                         Turning this off keeps the wheels cold even with the
                         bus attached. Code constructing a :class:`Jelly`
                         directly ignores it (``channel=None`` is the
                         wheel-less form there).
        channel:         SocketCAN interface for the wheel motors. ``None``
                         disables the wheels entirely (lift-only Jelly).
        max_speed:       Peak wheel speed (rad/s) at a full-deflection command.
        turn_scale:      Rotation weight relative to translation, in [0, 1].
        slew:            Max change of the normalized body command per second;
                         limits accel/decel so command steps ramp the wheels.
                         One vector limit across translation and rotation
                         together. The default takes 4s from rest to full
                         deflection (halved from 2s: the faster ramp lurched
                         the base, and the arms on it, at every stick flick).
        axis_snap_deg:   Translation headings within this many degrees of a
                         cardinal axis (forward/back/left/right) are snapped
                         onto that axis, absorbing off-axis thumb error during
                         stick flicks so a "straight" command drives exactly
                         straight. 0 disables. Deliberate diagonals (further
                         off-axis than this) pass through unchanged.
        imu:             Use the carrier board's BMI088 as the yaw reference
                         for the heading hold (wired by teleop; see
                         ``almond_axol.robot.gyro``). Independent of the
                         cameras — the overhead ZED keeps its gst pipeline.
        yaw_hold_gain:   Heading-hold feedback gain, normalized wz per rad of
                         heading error. While translating without a commanded
                         rotation, the yaw rate fed via :meth:`Jelly.feed_yaw_rate`
                         is integrated into a heading error that is steered
                         back to zero. 0 disables; a *negative* gain
                         compensates a sensor whose sign convention is
                         inverted. Idle no-op unless yaw rates are actually
                         fed (and fresh).
        yaw_hold_max:    Clamp on the heading-hold correction (normalized wz).
        yaw_log:         Trace the heading hold: a 10 Hz state line while the
                         Jelly translates and a per-stroke summary of the
                         heading it actually drifted (see :class:`_YawLog`).
                         For diagnosing drift; off in normal operation.
        deadzone:        Stick deadzone (fraction of full deflection) applied
                         by input frontends (VR thumbsticks, gamepad).
        stick_expo:      Stick response curve, in [0, 1] (see
                         :func:`stick_curve`): ``0`` maps deflection to speed
                         linearly; higher keeps more of the stick's travel for
                         slow, fine moves, with full deflection still full
                         speed. The default ``0.6`` gives ~11% speed at a
                         quarter of the stick's travel past the deadzone and
                         ~28% at half (linear: 25% / 50%).
        hold_kp:         Stiffness (Nm/rad) of the position hold; 0 makes
                         every park the braking-only hold (see the module docs).
        hold_kd:         Damping (Nm·s/rad) of both park holds; 0 disables
                         parking (wheels just idle in velocity mode). At most 5.
        frequency:       Wheel command task rate in Hz.
        command_timeout: Seconds without a fresh :meth:`Jelly.set_command`
                         before Jelly stops. A driving base ramps to a stop
                         at ``stop_slew`` and parks with its wheels still
                         enabled; parked wheels keep their hold; the lift
                         gets one STOP and then silence so the legs' 300 ms
                         jog deadman takes over. Must comfortably exceed the
                         source's frame period (a headset streams at 72-120
                         Hz).
        stop_slew:       Ramp (normalized command per second) used to stop on
                         a ``command_timeout`` gap. The default stops from full
                         speed in 0.25 s: much faster than ``slew`` so a lost
                         link stops the base promptly, yet still a ramp
                         rather than a step to zero.
        link_timeout:    Seconds without a fresh command before the source
                         counts as lost. Wheels that are still not parked
                         then (parking off or failed) get one zero-velocity
                         frame and nothing more on CAN, so their
                         ``can_timeout_ms`` alarm torques them off (they are
                         later re-enabled into the park hold). Must be at least
                         ``command_timeout``; equal skips the ramp-and-hold
                         stop.
        can_timeout_ms:  Damiao loss-of-comms alarm written to every wheel at
                         enable (RAM only, readback-verified; the enable
                         fails if a wheel does not take it). A wheel that
                         receives no command frame for this long faults
                         ``LOST_COMM`` and torques itself off — the runaway
                         safety layer for a hung or dead host. Cannot be
                         disabled, and must be at least twice the command
                         period so a single late tick does not trip it.
        lift:            Use the telescoping lift (the jelly_legs board, see
                         :mod:`almond_axol.robot.lift`) when its bus is
                         attached; off keeps it cold. The lift bus being down
                         at enable time only disables the lift with a warning,
                         so Jelly can still drive without it.
        lift_channel:    SocketCAN interface carrying the jelly_legs lift
                         controller. ``None`` (the default) follows the
                         wiring ``axol can.setup`` found: the chest bus
                         (``can_alm_axol_c``) when that interface exists,
                         otherwise the wheel bus (``can_alm_axol_b``) the lift
                         shares with the motors (see
                         :func:`almond_axol.robot.lift.resolve_lift_channel`).
        lift_speed:      Lift jog speed in encoder counts/s (the firmware's
                         full speed is ~650).
    """

    design: str = "v1"
    wheels: bool = True
    channel: str | None = DEFAULT_CHANNEL
    max_speed: float = 20.0
    turn_scale: float = 1.0
    slew: float = 0.25
    axis_snap_deg: float = 15.0
    imu: bool = False
    yaw_hold_gain: float = 2.0
    yaw_hold_max: float = 0.3
    yaw_log: bool = False
    deadzone: float = 0.15
    stick_expo: float = 0.6
    hold_kp: float = 60.0
    hold_kd: float = 1.5
    frequency: float = 50.0
    command_timeout: float = 0.2
    can_timeout_ms: float = 200.0
    stop_slew: float = 4.0
    link_timeout: float = 1.0
    lift: bool = True
    lift_channel: str | None = None
    lift_speed: int = JOG_SPEED

    def __post_init__(self) -> None:
        self.design = normalize_jelly_design(self.design)


def detect_jelly(cfg: JellyConfig) -> JellyConfig | None:
    """Narrow ``cfg`` to the Jelly hardware attached to this host.

    Jelly is inferred from the CAN interfaces present rather than configured:
    ``axol can.setup`` (and the control panel's automatic CAN discovery) pin
    the wheel bus to ``can_alm_axol_b`` and the lift's own bus to
    ``can_alm_axol_c``, so an interface existing under ``/sys/class/net`` is
    the device being plugged in. The wheels are used when ``cfg.wheels`` is on
    and ``cfg.channel`` exists; the lift when ``cfg.lift`` is on and its
    resolved bus (:func:`~almond_axol.robot.lift.resolve_lift_channel`)
    exists. The ``wheels`` / ``lift`` switches are the operator's opt-out for
    attached hardware.

    Returns a copy of ``cfg`` with the absent parts switched off
    (``channel=None`` / ``lift=False``), or ``None`` when neither the wheels
    nor the lift are available — this robot has no Jelly to drive.
    """
    wheels = cfg.wheels and cfg.channel is not None and _iface_exists(cfg.channel)
    lift = cfg.lift and _iface_exists(resolve_lift_channel(cfg.lift_channel))
    if not wheels and not lift:
        return None
    return replace(cfg, channel=cfg.channel if wheels else None, lift=lift)


def _iface_exists(channel: str) -> bool:
    return (_SYS_NET / channel).exists()


def drive_settings(cfg: JellyConfig) -> dict[str, Any]:
    """The stick and drive settings in use, for each episode's ``jelly`` metadata.

    What a reader needs to turn ``/teleop/joy`` into the command Jelly was
    asked for, and that command into speeds: the configured values and the
    fixed stick constants. The recorder adds the full stick speeds
    (:func:`almond_axol.recording.mcap.recorder.jelly_metadata`).
    """
    return {
        "deadzone": cfg.deadzone,
        "stick_expo": cfg.stick_expo,
        "max_wheel_speed_rad_s": cfg.max_speed,
        "turn_scale": cfg.turn_scale,
        "slew_per_s": cfg.slew,
        "axis_snap_deg": cfg.axis_snap_deg,
        "heading_hold": "on" if cfg.imu and cfg.yaw_hold_gain != 0.0 else "off",
        "yaw_hold_gain": cfg.yaw_hold_gain,
        "yaw_hold_max": cfg.yaw_hold_max,
        "control_rate_hz": cfg.frequency,
        "command_timeout_s": cfg.command_timeout,
        "wheel_motor_timeout_s": cfg.can_timeout_ms / 1000.0,
        "lift_controller_timeout_s": JOG_DEADMAN_S,
        "lift_speed_counts_s": cfg.lift_speed,
        "lift_stick_threshold": LIFT_STICK_THRESHOLD,
        "stick_decide_radius": STICK_DECIDE_RADIUS,
        "lift_stick_max_angle_deg": LIFT_STICK_MAX_ANGLE_DEG,
    }


def _pack_config(cfg: JellyConfig) -> bytes:
    """The ``C`` message that configures the Rust core.

    Thirteen little-endian f64 values, in the order ``Config`` in
    ``rust/axol-rt/src/jelly.rs`` reads them; the core rejects any other
    length, so an older or newer Python side cannot start it with an implicit
    (disabled) CAN timeout or link timeout.
    """
    return b"C" + struct.pack(
        "<13d",
        cfg.max_speed,
        cfg.turn_scale,
        cfg.slew,
        cfg.axis_snap_deg,
        cfg.yaw_hold_gain,
        cfg.yaw_hold_max,
        cfg.hold_kp,
        cfg.hold_kd,
        cfg.frequency,
        cfg.command_timeout,
        cfg.can_timeout_ms,
        cfg.stop_slew,
        cfg.link_timeout,
    )


class _YawLog:
    """Per-stroke trace of the heading hold (see ``JellyConfig.yaw_log``).

    Fed every command cycle; emits a throttled state line while Jelly is
    translating and a summary when the stroke ends.

    The number to read is the stroke's heading drift — ``yaw_err``, the
    measured rotation since the stroke began. A stroke ending near zero means
    the hold did its job and whatever drift is still visible is the lateral
    slide along the unloaded diagonal, which no wheel command can correct
    (``diagnostics/base/floor_sim.py``); a growing one means the hold isn't
    working, and the rest of the line says why — no samples, stale samples, a
    correction pinned at ``yaw_hold_max``, or a bias being integrated into the
    error while Jelly never sits still long enough to learn it.
    """

    def __init__(self) -> None:
        self._t0: float | None = None  # stroke start, None between strokes
        self._next_trace = 0.0
        self._cycles = 0
        self._held = 0
        self._saturated = 0
        self._corr_sum = 0.0
        self._corr_max = 0.0
        self._age_max = 0.0
        self._err_last = 0.0  # the controller zeroes yaw_err as a stroke ends
        self._samples0 = 0

    def update(
        self,
        *,
        now: float,
        translating: bool,
        held: bool,
        rate: float | None,
        bias: float,
        err: float,
        corr: float,
        saturated: bool,
        age: float | None,
        samples: int,
    ) -> None:
        if not translating:
            if self._t0 is not None:
                self._summarize(now, bias, samples)
                self._t0 = None
            return

        if self._t0 is None:
            self._t0 = now
            self._next_trace = now
            self._cycles = self._held = self._saturated = 0
            self._corr_sum = self._corr_max = self._age_max = 0.0
            self._samples0 = samples

        self._cycles += 1
        self._held += int(held)
        self._saturated += int(saturated)
        self._corr_sum += abs(corr)
        self._corr_max = max(self._corr_max, abs(corr))
        self._err_last = err
        if age is not None:
            self._age_max = max(self._age_max, age)

        if now >= self._next_trace:
            self._next_trace = now + 1.0 / _YAW_TRACE_HZ
            _logger.info(
                "yaw t=%5.2fs rate=%s bias=%+.4f err=%+6.2fdeg corr=%+.3f%s age=%s",
                now - self._t0,
                f"{rate:+.4f}" if rate is not None else "none",
                bias,
                math.degrees(err),
                corr,
                " SAT" if saturated else "",
                f"{age * 1e3:.0f}ms" if age is not None else "none",
            )

    def _summarize(self, now: float, bias: float, samples: int) -> None:
        assert self._t0 is not None
        dt = max(now - self._t0, 1e-6)
        cycles = max(self._cycles, 1)
        _logger.info(
            "yaw stroke: %.1fs, heading drift %+.2fdeg, hold active %d%% of %d "
            "cycles (|corr| mean %.3f max %.3f, saturated %d%%), imu %.0fHz "
            "max age %.0fms, bias %+.4frad/s",
            dt,
            math.degrees(self._err_last),
            round(100 * self._held / cycles),
            self._cycles,
            self._corr_sum / cycles,
            self._corr_max,
            round(100 * self._saturated / cycles),
            (samples - self._samples0) / dt,
            self._age_max * 1e3,
            bias,
        )


class Jelly:
    """Latched-command controller for Jelly (wheels + lift).

    Typical usage::

        jelly = Jelly()          # config from the robot's shared settings
        await jelly.enable()
        jelly.set_command(vx=0.5, vy=0.0, wz=0.0, lift=0)   # from any thread
        ...
        await jelly.disable()

    :meth:`set_command` only latches the target. The Rust service owns wheel
    control and CAN; a small Python bridge forwards targets and owns the
    separate lift driver. Values are normalized to [-1, 1] (body frame: +x
    forward, +y left, +wz CCW); ``lift`` is +1 up / 0 stop / -1 down.

    ``config=None`` (default) loads the shared ``jelly.*`` settings
    (``~/.almond/settings.json``, the file the control panel and ``axol
    teleop`` use; see :mod:`almond_axol.settings`) over the defaults; pass a
    :class:`JellyConfig` to override.
    """

    def __init__(self, config: JellyConfig | None = None) -> None:
        if config is None:
            from ..settings import shared_config

            config = shared_config(JellyConfig, "teleop", "jelly")
        self._config = config
        self._lift: Lift | None = None
        self._task: asyncio.Task | None = None
        self._reader_task: asyncio.Task | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._socket_path = f"/tmp/axol-jelly-{os.getpid()}-{id(self):x}.sock"
        self._ready = asyncio.Event()

        # Latched target, written from any thread (single-reference swap is
        # atomic under the GIL), consumed by the command task.
        self._target: tuple[float, float, float, int] = (0.0, 0.0, 0.0, STOP)
        self._target_time: float = 0.0
        # The same target as one immutable record for observers (recording):
        # (command id, monotonic issue time, vx, vy, wz, lift). The id counts
        # set_command calls this session.
        self._command_count = 0
        self._command: tuple[int, float, float, float, float, int] | None = None
        # The last VR frame object mapped by apply_vr_frame. A frame that is
        # handed over twice (a poller re-reading the server's latest frame,
        # say) must not count as a fresh command.
        self._last_vr_frame: object | None = None
        # Turn-or-lift lock on the headset's right stick (VR thread only).
        self._right_stick = RightStickLock()

        # Latest external yaw-rate sample (rad/s CCW, monotonic timestamp),
        # written from any thread; None until a sensor feeds one. The counter
        # lets the command loop report the sensor's delivered rate, which is
        # what distinguishes a slow source from a dead one.
        self._yaw_rate: tuple[float, float] | None = None
        self._yaw_samples = 0

        # Introspection for status displays (updated by the command task).
        self.body_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.wheel_speeds: list[float] = [0.0] * len(WHEELS)
        # The latest wheel reading, replaced whole so a reader on another
        # thread never sees a mix of two. None until the Rust core reports one.
        self.wheel_sample: WheelSample | None = None
        self.yaw_correction: float = 0.0
        self.lift_dir: int = STOP
        self.parked: bool = False
        self.park_failed: bool = False
        self.send_failed: bool = False
        # Whether the Rust core currently sees a fresh command source, and
        # whether any wheel is faulted/torqued off (tripped by its CAN timeout
        # and awaiting re-enable, or a fault the core will not clear).
        self.linked: bool = False
        self.wheel_fault: bool = False
        # ``{"base": ..., "lift": ...}``: the wheel motors' IDs and the base's
        # (see almond_axol.robot.hardware_ids) and the lift board's firmware,
        # read at the last enable; episodes record them.
        self.hardware_ids: dict[str, Any] = {}
        # Whether ``enable`` reads them. It adds CAN reads to every enable, so
        # only a session that records them (an MCAP recording) turns it on.
        self.read_hardware_ids = False

    @property
    def config(self) -> JellyConfig:
        """The configuration this Jelly controller uses (read-only)."""
        return self._config

    @property
    def has_wheels(self) -> bool:
        """True when a wheel CAN channel is configured."""
        return self._config.channel is not None

    @property
    def has_lift(self) -> bool:
        """True when the lift driver is up (chest bus opened at enable time)."""
        return self._lift is not None

    @property
    def lift_status(self) -> LiftStatus | None:
        """Latest jelly_legs status frame, or None (no lift / board silent)."""
        return self._lift.status if self._lift is not None else None

    @property
    def lift_raised(self) -> float | None:
        """Lift height as a fraction of its travel (1 = fully raised), or None.

        ``None`` until the lift is up, homed and answering (a status within
        the last 2 s). IK places the deck by it (see
        :meth:`almond_axol.kinematics.solver.KinematicsSolver.set_lift`).
        """
        lift = self._lift
        if lift is None or not lift.status_is_fresh(2.0):
            return None
        percent = lift.height_percent
        return None if percent is None else percent / 100.0

    @property
    def battery(self) -> BatteryStatus | None:
        """Battery estimate from the lift board's rail voltage, or None.

        Read through the lift board, so it needs the lift (``has_lift``) and
        firmware that answers ``GET_POWER``; see :mod:`almond_axol.robot.battery`.
        """
        return self._lift.battery if self._lift is not None else None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def enable(self) -> None:
        """Start the Rust wheel controller and the optional lift."""
        try:
            await self._enable()
        except BaseException:
            # enable() callers cannot invoke disable() through an async context
            # that never entered. Finish rollback even when enable was cancelled.
            cleanup = asyncio.create_task(self.disable(), name="jelly-startup-rollback")
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except BaseException:  # noqa: BLE001 - preserve original error
                    # A second cancellation (or other interruption) must not
                    # turn shield into fire-and-forget cleanup: the event loop
                    # may close as soon as the original error reaches caller.
                    continue
            if not cleanup.cancelled():
                cleanup_exc = cleanup.exception()
                if cleanup_exc is not None:
                    _logger.error(
                        "Jelly startup rollback failed",
                        exc_info=cleanup_exc,
                    )
            else:
                _logger.error("Jelly startup rollback was unexpectedly cancelled")
            raise

    async def _enable(self) -> None:
        """Start Jelly resources; :meth:`enable` owns rollback."""
        cfg = self._config
        self._ready.clear()
        self.hardware_ids = {}
        self.send_failed = False
        self.linked = False
        self.wheel_fault = False
        if cfg.channel is not None:
            # The motor-side timeout is the safety layer; refuse a config that
            # disables it or that the command stream cannot reliably feed. The
            # Rust core checks the same before touching the wheels.
            period_ms = 1000.0 / cfg.frequency
            if not math.isfinite(cfg.can_timeout_ms) or cfg.can_timeout_ms <= 0.0:
                raise ValueError(
                    "Jelly can_timeout_ms must be a positive number — the wheel "
                    "loss-of-comms alarm is the runaway safety layer and cannot "
                    "be disabled"
                )
            if cfg.can_timeout_ms < 2.0 * period_ms:
                raise ValueError(
                    f"Jelly can_timeout_ms ({cfg.can_timeout_ms:g} ms) must be at "
                    f"least twice the command period ({period_ms:g} ms at "
                    f"{cfg.frequency:g} Hz), or a single late cycle trips the wheels"
                )
        if not math.isfinite(cfg.command_timeout) or cfg.command_timeout <= 0.0:
            raise ValueError("Jelly command_timeout must be a positive number")
        if not math.isfinite(cfg.stop_slew) or cfg.stop_slew <= 0.0:
            raise ValueError("Jelly stop_slew must be a positive number")
        if cfg.link_timeout == JellyConfig.link_timeout < cfg.command_timeout:
            # Only command_timeout was set (before link_timeout existed it was
            # the only one): the wheels turn off when it passes, as then.
            cfg = self._config = replace(cfg, link_timeout=cfg.command_timeout)
        if (
            not math.isfinite(cfg.link_timeout)
            or cfg.link_timeout < cfg.command_timeout
        ):
            raise ValueError(
                f"Jelly link_timeout ({cfg.link_timeout:g} s) must be a number at "
                f"least command_timeout ({cfg.command_timeout:g} s)"
            )
        if cfg.lift:
            # Publish the lift before its first await so cancellation during a
            # partial start can still find and close its bus.
            lift = Lift(cfg.lift_channel, cfg.lift_speed)
            self._lift = lift
            try:
                await lift.start()
            except Exception as exc:  # noqa: BLE001 - lift is best-effort
                # Keep it published until close succeeds; if close itself
                # fails, the outer rollback gets another chance to finish.
                await lift.close()
                self._lift = None
                _logger.warning(
                    "Jelly lift: could not open the lift bus %s (%s) — "
                    "the lift is disabled for this session",
                    lift.channel,
                    exc,
                )
            else:
                read_firmware = (
                    getattr(lift, "read_firmware", None)
                    if self.read_hardware_ids
                    else None
                )
                firmware = await read_firmware() if read_firmware else {}
                if firmware:
                    self.hardware_ids["lift"] = dict(firmware)
                if cfg.channel is not None and lift.channel == cfg.channel:
                    _logger.info(
                        "Jelly lift: jelly_legs shares the wheel bus %s", lift.channel
                    )

        if cfg.channel is not None:
            from ..cli.can.setup import bring_up_interfaces, iface_up

            if not iface_up(cfg.channel):
                bring_up_interfaces([cfg.channel])
            # The wheel motors' IDs, before the wheel core takes the bus.
            if self.read_hardware_ids:
                from .hardware_ids import read_wheels

                self.hardware_ids["base"] = await read_wheels(
                    cfg.channel, [(w.name, w.motor_id) for w in WHEELS]
                )
            self._proc = subprocess.Popen(
                [
                    find_binary(),
                    "jelly",
                    "--socket",
                    self._socket_path,
                    "--iface",
                    cfg.channel,
                ]
            )
            deadline = asyncio.get_running_loop().time() + 5.0
            while True:
                try:
                    self._reader, self._writer = await asyncio.open_unix_connection(
                        self._socket_path
                    )
                    break
                except (ConnectionRefusedError, FileNotFoundError):
                    if self._proc.poll() is not None:
                        returncode = self._proc.returncode
                        raise RuntimeError(
                            f"axol-rt Jelly core exited with {returncode}. If the "
                            "robot software was updated, run `axol rt.install` so "
                            "the core matches it."
                        ) from None
                    if asyncio.get_running_loop().time() >= deadline:
                        raise RuntimeError("timed out connecting to axol-rt Jelly core")
                    await asyncio.sleep(0.05)
            self._reader_task = asyncio.create_task(
                self._rust_reader_loop(), name="jelly-rust-reader"
            )
            self._send_rust(_pack_config(cfg))
            await self._writer.drain()
            await asyncio.wait_for(self._ready.wait(), 10.0)
            if self.send_failed:
                raise RuntimeError("axol-rt Jelly core failed during startup")
            _logger.info(
                "Jelly Rust wheel core enabled on %s (loss-of-comms alarm %.0f ms: "
                "the wheels torque off on their own when the command stream stops)",
                cfg.channel,
                cfg.can_timeout_ms,
            )

        if cfg.yaw_hold_gain != 0.0:
            _logger.info(
                "Jelly heading hold: gain=%.2f max=%.2f imu=%s%s",
                cfg.yaw_hold_gain,
                cfg.yaw_hold_max,
                cfg.imu,
                " (yaw_log on)" if cfg.yaw_log else "",
            )

        self._task = asyncio.create_task(self._bridge_loop(), name="jelly-rust-bridge")

    async def disable(self) -> None:
        """Stop the command task, stop and disable the wheels, release the lift."""
        # Do this synchronously before any wheel/core await. Lift._run owns the
        # CAN writes and will observe the latch independently of wheel teardown.
        if self._lift is not None:
            self._lift.command(STOP)
        self.lift_dir = STOP

        if self._task is not None:
            task = self._task
            self._task = None
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001 - bridge may have lost IPC
                _logger.warning("Jelly bridge stopped with an error: %s", exc)

        if self._writer is not None:
            try:
                self._send_rust(b"Q")
                await asyncio.wait_for(self._writer.drain(), 1.0)
            except (ConnectionError, RuntimeError, TimeoutError):
                pass
            self._writer.close()
            try:
                await asyncio.wait_for(self._writer.wait_closed(), 1.0)
            except (ConnectionError, TimeoutError):
                pass
            self._writer = None
        if self._reader_task is not None:
            try:
                await asyncio.wait_for(self._reader_task, 2.0)
            except TimeoutError:
                self._reader_task.cancel()
                try:
                    await self._reader_task
                except asyncio.CancelledError:
                    pass
            except Exception as exc:  # noqa: BLE001 - keep teardown going
                _logger.warning("Jelly reader stopped with an error: %s", exc)
            self._reader_task = None
        self._reader = None
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    await asyncio.to_thread(self._proc.wait, 3.0)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        await asyncio.to_thread(self._proc.wait, 2.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        await asyncio.to_thread(self._proc.wait)
            self._proc = None
        try:
            os.unlink(self._socket_path)
        except OSError:
            pass

        if self._lift is not None:
            await self._lift.close()
            self._lift = None
        _logger.info("Jelly disabled")

    # ------------------------------------------------------------------
    # Command interface (any thread)
    # ------------------------------------------------------------------

    def set_command(self, vx: float, vy: float, wz: float, lift: int = STOP) -> None:
        """Latch a normalized body-velocity + lift command.

        Args:
            vx:   Forward velocity, [-1, 1].
            vy:   Leftward velocity, [-1, 1].
            wz:   Counter-clockwise rotation, [-1, 1].
            lift: +1 raise, 0 stop, -1 lower.

        Safe to call from any thread at any rate — but it must be called
        *continuously* while the source is alive, including while it is
        commanding zero. The command task consumes the latest value; if no
        fresh command arrives within ``JellyConfig.command_timeout`` the
        source is treated as dead: driving wheels are stopped once and then
        left to their CAN timeout, parked wheels keep their hold (see
        :class:`Jelly`). Re-sending an old command from a source that has
        actually lost its input is a bug: that is what keeps the wheels'
        loss-of-comms alarm from tripping.
        """

        def clamp(v: float, *, name: str) -> float:
            if isinstance(v, bool):
                raise ValueError(f"Jelly {name} command must be a finite number")
            try:
                value = float(v)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Jelly {name} command must be a finite number"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(f"Jelly {name} command must be a finite number")
            return max(-1.0, min(1.0, value))

        try:
            vx, vy, wz = (
                clamp(vx, name="vx"),
                clamp(vy, name="vy"),
                clamp(wz, name="wz"),
            )
            if (
                isinstance(lift, bool)
                or not isinstance(lift, int)
                or lift
                not in {
                    DOWN,
                    STOP,
                    UP,
                }
            ):
                raise ValueError("Jelly lift command must be -1, 0, or 1")
        except ValueError:
            # Invalid input must fail toward a stop. In particular,
            # ``min(1, NaN)`` evaluates to 1 in Python, so a naive clamp can
            # turn a malformed network/SDK value into full Jelly speed.
            self._target = (0.0, 0.0, 0.0, STOP)
            self._target_time = time.monotonic()
            self._note_command()
            raise

        self._target = (vx, vy, wz, int(lift))
        self._target_time = time.monotonic()
        self._note_command()

    def _note_command(self) -> None:
        self._command_count += 1
        self._command = (self._command_count, self._target_time, *self._target)

    @property
    def latest_command(self) -> tuple[int, float, float, float, float, int] | None:
        """The newest drive and lift command, or ``None`` before the first.

        ``(command_id, issued_at, vx, vy, wz, lift)``: ``command_id`` counts
        :meth:`set_command` calls this session, ``issued_at`` is when it was
        called (:func:`time.monotonic`), the speeds are fractions of full
        speed and ``lift`` is ``UP``, ``STOP`` or ``DOWN``.
        """
        return self._command

    def apply_vr_frame(  # noqa: ANN001
        self,
        frame,
        resetting: bool = False,
        box_mode: bool = False,
        *,
        snap_deg: float = 0.0,
    ) -> None:
        """Map a headset :class:`~almond_axol.vr.models.VRFrame` to a command.

        Latches what :meth:`vr_command` maps the frame to. ``snap_deg`` snaps
        the translation onto an axis here (:func:`snap_to_axes`), for a Jelly
        opened with the core's own snap off.
        """
        command = self.vr_command(frame, resetting=resetting, box_mode=box_mode)
        if command is None:
            return
        vx, vy, wz, lift = command
        vx, vy = snap_to_axes(vx, vy, snap_deg)
        self.set_command(vx, vy, wz, lift)

    def vr_command(  # noqa: ANN001
        self, frame, *, resetting: bool = False, box_mode: bool = False
    ) -> tuple[float, float, float, int] | None:
        """The ``(vx, vy, wz, lift)`` a headset frame asks for, or None.

        The single source of truth for the VR control mapping, shared by
        plain teleop (``VRTeleop``) and data collection (``AxolVRTeleop``) so
        the two flows cannot drift apart. Stick deflection is the deadman:
        Jelly moves only while a stick is pushed past its deadzone,
        independent of the arm engage toggle.

        - Left stick: translate.
        - Right stick, outside box mode: left/right turns, forward/back runs
          the lift (forward raises, past :data:`LIFT_STICK_THRESHOLD`).
          Each push does one or the other (:class:`RightStickLock`), so a
          push for the lift never turns the base. The stick clicks don't
          touch the lift.
        - Right stick, in box mode: left/right turns; forward/back is the
          grip width (the IK worker reads it), so the lift runs on held
          stick clicks instead (right raises, left lowers), already split
          from grasp taps by
          :meth:`~almond_axol.teleop.core.VRTeleopCore.box_stick_frame`.

        Args:
            frame:     The incoming VR frame (only its stick fields are read).
            resetting: True while the arms replay a reset trajectory (or the
                       frame itself carries a reset) — forces a stop so the
                       base doesn't creep during the return to rest.
            box_mode:  True while the teleop session is in box mode.

        Returns None for a frame already mapped. Call it from the VR thread
        only (the right-stick lock is not locked). Only a *new* frame counts
        as a live source: call this from the server's on-frame callback, once
        per received frame. The same frame object handed over again (a poller
        re-reading the latest frame after the headset went quiet) is ignored
        rather than refreshing the deadline — that would be a stale command
        dressed up as a fresh one. Staleness is the latching side's job: a
        dead frame stream times out to a full stop.
        """
        if frame is self._last_vr_frame:
            return None
        self._last_vr_frame = frame
        dz = self._config.deadzone
        rx = float(getattr(frame, "r_stick_x", 0.0))
        ry = float(getattr(frame, "r_stick_y", 0.0))
        if resetting or frame.reset:
            self._right_stick.block(rx, ry, dz)
            return (0.0, 0.0, 0.0, STOP)
        if box_mode:
            # A push begun on the width stick must not carry over into the
            # lift when box mode ends: wait for the stick to centre first.
            self._right_stick.block(rx, ry, dz)
            if frame.r_stick_click and not frame.l_stick_click:
                lift = UP
            elif frame.l_stick_click and not frame.r_stick_click:
                lift = DOWN
            else:
                lift = STOP
        else:
            axis = self._right_stick.update(rx, ry, dz)
            lift = STOP
            if axis == "lift":
                # Pushed forward reads negative (gamepad convention).
                if ry <= -LIFT_STICK_THRESHOLD:
                    lift = UP
                elif ry >= LIFT_STICK_THRESHOLD:
                    lift = DOWN
            if axis != "turn":
                rx = 0.0
        vx, vy, wz = stick_command(
            frame.l_stick_x,
            frame.l_stick_y,
            rx,
            dz,
            self._config.stick_expo,
        )
        return (vx, vy, wz, lift)

    def feed_yaw_rate(self, rate: float) -> None:
        """Latch an external yaw-rate sample (rad/s, CCW positive from above).

        Fed by a gyro source (the board BMI088, see
        ``almond_axol.robot.gyro``) from any thread at any rate; the command
        task's heading hold consumes the latest sample. Samples older than
        the staleness window are ignored, so a dead sensor simply disables
        the hold rather than freezing a stale correction.
        """
        try:
            value = float(rate)
        except (OverflowError, TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            # A malformed/dead IMU must disable heading hold, never inject a
            # NaN into wheel mixing. Keep the motion target itself unchanged.
            self._yaw_rate = None
            return
        self._yaw_rate = (value, time.monotonic())
        self._yaw_samples += 1

    # ------------------------------------------------------------------
    # Rust bridge (IPC only; control timing and CAN stay in Rust)
    # ------------------------------------------------------------------

    def _send_rust(self, payload: bytes) -> None:
        if self._writer is None or self._writer.is_closing():
            raise RuntimeError("Jelly Rust core is not connected")
        self._writer.write(struct.pack("<I", len(payload)) + payload)

    async def _rust_reader_loop(self) -> None:
        assert self._reader is not None
        yaw_log = _YawLog() if self._config.yaw_log else None
        try:
            while True:
                (size,) = struct.unpack("<I", await self._reader.readexactly(4))
                payload = await self._reader.readexactly(size)
                if payload == b"R":
                    self._ready.set()
                    continue
                if payload[:1] == b"E":
                    self.send_failed = True
                    _logger.error(
                        "Jelly Rust core: %s",
                        payload[1:].decode(errors="replace"),
                    )
                    self._ready.set()
                    continue
                if payload[:1] != b"U" or len(payload) not in (
                    _STATUS_SIZE,
                    _STATUS_SIZE_WITH_WHEELS,
                ):
                    _logger.warning("Jelly Rust core sent an invalid status packet")
                    continue
                *values, flags = struct.unpack("<10dB", payload[1:_STATUS_SIZE])
                if len(payload) == _STATUS_SIZE_WITH_WHEELS:
                    wheels = struct.unpack("<9d", payload[_STATUS_SIZE:])
                    self.wheel_sample = WheelSample(
                        positions=wheels[0:4], velocities=wheels[4:8], at=wheels[8]
                    )
                self.body_cmd = tuple(values[:3])
                self.wheel_speeds = list(values[3:7])
                self.yaw_correction = values[7]
                self.parked = bool(flags & 1)
                self.park_failed = bool(flags & 2)
                self.send_failed = bool(flags & 4)
                self.linked = bool(flags & 8)
                self.wheel_fault = bool(flags & 16)
                if self._lift is not None:
                    # Turning wheels sag the rail the battery estimate reads.
                    self._lift.external_load = any(
                        abs(speed) > _WHEEL_LOAD_RAD_S for speed in self.wheel_speeds
                    )
                if yaw_log is not None:
                    sample = self._yaw_rate
                    rate = sample[0] if sample is not None else None
                    age = time.monotonic() - sample[1] if sample is not None else None
                    translating = math.hypot(*self.body_cmd[:2]) > 0.1
                    held = (
                        translating
                        and abs(self.body_cmd[2]) <= 0.05
                        and age is not None
                        and age <= 0.3
                    )
                    yaw_log.update(
                        now=time.monotonic(),
                        translating=translating,
                        held=held,
                        rate=rate,
                        bias=values[9],
                        err=values[8],
                        corr=values[7],
                        saturated=abs(values[7]) >= self._config.yaw_hold_max,
                        age=age,
                        samples=self._yaw_samples,
                    )
        except (asyncio.IncompleteReadError, ConnectionResetError):
            if not self._ready.is_set():
                self.send_failed = True
            self._ready.set()
        except asyncio.CancelledError:
            raise

    async def _bridge_loop(self) -> None:
        """Forward the latched target to the Rust core and drive the lift.

        The live-source requirement applies to *motion*. While the latched
        command is fresh the lift streams it (JOG while held, STOP while
        idle). When the command goes stale the lift is suspended — one STOP,
        then nothing on CAN — so the jelly_legs jog deadman, not a host
        keepalive, decides what the legs do; the Rust core meanwhile ramps the
        wheels to a stop and parks them from the target's own age. When a
        fresh command arrives the lift stream resumes.
        """
        interval = 1.0 / self._config.frequency
        warned_silent = False
        started = time.monotonic()
        linked = False  # the source was fresh on the previous cycle
        try:
            while True:
                now = time.monotonic()
                vx, vy, wz, lift_dir = self._target
                age = max(0.0, now - self._target_time)
                fresh = age <= self._config.command_timeout
                if not fresh:
                    lift_dir = STOP
                    if linked:
                        # The source died (teleop thread gone, headset stream
                        # dropped, wedged poller): release the lift once and go
                        # quiet rather than re-sending a stale STOP forever.
                        linked = False
                        _logger.info(
                            "Jelly: command source silent for %.0f ms — "
                            "stopping the lift and going quiet on its bus",
                            self._config.command_timeout * 1e3,
                        )
                        if self._lift is not None:
                            self._lift.suspend()
                elif not linked:
                    linked = True
                    _logger.info("Jelly: command source live — resuming control")
                if fresh and self._lift is not None:
                    self._lift.command(lift_dir)
                self.lift_dir = lift_dir if self._lift is not None else STOP

                if self._writer is not None:
                    self._send_rust(b"T" + struct.pack("<4d", vx, vy, wz, age))
                    if self._yaw_rate is not None:
                        rate, ts = self._yaw_rate
                        self._send_rust(
                            b"Y" + struct.pack("<2d", rate, max(0.0, now - ts))
                        )
                    # A wedged wheel socket must not wedge the independent lift
                    # deadman past the target's own expiry. A normal drain is
                    # much faster than one command interval; the 1 ms floor
                    # only keeps wait_for's timeout strictly positive when the
                    # target is already stale.
                    drain_timeout = max(
                        1e-3,
                        min(
                            interval,
                            self._config.command_timeout - age,
                        ),
                    )
                    await asyncio.wait_for(self._writer.drain(), drain_timeout)
                if (
                    not warned_silent
                    and self._config.imu
                    and self._config.yaw_hold_gain != 0.0
                    and any(abs(v) >= 1e-3 for v in (vx, vy, wz))
                    and self._yaw_rate is None
                    and now - started > _YAW_SILENT_WARN_S
                ):
                    warned_silent = True
                    _logger.warning(
                        "Jelly heading hold has no yaw samples after %.0fs",
                        _YAW_SILENT_WARN_S,
                    )
                await asyncio.sleep(interval)
        finally:
            # Lift._run otherwise keeps retransmitting its last jog forever,
            # preventing the firmware deadman from expiring when wheel IPC dies.
            if self._lift is not None:
                self._lift.command(STOP)
            self.lift_dir = STOP
