"""
axol tune.friction

Identify the four friction-model parameters (Fc, k, Fv, Fo) for an Axol joint
in a single bidirectional sweep.

Sweeps the full joint range at multiple velocities, both forward and backward.
Bidirectional averaging at the same position separates gravity from friction:

    avg(τ_fwd, τ_bwd) at same q     →  gravity(q) + Fo
    half(τ_fwd - τ_bwd) at same q   →  Fc·tanh(0.1·k·v) + Fv·v

The half-difference (the part that flips sign with velocity) is fit to the
friction model and yields ``Fc``, ``k``, and ``Fv``. The average is then
compared against the URDF gravity model (see
:class:`almond_axol.robot.gravity.GravityCompensator`) — the constant residual
becomes ``Fo`` and the shape residual is reported as a sanity check on the
``mass`` / ``com`` values in :class:`JointConfig`.

At runtime:
    tff(q, v) = gravity_model(q) + Fc·tanh(0.1·k·v) + Fv·v + Fo

Pass ``--save`` to persist the fitted parameters to this robot's calibration
file (``~/.almond/calibration.json``); ``AxolConfig`` loads that file on
construction, so the values take effect for every operation on this machine
without touching ``config.py``. Friction is motor-specific — run this per
joint, per arm, on every robot you build.

Slow profile (``--profile slow``): the calibration for slow, smooth motion.
The default sweep speeds (7-72°/s) miss where the slow shake lives, and the
Coulomb-plus-viscous fit cannot hold the Stribeck drop or its load
dependence. ``--profile slow`` sweeps 1, 2, 3, 5, 8, 15 and 30°/s, the slow
speeds (under 8°/s) in two windows — one where the joint carries the least
gravity, one where it carries the most — and fits the realtime core's own
friction law to all of it (:mod:`almond_axol.tuning.friction_model`):
sliding friction ``fc + fl·|g|`` with the runtime's k cap, viscous ``fv``,
and the low-speed excess ``dfs + ls·|g|`` over speed ``vs``. ``--save``
stores the friction fit and the Stribeck fields (at ``--stribeck-gain``).
``--fit-csv`` re-fits saved ``--raw-csv`` files without moving anything.

Examples:
    axol tune.friction --l --joint shoulder_1 --kp 30 --kd 0.8
    axol tune.friction --r --joint elbow --kp 20 --kd 0.6 --save
    axol tune.friction --l --joint wrist_1 --velocities 12 35 60
    axol tune.friction --r --joint shoulder_1 --profile slow --raw-csv s1.csv --save
    axol tune.friction --r --joint shoulder_1 --fit-csv s1.csv
"""

import argparse
import asyncio
import csv
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.optimize import curve_fit

from ...constants import ARM_JOINTS
from ...motor import CanBus, ControlMode, Joint, Motor, MotorError
from ...robot.axol import arm_limits
from ...robot.calibration import CALIBRATION_PATH, update_joint_calibration
from ...robot.gravity import GravityCompensator
from ...robot.motor_models import (
    X8_150,
    note_motor_models,
    recorded_model,
    shoulder_variant,
)
from ...tuning import (
    JointFrameMotor,
    joint_frame_motors,
    ramp_stages,
    sweep_safety,
)
from ...utils.paths import almond_home
from ...utils.state_files import (
    privileged_service_active,
    require_path_beneath,
    secure_open_new_text,
)
from ..motor import add_side_and_channel_arguments, resolve_channel

if TYPE_CHECKING:
    from ...tuning.friction_model import FrictionFit, Sample

_TAU = 2 * math.pi
_RAMP_SPEED = 0.25  # rad/s
_SWEEP_MARGIN = 0.05  # rad — don't sweep all the way to hard limits
_SWEEP_DECEL = 3.0  # rad/s² — braking rate for the target at the end of a pass
_WARMUP_FRACTION = 0.15  # skip first 15% of each pass for motor settling
_RATE_HZ = 100.0
_N_BINS = 40  # position bins for matching fwd/bwd samples

# Default velocity sweep in deg/s (0.02, 0.05, 0.1, 0.15, 0.2 rev/s exactly).
# The CLI speaks deg/s; the sweep internals run rad/s.
DEFAULT_VELOCITIES_DEG = [v * 360.0 for v in [0.02, 0.05, 0.1, 0.15, 0.2]]
#: ``--profile slow``: down into the speeds slow motion runs at.
SLOW_VELOCITIES_DEG = [1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 30.0]
#: Below this speed (deg/s) a slow-profile pass sweeps two windows, not the
#: whole range: a full range at 1°/s is minutes per direction.
_WINDOW_BELOW_DEG = 8.0
#: A window lasts about this long per direction (s), and spans at least
#: ``_WINDOW_MIN_DEG`` (enough 0.5° bins to average a gear-mesh ripple out).
_WINDOW_S = 15.0
_WINDOW_MIN_DEG = 8.0
#: Default share of the fitted low-speed excess the runtime cancels
#: (``stribeck_gain``), per joint. On for shoulder_1, shoulder_2 and the
#: elbow (right shoulder_1's creep ripple was lowest at 0.8, 2026-09-24;
#: shoulder_2's at kp 500 with its host damper, 2026-10-06 — at its old kp
#: 250 the term raised its slow_osc ripple 30%, 2026-09-29). Off elsewhere:
#: on shoulder_3 it raised the wrist IMU's creep sway 39% (2026-10-06), and
#: on wrist_1 its small joint gain came with more wrist IMU sway.
DEFAULT_STRIBECK_GAIN = {
    Joint.SHOULDER_1: 0.8,
    Joint.SHOULDER_2: 0.8,
    Joint.ELBOW: 0.8,
}

#: Fixed impedance gains the calibration tools hold, move and sweep every
#: joint with — the long-standing set the factory swept with before the
#: slow-motion tuning, never the production config. The slow-motion shoulder
#: gains (kp 450-500, on a joint calibrated with this tool's slow profile) are
#: tuned to run with the realtime core's host damping and feedforward, which
#: the calibration path does not have.
CAL_GAINS: dict[Joint, tuple[float, float]] = {
    Joint.SHOULDER_1: (250.0, 3.5),
    Joint.SHOULDER_2: (250.0, 3.5),
    Joint.SHOULDER_3: (180.0, 5.0),
    Joint.ELBOW: (130.0, 5.0),
    Joint.WRIST_1: (180.0, 1.7),
    Joint.WRIST_2: (130.0, 2.25),
    Joint.WRIST_3: (130.0, 2.0),
}
#: Rate the impedance moves are streamed at, and the motors' mode-switch
#: settle (a MyActuator 0x76 reset ignores commands for ~2 s).
_MOVE_HZ = 100.0
_RESET_SETTLE_S = 2.5
#: Arrival tolerance (rad) and how long a move may take to settle into it.
_ARRIVE_TOL = 0.05
_ARRIVE_TIMEOUT_S = 3.0


#: A pass shorter than this (rad) is not run: the target stays where it was.
_MIN_TRAVEL = 0.02
#: A commanded start further than this (rad) from the measured position is
#: not this joint's last target (far more than any load sags a joint): the
#: ramp starts at the measured position instead.
_START_SLACK = 0.5


def _swept_to(start: float, end: float) -> float:
    """Where a pass from ``start`` to ``end`` leaves the target (rad)."""
    return end if abs(end - start) >= _MIN_TRAVEL else start


async def _ramp_to(
    motor: JointFrameMotor,
    kp: float,
    kd: float,
    target: float,
    duration: float = 2.0,
    start: float | None = None,
) -> None:
    """Ramp the joint's target linearly to ``target`` over ``duration``.

    ``start`` is where the last command left the target; pass it whenever it
    is known. These moves carry no gravity feedforward, so a loaded joint
    sits ``g/kp`` short of its target (about 5° at 21 Nm on kp 250).
    Starting at the *measured* position instead drops that spring torque in
    one cycle: the arm fell about 5° and bounced at every turnaround of a
    loaded sweep window. ``None`` starts at the measured position, for a
    joint still on its gravity-fed hold.
    """
    start_pos = await motor.get_position()
    if start is not None and abs(start - start_pos) <= _START_SLACK:
        start_pos = start
    count = max(2, math.ceil(duration * _RATE_HZ) + 1)
    samples = [
        (start_pos + i / (count - 1) * (target - start_pos), target, 0.0)
        for i in range(count)
    ]
    await motor.run_experiment(
        kp=kp,
        kd=kd,
        rate_hz=_RATE_HZ,
        samples=samples,
        differentiate=False,
        feedforward=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.8),
    )
    motor.hold = target


# Homing order: distal to proximal. This ordering is what makes commanding
# the all-zero rest pose safe from *any* starting pose — straightening the
# wrists and then the elbow first means each shoulder later swings an
# already-straight arm, whose path down to vertical stays outboard of the
# base. Zeroing everything at once can sweep a bent forearm through the
# chassis (which is why shoulder_2/wrist_2 were historically left unhomed —
# leaving every run to start from a partially unknown pose instead).
_HOME_ORDER: tuple[Joint, ...] = (
    Joint.WRIST_3,
    Joint.WRIST_2,
    Joint.WRIST_1,
    Joint.ELBOW,
    Joint.SHOULDER_3,
    Joint.SHOULDER_2,
    Joint.SHOULDER_1,
)


_GRAVITY: list[GravityCompensator] = []


def _gravity_torques(
    motors: dict[Joint, JointFrameMotor], q: dict[Joint, float]
) -> dict[Joint, float]:
    """The arm's gravity torque (Nm) at joint-frame pose ``q``, per joint.

    Zero for an arm whose side is unknown (test doubles).
    """
    sides = {getattr(m, "_is_left", None) for m in motors.values()}
    if len(sides) != 1 or None in sides:
        return {j: 0.0 for j in q}
    if not _GRAVITY:
        _GRAVITY.append(GravityCompensator())
    arm_q = np.array([q.get(j, 0.0) for j in ARM_JOINTS])
    g = _GRAVITY[0].gravity_arm(arm_q, is_left=sides.pop())
    return {j: float(g[i]) for i, j in enumerate(ARM_JOINTS) if j in q}


async def _send_holds(
    motors: dict[Joint, JointFrameMotor],
    q: dict[Joint, float],
    v: dict[Joint, float] | None = None,
) -> None:
    """One impedance command per joint: hold ``q`` (joint frame) at the
    calibration gains with the arm's gravity at that pose fed forward."""
    tau = _gravity_torques(motors, q)
    await asyncio.gather(
        *[
            motors[j].set_impedance(
                q[j],
                (v or {}).get(j, 0.0),
                *CAL_GAINS.get(j, (100.0, 2.0)),
                tau.get(j, 0.0),
            )
            for j in q
        ]
    )


async def _hold_all(motors: dict[Joint, JointFrameMotor]) -> None:
    """Hold every joint where it is now."""
    joints = list(motors)
    positions = await asyncio.gather(*[motors[j].get_position() for j in joints])
    q = dict(zip(joints, positions))
    for j, pos in q.items():
        motors[j].hold = pos
    await _send_holds(motors, q)


async def _enter_impedance_hold(motors: dict[Joint, JointFrameMotor]) -> None:
    """Put every joint on the impedance frame and hold it before anything moves.

    The calibration tools never use the motors' own position loops (0xA4 /
    Damiao position-velocity): every hold and move is an impedance command
    at :data:`CAL_GAINS` with gravity fed forward. And no joint is left
    free: they once homed one joint at a time on 0xA4 with every other
    joint reset and unheld until its turn — a free
    shoulder swung while the joints below it moved (2026-10-07). The mode
    switch's reset drops torque for ~2 s with nothing moving; then every
    joint is held at once.
    """
    await asyncio.gather(
        *[m.set_control_mode(ControlMode.IMPEDANCE) for m in motors.values()]
    )
    await asyncio.sleep(_RESET_SETTLE_S)
    await _hold_all(motors)


async def _ramp_verified(
    motors: dict[Joint, JointFrameMotor], targets: dict[Joint, float]
) -> None:
    """Move joints to joint-frame targets on impedance and verify arrival.

    Every other joint keeps holding its pose (its last hold, or where it is),
    with the arm's gravity recomputed along the way. The moving joints follow
    a raised-cosine profile together, peaking at ``_RAMP_SPEED``; arrival is
    verified, not assumed, and a joint still off target raises instead of
    letting anything run from an unsafe pose.

    Read before commanding: the read re-derives each fixed-stop joint's ±360°
    boot wrap (see JointFrameMotor) — the MyActuator reset can leave a
    reading a full turn off, and a command against it drives the motor a full
    turn (right elbow into its hard stop at 40 Nm, 2026-09-22). Then refuse
    anything still implausible.
    """
    joints = list(targets)
    if not joints:
        return
    every = list(motors)
    pre = dict(
        zip(every, await asyncio.gather(*[motors[j].get_position() for j in every]))
    )
    bad = []
    for j in joints:
        is_left = getattr(motors[j], "_is_left", None)
        if is_left is None:
            continue
        lo, hi = arm_limits(j, is_left)
        pos = pre[j]
        if not (lo - _RAMP_SANITY_SLACK <= pos <= hi + _RAMP_SANITY_SLACK):
            bad.append(
                f"{j.value} reads {math.degrees(pos):+.1f}° (limits "
                f"[{math.degrees(lo):+.0f}, {math.degrees(hi):+.0f}]°)"
            )
    if bad:
        raise RuntimeError(
            "refusing to ramp — implausible joint reading(s): "
            + ", ".join(bad)
            + " — a multi-turn wrap or an unset zero; power-cycle or reset "
            "the motor and re-run `axol motor.set-zero-pos --guided` if it persists"
        )
    held = {
        j: (getattr(motors[j], "hold", None) if j not in targets else None)
        for j in every
    }
    base = {j: (held[j] if held[j] is not None else pre[j]) for j in every}
    dist = max(abs(targets[j] - pre[j]) for j in joints)
    if dist > 1e-3:
        # Raised cosine: the peak speed is pi/2 x the mean, held to _RAMP_SPEED.
        duration = max(dist * math.pi / (2.0 * _RAMP_SPEED), 0.5)
        n = max(2, math.ceil(duration * _MOVE_HZ))
        t0 = time.monotonic()
        for i in range(1, n + 1):
            s_frac = 0.5 - 0.5 * math.cos(math.pi * i / n)
            ds = 0.5 * math.pi / duration * math.sin(math.pi * i / n)
            q = dict(base)
            v = {}
            for j in joints:
                span = targets[j] - pre[j]
                q[j] = pre[j] + s_frac * span
                v[j] = ds * span
            await _send_holds(motors, q, v)
            # After a stall (the event loop busy elsewhere), carry on at the
            # profile's pace rather than sending the missed steps back to back,
            # which would rush the joint through them.
            late = time.monotonic() - (t0 + i / _MOVE_HZ)
            if late > 1.0 / _MOVE_HZ:
                t0 += late
            await asyncio.sleep(max(0.0, t0 + i / _MOVE_HZ - time.monotonic()))
    for j in joints:
        motors[j].hold = targets[j]
    final = {j: (targets[j] if j in targets else base[j]) for j in every}
    await _send_holds(motors, final)
    positions: list[float] = []
    deadline = time.monotonic() + _ARRIVE_TIMEOUT_S
    while True:
        await asyncio.sleep(0.1)
        positions = await asyncio.gather(*[motors[j].get_position() for j in joints])
        if all(
            abs(pos - targets[j]) < _ARRIVE_TOL for j, pos in zip(joints, positions)
        ):
            return
        if time.monotonic() > deadline:
            break
    stragglers = ", ".join(
        f"{j.value} at {math.degrees(pos):+.1f}° "
        f"(target {math.degrees(targets[j]):+.1f}°)"
        for j, pos in zip(joints, positions)
        if abs(pos - targets[j]) >= _ARRIVE_TOL
    )
    raise RuntimeError(
        f"joints never reached their target: {stragglers} "
        f"— aborting before anything runs from an unsafe pose"
    )


#: A joint this far (rad) from its rest pose still carries gravity load; the
#: tuners refuse to reset/disable it and leave it holding instead.
_REST_TOL = math.radians(5.0)
#: A joint reading this far outside its arm limits is not a position, it is
#: a wrapped multi-turn count or an unset zero — never ramp from it.
_RAMP_SANITY_SLACK = math.radians(15.0)


async def _safe_torque_off(
    motors: dict[Joint, JointFrameMotor], raw: dict[Joint, Motor] | None = None
) -> bool:
    """Reset every joint to IMPEDANCE and disable — but only when every arm
    joint is within ``_REST_TOL`` of rest.

    The MyActuator mode switch is a firmware reset (torque drops for ~2 s)
    and disable is torque-off; a joint that did not make it home would fall.
    That happened on the elbow after a 0xA4 probe whose return climb stalled
    on the stock firmware position loop. When a joint is off rest this leaves
    every motor holding its last command, says which joint and where, and
    returns ``False`` so the caller can tell the operator what to do.
    """
    off_rest: list[str] = []
    for j, m in motors.items():
        try:
            pos = await m.get_position()
        except MotorError:
            off_rest.append(f"{j.value} (no position reply)")
            continue
        if abs(pos) > _REST_TOL:
            off_rest.append(f"{j.value} at {math.degrees(pos):+.1f}°")
    if off_rest:
        print(
            "  ! NOT disabling: "
            + ", ".join(off_rest)
            + " — still under gravity load. Motors are left holding their last "
            "command. Home the arm (gravity-comp, or hand-guide it to rest) before "
            "powering down."
        )
        return False
    await asyncio.gather(
        *[m.set_control_mode(ControlMode.IMPEDANCE) for m in motors.values()]
    )
    await asyncio.gather(
        *[
            m.disable()
            for m in (raw or {j: m.motor for j, m in motors.items()}).values()
        ]
    )
    return True


#: How far inside its range a joint is parked when its rest pose (0) sits on
#: a hard stop. Held on a firmware position loop *at* the stop, the loop
#: leans on the stop, the motor's stall protection cuts its output and the
#: joint hangs limp: the right elbow (limits −150..0) sagged 2–6° and swung
#: with whatever else was moving during every wrist run (2026-09-22). Two
#: degrees inside is still within ``_REST_TOL`` of rest for the torque-off.
_STOP_STANDOFF = math.radians(2.0)


def rest_target(joint: Joint, is_left: bool | None) -> float:
    """The hold target for a homed joint: 0, or 2° inside a limit that is 0."""
    if is_left is None:
        return 0.0
    lo, hi = arm_limits(joint, is_left)
    if abs(hi) < _STOP_STANDOFF:
        return hi - _STOP_STANDOFF
    if abs(lo) < _STOP_STANDOFF:
        return lo + _STOP_STANDOFF
    return 0.0


async def _home_all(
    motors: dict[Joint, JointFrameMotor], exclude: Joint | None = None
) -> None:
    """Ramp every joint to rest, one at a time in ``_HOME_ORDER``.

    Rest is 0, except a joint whose 0 is a hard stop, which parks 2° inside
    (see :func:`rest_target`). Joints already at rest verify in one poll, so
    a mostly-homed arm costs a fraction of a second per joint.

    Every joint's hold is first re-anchored where it is: homing usually
    follows an experiment (a sweep, or one cut short by Ctrl-C) that left
    the joint somewhere other than its last hold, and holding the old
    target stepped it back at full stiffness — left shoulder_1 jumped 5.7°
    to its pre-sweep start, overshot to -10.9° and rang (2026-10-07).
    """
    joints = list(motors)
    now = await asyncio.gather(*[motors[j].get_position() for j in joints])
    for j, pos in zip(joints, now):
        motors[j].hold = pos
    for j in _HOME_ORDER:
        if j == exclude or j not in motors:
            continue
        await _ramp_verified(
            motors, {j: rest_target(j, getattr(motors[j], "_is_left", None))}
        )


async def _run_sweep_raw(
    motor: JointFrameMotor,
    kp: float,
    kd: float,
    start_pos: float,
    velocity_rad_s: float,
    end_pos: float,
) -> list[tuple[float, float]]:
    """Sweep from start_pos to end_pos at constant velocity, then brake.

    The commanded target cruises at constant velocity and decelerates
    smoothly (at ``_SWEEP_DECEL``) to rest exactly at ``end_pos``. Halting
    the target abruptly instead lets the arm's momentum carry it past the
    sweep limit at the higher velocities — into the robot base on capped
    joints like shoulder_2 — because only the soft tuning-hold gains are
    there to catch it.

    Returns list of ``(q_actual, tau_measured)`` collected during the
    constant-velocity cruise only (the braking phase is not at the sweep
    velocity, so its samples would pollute the friction fit; the first
    ``_WARMUP_FRACTION`` of the cruise is likewise discarded for motor
    settling). ``tau_measured`` is read from the motor's feedback frame
    (motor-side torque estimate), **not** computed from host-side
    ``kp·pos_err + kd·vel_err`` — host-side numerical differentiation of
    position is too noisy at the velocities we sweep, and the motor's own
    estimate is already what we want.
    """
    travel = abs(end_pos - start_pos)
    if travel < _MIN_TRAVEL:
        return []
    v = abs(velocity_rad_s)
    sign = 1.0 if velocity_rad_s > 0 else -1.0
    # Cap the braking distance to half the pass so short passes still cruise.
    d_decel = min(0.5 * v * v / _SWEEP_DECEL, 0.5 * travel)
    t_decel = 2.0 * d_decel / v
    decel = v / t_decel if t_decel > 0 else 0.0
    d_cruise = travel - d_decel
    t_cruise = d_cruise / v
    warmup_time = t_cruise * _WARMUP_FRACTION
    count = max(1, math.ceil((t_cruise + t_decel) * _RATE_HZ))
    program = []
    cruise_mask = []
    for i in range(count):
        t = i / _RATE_HZ
        if t <= t_cruise:
            target = start_pos + sign * v * t
            v_des = sign * v
        else:
            tau = t - t_cruise
            v_brake = max(v - decel * tau, 0.0)
            target = start_pos + sign * (d_cruise + v * tau - 0.5 * decel * tau * tau)
            v_des = sign * v_brake
        program.append((target, target, 0.0, v_des))
        cruise_mask.append(warmup_time <= t <= t_cruise)
    rows = await motor.run_experiment(
        kp=kp,
        kd=kd,
        rate_hz=_RATE_HZ,
        samples=program,
        differentiate=False,
        feedforward=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.8),
    )
    return [
        (row["actual"], row["torque"])
        for row, keep in zip(rows, cruise_mask)
        if keep and math.isfinite(row["actual"]) and math.isfinite(row["torque"])
    ]


def _bin_by_position(
    samples: list[tuple[float, float]],
    sweep_lo: float,
    sweep_hi: float,
    n_bins: int = _N_BINS,
) -> dict[float, float]:
    """Return {bin_center: mean_tau} from (q, tau) samples."""
    span = sweep_hi - sweep_lo
    if span <= 0:
        return {}
    bin_width = span / n_bins
    buckets: dict[int, list[float]] = {}
    for q, tau in samples:
        idx = int((q - sweep_lo) / bin_width)
        idx = max(0, min(n_bins - 1, idx))
        buckets.setdefault(idx, []).append(tau)
    return {
        sweep_lo + (idx + 0.5) * bin_width: float(np.mean(taus))
        for idx, taus in buckets.items()
        if len(taus) >= 2
    }


def _compare_to_gravity_model(
    avg_samples: list[tuple[float, float]],
    joint: Joint,
    is_left: bool,
    other_targets: dict[Joint, float],
) -> float | None:
    """Compare ``tau_avg`` to the URDF gravity model and return ``Fo``.

    For each ``(q, tau_avg)`` sample, predicts gravity at the pose used during
    the sweep — test joint at ``q``, other arm joints at the targets they
    were ramped to — and reports the residual. The mean residual is the
    constant friction offset ``Fo``; the residual after removing the bias is
    a sanity check on the per-link ``mass`` / ``com`` values.
    """
    if len(avg_samples) < 5:
        print("  ! Too few avg samples to compare against gravity model.")
        return None

    gc = GravityCompensator()
    test_idx = ARM_JOINTS.index(joint)
    arm_q_buf = np.zeros(len(ARM_JOINTS), dtype=np.float32)
    for j, target in other_targets.items():
        if j in ARM_JOINTS and j != joint:
            arm_q_buf[ARM_JOINTS.index(j)] = float(target)

    measured = np.array([s[1] for s in avg_samples], dtype=np.float64)
    predicted = np.empty_like(measured)
    for i, (q, _) in enumerate(avg_samples):
        arm_q_buf[test_idx] = float(q)
        predicted[i] = float(gc.gravity_arm(arm_q_buf, is_left=is_left)[test_idx])

    residual = measured - predicted
    Fo = float(np.mean(residual))
    rms_after_bias = float(np.sqrt(np.mean((residual - Fo) ** 2)))
    rms_total = float(np.sqrt(np.mean(residual**2)))

    pred_rms = float(np.sqrt(np.mean(predicted**2)))
    pred_peak = float(np.max(np.abs(predicted)))

    print("\n  URDF gravity check (mass/com from JointConfig):")
    print(f"    Predicted gravity : {pred_rms:.4f} Nm RMS  (peak {pred_peak:.4f} Nm)")
    print(f"    Fo                : {Fo:+.4f} Nm  (mean residual → FrictionParams.fo)")
    # Joints with a vertical rotation axis (e.g. shoulder_3, wrist_3 at q≈0)
    # see no gravity moment, so the relative-error metric is meaningless;
    # report the absolute residual without a percentage or warning.
    if pred_rms < 0.1:
        print(
            f"    Shape residual    : {rms_after_bias:.4f} Nm RMS  "
            "(no gravity dependence at this pose — abs residual is just noise)"
        )
        print(f"    Total residual    : {rms_total:.4f} Nm RMS")
    else:
        pct = rms_after_bias / pred_rms * 100.0
        print(
            f"    Shape residual    : {rms_after_bias:.4f} Nm RMS  ({pct:.1f}% of predicted)"
        )
        print(f"    Total residual    : {rms_total:.4f} Nm RMS")
        if pct > 20.0 and rms_after_bias > 0.1:
            print(
                "    ! Large shape residual: URDF mass/com likely off for this "
                "joint or its children. Verify with `axol gravity-comp`."
            )
    return Fo


def _tanh_friction(v: np.ndarray, Fc: float, k: float, Fv: float) -> np.ndarray:
    return Fc * np.tanh(0.1 * k * v) + Fv * v


def _fit_friction_halfdiff(
    halfdiff_samples: list[tuple[float, float]],
) -> tuple[float, float, float] | None:
    """Fit Fc*tanh(0.1*k*v) + Fv*v to half-difference samples.

    Returns (Fc, k, Fv) or None.
    """
    if len(halfdiff_samples) < 5:
        print("  ! Too few half-diff samples to fit friction.")
        return None
    v_arr = np.array([s[0] for s in halfdiff_samples])
    t_arr = np.array([s[1] for s in halfdiff_samples])

    # Half-differences should be positive; clamp noise-driven negatives
    t_arr = np.maximum(t_arr, 0.0)

    Fc_guess = float(np.mean(t_arr))
    try:
        popt, _ = curve_fit(
            _tanh_friction,
            v_arr,
            t_arr,
            p0=[Fc_guess, 10.0, 0.02],
            bounds=([0, 0.1, 0], [10.0, 1000.0, 5.0]),
            maxfev=10000,
        )
        return float(popt[0]), float(popt[1]), float(popt[2])
    except Exception as e:
        print(f"  ! Friction fit failed: {e}")
        return None


async def _identify_joint(
    motor: JointFrameMotor,
    joint: Joint,
    kp: float,
    kd: float,
    is_left: bool,
    velocities: list[float],
    lo_override: float | None = None,
    hi_override: float | None = None,
    dump_csv: Path | None = None,
    raw_csv: Path | None = None,
    n_bins: int = _N_BINS,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Run bidirectional multi-velocity sweep over the full joint range.

    Returns:
        avg_samples:      (q, tau_avg)  — for gravity+Fo fitting
        halfdiff_samples: (v, tau_half) — for Fc/k/Fv fitting

    If ``dump_csv`` is given, every matched (fwd, bwd) bin is also written to
    a CSV with the per-velocity, per-position torque values. Useful for
    plotting the raw friction-vs-velocity curve and comparing arms.

    ``raw_csv`` writes every cruise sample (``q``, ``tau``, speed, direction)
    unbinned — the input ``--fit-csv`` re-fits the slow-profile model from.
    ``n_bins`` sets the bin count for the fit.
    """
    lo, hi = arm_limits(joint, is_left)
    if lo_override is not None:
        lo = lo_override
    if hi_override is not None:
        hi = hi_override
    sweep_lo = lo + _SWEEP_MARGIN
    sweep_hi = hi - _SWEEP_MARGIN

    print(f"\n  Joint limits: [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}]°")
    print(
        f"  Sweep range:  [{math.degrees(sweep_lo):.1f}, {math.degrees(sweep_hi):.1f}]°"
    )
    print(f"  Kp={kp}  Kd={kd}")

    if sweep_hi - sweep_lo < 0.1:
        print("  ! Joint range too small to sweep.")
        return [], []

    all_avg: list[tuple[float, float]] = []
    all_halfdiff: list[tuple[float, float]] = []
    # (q, v, tau_half): the half-difference against the pose it was taken at,
    # for the load-dependent fit (gear friction grows with gravity torque).
    all_halfdiff_q: list[tuple[float, float, float]] = []

    csv_file = None
    csv_writer = None
    raw_file = None
    raw_writer = None
    if raw_csv is not None:
        raw_file = secure_open_new_text(raw_csv, newline="")
        raw_writer = csv.writer(raw_file)
        raw_writer.writerow(
            ["joint", "side", "pass", "v_rad_s", "direction", "q_rad", "tau_nm"]
        )
        print(f"  Dumping every cruise sample to {raw_csv}")
    if dump_csv is not None:
        csv_file = secure_open_new_text(dump_csv, newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "joint",
                "side",
                "v_rad_s",
                "q_rad",
                "tau_fwd_nm",
                "tau_bwd_nm",
                "tau_avg_nm",
                "tau_halfdiff_nm",
            ]
        )
        print(f"  Dumping per-bin samples to {dump_csv}")

    # Where the last command left the target (see _ramp_to). None until the
    # first ramp, which leaves the gravity-fed hold at the measured position.
    cmd: float | None = None
    try:
        for pass_index, v in enumerate(velocities):
            print(f"\n  v = {math.degrees(v):.1f} deg/s ...")

            # Ramp to sweep start with time proportional to distance
            cur = await motor.get_position() if cmd is None else cmd
            ramp_dur = abs(sweep_lo - cur) / _RAMP_SPEED + 1.0
            await _ramp_to(motor, kp, kd, sweep_lo, duration=ramp_dur, start=cmd)
            await asyncio.sleep(0.3)

            fwd = await _run_sweep_raw(motor, kp, kd, sweep_lo, +v, sweep_hi)
            turn = _swept_to(sweep_lo, sweep_hi)
            print(f"    fwd: {len(fwd)} samples")

            # Hold at turnaround to damp velocity before reversing
            await _ramp_to(motor, kp, kd, turn, duration=2.0, start=turn)

            bwd = await _run_sweep_raw(motor, kp, kd, turn, -v, sweep_lo)
            cmd = _swept_to(turn, sweep_lo)
            print(f"    bwd: {len(bwd)} samples")
            if raw_writer is not None:
                side_name = "left" if is_left else "right"
                for direction, rows in (("+", fwd), ("-", bwd)):
                    for q, tau in rows:
                        raw_writer.writerow(
                            [
                                joint.value,
                                side_name,
                                pass_index,
                                f"{v:.6f}",
                                direction,
                                f"{q:.6f}",
                                f"{tau:.6f}",
                            ]
                        )
                raw_file.flush()  # type: ignore[union-attr]

            fwd_bins = _bin_by_position(fwd, sweep_lo, sweep_hi, n_bins)
            bwd_bins = _bin_by_position(bwd, sweep_lo, sweep_hi, n_bins)
            matched = sum(1 for q in fwd_bins if q in bwd_bins)
            print(f"    {matched}/{n_bins} position bins matched")

            for q_center, tau_f in fwd_bins.items():
                if q_center in bwd_bins:
                    tau_b = bwd_bins[q_center]
                    tau_avg = (tau_f + tau_b) / 2.0
                    tau_half = (tau_f - tau_b) / 2.0
                    all_avg.append((q_center, tau_avg))
                    all_halfdiff.append((v, tau_half))
                    all_halfdiff_q.append((q_center, v, tau_half))
                    if csv_writer is not None:
                        csv_writer.writerow(
                            [
                                joint.value,
                                "left" if is_left else "right",
                                f"{v:.6f}",
                                f"{q_center:.6f}",
                                f"{tau_f:.6f}",
                                f"{tau_b:.6f}",
                                f"{tau_avg:.6f}",
                                f"{tau_half:.6f}",
                            ]
                        )

            if csv_file is not None:
                csv_file.flush()

            await asyncio.sleep(0.2)
    finally:
        if csv_file is not None:
            csv_file.close()
        if raw_file is not None:
            raw_file.close()

    _identify_joint.last_halfdiff_q = all_halfdiff_q  # type: ignore[attr-defined]
    return all_avg, all_halfdiff


def _fit_load_friction(
    samples: list[tuple[float, float, float]],
    joint: Joint,
    is_left: bool,
    other_targets: dict[Joint, float],
    k_fixed: float,
    fv_fixed: float,
) -> tuple[float, float, float] | None:
    """Fit ``(Fc + Fl·|g(q)|)·tanh(0.1·k·v) + Fv·v`` to ``(q, v, tau_half)``.

    ``k`` and ``Fv`` are held at the constant-model fit so the two fits differ
    only in how the Coulomb level depends on gravity load. Returns
    ``(Fc0, Fl, load_span)`` — the zero-load Coulomb level, its slope per Nm
    of gravity torque, and how many Nm of load the sweep spanned. A sweep that
    stayed within ~3 Nm of load cannot separate the two and returns ``None``.
    """
    if len(samples) < 8:
        return None
    gc = GravityCompensator()
    test_idx = ARM_JOINTS.index(joint)
    arm_q = np.zeros(len(ARM_JOINTS), dtype=np.float32)
    for j, target in other_targets.items():
        if j in ARM_JOINTS and j != joint:
            arm_q[ARM_JOINTS.index(j)] = float(target)
    load = np.empty(len(samples))
    for i, (q, _v, _t) in enumerate(samples):
        arm_q[test_idx] = float(q)
        load[i] = abs(float(gc.gravity_arm(arm_q, is_left=is_left)[test_idx]))
    span = float(np.ptp(load))
    if span < 3.0:
        return None
    v = np.array([s[1] for s in samples])
    tau = np.maximum(np.array([s[2] for s in samples]) - fv_fixed * v, 0.0)
    sat = np.tanh(0.1 * k_fixed * v)
    # Linear least squares in (Fc0, Fl): tau ≈ sat·Fc0 + (sat·load)·Fl.
    A = np.c_[sat, sat * load]
    coef, _, _, _ = np.linalg.lstsq(A, tau, rcond=None)
    fc0, fl = float(coef[0]), float(coef[1])
    return max(fc0, 0.0), max(fl, 0.0), span


def sweep_load(
    joint: Joint, is_left: bool, other_targets: dict[Joint, float]
) -> "Callable[[float], float]":
    """|gravity torque| on ``joint`` at angle ``q``, the rest of the arm at
    the sweep pose."""
    gc = GravityCompensator()
    test_idx = ARM_JOINTS.index(joint)
    arm_q = np.zeros(len(ARM_JOINTS), dtype=np.float32)
    for j, target in other_targets.items():
        if j in ARM_JOINTS and j != joint:
            arm_q[ARM_JOINTS.index(j)] = float(target)

    def load(q: float) -> float:
        arm_q[test_idx] = float(q)
        return abs(float(gc.gravity_arm(arm_q, is_left=is_left)[test_idx]))

    return load


def slow_windows(
    lo: float, hi: float, speed: float, load: "Callable[[float], float]"
) -> list[tuple[float, float]]:
    """Sweep windows ``(start, end)`` for one slow-profile speed (rad/s).

    Full range at or above ``_WINDOW_BELOW_DEG``; below it, two windows of
    ``~_WINDOW_S`` of travel centred on the least- and most-loaded angles
    (clamped into range), so the fit sees the load dependence at every speed
    without a full-range pass taking minutes.
    """
    if math.degrees(speed) >= _WINDOW_BELOW_DEG:
        return [(lo, hi)]
    width = max(math.radians(_WINDOW_MIN_DEG), speed * _WINDOW_S)
    if width >= 0.5 * (hi - lo):
        return [(lo, hi)]
    qs = np.linspace(lo, hi, 121)
    loads = np.array([load(float(q)) for q in qs])
    out = []
    for centre in (float(qs[np.argmin(loads)]), float(qs[np.argmax(loads)])):
        start = min(max(centre - 0.5 * width, lo), hi - width)
        out.append((start, start + width))
    if abs(out[0][0] - out[1][0]) < 0.5 * width:
        # Load barely varies across the range: one window is the same data.
        out = out[:1]
    return out


def slow_profile_seconds(
    lo: float, hi: float, speeds: list[float], load: "Callable[[float], float]"
) -> float:
    """Rough duration of a slow-profile session (s): the sweeps plus a
    few seconds of ramp and hold around each."""
    total = 0.0
    for v in speeds:
        for a, b in slow_windows(lo, hi, v, load):
            total += 2.0 * (b - a) / v + 6.0
    return total


async def _identify_slow(
    motor: JointFrameMotor,
    kp: float,
    kd: float,
    speeds: list[float],
    lo: float,
    hi: float,
    load: "Callable[[float], float]",
    joint: Joint,
    is_left: bool,
    raw_csv: Path | None,
) -> dict[str, list]:
    """Run the slow-profile passes; every cruise sample, labelled."""
    rows: dict[str, list] = {
        "speed": [],
        "direction": [],
        "q": [],
        "tau": [],
        "group": [],
        "load": [],
    }
    raw_file = raw_writer = None
    if raw_csv is not None:
        raw_file = secure_open_new_text(raw_csv, newline="")
        raw_writer = csv.writer(raw_file)
        raw_writer.writerow(
            [
                "joint",
                "side",
                "pass",
                "v_rad_s",
                "direction",
                "q_rad",
                "tau_nm",
                "load_nm",
            ]
        )
        print(f"  Dumping every cruise sample to {raw_csv}")
    group = 0
    # Where the last command left the target (see _ramp_to). None until the
    # first ramp, which leaves the gravity-fed hold at the measured position.
    cmd: float | None = None
    try:
        for v in speeds:
            for start, end in slow_windows(lo, hi, v, load):
                print(
                    f"\n  v = {math.degrees(v):.1f} deg/s over "
                    f"[{math.degrees(start):.1f}, {math.degrees(end):.1f}]° "
                    f"(load {load(start):.1f}-{load(end):.1f} Nm) ..."
                )
                cur = await motor.get_position() if cmd is None else cmd
                await _ramp_to(
                    motor,
                    kp,
                    kd,
                    start,
                    duration=abs(start - cur) / _RAMP_SPEED + 1.0,
                    start=cmd,
                )
                await asyncio.sleep(0.3)
                fwd = await _run_sweep_raw(motor, kp, kd, start, +v, end)
                turn = _swept_to(start, end)
                await _ramp_to(motor, kp, kd, turn, duration=2.0, start=turn)
                bwd = await _run_sweep_raw(motor, kp, kd, turn, -v, start)
                cmd = _swept_to(turn, start)
                print(f"    fwd {len(fwd)} / bwd {len(bwd)} samples")
                for direction, samples in (("+", fwd), ("-", bwd)):
                    for q, tau in samples:
                        ld = load(q)
                        rows["speed"].append(v)
                        rows["direction"].append(direction)
                        rows["q"].append(q)
                        rows["tau"].append(tau)
                        rows["group"].append(group)
                        rows["load"].append(ld)
                        if raw_writer is not None:
                            raw_writer.writerow(
                                [
                                    joint.value,
                                    "left" if is_left else "right",
                                    group,
                                    f"{v:.6f}",
                                    direction,
                                    f"{q:.6f}",
                                    f"{tau:.6f}",
                                    f"{ld:.4f}",
                                ]
                            )
                if raw_file is not None:
                    raw_file.flush()
                group += 1
                await asyncio.sleep(0.2)
    finally:
        if raw_file is not None:
            raw_file.close()
    return rows


def fit_and_report(
    rows: dict[str, "np.ndarray | list"],
    joint: Joint,
    is_left: bool,
    other_targets: dict[Joint, float],
) -> "FrictionFit | None":
    """Fit the runtime friction law to slow-profile samples and print the
    per-speed scorecard. ``fo`` comes from the averages against the URDF
    gravity model at the sweep pose; rows carrying their own load (runs
    whose other joints were elsewhere) contribute to the friction fit only."""
    from dataclasses import replace

    from ...tuning.friction_model import fit_friction, matched_samples, speed_table

    load_fn = sweep_load(joint, is_left, other_targets)
    loads = np.asarray(rows["load"], dtype=float)
    qs = np.asarray(rows["q"], dtype=float)
    # A row with a load that is not the sweep pose's (a tune.motion run, via
    # scripts/runs_to_friction_csv.py) was taken elsewhere: it informs the
    # friction curve but not fo. A slow-profile sweep records its own
    # sweep-pose load, which matches.
    own = np.isfinite(loads)
    at_pose = own.copy()
    if own.any():
        check = np.where(own)[0]
        ref_load = np.array([load_fn(float(q)) for q in qs[check]])
        at_pose[check] = np.abs(ref_load - loads[check]) < 0.05
    own = own & ~at_pose
    gc = GravityCompensator()
    test_idx = ARM_JOINTS.index(joint)
    arm_q = np.zeros(len(ARM_JOINTS), dtype=np.float32)
    for j, target in other_targets.items():
        if j in ARM_JOINTS and j != joint:
            arm_q[ARM_JOINTS.index(j)] = float(target)

    def gravity_residual(s: "Sample") -> float:
        arm_q[test_idx] = float(s.q)
        return s.average - float(gc.gravity_arm(arm_q, is_left=is_left)[test_idx])

    def pick(mask: np.ndarray, load: "Callable[[float], float] | np.ndarray") -> list:
        if not mask.any():
            return []
        return matched_samples(
            np.asarray(rows["speed"])[mask],
            np.asarray(rows["direction"])[mask],
            np.asarray(rows["q"])[mask],
            np.asarray(rows["tau"])[mask],
            load,
            np.asarray(rows["group"])[mask],
        )

    # Sweep rows sit at the sweep pose (their gravity comes from the model
    # and gives fo); rows with their own load came from elsewhere and only
    # inform the friction curve.
    sweep_samples = pick(~own, load_fn)
    samples = sweep_samples + (pick(own, loads[own]) if own.any() else [])
    try:
        fit = fit_friction(samples)
    except ValueError as exc:
        print(f"  ! Slow-profile fit failed: {exc}")
        return None
    if sweep_samples:
        fit = replace(
            fit, fo=float(np.mean([gravity_residual(x) for x in sweep_samples]))
        )
    print("\n  Friction curve (runtime law), per sweep speed:")
    print("    speed    bins   |g| Nm   measured   fit")
    for r in speed_table(fit, samples):
        print(
            f"    {r['speed_deg_s']:5.1f}°/s {r['n']:5d}  {r['load_nm']:6.2f}   "
            f"{r['measured_nm']:7.3f}   {r['fit_nm']:7.3f}"
        )
    print(
        f"\n    sliding  fc = {fit.fc:.4f} Nm + fl = {fit.fl:.4f}·|g|   "
        f"(k {fit.k:.0f}, fv {fit.fv:.4f} Nm·s/rad, fo {fit.fo:+.4f} Nm)"
    )
    print(
        f"    low-speed excess dfs = {fit.dfs:.4f} Nm + ls = {fit.ls:.4f}·|g| "
        f"over vs = {fit.vs:.4f} rad/s ({math.degrees(fit.vs):.1f}°/s)"
    )
    print(
        f"    fit: {fit.n} bins over {fit.load_span:.1f} Nm of load, residual "
        f"{fit.rms:.3f} Nm RMS (R² {fit.r2:.2f} — the rest is position-dependent "
        "ripple, which the curve cannot hold)"
    )
    if fit.load_span < 3.0:
        print("    (load terms pinned at 0: the data spans < 3 Nm of gravity load)")
    return fit


def _motor_model(motor: object) -> str | None:
    """The model a motor's driver read at bring-up, if it read one."""
    raw = getattr(motor, "motor", motor)
    model = getattr(getattr(raw, "_driver", None), "_model", None)
    return model if isinstance(model, str) and model else None


def _stribeck_gain(
    args: argparse.Namespace, joint: Joint, side: str, model: str | None = None
) -> float | None:
    """The share of the fitted low-speed excess to save for ``side``'s joint.

    An X8-P20-150 shoulder saves it off unless asked: the cancellation is
    untested on that motor at the spring it runs (see ``_X8_150_GAINS`` in
    :mod:`almond_axol.robot.config`). ``model`` is what the motor said in
    this run; without it (``--fit-csv`` touches no motor) the last recorded
    model stands in.

    ``None`` means save no gain: a shoulder whose motor is not known. A gain
    saved in the calibration wins over the defaults for good, so a guess
    would pin the wrong one. Without it the joint takes the default for the
    motor it turns out to have. The fit itself is saved either way.
    """
    if args.stribeck_gain is not None:
        return float(args.stribeck_gain)
    if joint in (Joint.SHOULDER_1, Joint.SHOULDER_2):
        model = model or recorded_model(side, joint.value)
        if model is None:
            return None
        if shoulder_variant(model) == X8_150:
            return 0.0
    return DEFAULT_STRIBECK_GAIN.get(joint, 0.0)


def stribeck_fields(fit: "FrictionFit", gain: float | None) -> dict[str, float]:
    """The ``stribeck_*`` fields to save: the fit, and the gain unless it is
    left to the default (``None``, see :func:`_stribeck_gain`)."""
    fields = fit.stribeck_params(0.0 if gain is None else gain)
    if gain is None:
        del fields["stribeck_gain"]
    return fields


def save_slow_fit(
    fit: "FrictionFit", side: str, joint: Joint, gain: float | None
) -> Path:
    path = update_joint_calibration(
        side,
        joint.value,
        friction=fit.friction_params(),
        stribeck=stribeck_fields(fit, gain),
    )
    if gain is None:
        print(
            f"\n  Saved friction + Stribeck fit to {path}. No Stribeck gain "
            f"saved: {joint.value}'s motor model is not known yet, so the "
            "default for its motor applies."
        )
    else:
        print(f"\n  Saved friction + Stribeck (gain {gain:g}) to {path}")
    return path


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``tune.friction`` subcommand."""
    p = subparsers.add_parser(
        "tune.friction",
        help="Identify the friction-model parameters (Fc, k, Fv, Fo) for one joint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    add_side_and_channel_arguments(p)
    p.add_argument(
        "--joint",
        required=True,
        choices=[j.value for j in ARM_JOINTS],
        metavar="JOINT",
        help=f"Joint to identify: {', '.join(j.value for j in ARM_JOINTS)}",
    )
    p.add_argument(
        "--kp",
        type=float,
        default=None,
        help="Proportional gain (default: the calibration gains, CAL_GAINS)",
    )
    p.add_argument(
        "--kd",
        type=float,
        default=None,
        help="Derivative gain (default: the calibration gains)",
    )
    p.add_argument(
        "--velocities",
        type=float,
        nargs="+",
        default=None,
        metavar="DEG_S",
        help="Velocity setpoints in deg/s (default: 7.2 18 36 54 72; "
        "--profile slow: 1 2 3 5 8 15 30)",
    )
    p.add_argument(
        "--profile",
        choices=("standard", "slow"),
        default="standard",
        help="standard: full-range sweeps, Coulomb + viscous fit. slow: the "
        "slow-motion calibration — 1-30°/s, the slow speeds in a low- and a "
        "high-load window, fitted with the realtime core's own friction law "
        "(sliding + load + Stribeck excess); --save stores all of it",
    )
    p.add_argument(
        "--stribeck-gain",
        type=float,
        default=None,
        help="Share of the fitted low-speed excess the runtime cancels, saved "
        "with --profile slow (default 0.8 on shoulder_1, shoulder_2 and the elbow, 0 "
        "elsewhere and on RMD-X8-P20-150 shoulders)",
    )
    p.add_argument(
        "--fit-csv",
        type=Path,
        nargs="+",
        default=None,
        metavar="PATH",
        help="Fit the slow-profile model to saved --raw-csv files (or "
        "scripts/runs_to_friction_csv.py output) instead of sweeping — no "
        "motors touched; --save still applies",
    )
    p.add_argument(
        "--lo",
        type=float,
        default=None,
        metavar="DEG",
        help="Override lower joint limit for the sweep (degrees)",
    )
    p.add_argument(
        "--hi",
        type=float,
        default=None,
        metavar="DEG",
        help="Override upper joint limit for the sweep (degrees)",
    )
    p.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write every cruise sample (q, tau, speed, direction) unbinned — "
        "re-fit them later with --fit-csv",
    )
    p.add_argument(
        "--bins",
        type=int,
        default=_N_BINS,
        help=f"Position bins the fwd/bwd matching and fit use (default: {_N_BINS})",
    )
    p.add_argument(
        "--dump-csv",
        nargs="?",
        const="__auto__",
        default=None,
        metavar="PATH",
        help="Write per-bin (v, q, tau_fwd, tau_bwd, tau_avg, tau_halfdiff) "
        "rows to a CSV for offline plotting / arm-vs-arm comparison. Pass "
        "without a value to auto-name as "
        "logs/friction_<side>_<joint>_<timestamp>.csv, or pass an explicit "
        "path.",
    )
    p.add_argument(
        "--save",
        action="store_true",
        help="Save the fitted friction parameters to this robot's calibration "
        f"file ({CALIBRATION_PATH}); they then override the shared defaults "
        "on this machine",
    )
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    """Run the friction-identification session for the selected joint."""
    asyncio.run(_run(args))


async def _run(args: argparse.Namespace) -> None:
    joint = Joint(args.joint)
    is_left = args.l
    side_str = "left" if is_left else "right"
    # Fixed calibration gains unless overridden — never the production
    # config's, which rely on the realtime core's host damping (CAL_GAINS).
    kp = args.kp if args.kp is not None else CAL_GAINS[joint][0]
    kd = args.kd if args.kd is not None else CAL_GAINS[joint][1]

    dump_csv: Path | None = None
    if args.dump_csv == "__auto__":
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        dump_csv = Path("logs") / f"friction_{side_str}_{joint.value}_{timestamp}.csv"
    elif args.dump_csv is not None:
        dump_csv = Path(args.dump_csv)
    if dump_csv is not None:
        if privileged_service_active():
            if not dump_csv.is_absolute():
                dump_csv = almond_home() / dump_csv
            dump_csv = require_path_beneath(
                dump_csv,
                almond_home(),
                label="friction CSV output",
            )

    if args.velocities is None:
        args.velocities = (
            SLOW_VELOCITIES_DEG if args.profile == "slow" else DEFAULT_VELOCITIES_DEG
        )
    velocities_rad = [math.radians(v) for v in args.velocities]

    if args.fit_csv:
        from ...tuning.friction_model import read_raw_csv

        other_targets, _, _, _ = sweep_safety(joint, is_left)
        data = read_raw_csv(args.fit_csv)
        if str(data["joint"]) not in ("", joint.value):
            raise SystemExit(f"--fit-csv holds {data['joint']}, not {joint.value}")
        print(f"\nFitting {side_str} {joint.value} from {len(data['q'])} saved samples")
        fit = fit_and_report(data, joint, is_left, other_targets)
        if fit is not None and args.save:
            save_slow_fit(fit, side_str, joint, _stribeck_gain(args, joint, side_str))
        elif fit is not None:
            print("\n  (re-run with --save to persist)")
        return

    print(f"\nAxol friction identification — {side_str} {joint.value}")
    print(f"  Velocity sweep: {[round(v, 1) for v in args.velocities]} deg/s")
    print(f"  Kp={kp}  Kd={kd}")

    channel = resolve_channel(args)

    async with CanBus(channel) as bus:
        raw_motors = {j: Motor(bus, j) for j in ARM_JOINTS}
        await asyncio.gather(*[m.enable() for m in raw_motors.values()])
        note_motor_models(side_str, raw_motors)
        # Motor encoders are zeroed at end stops; the sweep ranges, gravity
        # poses, and park targets below are joint frame (0 = rest), so wrap
        # the motors in the frame conversion before any position I/O.
        motors = await joint_frame_motors(raw_motors, is_left)
        # Everything on impedance and held where it is before anything moves;
        # then the whole arm homes to the rest pose, so every run starts from
        # a known pose instead of wherever the operator (or a previous run)
        # left the base-collision joints.
        await _enter_impedance_hold(motors)

        try:
            print("  Homing all joints to rest (distal to proximal) ...")
            await _home_all(motors)

            # Shared sweep-safety geometry (see sweep_safety): base-collision
            # caps, camera clearance, and gravity-load poses. Staged ramps:
            # proximal joints settle before the wrists rotate to their holds.
            other_targets, lo_default, hi_default, notes = sweep_safety(joint, is_left)
            for note in notes:
                print(f"  {note}")
            for stage in ramp_stages(other_targets):
                await _ramp_verified(motors, stage)

            if args.profile == "slow":
                lo, hi = arm_limits(joint, is_left)
                lo = (
                    math.radians(args.lo)
                    if args.lo is not None
                    else (lo_default if lo_default is not None else lo)
                )
                hi = (
                    math.radians(args.hi)
                    if args.hi is not None
                    else (hi_default if hi_default is not None else hi)
                )
                lo, hi = lo + _SWEEP_MARGIN, hi - _SWEEP_MARGIN
                load_fn = sweep_load(joint, is_left, other_targets)
                print(
                    f"  Slow profile: {len(velocities_rad)} speeds, about "
                    f"{slow_profile_seconds(lo, hi, velocities_rad, load_fn) / 60:.0f} min"
                )
                rows = await _identify_slow(
                    motors[joint],
                    kp,
                    kd,
                    velocities_rad,
                    lo,
                    hi,
                    load_fn,
                    joint,
                    is_left,
                    args.raw_csv,
                )
                fit = fit_and_report(rows, joint, is_left, other_targets)
                if fit is not None and args.save:
                    save_slow_fit(
                        fit,
                        side_str,
                        joint,
                        _stribeck_gain(
                            args, joint, side_str, _motor_model(raw_motors[joint])
                        ),
                    )
                elif fit is not None:
                    print("\n  (re-run with --save to persist)")
                return

            avg_samples, halfdiff_samples = await _identify_joint(
                motors[joint],
                joint,
                kp,
                kd,
                is_left,
                velocities_rad,
                lo_override=math.radians(args.lo)
                if args.lo is not None
                else lo_default,
                hi_override=math.radians(args.hi)
                if args.hi is not None
                else hi_default,
                dump_csv=dump_csv,
                raw_csv=args.raw_csv,
                n_bins=args.bins,
            )

            if not avg_samples and not halfdiff_samples:
                print("\nNo samples collected.")
                return

            print(f"\n{'─' * 50}")
            print(f"  Avg samples:       {len(avg_samples)}")
            print(f"  Half-diff samples: {len(halfdiff_samples)}")

            Fo_result = _compare_to_gravity_model(
                avg_samples, joint, is_left, other_targets
            )
            friction_result = _fit_friction_halfdiff(halfdiff_samples)

            Fo_out = Fo_result if Fo_result is not None else 0.0
            Fc_out = k_out = Fv_out = 0.0

            Fl_out = 0.0
            if friction_result is not None:
                Fc_out, k_out, Fv_out = friction_result
                print("\n  Fitted friction model: τ = Fc·tanh(0.1·k·v) + Fv·v + Fo")
                print(f"    Fc = {Fc_out:.4f} Nm  (Coulomb)")
                print(f"    k  = {k_out:.2f}      (tanh steepness)")
                print(f"    Fv = {Fv_out:.4f} Nm·s/rad  (viscous)")
                load_fit = _fit_load_friction(
                    getattr(_identify_joint, "last_halfdiff_q", []),
                    joint,
                    is_left,
                    other_targets,
                    k_out,
                    Fv_out,
                )
                if load_fit is not None:
                    fc0, fl, span = load_fit
                    print(
                        f"\n  Load-dependent Coulomb (gear friction grows with the torque it carries),\n"
                        f"  fitted over {span:.1f} Nm of gravity-load variation:\n"
                        f"    Fc0 = {fc0:.4f} Nm at zero load, Fl = {fl:.4f} Nm per Nm of gravity\n"
                        f"    → {fc0 + fl * 5:.2f} Nm at 5 Nm, {fc0 + fl * 12:.2f} Nm at 12 Nm "
                        f"(constant model: {Fc_out:.2f} everywhere)"
                    )
                    if fl > 0.0:
                        Fc_out, Fl_out = fc0, fl
                else:
                    print(
                        "\n  (load-dependent Coulomb not fitted: the sweep spanned < 3 Nm of "
                        "gravity load — pose the joint under load, e.g. --lo/--hi, to fit fl)"
                    )

            if friction_result is not None or Fo_result is not None:
                if args.save and friction_result is None:
                    # Saving here would write Fc=k=Fv=0 into the calibration
                    # file and override this robot's real friction values on
                    # every later AxolConfig load.
                    print(
                        "\n  ! Friction fit failed — not saving (only Fo was "
                        "estimated; zeros for Fc/k/Fv would override real "
                        "calibration values)."
                    )
                elif args.save:
                    path = update_joint_calibration(
                        side_str,
                        joint.value,
                        friction={
                            "fc": round(Fc_out, 4),
                            "k": round(k_out, 2),
                            "fv": round(Fv_out, 4),
                            "fo": round(Fo_out, 4),
                            "fl": round(Fl_out, 4),
                        },
                    )
                    print(f"\n  Saved to {path}")
                    print(
                        "  (loaded automatically by AxolConfig — every "
                        "operation on this machine now uses these values)"
                    )
                else:
                    print(
                        f"\n  Fitted for {side_str} {joint.value} "
                        "(re-run with --save to persist to this robot's calibration):"
                    )
                    print(
                        f"    FrictionParams(fc={Fc_out:.4f}, k={k_out:.2f}, "
                        f"fv={Fv_out:.4f}, fo={Fo_out:.4f}, fl={Fl_out:.4f}),"
                    )

            print(f"{'─' * 50}")

        except KeyboardInterrupt:
            print("\n  Interrupted.")
        finally:
            print("  Returning to rest and disabling ...")
            try:
                # Home every joint in the safe distal-to-proximal order,
                # the others held on impedance throughout.
                await _home_all(motors)
            except Exception as exc:  # noqa: BLE001 - reported, arm keeps holding
                print(f"  ! return to rest did not complete: {exc}")
            await _safe_torque_off(motors)
