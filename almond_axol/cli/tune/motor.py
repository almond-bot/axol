"""
axol tune.motor

Checks a shoulder motor for uneven push and corrects it.

Some RMD-X8-P20 shoulder motors push unevenly as they turn, and the arm
vibrates when the joint moves. This command swings one shoulder joint through
its range at 25, 37 and 50 deg/s and measures the vibration. If the motor pushes
evenly, nothing is saved and it ends after about 2 minutes. Otherwise it
measures the correction, compares the joint with and without it three times,
and saves it only if the arm vibrates less and no move got worse.

The correction loads by itself every time Axol starts. It belongs to that
motor: run this again after you replace or zero the motor or update its
firmware. ``axol tune.factory`` runs the same step for both shoulders.

Safety: only the chosen joint moves, on the realtime core that teleop uses.
Clear the space in front of, behind, above and beside the arm, let both arms hang at rest
with empty grippers, and keep the E-Stop in reach. Press Ctrl-C once to stop:
the arm returns to rest first.

Examples:
    axol tune.motor --r --joint shoulder_1
    axol tune.motor --l --joint shoulder_2
    axol tune.motor --r --joint shoulder_1 --check   # only say if it needs one
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ...constants import ARM_JOINTS
from ...motor import CanBus, Joint, Motor
from ...motor.motor import _JOINT_CONFIG
from ...motor.myactuator import MyActuatorMotor
from ...robot.axol import closer_end_stop
from ...robot.calibration import (
    CALIBRATION_PATH,
    joint_calibration,
    load_motor_corrections,
    slow_friction_calibrated,
    update_joint_calibration,
)
from ...robot.calibration_cloud import push_motor_correction, supabase_credentials
from ...robot.config import without_motor_corrections
from ...robot.identity import hub_serial
from ...robot.motor_correction import (
    MAX_READING_ERROR_RAD,
    MotorCorrection,
    MotorIdentity,
)
from ...rt.robot import read_motor_identity
from ...settings import shared_axol_config
from ...tuning import motor_push as push
from ...tuning.motion import ReferenceMotion, save_motion, start_pose
from ...utils.logquiet import quiet_noisy_loggers
from ..motor import add_side_and_channel_arguments, resolve_channel
from . import motion as tune_motion

#: The joints with an RMD-X8-P20 motor.
JOINTS = (Joint.SHOULDER_1, Joint.SHOULDER_2)

#: Where each joint swings (deg), outward or forward: most of its range, so
#: every load it can meet from the arm's weight is measured, both ways round.
#: shoulder_1 swings with shoulder_2 held out, so the arm clears the body.
_SWING_DEG = {Joint.SHOULDER_1: (-80.0, 170.0), Joint.SHOULDER_2: (10.0, 170.0)}
_ARM_OUT_DEG = 20.0
#: The push is the same at every speed. The core fades it out past this one.
_TABLE_SPEEDS_DEG = (max(push.SPEEDS_DEG),)
_RATE = 240.0
_RAMP_S = 1.0
_PAUSE_S = 0.5

#: Host and firmware damping measured together with the correction, on a joint
#: that still runs the gains it has before its slow friction calibration.
_UNCALIBRATED_GAINS = {"kd": 5.0, "kd_host": 10.0, "kd_host_q": 3.0}

#: Test pushes (Nm) at each load of the table: enough to see the answer, too
#: little to shake the arm much more than it already does.
_TEST_PUSH_NM = tuple(np.interp(np.abs(push.LOADS_NM), (0.0, 20.0), (0.4, 1.0)))
#: Their phases (deg) at the two harmonics: together with no push at all, these
#: tell what each harmonic's push does on its own.
_TEST_PHASES_DEG = ((0.0, 0.0), (120.0, 240.0), (240.0, 120.0))
#: Fitted pushes flown before the best of them is proved. Each one is fitted to
#: every swing before it. It stops when two in a row gain less than _WORTH_IT.
_TRIES = 7
_WORTH_IT = 0.05
_ROUNDS = 3  # of without / with

#: tune.motion's vibration guard (deg RMS). An uncorrected motor reads up to
#: 0.23, over its default of 0.15.
_GUARD_VIB_DEG = 0.30


class Result(Enum):
    HEALTHY = "healthy"  # pushes evenly: nothing to correct
    CORRECTED = "corrected"  # measured, proved and saved
    NEEDS_CORRECTION = "needs correction"  # --check only
    FAILED = "failed"  # nothing saved


@dataclass
class Outcome:
    result: Result
    reason: str = ""
    correction: MotorCorrection | None = None
    interrupted: bool = False  # the operator pressed Ctrl-C


class _Quiet(io.TextIOBase):
    """Sends a swing's scorecards to a log and its warnings to the operator."""

    def __init__(self, log: TextIO) -> None:
        self._log, self._out, self._line = log, sys.stdout, ""

    def write(self, text: str) -> int:
        self._log.write(text)
        *lines, self._line = (self._line + text).split("\n")
        for line in lines:
            if line.strip().startswith(("!", "interrupted")):
                print(line, file=self._out, flush=True)
        return len(text)

    def flush(self) -> None:
        self._log.flush()


class _Stopped(RuntimeError):
    """A swing ended early; nothing it recorded can be used."""


def swing_motion(joint: Joint, is_left: bool) -> ReferenceMotion:
    """``joint`` through its range at each measured speed, everything else held."""
    pose = np.degrees(start_pose())
    base = 0 if is_left else 7
    outward = -1.0 if is_left else 1.0
    pose[1] -= _ARM_OUT_DEG
    pose[8] += _ARM_OUT_DEG
    column = base + ARM_JOINTS.index(joint)
    low, high = _SWING_DEG[joint]
    if joint is Joint.SHOULDER_1:
        rest, turns = pose[column], (-outward * high, -outward * low)
    else:
        rest, turns = outward * low, (outward * high,)
        pose[column] = rest

    def leg(a: float, b: float, speed: float) -> np.ndarray:
        ramp = np.arange(round(_RAMP_S * _RATE)) / (_RAMP_S * _RATE)
        ease = 3 * ramp**2 - 2 * ramp**3
        cruise = max(0, round((abs(b - a) / speed - _RAMP_S) * _RATE))
        travelled = np.cumsum(np.r_[ease, np.ones(cruise), 1 - ease])
        return a + (b - a) * travelled / travelled[-1]

    def still(angle: float, seconds: float) -> np.ndarray:
        return np.full(round(seconds * _RATE), angle)

    rows = [still(rest, 1.0)]
    for speed in push.SPEEDS_DEG:
        at = rest
        for to in (*turns, rest):
            rows += [leg(at, to, speed), still(to, _PAUSE_S)]
            at = to
    track = np.concatenate(rows)
    q = np.tile(pose, (len(track), 1))
    q[:, column] = track
    name = f"{joint.value}_swing_{'left' if is_left else 'right'}"
    return ReferenceMotion(
        name, _RATE, np.radians(q).astype(np.float32), {"source": "tune.motor"}
    )


@dataclass
class _Session:
    """Flies the swing with a trial correction and hands back its recording."""

    joint: Joint
    is_left: bool
    motor: MotorIdentity
    offset: float  # joint = motor + offset
    folder: Path
    channel: str = ""
    flown: int = 0
    motion_path: Path = field(init=False)
    start: float = field(init=False)  # rad, the joint at the start of a swing

    def __post_init__(self) -> None:
        motion = swing_motion(self.joint, self.is_left)
        column = (0 if self.is_left else 7) + ARM_JOINTS.index(self.joint)
        self.start = float(motion.q[0, column])
        self.motion_path = save_motion(motion, self.folder / f"{motion.name}.npz")

    @property
    def side(self) -> str:
        return "left" if self.is_left else "right"

    @property
    def motor_id(self) -> int:
        return _JOINT_CONFIG[self.joint].motor_id

    @property
    def ways(self) -> dict[int, str]:
        """What the operator sees when the motor angle falls and rises."""
        away, back = (
            ("forward", "back") if self.joint is Joint.SHOULDER_1 else ("out", "in")
        )
        # The left arm's shoulder_1 swings forward with its angle rising, and
        # its shoulder_2 out with it falling. The right arm mirrors both.
        rises = self.is_left == (self.joint is Joint.SHOULDER_1)
        away_is, back_is = (push.DOWN, push.UP) if rises else (push.UP, push.DOWN)
        return {away_is: away, back_is: back}

    @property
    def side_index(self) -> int:
        return 0 if self.is_left else 1

    def fly(self, correction: MotorCorrection | None) -> Path:
        """One guarded swing. Raises :class:`_Stopped` unless it completed."""
        self.flown += 1
        prefix = self.folder / f"swing{self.flown:02d}"
        parser = argparse.ArgumentParser()
        tune_motion.add_parser(parser.add_subparsers())
        words = ["tune.motion", "--motion", str(self.motion_path)]
        words += ["--arms", self.side, "--record", str(prefix)]
        words += ["--no-imu", "--no-save-run", "--guard-vib-deg", str(_GUARD_VIB_DEG)]
        for name, value in (correction.gains if correction else {}).items():
            words += ["--gain", f"{self.side}.{self.joint.value}.{name}={value}"]
        args = parser.parse_args(words)
        # Every other joint keeps the correction it already has.
        others = {
            key: value
            for key, value in load_motor_corrections(hub_serial()).items()
            if key != (self.side, self.joint.value)
        }
        if correction is not None:
            others[self.side, self.joint.value] = correction
        args.motor_corrections = others
        args.arm_channels = {f"{self.side}_channel": self.channel}
        args.finished = False
        with (
            open(f"{prefix}.log", "w") as log,
            contextlib.redirect_stdout(_Quiet(log)),
            without_motor_corrections(),
        ):
            trips = asyncio.run(tune_motion._run(args))
        if trips:
            raise _Stopped(f"a safety limit stopped the arm ({trips[0]})")
        trace = Path(f"{prefix}_rt.npz")
        if (
            not args.finished
            or not trace.exists()
            or len(self.shake(trace)) != 2 * len(push.SPEEDS_DEG)
        ):
            raise _Stopped("the swing did not finish")
        return trace

    def shake(self, trace: Path) -> dict[tuple[int, float], push.Shake]:
        return push.arm_shake(trace, self.side_index, self.motor_id)

    def load(self, trace: Path) -> push.JointTrace:
        rows = push.JointTrace.load(
            trace, self.side_index, self.motor_id, self._config().kp
        )
        # A reset can bring the motor's reading back a full turn off, and a
        # turn is not a whole number of electrical cycles.
        apart = self.start - (float(np.median(rows.reading[:60])) + self.offset)
        turns = round(apart / (2 * math.pi))
        return replace(rows, reading=rows.reading + turns * 2 * math.pi)

    def _config(self) -> Any:
        with without_motor_corrections():
            config = shared_axol_config().resolved()
        return getattr(getattr(config, self.side), self.joint.value)

    def gains(self) -> dict[str, float]:
        # The slow friction calibration brings its own, tuned, damping.
        entry = joint_calibration(self.side, self.joint.value, hub_serial())
        return {} if slow_friction_calibrated(entry) else dict(_UNCALIBRATED_GAINS)

    def saved(self) -> push.Table | None:
        """The push this motor's saved correction holds, in the core's frame."""
        entry = joint_calibration(self.side, self.joint.value, hub_serial())
        if not entry.get("motor_correction"):
            return None
        old = MotorCorrection.from_json(entry["motor_correction"])
        moved = self.motor.zero_moved(old.motor)
        if moved is None or (old.motor, old.speeds_deg, old.loads_nm) != (
            self.motor,
            _TABLE_SPEEDS_DEG,
            push.LOADS_NM,
        ):
            return None
        offset = self.offset + moved
        turn = np.exp(1j * np.array(push.HARMONICS) * push.CYCLES_PER_TURN * offset)
        return {
            d: np.array(old.push[d][0]) * turn[:, None] for d in (push.UP, push.DOWN)
        }

    def correction(
        self, table: push.Table, reading: push.ReadingMap | None
    ) -> MotorCorrection:
        """The core-frame results as a joint-frame correction."""
        turn = [
            np.exp(-1j * h * push.CYCLES_PER_TURN * self.offset) for h in push.HARMONICS
        ]
        return MotorCorrection(
            motor=self.motor,
            cycles_per_turn=push.CYCLES_PER_TURN,
            delay_s=push.APPLY_DELAY_S,
            speeds_deg=_TABLE_SPEEDS_DEG,
            loads_nm=push.LOADS_NM,
            push=tuple(
                (
                    tuple(
                        tuple(complex(c) for c in row * t)
                        for row, t in zip(table[d], turn)
                    ),
                )
                for d in (push.UP, push.DOWN)
            ),
            reading_start=reading.start + self.offset if reading else 0.0,
            reading_step=reading.step if reading else 0.0,
            reading_error=tuple(float(e) for e in reading.error) if reading else (),
            gains=self.gains(),
        )


def _test_push(phases_deg: tuple[float, float]) -> push.Table:
    """The test push, turned by its own phase at each harmonic."""
    turn = np.exp(1j * np.radians(phases_deg))
    return {d: np.outer(turn, _TEST_PUSH_NM) for d in push.no_push()}


def measure(session: _Session, *, check_only: bool = False) -> Outcome:
    """Check the motor and, if it needs one, measure and prove its correction."""
    total = 2 + 1 + len(_TEST_PHASES_DEG) + _TRIES + 2 * _ROUNDS

    def fly(what: str, correction: MotorCorrection | None) -> Path:
        of = "" if check_only else f" of up to {total}"
        print(f"\n--- Swing {session.flown + 1}{of}: {what} ---", flush=True)
        return session.fly(correction)

    first = fly("check the motor", None)
    raw = session.load(first)
    level = push.unevenness(raw.t, raw.reading)
    if level is None:
        raise _Stopped("the swing recorded too little motion to judge")
    print(f"\n  Uneven push: {level:.2f} (limit {push.UNEVEN_LIMIT:g})")
    if level < push.UNEVEN_LIMIT:
        return Outcome(Result.HEALTHY)
    if check_only:
        return Outcome(Result.NEEDS_CORRECTION)

    reading = push.fit_reading_error([raw])
    if reading is not None and np.abs(reading.error).max() > MAX_READING_ERROR_RAD:
        return Outcome(
            Result.FAILED,
            "The motor's position reading is too far off to correct. "
            "Nothing was saved. Contact Almond.",
        )
    tries: list[push.Try] = []

    def attempt(what: str, table: push.Table) -> Path:
        trace = fly(what, session.correction(table, reading))
        places = push.ripple_places(session.load(trace), reading)
        buzz = {key: shake.buzz for key, shake in session.shake(trace).items()}
        tries.append(push.Try(table, places, buzz))
        return trace

    plain = attempt("correct the position reading", push.no_push())
    # A second recording steadies the position map before the pushes use it.
    reading = push.fit_reading_error([raw, session.load(plain)]) or reading
    places = push.ripple_places(session.load(plain), reading)
    tries[0] = replace(tries[0], places=places)
    for phases in _TEST_PHASES_DEG:
        attempt("measure how the arm answers a small push", _test_push(phases))
    saved = session.saved()
    if saved is not None:
        attempt("try the saved correction", saved)
    best, buzz = push.pick_best(tries)
    idle = 0
    for n in range(_TRIES):
        attempt(f"try correction {n + 1}", push.propose(tries))
        before_it = buzz
        best, buzz = push.pick_best(tries)
        idle = idle + 1 if buzz > (1 - _WORTH_IT) * before_it else 0
        if idle == 2:
            break
    correction = session.correction(best, reading)

    before, after = [], []
    for n in range(_ROUNDS):
        before.append(session.shake(fly(f"compare, round {n + 1}: without", None)))
        after.append(session.shake(fly(f"compare, round {n + 1}: with", correction)))
    ways = session.ways
    _print_comparison(before, after, ways)
    verdict = push.judge(before, after, ways)
    if not verdict.better:
        return Outcome(
            Result.FAILED,
            f"The correction was not saved: {verdict.reason}. Contact Almond.",
        )
    correction = replace(
        correction,
        measured_at=datetime.now(UTC).isoformat(timespec="seconds"),
        shake={"uneven": round(level, 3), "change": round(verdict.change, 3)},
    )
    return Outcome(Result.CORRECTED, verdict.reason, correction)


def _print_comparison(
    before: list[dict], after: list[dict], ways: dict[int, str]
) -> None:
    print("\n  Vibration of the arm (deg RMS)    without    with")
    for direction, name in ways.items():
        for speed in push.SPEEDS_DEG:
            old = push.mean_shake([r[direction, speed] for r in before]).buzz
            new = push.mean_shake([r[direction, speed] for r in after]).buzz
            print(f"    {name:<8}{speed:3.0f} deg/s{'':14}{old:.3f}     {new:.3f}")


async def _read_motor(
    joint: Joint, is_left: bool, channel: str
) -> tuple[str, MotorIdentity]:
    async with CanBus(channel) as bus:
        driver = Motor(bus, joint)._driver
        if not isinstance(driver, MyActuatorMotor):
            raise SystemExit(f"{joint.value} has no motor this command can correct.")
        return await driver.get_model(), await read_motor_identity(driver)


def tune_joint(
    joint: Joint,
    is_left: bool,
    channel: str,
    *,
    check_only: bool = False,
    folder: Path | None = None,
    hub: str | None = None,
) -> Outcome:
    """Check one shoulder motor, correct it if needed, and save the result."""
    side = "left" if is_left else "right"
    print(f"\n=== {side} {joint.value}: motor check ===")
    model, motor = asyncio.run(_read_motor(joint, is_left, channel))
    if "X8-P20" not in model.upper():
        return Outcome(Result.HEALTHY, f"Not checked: it is an {model}.")
    with tempfile.TemporaryDirectory(prefix="axol-motor-") as scratch:
        where = folder or Path(scratch)
        where.mkdir(parents=True, exist_ok=True)
        session = _Session(
            joint, is_left, motor, closer_end_stop(joint, is_left)[0], where, channel
        )
        try:
            outcome = measure(session, check_only=check_only)
        except _Stopped as exc:
            return Outcome(Result.FAILED, f"Stopped: {exc}. Nothing was saved.")
        except KeyboardInterrupt:
            return Outcome(
                Result.FAILED, "You stopped it. Nothing was saved.", interrupted=True
            )
    serial = hub or hub_serial()
    if outcome.result is Result.CORRECTED:
        update_joint_calibration(
            side, joint.value, motor_correction=outcome.correction, hub_serial=serial
        )
        assert outcome.correction is not None
        upload_correction(side, joint.value, outcome.correction)
    elif outcome.result is Result.HEALTHY and not check_only:
        # A motor that no longer needs the correction it had (it was replaced).
        if joint_calibration(side, joint.value, serial).get("motor_correction"):
            update_joint_calibration(
                side, joint.value, motor_correction=None, hub_serial=serial
            )
    return outcome


def upload_correction(side: str, joint: str, correction: MotorCorrection) -> None:
    """Store it under its motor, when this computer may, so the robot keeps it
    with another hub or computer."""
    creds = supabase_credentials()
    if creds is None:
        print(
            "Saved on this computer only: no upload key. Run `axol "
            "calibration.push` with the key before the robot gets another "
            "hub or computer."
        )
        return
    try:
        push_motor_correction(creds, side, joint, correction)
    except RuntimeError as exc:
        print(f"! The correction was not uploaded: {exc}")
    else:
        print("Uploaded. Any computer finds it by the motor.")


def report(side: str, joint: Joint, outcome: Outcome) -> None:
    """Tell the operator how it ended and what to do next."""
    name = f"{side} {joint.value}"
    lines = {
        Result.HEALTHY: outcome.reason or "It pushes evenly. No correction is needed.",
        Result.CORRECTED: f"Corrected, {outcome.reason}. Saved to {CALIBRATION_PATH}.",
        Result.NEEDS_CORRECTION: "It pushes unevenly. Run this again without --check.",
        Result.FAILED: outcome.reason,
    }
    print(f"\n{name}: {lines[outcome.result]}")


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``tune.motor`` subcommand."""
    p = subparsers.add_parser(
        "tune.motor",
        help="Check a shoulder motor for uneven push and correct it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    add_side_and_channel_arguments(p)
    p.add_argument(
        "--joint",
        required=True,
        choices=[j.value for j in JOINTS],
        help="Shoulder joint to check: shoulder_1 or shoulder_2",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Only say whether the motor needs a correction (about 1 minute)",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Keep the recording of every swing in this folder",
    )
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # no JAX start-up notes
    logging.basicConfig(level=logging.WARNING)
    quiet_noisy_loggers()
    joint = Joint(args.joint)
    side = "left" if args.l else "right"
    outcome = tune_joint(
        joint, args.l, resolve_channel(args), check_only=args.check, folder=args.raw_dir
    )
    report(side, joint, outcome)
    if outcome.result in (Result.FAILED, Result.NEEDS_CORRECTION):
        raise SystemExit(1)
