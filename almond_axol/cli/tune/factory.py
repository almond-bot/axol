"""
axol tune.factory

Full-robot factory calibration: friction and gravity for all 14 joints (both
arms x 7) in one command, saved to this machine's calibration file and
uploaded to the cloud keyed by the Axol hub adapter's serial.

One bidirectional multi-velocity sweep per joint yields both fits. The default
``--profile slow`` is ``tune.friction --profile slow``'s sweep — 1, 2, 3, 5,
8, 15, 30 deg/s, the speeds under 8 deg/s in a low- and a high-load window —
fitted with the realtime core's own friction law (sliding ``fc + fl·|g|``,
viscous, and the low-speed Stribeck excess ``dfs + ls·|g|`` over ``vs``),
with the full-range passes' averaged torques feeding the gravity fit; the
Stribeck share cancelled is saved per joint (0.8 on shoulder_1,
shoulder_2 and the elbow, 0 elsewhere). That fit is also what switches a
joint from the long-standing gains to the stiffer slow-motion set (see
``_SLOW_FRICTION_GAINS`` in :mod:`almond_axol.robot.config`), which
oscillates on uncalibrated friction. ``--profile standard`` is the old 7-72 deg/s sweep with
a Coulomb + viscous fit (the same sweep ``tune.friction`` and
``tune.gravity`` run individually):

  - half(t_fwd - t_bwd) at matched positions -> Fc / k / Fv (friction)
  - avg(t_fwd, t_bwd) at matched positions   -> gravity(q), fit to the
    link's real centre of mass, with the friction offset Fo refit against
    the corrected model

Each arm runs distal -> proximal (wrist_3 ... shoulder_1) and every joint's
fit is saved before the next joint sweeps, so proximal sweeps see the
already-corrected distal links — the ordering ``tune.gravity`` asks the
operator to keep by hand, kept automatically here.

With ``--arms both`` the two arms sweep at the same time, except where their
sweeps could meet: each arm sweeps shoulder_3 alone while the other holds at
rest. Each arm closes its gripper first and holds it shut until the end.
Each output line starts with its arm. ``--one-arm-at-a-time`` runs the
left arm, then the right.

When friction and gravity are done, the shoulder motors are checked one at a time
for uneven push and corrected if they need it (``tune.motor``, which runs the
finished calibration's gains). A motor that pushes evenly gets nothing.

Custom end-effectors: the gravity fit only identifies each link's first
moment (mass x CoM) and keeps the mass fixed, so a gripper heavier or
longer than stock needs its link mass given up front. ``--mass`` sets a
link's mass (the gripper is lumped into ``wrist_3``) and ``--com`` seeds its
CoM; both are written to the calibration file *before* the sweeps, so every
fit — including the proximal joints that carry the gripper — runs against
the custom numbers, and they ride along in the cloud document. A link mass
set in the panel settings (Advanced → Axol) is taken the same way, below
any ``--mass``. A fitted CoM
is always uploaded with the mass it was fitted against. Pass the stock mass
(``--mass wrist_3=0.75``) to go back after refitting a standard gripper.

Results land in ``~/.almond/calibration.json`` (this machine uses them
immediately) and, when the Supabase write key is configured
(``AXOL_SUPABASE_KEY`` in the environment or a ``.env``), the same document
is upserted to the public ``axol-calibrations`` storage bucket keyed by the
hub adapter serial — any later machine fetches it keylessly with ``axol
calibration.pull`` (or automatically during ``axol can.setup``). Without
the key the upload is skipped and the local calibration still happens.

Last, each arm holds a few poses from each sweep (reached from above and
below, so friction cancels) and fits every link's mass and CoM at once from
the torques it holds (:mod:`almond_axol.tuning.arm_gravity`), saved only
when it predicts held-out poses better. Then it prints an accuracy check:
how far each joint, and the gripper, would rest from a commanded pose at
the running gains. ``--no-held-poses`` skips this step.

About 1 h for both arms on the slow profile (about 6 min per joint, about
5 min of held poses per arm, about 2 min per shoulder motor), or about 2 h
with ``--one-arm-at-a-time``. Each shoulder motor that needs a correction adds
about 25 min.

Examples:
    axol tune.factory                       # both arms, slow profile
    axol tune.factory --arms left           # one arm only
    axol tune.factory --one-arm-at-a-time   # left arm, then right arm
    axol tune.factory --joints shoulder_2 shoulder_1   # finish a stopped run
    axol tune.factory --profile standard --velocities 18 36   # the old, quick sweep
    axol tune.factory --mass wrist_3=1.1    # custom gripper on both arms
    axol tune.factory --mass left.wrist_3=1.1 --com left.wrist_3=-0.03,0,-0.14
"""

import argparse
import asyncio
import contextvars
import math
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from ...constants import ARM_JOINTS, CAN_LEFT, CAN_RIGHT
from ...motor import CanBus, ControlMode, Joint, Motor
from ...robot.axol import (
    _GRIPPER_CALIB_KD,
    _GRIPPER_CALIB_KP,
    _gripper_nominal_stroke,
    seek_gripper_stop,
)
from ...robot.calibration import (
    CALIBRATION_PATH,
    load_calibration,
    update_joint_calibration,
)
from ...robot.calibration_cloud import (
    cloud_name,
    fetch_calibration,
    merge_cloud_document,
    push_calibration,
    supabase_credentials,
)
from ...robot.config import AxolConfig, gripper_close_direction
from ...robot.jelly_hold import WheelsNotStarted, held_wheels, wheels_config
from ...robot.motor_models import note_motor_models
from ...robot.robot_id import identify_attached
from ...tuning import (
    JointFrameMotor,
    joint_frame_motors,
    ramp_stages,
    sweep_safety,
)
from ..can.setup import hub_serial
from .friction import (
    _SWEEP_MARGIN,
    CAL_GAINS,
    DEFAULT_VELOCITIES_DEG,
    SLOW_VELOCITIES_DEG,
    _compare_to_gravity_model,
    _enter_impedance_hold,
    _fit_friction_halfdiff,
    _home_all,
    _identify_joint,
    _identify_slow,
    _motor_model,
    _ramp_verified,
    _safe_torque_off,
    _send_holds,
    _stribeck_gain,
    fit_and_report,
    rest_target,
    slow_profile_seconds,
    stribeck_fields,
    sweep_load,
)
from .gravity import fit_com
from .motor import JOINTS as MOTOR_JOINTS
from .motor import Outcome, Result, tune_joint
from .motor import report as report_motor

# Held poses (see _collect_held_poses): each sweep's posture, held at these
# fractions of the joint's sweep range, reached from above and from below.
_HOLD_FRACTIONS = (0.15, 0.5, 0.85)
_HOLD_APPROACH = math.radians(1.5)
_HOLD_SETTLE_S = 1.0
_HOLD_MEASURE_S = 1.0
_HOLD_HZ = 50.0
# Gravity error that moves the gripper less than this is never worth a
# warning, however little friction the arm has.
_ACCURACY_OK_MM = 1.0

# How hard each closed gripper is held shut during the run (Nm at the motor).
_GRIPPER_HOLD_NM = 0.5

# Distal -> proximal: proximal sweeps carry every distal link, so distal CoMs
# must be corrected first for clean attribution (see tune.gravity).
_CAL_ORDER: tuple[Joint, ...] = (
    Joint.WRIST_3,
    Joint.WRIST_2,
    Joint.WRIST_1,
    Joint.ELBOW,
    Joint.SHOULDER_3,
    Joint.SHOULDER_2,
    Joint.SHOULDER_1,
)
_SIDES = ("left", "right")
# Joints an arm sweeps alone, with the other arm holding at rest. Their sweep
# poses reach across the chest: checked against the URDF's collision shapes,
# both arms on shoulder_3 overlap by 8.8 cm, and shoulder_3 on one arm with
# shoulder_1 on the other by 5 cm. Every other pair of sweeps (both arms in
# any phase of any other joints) keeps 16.5 cm or more between the arms with
# the parallel gripper, and 11.5 cm or more with the parcel gripper.
_SOLO_JOINTS = frozenset({Joint.SHOULDER_3})
# shoulder_3's posture reaches across the chest, where it can meet the
# other arm (see _SOLO_JOINTS); the held poses leave it out so both arms
# can hold theirs at the same time.
_HOLD_GROUPS: tuple[Joint, ...] = tuple(j for j in _CAL_ORDER if j not in _SOLO_JOINTS)


class _ArmTurns:
    """Keeps the two arms' sweeps apart where they could meet.

    Each solo joint (:data:`_SOLO_JOINTS`) runs on one arm at a time, left
    first. An arm starts a solo joint only once the other arm has finished
    every joint before it, and starts the joint after it only once the other
    arm has finished the solo joint too. Every joint ends with the arm homed,
    so an arm waiting here holds at rest. ``order`` is the joints this run
    sweeps, in :data:`_CAL_ORDER` order.
    """

    def __init__(self, order: tuple[Joint, ...] = _CAL_ORDER) -> None:
        self._order = order
        self._done: dict[tuple[str, Joint], asyncio.Event] = {
            (side, joint): asyncio.Event() for side in _SIDES for joint in order
        }

    def waits(self, side: str, joint: Joint) -> list[tuple[str, Joint]]:
        """The (arm, joint) finishes ``side`` must wait for before ``joint``."""
        other = "right" if side == "left" else "left"
        i = self._order.index(joint)
        out: list[tuple[str, Joint]] = []
        if joint in _SOLO_JOINTS:
            if i > 0:  # the other arm is done with the shared joints, at rest
                out.append((other, self._order[i - 1]))
            if side == "right":  # left goes first
                out.append((other, joint))
        if i > 0 and self._order[i - 1] in _SOLO_JOINTS:
            out.append((other, self._order[i - 1]))  # its solo turn is over
        return out

    async def before(self, side: str, joint: Joint) -> None:
        """Wait until ``side`` may start sweeping ``joint``."""
        await self._wait_for(side, self.waits(side, joint))

    async def before_holds(self, side: str) -> None:
        """Wait until the other arm's solo sweeps are over: the held poses
        may not share the space with them."""
        other = "right" if side == "left" else "left"
        await self._wait_for(
            side, [(other, j) for j in self._order if j in _SOLO_JOINTS]
        )

    async def _wait_for(self, side: str, waits: list[tuple[str, Joint]]) -> None:
        pending = [self._done[w] for w in waits if not self._done[w].is_set()]
        if pending:
            other = "right" if side == "left" else "left"
            print(f"  Holding at rest until the {other} arm is clear ...")
            for event in pending:
                await event.wait()

    def after(self, side: str, joint: Joint) -> None:
        """Record that ``side`` finished ``joint`` and is back at rest."""
        self._done[(side, joint)].set()


# The arm whose output this task prints ("" outside a two-arm run).
_ARM_LABEL: contextvars.ContextVar[str] = contextvars.ContextVar(
    "factory_arm_label", default=""
)


class _LabelledOutput:
    """A stdout that starts each line with the printing arm's label.

    The label comes from :data:`_ARM_LABEL`, which each arm's task (and the
    fit threads it starts with ``asyncio.to_thread``) carries in its context.
    Partial lines wait per label for their newline, so the arms' lines never
    mix.
    """

    def __init__(self, out: Any) -> None:
        self._out = out
        self._partial: dict[str, str] = {}
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        label = _ARM_LABEL.get()
        with self._lock:
            if not label:
                return self._out.write(text)
            *lines, rest = (self._partial.get(label, "") + text).split("\n")
            for line in lines:
                self._out.write(f"{label}{line}\n")
            self._partial[label] = rest
        return len(text)

    def flush(self) -> None:
        with self._lock:
            for label, rest in self._partial.items():
                if rest:
                    self._out.write(f"{label}{rest}\n")
            self._partial.clear()
            self._out.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._out, name)


class LinkOverride(TypedDict, total=False):
    """Operator-supplied inertial numbers for one link (custom end-effector)."""

    mass: float
    com: tuple[float, float, float]


def _parse_link_target(spec: str, flag: str) -> tuple[str | None, str, str]:
    """Split ``[side.]joint=value`` into ``(side or None, joint, value)``."""
    target, sep, value = spec.partition("=")
    if not sep or not value.strip():
        raise ValueError(f"{flag} {spec!r}: expected [left.|right.]JOINT=VALUE")
    side, dot, joint = target.strip().rpartition(".")
    if not dot:
        side = None
    elif side not in _SIDES:
        raise ValueError(f"{flag} {spec!r}: side must be left or right")
    valid = [j.value for j in ARM_JOINTS]
    if joint not in valid:
        raise ValueError(
            f"{flag} {spec!r}: unknown joint {joint!r} (one of {', '.join(valid)})"
        )
    return side, joint, value.strip()


def parse_link_overrides(
    mass_specs: list[str], com_specs: list[str], sides: list[str]
) -> dict[str, dict[str, LinkOverride]]:
    """Parse ``--mass`` / ``--com`` into ``{side: {joint: LinkOverride}}``.

    A ``--mass`` without a side applies to every arm being calibrated (mass
    is the same on both). ``--com`` must name its side: CoMs are expressed
    in each arm's own link frame, which mirrors between the arms. Naming an
    arm that is not being calibrated is an error rather than a silent no-op.
    """
    out: dict[str, dict[str, LinkOverride]] = {}

    def targets(side: str | None, spec: str, flag: str) -> list[str]:
        if side is None:
            return list(sides)
        if side not in sides:
            raise ValueError(f"{flag} {spec!r}: the {side} arm is not being calibrated")
        return [side]

    for spec in mass_specs:
        side, joint, raw = _parse_link_target(spec, "--mass")
        try:
            mass = float(raw)
        except ValueError:
            raise ValueError(f"--mass {spec!r}: {raw!r} is not a number") from None
        if not (math.isfinite(mass) and mass > 0.0):
            raise ValueError(f"--mass {spec!r}: mass must be positive (kg)")
        for s in targets(side, spec, "--mass"):
            out.setdefault(s, {}).setdefault(joint, {})["mass"] = mass

    for spec in com_specs:
        side, joint, raw = _parse_link_target(spec, "--com")
        if side is None:
            raise ValueError(
                f"--com {spec!r}: name the side (left.{joint}=... / "
                f"right.{joint}=...) — CoMs mirror between the arms"
            )
        try:
            com = tuple(float(v) for v in raw.split(","))
        except ValueError:
            raise ValueError(f"--com {spec!r}: expected X,Y,Z in metres") from None
        if len(com) != 3 or not all(math.isfinite(v) for v in com):
            raise ValueError(f"--com {spec!r}: expected X,Y,Z in metres")
        for s in targets(side, spec, "--com"):
            out.setdefault(s, {}).setdefault(joint, {})["com"] = (
                com[0],
                com[1],
                com[2],
            )
    return out


def _keep_gravity(args: argparse.Namespace | None) -> bool:
    return bool(getattr(args, "keep_gravity", False))


def _warn_stock_gravity(
    sides: list[str], overrides: dict[str, dict[str, LinkOverride]]
) -> list[str]:
    """Tell the operator when a gripperless robot still runs the stock
    gripper's wrist_3 mass (and no ``--mass`` gives one): its own gravity
    comp isn't set, and every fit would run against the wrong load."""
    from ...robot.config import STOCK_GRAVITY_WARNING, stock_gravity_sides
    from ...settings import shared_axol_config

    try:
        cfg = shared_axol_config()
    except Exception:  # noqa: BLE001 - unreadable settings: nothing to judge
        return []
    stock = [
        side
        for side in stock_gravity_sides(cfg)
        if side in sides
        and "mass" not in overrides.get(side, {}).get(Joint.WRIST_3.value, {})
    ]
    if stock:
        mass = getattr(cfg, stock[0]).wrist_3.mass
        print("\n" + "!" * 72)
        print(
            "  ! " + STOCK_GRAVITY_WARNING.format(sides=" and ".join(stock), mass=mass)
        )
        print(
            "  ! Set it first (panel Advanced → Axol, or calibration.json), or pass "
            "--mass wrist_3=KG; Ctrl-C now to stop."
        )
        print("!" * 72 + "\n")
    return stock


def settings_link_overrides(sides: list[str]) -> dict[str, dict[str, LinkOverride]]:
    """The link masses / CoMs this robot's shared settings set (the panel's
    Advanced → Axol, ``~/.almond/settings.json``), per side and joint.

    Teleop and the SDK run the gravity model with these on top of the
    calibration file, but ``tune.factory`` builds its model from the file
    alone — so a hand-tuned gravity comp has to be handed to the fits, or
    ``fo`` and the load terms would be fitted against a model the robot
    never runs. Only the links the settings actually change are returned.
    """
    from ...settings import shared_axol_config

    shared = shared_axol_config()
    bare = AxolConfig()
    out: dict[str, dict[str, LinkOverride]] = {}
    for side in sides:
        for j in ARM_JOINTS:
            mine = getattr(getattr(shared, side), j.value)
            base = getattr(getattr(bare, side), j.value)
            link: LinkOverride = {}
            if not math.isclose(float(mine.mass), float(base.mass), abs_tol=1e-9):
                link["mass"] = float(mine.mass)
            if any(
                not math.isclose(float(a), float(b), abs_tol=1e-9)
                for a, b in zip(mine.com, base.com)
            ):
                link["com"] = (
                    float(mine.com[0]),
                    float(mine.com[1]),
                    float(mine.com[2]),
                )
            if link:
                out.setdefault(side, {})[j.value] = link
    return out


def merge_settings_overrides(
    overrides: dict[str, dict[str, LinkOverride]],
    from_settings: dict[str, dict[str, LinkOverride]],
    *,
    keep_gravity: bool,
) -> list[tuple[str, str]]:
    """Fold the panel settings' link masses / CoMs into ``overrides`` in place.

    ``--mass`` / ``--com`` always win. Under ``keep_gravity`` the settings'
    masses and CoMs are both taken as-is (nothing is fitted). Otherwise only
    their masses are: teleop runs the settings' mass on top of the
    calibration file, and the fit only identifies m·c, so every CoM must be
    fitted against that mass or the saved pair is wrong at runtime (a
    camera or heavier gripper entered in the panel would otherwise be
    dumped into the light wrist / elbow CoMs and rejected). A settings CoM
    is not taken as a seed: it would shadow the fitted CoM at runtime
    anyway, so those links are returned as ``(side, joint)`` for a warning.
    """
    shadowed: list[tuple[str, str]] = []
    for side_str, joints in from_settings.items():
        for joint_name, link in joints.items():
            given = overrides.get(side_str, {}).get(joint_name, {})
            if keep_gravity:
                taken: LinkOverride = dict(link)  # type: ignore[assignment]
            else:
                taken = {"mass": link["mass"]} if "mass" in link else {}
                # Even a --com seed is only fitted from: the settings CoM
                # still wins at runtime.
                if "com" in link:
                    shadowed.append((side_str, joint_name))
            if taken:
                overrides.setdefault(side_str, {})[joint_name] = {**taken, **given}
    return shadowed


def _joint_name(text: str) -> str:
    names = [j.value for j in _CAL_ORDER]
    if text not in names:
        # Not argparse ``choices``: the dashboard draws those as a dropdown,
        # which can only pick one joint.
        raise argparse.ArgumentTypeError(
            f"unknown joint {text!r}. Use one or more of: {', '.join(names)}"
        )
    return text


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``tune.factory`` subcommand."""
    p = subparsers.add_parser(
        "tune.factory",
        help="Factory calibration: friction + gravity for all 14 joints, "
        "saved locally and uploaded to the cloud by hub serial.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    p.add_argument(
        "--arms",
        choices=["both", "left", "right"],
        default="both",
        help="Which arm(s) to calibrate (default: both)",
    )
    p.add_argument(
        "--joints",
        nargs="+",
        type=_joint_name,
        default=None,
        metavar="JOINT",
        help="Sweep only these joints (default: all seven), always from the wrist "
        "to the shoulder. Use it to finish a run that stopped: the other joints "
        "keep their saved calibration. The held poses still run at the end.",
    )
    p.add_argument(
        "--one-arm-at-a-time",
        action="store_true",
        help="With --arms both, calibrate the left arm, then the right arm, "
        "instead of both together. Takes about twice as long.",
    )
    p.add_argument(
        "--left-channel",
        default=CAN_LEFT,
        metavar="IFACE",
        help=f"Left arm CAN interface (default: {CAN_LEFT})",
    )
    p.add_argument(
        "--right-channel",
        default=CAN_RIGHT,
        metavar="IFACE",
        help=f"Right arm CAN interface (default: {CAN_RIGHT})",
    )
    p.add_argument(
        "--profile",
        choices=("slow", "standard"),
        default="slow",
        help="slow (default): the slow-motion friction calibration of "
        "tune.friction --profile slow — the realtime core's friction law with "
        "load dependence and the Stribeck excess — plus gravity from its "
        "full-range passes (~6 min/joint). standard: the old 7-72 deg/s "
        "Coulomb + viscous sweep (quicker, no load or low-speed terms)",
    )
    p.add_argument(
        "--velocities",
        type=float,
        nargs="+",
        default=None,
        metavar="DEG_S",
        help="Sweep speeds in deg/s (default: slow 1 2 3 5 8 15 30; standard "
        "7.2 18 36 54 72). The gravity fit uses the full-range passes' "
        "averaged torques.",
    )
    p.add_argument(
        "--stribeck-gain",
        type=float,
        default=None,
        help="Stribeck share saved for every joint (slow profile; default 0.8 "
        "on shoulder_1, shoulder_2 and the elbow, 0 elsewhere and on "
        "RMD-X8-P20-150 shoulders)",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Write each joint's raw sweep samples to DIR/<side>-<joint>.csv "
        "(tune.friction --fit-csv re-fits them without moving anything)",
    )
    p.add_argument(
        "--hub-serial",
        default=None,
        metavar="SERIAL",
        help="Robot identity for the cloud upload (default: the attached "
        "Axol hub adapter's USB serial)",
    )
    p.add_argument(
        "--keep-gravity",
        action="store_true",
        help="Keep this robot's gravity model: every fit runs against the link "
        "masses / CoMs set in the panel's settings (Advanced → Axol) on top of "
        "the calibration file, and no CoM or mass is fitted or saved — friction, "
        "Stribeck and Fo only. For robots whose gravity comp was tuned by hand.",
    )
    p.add_argument(
        "--mass",
        action="append",
        default=[],
        metavar="[SIDE.]JOINT=KG",
        help="Link mass for a custom end-effector or wrist camera (repeatable), "
        "e.g. wrist_3=1.1 (both arms) or left.wrist_3=1.1. The gripper and "
        "anything mounted on it count as wrist_3. Overrides a mass set in the "
        "panel settings. Saved and uploaded with the calibration.",
    )
    p.add_argument(
        "--com",
        action="append",
        default=[],
        metavar="SIDE.JOINT=X,Y,Z",
        help="Starting link CoM in metres, that arm's URDF link frame "
        "(repeatable), e.g. left.wrist_3=-0.03,0,-0.14. The gravity fit "
        "refines it; it is uploaded as-is if the fit is rejected.",
    )
    p.add_argument(
        "--no-held-poses",
        dest="held_poses",
        action="store_false",
        help="Skip the last step: holding poses to fit the whole arm's gravity "
        "and check how accurately it holds a pose (about 5 min per arm).",
    )
    p.add_argument(
        "--held-poses-only",
        action="store_true",
        help="Skip the sweeps: only hold the poses, fit the whole arm's gravity "
        "and check how accurately it holds a pose (about 5 min).",
    )
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    """Run the full factory-calibration session."""
    document, sides = asyncio.run(_run(args))
    failed = _correct_motors(document, sides, _joint_order(args))
    _upload(document)
    if failed:
        raise SystemExit(
            f"Calibrated, but {' and '.join(failed)} could not be checked or "
            "corrected. See the messages above."
        )


def _correct_motors(
    document: dict[str, Any],
    sides: list[tuple[str, str]],
    order: tuple[Joint, ...] = _CAL_ORDER,
) -> list[str]:
    """Check the shoulder motors this run calibrated (``order``) and correct
    those that need it.

    Runs last, because a correction is measured on the gains the finished
    calibration gives the joint. Adds each result to ``document`` and returns
    the motors that failed.
    """
    failed: list[str] = []
    for side, channel in sides:
        for joint in MOTOR_JOINTS:
            if joint not in order:
                continue
            try:
                outcome = tune_joint(
                    joint, side == "left", channel, hub=document["hub_serial"]
                )
            except Exception as exc:  # noqa: BLE001 - the calibration is still uploaded
                outcome = Outcome(Result.FAILED, f"Stopped: {exc}")
            report_motor(side, joint, outcome)
            if outcome.result is Result.FAILED:
                failed.append(f"{side} {joint.value}")
            if outcome.interrupted:
                return failed
            saved = load_calibration(expected_hub_serial=document["hub_serial"])
            entry = saved[side].get(joint.value, {})
            if "motor_correction" in entry:
                document[side].setdefault(joint.value, {})["motor_correction"] = entry[
                    "motor_correction"
                ]
    return failed


def _note_unused_sweep_fit(
    exc: RuntimeError, args: argparse.Namespace | None = None
) -> None:
    """One link can't explain a load that is spread over several: the
    whole-arm fit from the held poses sets the gravity instead."""
    if args is None or getattr(args, "held_poses", True):
        print(
            "  Gravity: this joint's sweep alone can't tell which link the load "
            "is on. The held poses at the end will set it."
        )
    else:
        print(f"  ! Gravity not updated: {exc}")
        print("    Run without --no-held-poses to fit the whole arm's gravity.")


async def _calibrate_joint(
    motors: dict[Joint, JointFrameMotor],
    joint: Joint,
    is_left: bool,
    velocities_rad: list[float],
    hub_serial: str,
    args: argparse.Namespace | None = None,
    override: LinkOverride | None = None,
) -> dict[str, Any] | None:
    """Sweep one joint, fit friction + CoM, save both, return the entry.

    The config is re-read per joint so each fit sees the CoMs already saved
    by the more-distal joints of this same session. ``override`` holds the
    operator's custom-link numbers (already in the calibration file); they
    are kept in the returned entry even when a fit fails, so the cloud copy
    always carries them.
    """
    side_str = "left" if is_left else "right"
    resolved = AxolConfig().resolved()
    jc = getattr(resolved.left if is_left else resolved.right, joint.value)
    # Fixed calibration gains, not the production config's (see CAL_GAINS).
    kp, kd = CAL_GAINS[joint]
    print(f"\n{'=' * 60}")
    print(f"  {side_str} {joint.value}  (Kp={kp:g}  Kd={kd:g})")
    print(f"{'=' * 60}")

    # Shared sweep-safety geometry: base-collision caps, camera clearance,
    # and gravity-load poses (joints whose axis hangs vertical are posed so
    # gravity actually loads them). The clearance pose also feeds the
    # gravity model so the fit matches the pose the sweep ran at. Staged
    # ramps: proximal joints settle before the wrists rotate to their holds.
    other_targets, lo_default, hi_default, notes = sweep_safety(joint, is_left)
    for note in notes:
        print(f"  {note}")
    for stage in ramp_stages(other_targets):
        await _ramp_verified(motors, stage)

    if args is not None and args.profile == "slow":
        return await _calibrate_joint_slow(
            motors,
            joint,
            is_left,
            velocities_rad,
            hub_serial,
            args,
            jc,
            kp,
            kd,
            other_targets,
            lo_default,
            hi_default,
            override,
        )
    try:
        avg_samples, halfdiff_samples = await _identify_joint(
            motors[joint],
            joint,
            kp,
            kd,
            is_left,
            velocities_rad,
            lo_override=lo_default,
            hi_override=hi_default,
        )
    finally:
        # Park the joint and re-verify the whole arm at rest (returns the
        # clearance joints too) — all on impedance, every joint held.
        await _home_all(motors)

    def fit_and_save() -> dict[str, Any] | None:
        """Fit and save this joint. Runs in a thread, off the event loop."""
        # What the operator set must reach the cloud even if the fits fail.
        base: dict[str, Any] = {}
        if override:
            base["mass"] = jc.mass
            if "com" in override:
                base["com"] = list(override["com"])

        if len(avg_samples) < 8:
            print(f"  ! Too few samples on {joint.value} — skipping its fits.")
            return base or None

        friction_fit = _fit_friction_halfdiff(halfdiff_samples)

        q_bins = np.array([s[0] for s in avg_samples])
        tau_meas = np.array([s[1] for s in avg_samples])
        order = np.argsort(q_bins)
        q_bins, tau_meas = q_bins[order], tau_meas[order]
        gravity_fit = None
        if not _keep_gravity(args):
            try:
                gravity_fit = fit_com(q_bins, tau_meas, joint, is_left, other_targets)
            except RuntimeError as exc:
                # An implausible fit means bad sweep data — keep the CAD CoM but
                # don't lose the friction fit over it.
                _note_unused_sweep_fit(exc, args)

        com_fit = None
        if gravity_fit is not None:
            com_fit, fo, tau_before, tau_after = gravity_fit
            res_before = tau_meas - tau_before
            res_after = tau_meas - tau_after - fo
            rms_b = float(np.sqrt(np.mean((res_before - np.mean(res_before)) ** 2)))
            rms_a = float(np.sqrt(np.mean(res_after**2)))
            delta_mm = [(f - c) * 1000 for f, c in zip(com_fit, jc.com)]
            print(
                f"  CoM shift ({delta_mm[0]:+.1f}, {delta_mm[1]:+.1f}, "
                f"{delta_mm[2]:+.1f}) mm — shape residual "
                f"{rms_b:.4f} -> {rms_a:.4f} Nm RMS"
            )
        else:
            # No gravity signal (axis parallel to gravity) or rejected fit: CAD
            # CoM stays, Fo is the mean residual against the current model.
            fo_result = _compare_to_gravity_model(
                avg_samples, joint, is_left, other_targets
            )
            fo = fo_result if fo_result is not None else 0.0

        entry: dict[str, Any] = dict(base)
        if friction_fit is not None:
            fc, k, fv = friction_fit
            entry["friction"] = {
                "fc": round(fc, 4),
                "k": round(k, 2),
                "fv": round(fv, 4),
                "fo": round(fo, 4),
            }
            print(
                f"  Friction: Fc={fc:.4f} Nm  k={k:.2f}  Fv={fv:.4f} Nm·s/rad  "
                f"Fo={fo:+.4f} Nm"
            )
        else:
            print(f"  ! Friction fit failed on {joint.value} — not saving friction.")
        if com_fit is not None:
            entry["com"] = [round(v, 5) for v in com_fit]
            # Only m·c is identified: pin the mass the CoM was fitted against so
            # the pair stays consistent wherever the document is pulled.
            entry["mass"] = jc.mass

        if not entry:
            return None
        update_joint_calibration(
            side_str,
            joint.value,
            friction=entry.get("friction"),
            com=tuple(entry["com"]) if "com" in entry else None,
            mass=entry.get("mass"),
            hub_serial=hub_serial,
        )
        return entry

    # Off the event loop: with both arms running, a fit here must not stall
    # the other arm's host-paced moves.
    return await asyncio.to_thread(fit_and_save)


async def _park_joint(
    motors: dict[Joint, JointFrameMotor], joint: Joint, kp: float, kd: float
) -> None:
    """Park the swept joint and home the arm, every joint held on impedance.

    ``_home_all`` alone: a smooth ramp at ``_RAMP_SPEED`` with gravity fed
    forward, distal to proximal, so the swept joint parks before the
    clearance joints proximal to it. A fixed 4 s linear ramp to 0 used to
    run first — up to ~44 deg/s from a standing start with no velocity
    feedforward, which lurched the shoulders back from the far end of their
    sweeps (2026-10-07), and drove the elbow at its 0 hard stop.
    """
    await _home_all(motors)


async def _calibrate_joint_slow(
    motors: dict[Joint, JointFrameMotor],
    joint: Joint,
    is_left: bool,
    velocities_rad: list[float],
    hub_serial: str,
    args: argparse.Namespace,
    jc: Any,
    kp: float,
    kd: float,
    other_targets: dict[Joint, float],
    lo_default: float | None,
    hi_default: float | None,
    override: LinkOverride | None = None,
) -> dict[str, Any] | None:
    """The slow-profile sweep of one joint: runtime-law friction + Stribeck
    from every pass, gravity (CoM) from the full-range passes' averages.

    ``override`` is the operator's custom-link numbers, carried into the
    returned entry as in :func:`_calibrate_joint`."""
    from dataclasses import replace

    from ...robot.axol import arm_limits
    from ...tuning.friction_model import matched_samples

    side_str = "left" if is_left else "right"
    lo, hi = arm_limits(joint, is_left)
    lo = lo_default if lo_default is not None else lo
    hi = hi_default if hi_default is not None else hi
    lo, hi = lo + _SWEEP_MARGIN, hi - _SWEEP_MARGIN
    load_fn = sweep_load(joint, is_left, other_targets)
    print(
        f"  Slow profile: {len(velocities_rad)} speeds, about "
        f"{slow_profile_seconds(lo, hi, velocities_rad, load_fn) / 60:.0f} min"
    )
    raw_csv = None
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_csv = args.raw_dir / f"{side_str}-{joint.value}.csv"
    try:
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
            raw_csv,
        )
    finally:
        await _park_joint(motors, joint, kp, kd)

    def fit_and_save() -> dict[str, Any] | None:
        """Fit and save this joint. Runs in a thread, off the event loop."""
        # What the operator set must reach the cloud even if the fits fail.
        base: dict[str, Any] = {}
        if override:
            base["mass"] = jc.mass
            if "com" in override:
                base["com"] = list(override["com"])

        if len(rows["q"]) < 50:
            print(f"  ! Too few samples on {joint.value} — skipping its fits.")
            return base or None

        # Gravity: the averaged fwd/bwd torque of the passes that swept the whole
        # range (the windowed slow passes cover only part of it), pooled per bin.
        speeds = np.asarray(rows["speed"])
        groups = np.asarray(rows["group"])
        qs = np.asarray(rows["q"])
        full = np.zeros(len(qs), dtype=bool)
        for g in set(groups.tolist()):
            sel = groups == g
            if float(np.ptp(qs[sel])) > 0.8 * (hi - lo):
                full |= sel
        avg = matched_samples(
            speeds[full],
            np.asarray(rows["direction"])[full],
            qs[full],
            np.asarray(rows["tau"])[full],
            load_fn,
            groups[full],
        )
        com_fit = None
        fo = None
        if len(avg) >= 8 and not _keep_gravity(args):
            by_bin: dict[float, list[float]] = {}
            for smp in avg:
                by_bin.setdefault(round(smp.q, 6), []).append(smp.average)
            q_bins = np.array(sorted(by_bin))
            tau_meas = np.array([float(np.mean(by_bin[q])) for q in q_bins])
            try:
                gravity_fit = fit_com(q_bins, tau_meas, joint, is_left, other_targets)
            except RuntimeError as exc:
                _note_unused_sweep_fit(exc, args)
                gravity_fit = None
            if gravity_fit is not None:
                com_fit, fo, tau_before, tau_after = gravity_fit
                delta_mm = [(f - c) * 1000 for f, c in zip(com_fit, jc.com)]
                print(
                    f"  CoM shift ({delta_mm[0]:+.1f}, {delta_mm[1]:+.1f}, "
                    f"{delta_mm[2]:+.1f}) mm"
                )

        fit = fit_and_report(rows, joint, is_left, other_targets)
        if fit is None:
            print(f"  ! Friction fit failed on {joint.value} — not saving friction.")
            if com_fit is None:
                return base or None
        elif fo is not None:
            # fo against the corrected CoM, not the CAD one.
            fit = replace(fit, fo=float(fo))

        entry: dict[str, Any] = dict(base)
        stribeck = None
        if fit is not None:
            entry["friction"] = fit.friction_params()
            stribeck = stribeck_fields(
                fit, _stribeck_gain(args, joint, side_str, _motor_model(motors[joint]))
            )
            entry.update(stribeck)
        if com_fit is not None:
            entry["com"] = [round(v, 5) for v in com_fit]
            # Only m·c is identified: pin the mass the CoM was fitted against so
            # the pair stays consistent wherever the document is pulled.
            entry["mass"] = jc.mass
        try:
            update_joint_calibration(
                side_str,
                joint.value,
                friction=entry.get("friction"),
                stribeck=stribeck,
                com=tuple(entry["com"]) if "com" in entry else None,
                mass=entry.get("mass"),
                hub_serial=hub_serial,
            )
        except ValueError as exc:
            if stribeck is None:
                raise
            # A degenerate Stribeck fit must not cost the rest of a 1.5 h run:
            # save the joint without it (the coded default applies).
            print(f"  ! Not saving Stribeck on {joint.value}: {exc}")
            for field in stribeck:
                entry.pop(field, None)
            update_joint_calibration(
                side_str,
                joint.value,
                friction=entry.get("friction"),
                com=tuple(entry["com"]) if "com" in entry else None,
                mass=entry.get("mass"),
                hub_serial=hub_serial,
            )
        return entry

    # Off the event loop: with both arms running, a fit here must not stall
    # the other arm's host-paced moves.
    return await asyncio.to_thread(fit_and_save)


def _hold_pose_targets(joint: Joint, is_left: bool) -> list[dict[Joint, float]]:
    """The held poses of ``joint``'s sweep posture: every other joint where
    the sweep holds it, ``joint`` at :data:`_HOLD_FRACTIONS` of its range."""
    from ...robot.axol import arm_limits

    others, lo_cap, hi_cap, _notes = sweep_safety(joint, is_left)
    lo, hi = arm_limits(joint, is_left)
    lo = (lo_cap if lo_cap is not None else lo) + _SWEEP_MARGIN
    hi = (hi_cap if hi_cap is not None else hi) - _SWEEP_MARGIN
    base = {j: others.get(j, rest_target(j, is_left)) for j in ARM_JOINTS}
    return [{**base, joint: lo + f * (hi - lo)} for f in _HOLD_FRACTIONS]


def _approach(
    pose: dict[Joint, float], sign: float, is_left: bool
) -> dict[Joint, float]:
    """``pose`` with every joint moved ``_HOLD_APPROACH`` toward ``sign``,
    kept inside its limits (a joint against a limit approaches from one side)."""
    from ...robot.axol import arm_limits

    out = {}
    for j, q in pose.items():
        lo, hi = arm_limits(j, is_left)
        out[j] = min(
            max(q + sign * _HOLD_APPROACH, lo + _SWEEP_MARGIN), hi - _SWEEP_MARGIN
        )
    return out


async def _hold_and_read(
    motors: dict[Joint, JointFrameMotor], pose: dict[Joint, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Hold ``pose``, let the arm settle, then average every joint's
    position and torque. The holds are re-sent at ``_HOLD_HZ``: the torque
    comes back with each command's reply."""
    from ...tuning import cached_torque

    period = 1.0 / _HOLD_HZ
    q_sum = np.zeros(len(ARM_JOINTS))
    t_sum = np.zeros(len(ARM_JOINTS))
    n = 0
    steps_settle = int(_HOLD_SETTLE_S * _HOLD_HZ)
    steps = steps_settle + int(_HOLD_MEASURE_S * _HOLD_HZ)
    for i in range(steps):
        await _send_holds(motors, pose)
        if i >= steps_settle:
            q_sum += [motors[j].position for j in ARM_JOINTS]
            t_sum += [cached_torque(motors[j]) for j in ARM_JOINTS]
            n += 1
        await asyncio.sleep(period)
    return q_sum / n, t_sum / n


async def _collect_held_poses(
    motors: dict[Joint, JointFrameMotor], is_left: bool
) -> list[Any]:
    """Hold each sweep posture at a few points, from both sides.

    Only poses the sweeps already visited, reached the way the sweeps reach
    them (proximal joints first) and homed between postures. Returns
    :class:`~almond_axol.tuning.arm_gravity.HeldPose` records.
    """
    from ...tuning.arm_gravity import HeldPose

    poses = []
    for joint in _HOLD_GROUPS:
        targets = _hold_pose_targets(joint, is_left)
        others, *_ = sweep_safety(joint, is_left)
        try:
            for stage in ramp_stages(others):
                await _ramp_verified(motors, stage)
            for pose in targets:
                reads = []
                for sign in (1.0, -1.0):
                    await _ramp_verified(motors, _approach(pose, sign, is_left))
                    await _ramp_verified(motors, pose)
                    reads.append(await _hold_and_read(motors, pose))
                (q_hi, t_hi), (q_lo, t_lo) = reads
                if not (np.all(np.isfinite(t_hi)) and np.all(np.isfinite(t_lo))):
                    print(
                        f"  ! No torque reading at a {joint.value} pose, skipping it."
                    )
                    continue
                poses.append(
                    HeldPose(
                        q=(q_hi + q_lo) / 2,
                        tau=(t_hi + t_lo) / 2,
                        band=np.abs(t_hi - t_lo) / 2,
                        group=joint.value,
                    )
                )
        finally:
            await _home_all(motors)
        print(f"  Held {len(targets)} poses in the {joint.value} posture.")
    return poses


def _production_kp(side_str: str) -> np.ndarray:
    resolved = AxolConfig().resolved()
    arm = getattr(resolved, side_str)
    return np.array([float(getattr(arm, j.value).kp) for j in ARM_JOINTS])


def _report_accuracy(poses: list[Any], is_left: bool, side_str: str) -> bool:
    """Print the accuracy check; True when the gravity error is no larger
    than what friction can add."""
    from ...tuning.arm_gravity import accuracy

    kp = _production_kp(side_str)
    rows = accuracy(poses, is_left, AxolConfig(), kp)
    worst = max(rows, key=lambda r: r.tip_gravity_mm)
    band = max(r.tip_band_mm for r in rows)
    per_joint = np.max(np.abs([r.gravity_deg for r in rows]), axis=0)
    names = " ".join(f"{j.value}" for j in ARM_JOINTS)
    print("  Accuracy check (predicted from the held torques, at the running gains):")
    print(f"    worst joint error, degrees ({names}):")
    print("      " + " ".join(f"{v:.2f}" for v in per_joint))
    print(
        f"    gripper error from the gravity model: worst {worst.tip_gravity_mm:.1f} mm, "
        f"mean {float(np.mean([r.tip_gravity_mm for r in rows])):.1f} mm"
    )
    print(f"    friction can add up to {band:.1f} mm either way")
    # Friction alone can stop the arm anywhere inside its band, so a gravity
    # error smaller than that is as good as these poses can show.
    ok = worst.tip_gravity_mm <= max(_ACCURACY_OK_MM, band)
    if not ok:
        print(
            "  ! The gravity error is larger than friction explains. Check what is "
            "mounted on the wrist and its mass, then run tune.factory again."
        )
    return ok


async def _hold_phase(
    motors: dict[Joint, JointFrameMotor],
    is_left: bool,
    results: dict[str, dict[str, Any]],
    hub_serial: str,
    args: argparse.Namespace | None,
    overrides: dict[str, LinkOverride] | None = None,
) -> None:
    """Fit the whole arm's gravity from held poses, save it if it predicts
    better, then report how accurately the arm will hold a pose. A link
    mass the operator gave (``--mass`` or the panel settings) is kept."""
    from ...tuning.arm_gravity import fit_arm_gravity, summarize

    side_str = "left" if is_left else "right"
    print(
        f"\n  {side_str} arm: holding poses for the gravity fit and accuracy check ..."
    )
    poses = await _collect_held_poses(motors, is_left)
    if len(poses) < 6:
        print("  ! Too few held poses, skipping the whole-arm gravity fit.")
        return

    def fit_and_save() -> None:
        if not _keep_gravity(args):
            fixed = {
                Joint(name) for name, o in (overrides or {}).items() if "mass" in o
            }
            fit = fit_arm_gravity(poses, is_left, fixed_mass=fixed)
            for line in summarize(fit):
                print(line)
            if fit.accepted:
                for link in fit.changed():
                    com = tuple(round(v, 5) for v in link.com)
                    mass = round(link.mass, 4)
                    update_joint_calibration(
                        side_str,
                        link.joint.value,
                        com=com,  # type: ignore[arg-type]
                        mass=mass,
                        hub_serial=hub_serial,
                    )
                    entry = results.setdefault(link.joint.value, {})
                    entry["com"] = list(com)
                    entry["mass"] = mass
                _save_offsets(fit.offsets, is_left, results, hub_serial)
                print("  Whole-arm gravity fit saved.")
            else:
                print(f"  Whole-arm gravity fit not saved: {fit.reason}.")
        _report_accuracy(poses, is_left, side_str)

    await asyncio.to_thread(fit_and_save)


def _save_offsets(
    offsets: np.ndarray,
    is_left: bool,
    results: dict[str, dict[str, Any]],
    hub_serial: str,
) -> None:
    """Save each joint's fitted torque offset into its friction values: it
    and the gravity model were solved together, so they go together."""
    side_str = "left" if is_left else "right"
    arm = getattr(AxolConfig(), side_str)
    for joint, offset in zip(ARM_JOINTS, offsets):
        friction = asdict(getattr(arm, joint.value).friction)
        friction["fo"] = round(float(offset), 4)
        update_joint_calibration(
            side_str, joint.value, friction=friction, hub_serial=hub_serial
        )
        results.setdefault(joint.value, {})["friction"] = friction


def _joint_order(args: argparse.Namespace | None) -> tuple[Joint, ...]:
    """The joints to sweep, distal to proximal whatever order they came in."""
    if getattr(args, "held_poses_only", False):
        return ()
    names = getattr(args, "joints", None)
    if not names:
        return _CAL_ORDER
    return tuple(j for j in _CAL_ORDER if j.value in names)


def _fitted_gripper() -> str | None:
    """The gripper type in the robot's settings, ``None`` without grippers."""
    from ...settings import shared_axol_config

    try:
        cfg = shared_axol_config()
    except Exception as exc:  # noqa: BLE001 - calibration works without it
        print(f"  ! Could not read the gripper setting, leaving it off: {exc}")
        return None
    return cfg.gripper if cfg.has_gripper else None


async def _close_gripper(gripper: Motor, kind: str, is_left: bool) -> None:
    """Close the jaw and leave it held shut, so it can't swing or catch on
    anything during the sweeps.

    The motor keeps its last command, as the wrists do through a sweep. The
    grip is light (``_GRIPPER_HOLD_NM``): it is held for the whole run. A
    gripper that won't close is reported and left off, because the
    calibration doesn't depend on it.
    """
    side_str = "left" if is_left else "right"
    try:
        print(f"  Closing the {side_str} gripper ...")
        direction = gripper_close_direction(kind, is_left)
        await gripper.enable()
        await gripper.set_control_mode(ControlMode.IMPEDANCE)
        stop = await seek_gripper_stop(
            gripper,
            direction,
            side=side_str,
            nominal_stroke=_gripper_nominal_stroke(kind),
        )
        await gripper.set_impedance(
            stop + direction * _GRIPPER_HOLD_NM / _GRIPPER_CALIB_KP,
            0.0,
            _GRIPPER_CALIB_KP,
            _GRIPPER_CALIB_KD,
            0.0,
        )
    except Exception as exc:  # noqa: BLE001 - reported, the arm still calibrates
        print(
            f"  ! The {side_str} gripper did not close: {exc}. Calibration "
            "continues with that gripper off."
        )
        await _gripper_off(gripper, is_left)


async def _gripper_off(gripper: Motor, is_left: bool) -> None:
    try:
        await gripper.disable()
    except Exception as exc:  # noqa: BLE001 - must not mask the run's own error
        side_str = "left" if is_left else "right"
        print(f"  ! The {side_str} gripper motor did not turn off: {exc}")


async def _calibrate_arm(
    channel: str,
    is_left: bool,
    velocities_rad: list[float],
    results: dict[str, dict[str, Any]],
    hub_serial: str,
    args: argparse.Namespace | None = None,
    overrides: dict[str, LinkOverride] | None = None,
    turns: _ArmTurns | None = None,
) -> None:
    """Home the arm, calibrate its joints distal->proximal, park, disable.

    Populates ``results`` in place per completed joint so an interrupt
    mid-arm still leaves everything finished so far in the document (and
    already saved to the local calibration file). ``turns`` coordinates
    this arm with the other one when both run together.
    """
    side_str = "left" if is_left else "right"
    print(f"\n### {side_str.upper()} ARM ({channel}) ###")
    async with CanBus(channel) as bus:
        raw_motors = {j: Motor(bus, j) for j in ARM_JOINTS}
        await asyncio.gather(*[m.enable() for m in raw_motors.values()])
        note_motor_models(side_str, raw_motors)
        motors = await joint_frame_motors(raw_motors, is_left)
        # Every joint on impedance and held where it is before anything moves.
        await _enter_impedance_hold(motors)
        kind = _fitted_gripper()
        gripper = Motor(bus, Joint.GRIPPER) if kind is not None else None
        try:
            if gripper is not None and kind is not None:
                await _close_gripper(gripper, kind, is_left)
            print("  Homing all joints to rest (distal to proximal) ...")
            await _home_all(motors)
            for joint in _joint_order(args):
                if turns is not None:
                    await turns.before(side_str, joint)
                entry = await _calibrate_joint(
                    motors,
                    joint,
                    is_left,
                    velocities_rad,
                    hub_serial,
                    args,
                    (overrides or {}).get(joint.value),
                )
                if entry:
                    results[joint.value] = entry
                if turns is not None:
                    turns.after(side_str, joint)
            if args is None or getattr(args, "held_poses", True):
                if turns is not None:
                    await turns.before_holds(side_str)
                await _hold_phase(motors, is_left, results, hub_serial, args, overrides)
        finally:
            print("  Returning to rest and disabling ...")
            try:
                await _home_all(motors)
            except Exception as exc:  # noqa: BLE001 - reported, arm keeps holding
                print(f"  ! return to rest did not complete: {exc}")
            # Disables only at rest: a joint off rest would fall.
            await _safe_torque_off(motors)
            if gripper is not None:
                await _gripper_off(gripper, is_left)


async def _calibrate_both_arms(
    sides: list[tuple[str, str]],
    velocities_rad: list[float],
    document: dict[str, Any],
    serial: str,
    args: argparse.Namespace,
    overrides: dict[str, dict[str, LinkOverride]],
) -> None:
    """Calibrate both arms at the same time, taking turns on the solo joints.

    Each output line starts with its arm. If either arm fails, the other is
    cancelled, both return to rest and turn off (each arm's own cleanup),
    and the first error is raised.
    """
    turns = _ArmTurns(_joint_order(args))

    async def one_arm(side_str: str, channel: str) -> None:
        _ARM_LABEL.set(f"{side_str.capitalize():<5} | ")
        side_results: dict[str, dict[str, Any]] = {}
        document[side_str] = side_results
        await _calibrate_arm(
            channel,
            side_str == "left",
            velocities_rad,
            side_results,
            serial,
            args,
            overrides.get(side_str, {}),
            turns,
        )

    stdout = sys.stdout
    sys.stdout = _LabelledOutput(stdout)
    tasks = [asyncio.create_task(one_arm(side, channel)) for side, channel in sides]
    try:
        # Raises the first failure, as the one-arm-at-a-time path would.
        await asyncio.gather(*tasks)
    except BaseException:
        # Stop the other arm too, and wait for it to return to rest. A stop
        # (Ctrl-C) has already cancelled both: a second cancel would land in
        # the arm's own cleanup and leave its motors on.
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        sys.stdout.flush()
        sys.stdout = stdout


async def _run(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Fit friction and gravity. Returns the results and the arms that finished."""
    serial = args.hub_serial or hub_serial()
    if serial is None:
        raise SystemExit(
            "No Axol hub identity detected — attach the robot's hub or pass "
            "--hub-serial before starting factory calibration."
        )
    if not args.hub_serial:
        await identify_attached(serial, args.left_channel, args.right_channel)

    if args.velocities is None:
        args.velocities = (
            SLOW_VELOCITIES_DEG if args.profile == "slow" else DEFAULT_VELOCITIES_DEG
        )
    if getattr(args, "held_poses_only", False) and (
        getattr(args, "joints", None) or not getattr(args, "held_poses", True)
    ):
        raise SystemExit(
            "ERROR: --held-poses-only can't be used with --joints or --no-held-poses."
        )
    velocities_rad = [math.radians(v) for v in args.velocities]
    sides = {
        "both": [("left", args.left_channel), ("right", args.right_channel)],
        "left": [("left", args.left_channel)],
        "right": [("right", args.right_channel)],
    }[args.arms]
    try:
        overrides = parse_link_overrides(
            args.mass, args.com, [side for side, _ in sides]
        )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}")
    side_names = [side for side, _ in sides]
    try:
        from_settings = settings_link_overrides(side_names)
    except Exception as exc:  # noqa: BLE001 - an unreadable settings file
        if args.keep_gravity:
            raise SystemExit(
                f"ERROR: --keep-gravity could not read the shared settings: {exc}"
            )
        from_settings = {}
    shadowed = merge_settings_overrides(
        overrides, from_settings, keep_gravity=args.keep_gravity
    )

    creds = supabase_credentials()
    order = _joint_order(args)
    swept = "all joints" if order == _CAL_ORDER else ", ".join(j.value for j in order)
    swept = swept or "held poses only"
    print(f"\nAxol factory calibration — friction + gravity, {swept}")
    together = len(sides) == 2 and not getattr(args, "one_arm_at_a_time", False)
    arms = ", ".join(s for s, _ in sides)
    if together:
        arms += " together"
        if _SOLO_JOINTS & set(order):
            arms += " (shoulder_3 one arm at a time)"
    print(f"  Arms: {arms}")
    print(
        f"  Profile: {args.profile} — velocities "
        f"{[round(v, 1) for v in args.velocities]} deg/s"
    )
    print(f"  Robot ID: {cloud_name(serial)}")
    _warn_stock_gravity(side_names, overrides)
    if args.keep_gravity:
        print(
            "  Gravity: kept — fits run against this robot's model "
            "(calibration + panel settings); no CoM or mass is fitted or saved."
        )
    elif shadowed:
        links = ", ".join(f"{s} {j}" for s, j in shadowed)
        print(
            f"  ! The panel settings set the center of mass of {links}. Axol uses "
            "those, not the values this run fits there. Pass --keep-gravity to "
            "keep the settings, or clear them under General settings → Advanced."
        )
    if creds is None:
        print(
            "  Supabase: no write key (AXOL_SUPABASE_KEY, plus "
            "AXOL_SUPABASE_URL if not baked in) — results will be saved "
            "locally only."
        )
    # Write the custom-link numbers first: every sweep's fit (proximal
    # joints carry the end-effector too) reads them back from the file.
    for side_str, joints in overrides.items():
        for joint_name, override in joints.items():
            com = override.get("com")
            update_joint_calibration(
                side_str,
                joint_name,
                mass=override.get("mass"),
                com=com,
                hub_serial=serial,
            )
            shown = ", ".join(
                f"{k}={v}"
                for k, v in (("mass", override.get("mass")), ("com", com))
                if v is not None
            )
            print(f"  Custom link: {side_str} {joint_name} {shown}")

    document: dict[str, Any] = {"version": 1, "hub_serial": serial}
    finished: list[tuple[str, str]] = []
    try:
        # On Jelly, hold the wheels so the base can't roll under the sweeps
        # and skew the friction and gravity fits.
        async with held_wheels(lambda line: print(f"  {line}"), wheels_config()):
            if together:
                await _calibrate_both_arms(
                    sides, velocities_rad, document, serial, args, overrides
                )
                finished = list(sides)
            else:
                for side_str, channel in sides:
                    side_results: dict[str, dict[str, Any]] = {}
                    document[side_str] = side_results
                    await _calibrate_arm(
                        channel,
                        side_str == "left",
                        velocities_rad,
                        side_results,
                        serial,
                        args,
                        overrides.get(side_str, {}),
                    )
                    finished.append((side_str, channel))
    except WheelsNotStarted as exc:
        raise SystemExit(
            f"Jelly's wheels didn't start ({exc}), so Jelly could roll during "
            "calibration. Nothing moved. Check that Jelly is on, then run "
            "factory calibration again."
        ) from exc
    except KeyboardInterrupt:
        print("\n  Interrupted — keeping what completed.")
        finished = []
    return document, finished


def _upload(document: dict[str, Any]) -> None:
    """Say what was calibrated and add it to the cloud, if this computer may."""
    serial = document["hub_serial"]
    creds = supabase_credentials()
    n = sum(len(document.get(s, {})) for s in ("left", "right"))
    print(f"\n{'=' * 60}")
    print(f"  Calibrated {n} joints; saved to {CALIBRATION_PATH}")

    if creds is None:
        print("  Skipped cloud upload (no Supabase credentials).")
        return
    if n == 0:
        print("  Nothing calibrated — skipping cloud upload.")
        return
    # Merge over what the cloud already has, so a one-arm run doesn't wipe
    # the other arm's stored data.
    try:
        existing = fetch_calibration(serial) or {}
        merged = merge_cloud_document(existing, document, serial)
        push_calibration(creds, serial, merged)
        print(f"  Uploaded to Supabase as {cloud_name(serial)}.")
    except RuntimeError as exc:
        print(f"  ! Cloud upload failed: {exc}")
        print("    The local calibration is saved; re-run the upload later.")
