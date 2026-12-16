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

About 1.5 h for both arms on the slow profile (~6 min per joint).

A stopped run resumes. Every joint that finishes is written to a checkpoint
beside the calibration file, so ``--resume`` picks the run up at the joint it
stopped on instead of sweeping the finished ones again. Resuming is only
sound when the joints already fitted were fitted under the same conditions --
each arm runs distal to proximal so that a proximal joint's gravity fit sees
the distal CoMs this run saved -- so ``--resume`` refuses, and says why,
unless the robot, the arms, the profile, the sweep speeds, the Stribeck
share, the gravity policy and the link masses and CoMs all match, the
finished joints' fits are still in the calibration file, and the stop was
recent. A run that finishes clears its checkpoint.

Examples:
    axol tune.factory                       # both arms, slow profile
    axol tune.factory --resume              # pick up a stopped run
    axol tune.factory --arms left           # one arm only
    axol tune.factory --profile standard --velocities 18 36   # the old, quick sweep
    axol tune.factory --mass wrist_3=1.1    # custom gripper on both arms
    axol tune.factory --mass left.wrist_3=1.1 --com left.wrist_3=-0.03,0,-0.14
"""

import argparse
import asyncio
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from ...constants import ARM_JOINTS, CAN_LEFT, CAN_RIGHT
from ...motor import CanBus, Joint, Motor
from ...robot.calibration import (
    CALIBRATION_PATH,
    load_calibration,
    update_joint_calibration,
)
from ...robot.calibration_cloud import (
    fetch_calibration,
    push_calibration,
    supabase_credentials,
)
from ...robot.config import AxolConfig
from ...robot.motor_models import note_motor_models
from ...tuning import (
    JointFrameMotor,
    joint_frame_motors,
    ramp_stages,
    sweep_safety,
)
from ...tuning import factory_checkpoint as checkpoints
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
    _stribeck_gain,
    fit_and_report,
    slow_profile_seconds,
    stribeck_fields,
    sweep_load,
)
from .gravity import fit_com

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


def merge_cloud_document(
    existing: dict[str, Any], document: dict[str, Any], hub_serial: str
) -> dict[str, Any]:
    """Merge this session's results over the stored cloud document.

    Per joint and per field, like the local calibration file: a one-arm run
    keeps the other arm, and a joint whose gravity fit was rejected this
    time keeps its previously uploaded ``com`` / ``mass``.
    """
    merged: dict[str, Any] = {"version": 1, "hub_serial": hub_serial}
    for s in _SIDES:
        old = existing.get(s)
        new = document.get(s)
        side_doc = dict(old) if isinstance(old, dict) else {}
        if isinstance(new, dict):
            for joint, entry in new.items():
                prev = side_doc.get(joint)
                if (
                    isinstance(prev, dict)
                    and "stribeck_dfs" in entry
                    and "stribeck_gain" not in entry
                ):
                    # A fit saved without a gain replaces the stored fit's
                    # gain too (see update_joint_calibration).
                    prev = {k: v for k, v in prev.items() if k != "stribeck_gain"}
                side_doc[joint] = (
                    {**prev, **entry} if isinstance(prev, dict) else dict(entry)
                )
        if side_doc:
            merged[s] = side_doc
    return merged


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
        "--resume",
        action="store_true",
        help="Pick up a run that stopped, skipping the joints it finished. The "
        "run must be the same one: same robot, same arms, same profile, same "
        "sweep speeds, same link masses and centres of mass, and its fits must "
        "still be in this robot's calibration. Anything else, or a stop more "
        f"than {int(checkpoints.RESUME_MAX_AGE_H)} hours ago, and the run "
        "refuses to resume and says why",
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
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    """Run the full factory-calibration session."""
    asyncio.run(_run(args))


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
            print(f"  ! Gravity fit rejected: {exc}")
            print(
                "    Keeping this joint's current gravity values. A few rejected "
                "joints are normal, mostly elbow and wrist_1."
            )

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
            print(f"  ! Gravity fit rejected: {exc}")
            print(
                "    Keeping this joint's current gravity values. A few rejected "
                "joints are normal, mostly elbow and wrist_1."
            )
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


async def _calibrate_arm(
    channel: str,
    is_left: bool,
    velocities_rad: list[float],
    results: dict[str, dict[str, Any]],
    hub_serial: str,
    args: argparse.Namespace | None = None,
    overrides: dict[str, LinkOverride] | None = None,
    checkpoint: checkpoints.Checkpoint | None = None,
    skip: Sequence[str] = (),
) -> None:
    """Home the arm, calibrate all 7 joints distal->proximal, park, disable.

    Populates ``results`` in place per completed joint so an interrupt
    mid-arm still leaves everything finished so far in the document (and
    already saved to the local calibration file). Each one is noted in
    ``checkpoint`` as it finishes, so ``--resume`` can carry on from there.

    ``skip`` names the joints a stopped run already finished. They keep
    their saved fits, which the joints proximal to them sweep against, as
    they would have in one uninterrupted run.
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
        try:
            print("  Homing all joints to rest (distal to proximal) ...")
            await _home_all(motors)
            for joint in _CAL_ORDER:
                if joint.value in skip:
                    print(
                        f"  {joint.value}: calibrated by the stopped run "
                        "— skipping its sweep."
                    )
                    continue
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
                if checkpoint is not None:
                    checkpoints.record(checkpoint, side_str, joint.value, entry)
        finally:
            print("  Returning to rest and disabling ...")
            try:
                await _home_all(motors)
            except Exception as exc:  # noqa: BLE001 - reported, arm keeps holding
                print(f"  ! return to rest did not complete: {exc}")
            # Disables only at rest: a joint off rest would fall.
            await _safe_torque_off(motors)


async def _run(args: argparse.Namespace) -> None:
    serial = args.hub_serial or hub_serial()
    if serial is None:
        raise SystemExit(
            "No Axol hub identity detected — attach the robot's hub or pass "
            "--hub-serial before starting factory calibration."
        )

    if args.velocities is None:
        args.velocities = (
            SLOW_VELOCITIES_DEG if args.profile == "slow" else DEFAULT_VELOCITIES_DEG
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
    print("\nAxol factory calibration — friction + gravity, all joints")
    print(f"  Arms: {', '.join(s for s, _ in sides)}")
    print(
        f"  Profile: {args.profile} — velocities "
        f"{[round(v, 1) for v in args.velocities]} deg/s"
    )
    print(f"  Robot id (hub serial): {serial or 'not detected'}")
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
    inputs = checkpoints.RunInputs(
        hub_serial=serial,
        arms=args.arms,
        profile=args.profile,
        velocities_deg=tuple(float(v) for v in args.velocities),
        stribeck_gain=args.stribeck_gain,
        keep_gravity=bool(args.keep_gravity),
        overrides={s: dict(j) for s, j in overrides.items()},
    )
    checkpoint = (
        _resumed_checkpoint(inputs, serial)
        if getattr(args, "resume", False)
        else _fresh_checkpoint(inputs)
    )

    # Write the custom-link numbers first: every sweep's fit (proximal
    # joints carry the end-effector too) reads them back from the file. A
    # resumed run leaves alone what a finished joint saved over them (its
    # fitted CoM replaced the --com seed, as in one uninterrupted run).
    for side_str, joints in overrides.items():
        for joint_name, override in joints.items():
            fitted = checkpoint.entries_on(side_str).get(joint_name, {})
            com = None if "com" in fitted else override.get("com")
            mass = None if "mass" in fitted else override.get("mass")
            if com is None and mass is None:
                continue
            update_joint_calibration(
                side_str,
                joint_name,
                mass=mass,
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
    carried = 0
    try:
        for side_str, channel in sides:
            # A resumed run's finished fits go in the document as well, so
            # the upload carries the whole run, not just the part after it.
            side_results = checkpoint.entries_on(side_str)
            carried += len(side_results)
            document[side_str] = side_results
            skip = checkpoint.finished_on(side_str)
            if all(j.value in skip for j in _CAL_ORDER):
                print(
                    f"\n### {side_str.upper()} ARM ({channel}) ###\n"
                    "  Every joint calibrated by the stopped run — not moving it."
                )
                continue
            await _calibrate_arm(
                channel,
                side_str == "left",
                velocities_rad,
                side_results,
                serial,
                args,
                overrides.get(side_str, {}),
                checkpoint,
                skip,
            )
    except KeyboardInterrupt:
        print("\n  Interrupted — keeping what completed.")
        print("  Run `axol tune.factory --resume` with the same options to finish.")
    else:
        checkpoints.clear()

    n = sum(len(document.get(s, {})) for s in ("left", "right"))
    print(f"\n{'=' * 60}")
    print(f"  Calibrated {n} joints; saved to {CALIBRATION_PATH}")
    if carried:
        print(f"  ({carried} of them from the stopped run this one resumed)")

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
        print(f"  Uploaded to Supabase as {serial}.")
    except RuntimeError as exc:
        print(f"  ! Cloud upload failed: {exc}")
        print("    The local calibration is saved; re-run the upload later.")


def _fresh_checkpoint(inputs: checkpoints.RunInputs) -> checkpoints.Checkpoint:
    """A new run's checkpoint; says so when it replaces a stopped run's."""
    try:
        stopped = checkpoints.read()
    except checkpoints.CheckpointError:
        stopped = None
    if stopped is not None and stopped.total_finished():
        print(
            f"  A stopped run finished {stopped.total_finished()} joints; this "
            "run starts over and replaces its checkpoint (--resume continues it)."
        )
    # Replace it now, not at the first finished joint: a stop before then
    # must not leave the old run's checkpoint looking resumable.
    checkpoint = checkpoints.start(inputs)
    checkpoints.write(checkpoint)
    return checkpoint


def _resumed_checkpoint(
    inputs: checkpoints.RunInputs, serial: str
) -> checkpoints.Checkpoint:
    """The stopped run's checkpoint, or exit naming why it cannot resume."""
    try:
        stopped = checkpoints.read()
    except checkpoints.CheckpointError as exc:
        raise SystemExit(
            f"ERROR: --resume cannot read the stopped run's checkpoint: {exc}. "
            "Run without --resume to start over."
        )
    if stopped is None or not stopped.total_finished():
        raise SystemExit(
            "ERROR: --resume found no stopped run to pick up "
            f"({checkpoints.CHECKPOINT_PATH}). Run without --resume."
        )
    saved = load_calibration(expected_hub_serial=serial)
    reasons = checkpoints.blockers(stopped, inputs, saved)
    if reasons:
        lines = "\n".join(f"  - {r}" for r in reasons)
        raise SystemExit(
            f"ERROR: --resume refuses to pick up the stopped run:\n{lines}\n"
            "Run without --resume to calibrate every joint again."
        )
    print(f"  Resuming the run started {stopped.started_at}:")
    for side in _SIDES:
        done = stopped.finished_on(side)
        if done:
            print(f"    {side}: {', '.join(done)} already done")
    return stopped
