"""
axol tune.gravity-refit

Refit each arm's gravity model from the settles logged in normal use. No
motion: it reads ``~/.almond/settle_samples.jsonl``.

After a planned move from the page or the agent, Axol settles the arm on
its target and logs how far it had to correct each joint. That correction
times the joint's stiffness is the torque the gravity model left out at
that pose. With enough poses this fits every link's mass and centre of
mass at once, like the last step of ``axol tune.factory``. Only settles
logged since the calibration file last changed are used, so every sample
ran the same model. The fit is saved only with ``--save``, and only when it
predicts poses it wasn't fitted on better than the current model.

Examples:
    axol tune.gravity-refit            # report only
    axol tune.gravity-refit --save     # save an improvement
"""

from __future__ import annotations

import argparse

import numpy as np

from ...constants import ARM_JOINTS
from ...jog import settle_log
from ...robot.calibration import CALIBRATION_PATH, update_joint_calibration
from ...robot.config import AxolConfig
from ...robot.gravity import GravityCompensator
from ...tuning.arm_gravity import HeldPose, fit_arm_gravity, summarize

MIN_SAMPLES = 20


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "tune.gravity-refit",
        help="Refit the arms' gravity model from the settles logged in normal "
        "use (no motion).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    p.add_argument("--save", action="store_true", help="Save a fit that improves.")
    p.add_argument(
        "--arms", choices=["both", "left", "right"], default="both", help="Which arms"
    )
    p.set_defaults(func=run)


def samples(records: list[dict], side: str, cfg: AxolConfig) -> list[HeldPose]:
    """One :class:`HeldPose` per logged settle of ``side``: the torque the
    arm needed there is the model's plus ``kp`` times the correction."""
    is_left = side == "left"
    arm = getattr(cfg.resolved(), side)
    kp = np.array([float(getattr(arm, j.value).kp) for j in ARM_JOINTS])
    fo = np.array([float(getattr(arm, j.value).friction.fo) for j in ARM_JOINTS])
    sl = slice(0, 7) if is_left else slice(7, 14)
    gc = GravityCompensator(cfg)
    out = []
    for i, record in enumerate(r for r in records if side in r.get("arms", ())):
        q = np.asarray(record["target"], np.float64)[sl]
        offset = np.asarray(record["offset"], np.float64)[sl]
        tau = gc.gravity_arm(q, is_left=is_left) + fo + kp * offset
        out.append(HeldPose(q=q, tau=tau, band=np.zeros(7), group=str(i % 4)))
    return out


def run(args: argparse.Namespace) -> None:
    since = CALIBRATION_PATH.stat().st_mtime if CALIBRATION_PATH.is_file() else 0.0
    records = settle_log.read(since=since)
    cfg = AxolConfig()
    sides = ["left", "right"] if args.arms == "both" else [args.arms]
    print(f"Settles logged since the calibration last changed: {len(records)}")
    saved = False
    for side in sides:
        poses = samples(records, side, cfg)
        print(f"\n{side} arm: {len(poses)} settles")
        if len(poses) < MIN_SAMPLES:
            print(
                f"  Not enough yet (need {MIN_SAMPLES}). Move the arm to more "
                "poses from the page or the agent, then run this again."
            )
            continue
        # The settles carry one-sided friction, which would end up in the
        # motors' torque offsets: keep the ones tune.factory measured.
        fit = fit_arm_gravity(poses, side == "left", cfg, fit_offsets=False)
        for line in summarize(fit):
            print(line)
        if not fit.accepted:
            print(f"  Not saved: {fit.reason}.")
            continue
        if not args.save:
            print("  Run again with --save to keep it.")
            continue
        for link in fit.changed():
            update_joint_calibration(
                side,
                link.joint.value,
                com=tuple(round(v, 5) for v in link.com),  # type: ignore[arg-type]
                mass=round(link.mass, 4),
            )
        saved = True
        print("  Saved.")
    if saved:
        print("\nRestart Teleop to use the new gravity model.")
