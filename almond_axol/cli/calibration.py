"""
axol calibration.pull / calibration.push

Fetch this robot's factory calibration (friction + gravity, all joints —
including link masses, so a custom gripper's weight comes along — written by
``axol tune.factory``) from the cloud and cache it locally.

The robot is identified by an ID made from its arm motors, so the calibration
follows it to another hub or computer. Both arms must be powered. A robot
calibrated before the ID is found by its hub's USB serial. The fetched document is written to
``~/.almond/factory_calibration.json``, which every ``AxolConfig`` overlays
between the coded defaults and the local calibration file:

    coded config  <-  factory calibration (this cache)  <-  calibration.json

so anything you later tune locally (``tune.friction --save``, ``tune.pid
--save``, ...) still wins over the factory values.

No credentials needed — the calibration objects live in a public bucket
(``axol can.setup`` also runs this pull automatically at the end of setup).

``calibration.push`` goes the other way: it uploads this machine's local
calibration file (``~/.almond/calibration.json`` — everything ``tune.friction``,
``tune.gravity``, ``tune.pid``, ``tune.motor`` and ``motion``-side tools saved on this robot)
to the cloud under the robot's ID, merged per joint and per field over what is
already stored there, so a robot calibrated joint by joint needs no re-run of
``tune.factory`` to share its values. It needs the Supabase write key
(``AXOL_SUPABASE_KEY``, as ``tune.factory`` does).

Examples:
    axol calibration.pull
    axol calibration.pull --hub-serial 004800345542501420373234
    axol calibration.push --dry-run
    axol calibration.push
"""

import argparse
import asyncio
from pathlib import Path
from typing import Any

from ..constants import ARM_JOINTS
from ..robot.calibration import (
    CALIBRATION_PATH,
    load_calibration,
    save_factory_calibration,
)
from ..robot.calibration_cloud import (
    cloud_name,
    fetch_calibration,
    merge_cloud_document,
    push_calibration,
    supabase_credentials,
)
from ..robot.robot_id import identify_attached
from .can.setup import hub_serial


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``calibration.pull`` subcommand."""
    p = subparsers.add_parser(
        "calibration.pull",
        help="Fetch this robot's calibration into the local cache.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    p.add_argument(
        "--hub-serial",
        default=None,
        metavar="SERIAL",
        help="Robot identity (default: the attached Axol hub adapter's USB serial)",
    )
    p.set_defaults(func=run)

    u = subparsers.add_parser(
        "calibration.push",
        help="Upload this robot's local calibration file to the cloud, "
        "merged per joint over what is stored there.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    u.add_argument(
        "--hub-serial",
        default=None,
        metavar="SERIAL",
        help="Robot identity (default: the attached Axol hub adapter's USB serial)",
    )
    u.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be uploaded without uploading",
    )
    u.set_defaults(func=run_push)

    d = subparsers.add_parser(
        "calibration.head-depth",
        help="Correct the head camera's depth from the last camera calibration, "
        "without the robot moving.",
    )
    d.add_argument(
        "--package",
        type=Path,
        default=None,
        metavar="DIR",
        help="The calibration's folder (default: the calibration in use)",
    )
    d.add_argument(
        "--remove",
        action="store_true",
        help="Go back to the camera's factory calibration",
    )
    d.set_defaults(func=run_head_depth)


def run_head_depth(args: argparse.Namespace) -> None:
    """Measure and save the head camera's depth correction, or remove it."""
    import json

    from ..camera_calibration.file import DEFAULT_PATH
    from ..zed import stereo_fit

    folder = args.package
    try:
        saved = json.loads(DEFAULT_PATH.read_text())
    except (OSError, ValueError):
        saved = {}
    if args.remove:
        serials = [
            t.get("camera_serial")
            for t in saved.get("transforms", [])
            if t.get("child") == "head_camera_left_optical"
        ]
        if not serials or serials[0] is None:
            raise SystemExit("No camera calibration names this robot's head camera.")
        had = stereo_fit.remove(int(serials[0]))
        print(
            "Correction removed. Restart Teleop to use the factory calibration."
            if had
            else "The head camera already uses its factory calibration."
        )
        return
    if folder is None:
        if not saved.get("package"):
            raise SystemExit(
                "No camera calibration found. Run `axol calibration.cameras` first."
            )
        folder = Path(saved["package"])
    try:
        pair, result = stereo_fit.measure_package(folder)
    except stereo_fit.StereoFitError as exc:
        raise SystemExit(str(exc)) from exc
    path = stereo_fit.save(pair, result, source=folder.name)
    print(
        f"Distance error at the board: {100 * result.before.distance_error:+.2f}% "
        f"with the factory calibration, {100 * result.after.distance_error:+.2f}% "
        f"corrected.\nSaved {path}. Restart Teleop to use it."
    )


def _identified(args: argparse.Namespace) -> str:
    """The hub's serial, with the robot on it read from its motors."""
    if args.hub_serial:
        return args.hub_serial
    serial = hub_serial()
    if serial is None:
        raise SystemExit(
            "No Axol hub adapter detected — plug the robot in (or pass "
            "--hub-serial) so its calibration can be found."
        )
    if asyncio.run(identify_attached(serial)) is None:
        print(
            "! The motors did not all answer, so Axol is identified by its hub. "
            "Turn on both arms and run this again to use the robot's ID."
        )
    return serial


def run_push(args: argparse.Namespace) -> None:
    """Upload the local calibration file for this robot."""
    push_local(_identified(args), dry_run=args.dry_run)


def push_local(serial: str, *, dry_run: bool = False) -> None:
    """Merge the local calibration file into the robot's stored document."""
    local = load_calibration(CALIBRATION_PATH, expected_hub_serial=serial)
    name = cloud_name(serial)
    if not any(local.get(s) for s in ("left", "right")):
        raise SystemExit(
            f"No calibration for {name} in {CALIBRATION_PATH} — nothing to push."
        )
    try:
        cloud = fetch_calibration(serial)
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: could not read the stored calibration: {exc}")
    merged = merge_cloud_document(cloud or {}, local, serial)
    print(f"Calibration for {name} ({CALIBRATION_PATH}):")
    _summarize(merged)
    if dry_run:
        print("\n(dry run — nothing uploaded)")
        return
    creds = supabase_credentials()
    if creds is None:
        raise SystemExit(
            "No Supabase write key (AXOL_SUPABASE_KEY, plus AXOL_SUPABASE_URL "
            "if not baked in) — cannot upload."
        )
    try:
        push_calibration(creds, serial, merged)
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: {exc}")
    print(f"\nUploaded as {name}. Any computer Axol starts on downloads it.")


def _summarize(document: dict[str, Any]) -> None:
    for side in ("left", "right"):
        joints = document.get(side)
        if not isinstance(joints, dict) or not joints:
            print(f"  {side}: (no data)")
            continue
        parts = []
        for j in ARM_JOINTS:
            entry = joints.get(j.value)
            if not isinstance(entry, dict):
                continue
            tags = [
                t
                for t, k in (
                    ("friction", "friction"),
                    ("stribeck", "stribeck_dfs"),
                    ("mass", "mass"),
                    ("com", "com"),
                    ("gains", "kp"),
                    ("motor correction", "motor_correction"),
                )
                if entry.get(k) is not None
            ]
            parts.append(f"{j.value} ({'+'.join(tags)})" if tags else j.value)
        print(f"  {side}: {', '.join(parts) if parts else '(no data)'}")


def run(args: argparse.Namespace) -> None:
    """Fetch and cache the factory calibration for this robot."""
    serial = _identified(args)
    name = cloud_name(serial)
    print(f"Fetching the calibration of {name} ...")
    try:
        document = fetch_calibration(serial)
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: {exc}")
    if document is None:
        # Scope the empty cache to this robot so values cached for a previous
        # Axol can never survive a confirmed cloud miss.
        save_factory_calibration({"version": 1}, hub_serial=serial)
        raise SystemExit(
            f"No calibration stored for {name} — run "
            "axol tune.factory on the robot first."
        )
    path = save_factory_calibration(document, hub_serial=serial)
    print(f"Saved to {path}:")
    _summarize(document)
    print(
        "\nEvery AxolConfig now overlays these values between the coded "
        "defaults and the local calibration file (local tuning still wins)."
    )
