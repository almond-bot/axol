"""
axol reforge.setup / reforge.calibrate

Set up and calibrate Reforge's Joint Tracker (see ``almond_axol.robot.joint_tracker``
and ``docs/advanced/joint-tracker.mdx``) from the control panel or a shell.

Both commands run Reforge's setup script (``reforge_setup.sh`` next to this
module), which installs reforge-interface into its own Python 3.12 venv under
the run account and registers both arms with Reforge's license service:

    axol reforge.setup        license setup only; nothing moves
    axol reforge.calibrate    license setup, then the calibration that moves
                              both arms and builds a Joint Tracker model per arm

After a successful calibration this command saves each arm's model folder to
the shared settings (``axol.<side>.joint_tracker_model_dir``), which turns
Joint Tracker on for that arm in every later operation. It goes through the
settings store rather than the script so the write lands in the same
``settings.json`` the control panel reads, even when serve runs as root and
the script drops to the operator account.

The calibration also tunes each arm's PD gains (Reforge's ``pd_tuner``).
Reforge applies them through its own copy of Axol, which saves them to the
run account's settings, so this command saves the accepted gains of this run
to the shared settings too, with the same keys Reforge writes.

The Reforge API key is Almond's OEM key, shared with customers privately. It
comes from ``REFORGE_API_KEY`` in the environment or a
``.env`` file (loaded by the ``axol`` entry point). The robot's ID, made from
its arm motors, identifies it to Reforge (:func:`resolve_robot_id`).

Examples:
    axol reforge.setup
    axol reforge.calibrate
    axol reforge.calibrate --robot-id AX-0123456789AB
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from ..utils import reforge_license
from ..utils.reforge_license import RUN_USER_ENV

SCRIPT = Path(__file__).with_name("reforge_setup.sh")
API_KEY_ENV = "REFORGE_API_KEY"
INTERFACE_DIR_ENV = "REFORGE_INTERFACE_DIR"
# Where the setup script saves the ID in the license file.
SAVED_ID_KEY = "REFORGE_PROFILE_AXOL_EXT_ROBOT_ID"
SIDES = ("left", "right")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--robot-id",
        default=None,
        metavar="ID",
        help="Robot ID for the Joint Tracker license. Leave empty to use this "
        "robot's own ID.",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register ``reforge.setup`` (license only, nothing moves)."""
    p = subparsers.add_parser(
        "reforge.setup",
        help="Set up the Joint Tracker license for both arms. Nothing moves.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    _add_common(p)
    p.set_defaults(func=run, calibrate=False)


def add_calibrate_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register ``reforge.calibrate`` (moves both arms)."""
    p = subparsers.add_parser(
        "reforge.calibrate",
        help="Calibrate Joint Tracker on both arms and save the models. The arms move.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    _add_common(p)
    p.set_defaults(func=run, calibrate=True)


def run_account() -> tuple[str, Path]:
    """The account the script runs under and its home directory.

    Reforge stores its license and host ID under that account, so the runtime
    must pick the same one (:mod:`almond_axol.utils.reforge_license`).
    """
    try:
        return reforge_license.run_account()
    except KeyError as exc:
        raise SystemExit(
            f"{exc.args[0] if exc.args else 'The account was not found'}. Set "
            f"{RUN_USER_ENV} to the account you run Axol under, then run this again."
        ) from None


def saved_robot_id(license_file: Path) -> str | None:
    """The ID this robot is registered with Reforge under, if it is."""
    try:
        lines = license_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    for line in lines:
        name, _, value = line.partition("=")
        if name.strip() == SAVED_ID_KEY:
            return value.strip().strip("\"'") or None
    return None


def resolve_robot_id(
    explicit: str | None, license_file: Path, *, read_motors: bool
) -> str:
    """The ID that names this robot to Reforge.

    ``--robot-id`` wins. Otherwise it is the ID made from the arm motors
    (:mod:`almond_axol.robot.robot_id`), or the hub's serial while the motors
    have never been read. To Reforge a new ID is a new robot, which takes
    another license, so a robot registered under its hub's serial keeps it.

    ``read_motors`` reads the motors now, so nothing else may use the CAN
    buses. Without it the ID recorded at the last bring-up is used.
    """
    if explicit and explicit.strip():
        return explicit.strip()
    from ..robot.identity import attached_hub_serials, hub_serial
    from ..robot.robot_id import identify_attached, known_robot_id

    serial = hub_serial()
    if not serial or serial not in attached_hub_serials():
        raise SystemExit(
            "No Axol hub found. Check the hub's USB cable, or enter the robot "
            "ID, then run this again."
        )
    saved = saved_robot_id(license_file)
    if saved == serial:
        return serial
    if read_motors:
        found = asyncio.run(identify_attached(serial))
    else:
        found = known_robot_id(serial)
    if not found:
        return saved or serial
    if saved and saved != found:
        raise SystemExit(
            f"The Joint Tracker license on this computer is for robot {saved}, but "
            f"this robot's ID is {found}. Nothing moved. If it is the same robot "
            f"with a new motor or hub, enter {saved} as the robot ID and run this "
            "again. If it is another robot, contact Almond."
        )
    return found


def model_dirs(interface_dir: Path) -> dict[str, Path]:
    """Each arm's Joint Tracker model folder inside reforge-interface."""
    current = interface_dir / "src" / "robot" / "models" / "current"
    return {side: current / side / "joint_tracker" for side in SIDES}


def save_model_dirs(
    folders: dict[str, Path],
    store: Any = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Point each arm's ``joint_tracker_model_dir`` setting at its model.

    ``extra`` settings (the tuned gains) are saved in the same update.
    """
    for side, folder in folders.items():
        if not (folder / "model_bundle.json").is_file():
            raise SystemExit(
                f"Joint Tracker model for the {side} arm is missing from {folder}. "
                "Run the calibration again."
            )
    if store is None:
        from ..settings import load_store

        store = load_store()
    values: dict[str, Any] = {
        f"axol.{side}.joint_tracker_model_dir": str(f) for side, f in folders.items()
    }
    values.update(extra or {})
    store.update(values)


def gain_files(interface_dir: Path) -> dict[str, Path]:
    """Each arm's PD Tuner result inside reforge-interface."""
    current = interface_dir / "src" / "robot" / "models" / "current"
    return {side: current / side / "pd_tuner" / "pd_tuner_gains.json" for side in SIDES}


# Reforge's limits for Axol gains (reforge-interface's robot_interface).
KP_LIMITS = (1.0, 500.0)
KD_LIMITS = (0.0, 5.0)


def tuned_gains(path: Path, since: float) -> list[tuple[float, float]] | None:
    """One arm's accepted (kp, kd) per joint from this run, in ARM_JOINTS order.

    ``None`` when the file is missing, older than ``since`` (left from an
    earlier run), not accepted by Reforge, or holds a value Axol can't use.
    """
    from ..constants import ARM_JOINTS

    try:
        if path.stat().st_mtime < since:
            return None
        data = json.loads(path.read_text())
        if not (data.get("acceptance") or {}).get("accepted"):
            return None
        by_axis = {int(a["axis"]): a["tuned_gains"] for a in data["axes"]}
        gains = [
            (float(by_axis[i]["kp"]), float(by_axis[i]["kd"]))
            for i in range(len(ARM_JOINTS))
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for kp, kd in gains:
        if not (
            KP_LIMITS[0] <= kp <= KP_LIMITS[1] and KD_LIMITS[0] <= kd <= KD_LIMITS[1]
        ):
            return None
    return gains


def gain_settings(
    gains: dict[str, list[tuple[float, float]]], config: Any
) -> dict[str, float]:
    """The settings Reforge's gain write saves, for each tuned arm.

    Per joint ``kp`` and ``kd``, plus the joint's current effective
    ``kd_host`` and stiffness 1.0, so the tuned gains apply as they are.
    ``config`` is the resolved AxolConfig the panel runs.
    """
    from ..constants import ARM_JOINTS

    values: dict[str, float] = {}
    for side, arm_gains in gains.items():
        arm = getattr(config, side)
        for joint, (kp, kd) in zip(ARM_JOINTS, arm_gains, strict=True):
            values[f"axol.{side}.{joint.value}.kp"] = kp
            values[f"axol.{side}.{joint.value}.kd"] = kd
            values[f"axol.{side}.{joint.value}.kd_host"] = float(
                getattr(arm, joint.value).kd_host
            )
        values[f"axol.{side}_stiffness"] = 1.0
    return values


def save_calibration(interface_dir: Path, since: float) -> None:
    """Save both model folders and this run's accepted gains to the settings."""
    from ..settings import load_store, shared_axol_config

    store = load_store()
    gains: dict[str, list[tuple[float, float]]] = {}
    for side, path in gain_files(interface_dir).items():
        arm_gains = tuned_gains(path, since)
        if arm_gains is None:
            print(
                f"Reforge didn't tune new gains for the {side} arm. Its gains "
                "stay as they were.",
                flush=True,
            )
        else:
            gains[side] = arm_gains
    extra = gain_settings(gains, shared_axol_config(store).resolved()) if gains else {}
    folders = model_dirs(interface_dir)
    save_model_dirs(folders, store, extra)
    for side, folder in folders.items():
        print(f"Joint Tracker is on for the {side} arm: {folder}", flush=True)
    for side in gains:
        print(f"Tuned gains saved for the {side} arm.", flush=True)


def axol_requirement() -> str | None:
    """A requirement for the exact almond-axol build installed here.

    reforge-interface pins its own almond-axol, but its ``axol-rt`` client
    must speak the protocol of the ``axol-rt`` binary this install built, so
    the script installs this build over the pin. Git installs pin the commit,
    index installs the version, and a directory install (a dev checkout) its
    path. ``None`` when the package metadata can't say.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution("almond-axol")
    except PackageNotFoundError:
        return None
    name = "almond-axol[sim]"
    raw = dist.read_text("direct_url.json")
    if raw is None:
        return f"{name}=={dist.version}"
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    url = str(data.get("url") or "")
    commit = (data.get("vcs_info") or {}).get("commit_id")
    if url and commit:
        return f"{name} @ git+{url.removeprefix('git+')}@{commit}"
    if url.startswith("file://") and "dir_info" in data:
        return f"{name} @ {url}"
    return None


# Set by the axol service for `uv tool install` of Axol itself.
AXOL_UV_ENV = frozenset({"UV_TOOL_DIR", "UV_TOOL_BIN_DIR", "UV_PYTHON_INSTALL_DIR"})


def script_env(
    *,
    robot_id: str,
    run_user: str,
    interface_dir: Path,
    base: dict[str, str],
    requirement: str | None = None,
) -> dict[str, str]:
    """The script's environment: the caller's, plus what both sides must share."""
    # Axol's own uv folders belong to root. Reforge's venv is the run
    # account's, so its uv must use that account's defaults.
    env = {k: v for k, v in base.items() if k not in AXOL_UV_ENV}
    if requirement:
        env["AXOL_REQUIREMENT"] = requirement
    env["AXOL_SERIAL"] = robot_id
    env[RUN_USER_ENV] = run_user
    env[INTERFACE_DIR_ENV] = str(interface_dir)
    if not env.get("UV_BIN"):
        uv = shutil.which("uv", path=env.get("PATH"))
        if uv:
            env["UV_BIN"] = uv
    return env


def run_script(argv: list[str], env: dict[str, str], *, hold_wheels: bool) -> int:
    """Run the script; for a calibration on Jelly, with the wheels held.

    The arm sweeps can roll an unbraked base, which would skew the models.
    The script runs in a worker thread so the wheel hold keeps its loop.
    """
    if not hold_wheels:
        return subprocess.call(argv, env=env)
    from ..robot.jelly_hold import WheelsNotStarted, held_wheels, wheels_config

    async def held() -> int:
        def say(line: str) -> None:
            print(line, flush=True)

        async with held_wheels(say, wheels_config()):
            return await asyncio.to_thread(subprocess.call, argv, env=env)

    try:
        return asyncio.run(held())
    except WheelsNotStarted as exc:
        raise SystemExit(
            f"Jelly's wheels didn't start ({exc}), so Jelly could roll during "
            "calibration. Nothing moved. Check that Jelly is on, then run Joint "
            "Tracker calibration again."
        ) from exc


INSTALL_DOCS = "https://docs.almond.bot/advanced/joint-tracker#install"


def joint_tracker_installed() -> bool:
    """Whether this Axol install can load Joint Tracker models (reforge-core)."""
    return importlib.util.find_spec("reforge_core") is not None


def run(args: argparse.Namespace) -> None:
    if not os.environ.get(API_KEY_ENV, "").strip():
        raise SystemExit(
            "No Reforge API key. Contact Almond to get it. Add it as "
            f"{API_KEY_ENV} to the control panel's service (sudo systemctl edit "
            "axol), or to .env when you run axol in a terminal. Then run this "
            "again. See https://docs.almond.bot/advanced/joint-tracker#calibrate"
        )
    # Saved model folders turn Joint Tracker on for every arm operation, and an
    # arm that can't load them fails to start. Check before the arms move.
    if args.calibrate and not joint_tracker_installed():
        raise SystemExit(
            "Joint Tracker isn't installed in Axol, so teleop couldn't use the "
            "models. Nothing moved. Press Update in the control panel to install "
            f"it ({INSTALL_DOCS}), then run Joint Tracker calibration again."
        )
    run_user, home = run_account()
    reforge_license.return_license_to(run_user, home)
    interface_dir = Path(
        os.environ.get(INTERFACE_DIR_ENV) or home / "reforge-interface"
    )
    license_file = Path(
        os.environ.get(reforge_license.LICENSE_FILE_ENV)
        or home / reforge_license.LICENSE_FILENAME
    )
    robot_id = resolve_robot_id(args.robot_id, license_file, read_motors=args.calibrate)
    env = script_env(
        robot_id=robot_id,
        run_user=run_user,
        interface_dir=interface_dir,
        base=dict(os.environ),
        requirement=axol_requirement(),
    )
    argv = ["bash", str(SCRIPT)]
    if args.calibrate:
        argv.append("--calibrate")
    print(f"Joint Tracker: robot {robot_id}, account {run_user}", flush=True)
    started = time.time()
    rc = run_script(argv, env, hold_wheels=args.calibrate)
    if rc != 0:
        raise SystemExit(rc)
    if not args.calibrate and not joint_tracker_installed():
        print(
            "Before you calibrate, press Update in the control panel to install "
            f"Joint Tracker in Axol: {INSTALL_DOCS}",
            flush=True,
        )
    if args.calibrate:
        save_calibration(interface_dir, started)
        print(
            "Restart any running operation, such as teleop, to use the models.",
            flush=True,
        )
