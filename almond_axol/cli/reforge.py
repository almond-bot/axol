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
``.env`` file (loaded by the ``axol`` entry point). The hub serial identifies
the robot to Reforge; it defaults to the attached Axol hub.

Examples:
    axol reforge.setup
    axol reforge.calibrate
    axol reforge.calibrate --hub-serial 004800345542501420373234
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import pwd
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).with_name("reforge_setup.sh")
API_KEY_ENV = "REFORGE_API_KEY"
RUN_USER_ENV = "AXOL_RUN_USER"
# The account the script drops to when started as root, when nothing better
# is known (the script's own default).
DEFAULT_RUN_USER = "user"
# The installer points the root service's dataset cache at the installing
# user's home (HF_LEROBOT_HOME=/home/<user>/.cache/...), so its owner is the
# operator account.
LEROBOT_HOME_ENV = "HF_LEROBOT_HOME"
INTERFACE_DIR_ENV = "REFORGE_INTERFACE_DIR"
SIDES = ("left", "right")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--hub-serial",
        default=None,
        metavar="SERIAL",
        help="Robot ID for the Joint Tracker license. Leave empty to use the "
        "attached hub's serial.",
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

    Root (the installed service) hands the script to ``AXOL_RUN_USER``, else
    the account Axol was installed for (:func:`installing_user`), else
    ``user`` as the script itself does. Anyone else runs it as themselves.
    Reforge stores its host ID under that account, so the license and the
    runtime must agree on it.
    """
    if os.geteuid() != 0:
        entry = pwd.getpwuid(os.geteuid())
        return entry.pw_name, Path(entry.pw_dir)
    name = os.environ.get(RUN_USER_ENV) or installing_user() or DEFAULT_RUN_USER
    try:
        entry = pwd.getpwnam(name)
    except KeyError:
        raise SystemExit(
            f"No account named {name} on this computer. Set {RUN_USER_ENV} to the "
            "account you run Axol under, then run this again."
        ) from None
    return name, Path(entry.pw_dir)


def installing_user() -> str | None:
    """The non-root owner of the service's dataset cache, when it has one."""
    raw = os.environ.get(LEROBOT_HOME_ENV)
    if not raw:
        return None
    path = Path(raw)
    for candidate in (path, *path.parents):
        try:
            uid = candidate.stat().st_uid
        except OSError:
            continue
        if uid == 0:
            return None
        try:
            return pwd.getpwuid(uid).pw_name
        except KeyError:
            return None
    return None


def resolve_hub_serial(explicit: str | None) -> str:
    """The robot ID: ``--hub-serial``, else the attached Axol hub's serial."""
    if explicit and explicit.strip():
        return explicit.strip()
    from ..robot.identity import attached_hub_serials, hub_serial

    serial = hub_serial()
    if not serial or serial not in attached_hub_serials():
        raise SystemExit(
            "No Axol hub found. Check the hub's USB cable, or enter the hub "
            "serial, then run this again."
        )
    return serial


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
    serial: str,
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
    env["AXOL_SERIAL"] = serial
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
    interface_dir = Path(
        os.environ.get(INTERFACE_DIR_ENV) or home / "reforge-interface"
    )
    serial = resolve_hub_serial(args.hub_serial)
    env = script_env(
        serial=serial,
        run_user=run_user,
        interface_dir=interface_dir,
        base=dict(os.environ),
        requirement=axol_requirement(),
    )
    argv = ["bash", str(SCRIPT)]
    if args.calibrate:
        argv.append("--calibrate")
    print(f"Joint Tracker: robot {serial}, account {run_user}", flush=True)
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
