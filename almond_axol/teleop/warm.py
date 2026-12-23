"""Precompile the IK so a session starts without waiting for it.

The first IK start for a robot model (or after an update changes the solver)
compiles the solve with XLA: ~50 s on a Jetson, while the operator waits for
teleop to become ready. Later starts reuse it — the exported program
(:mod:`almond_axol.kinematics.aot`) and the persistent compilation cache.

:func:`warm_ik` does that first start ahead of time: it builds the IK worker
exactly as ``axol teleop`` / ``axol collect-data`` would on this robot — the
shared settings, the robot model (Jelly if attached, else the saved mount)
and gripper, the worker's XLA flags — and runs its startup (both solve graph
shapes, the startup trajectory), so every program a session will ask for is
already on disk. ``axol provision`` runs it last, so an update ends ready to
go; ``axol ik.warm`` runs it by hand (e.g. after pulling a dev checkout).
Nothing moves: no hardware is opened.

``axol serve`` runs :func:`run_background` when the robot model or gripper
changes (:mod:`almond_axol.serve.ik_warm`). A finished warm-up is noted in the
cache folder, so that one ends right away when there is nothing to compile.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..kinematics.config import KinematicsConfig
    from .config import VRTeleopConfig

_logger = logging.getLogger(__name__)


# Setups remembered as compiled; the oldest is forgotten first.
_MAX_WARMED = 32


def _warm_key(config: VRTeleopConfig, kinematics: KinematicsConfig) -> str:
    """Names everything that decides which programs a session asks for."""
    package = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    # reset_max_iterations is compiled into the path planner's program.
    h.update(repr((kinematics, config.reset_max_iterations)).encode())
    sources = [*sorted((package / "kinematics").glob("*.py"))]
    sources += [package / "teleop" / name for name in ("trajectory.py", "worker.py")]
    for path in sources:
        h.update(path.read_bytes())
    for name in ("almond-axol", "jax", "jaxlib", "almond-pyroki", "almond-jaxls"):
        try:
            h.update(f"{name}={importlib.metadata.version(name)}".encode())
        except importlib.metadata.PackageNotFoundError:
            h.update(f"{name}=?".encode())
    return h.hexdigest()


def _warmed(directory: Path) -> list[str]:
    from ..kinematics.jax_cache import WARMED_FILE

    try:
        keys = json.loads((directory / WARMED_FILE).read_text())
    except (OSError, ValueError):
        return []
    return [k for k in keys if isinstance(k, str)] if isinstance(keys, list) else []


def _note_warmed(directory: Path, key: str) -> None:
    from ..kinematics.jax_cache import WARMED_FILE

    keys = [k for k in _warmed(directory) if k != key][-(_MAX_WARMED - 1) :] + [key]
    path = directory / WARMED_FILE
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(keys))
        os.replace(tmp, path)
    except OSError as exc:
        _logger.debug("could not note the IK warm-up: %s", exc)


def warm_ik(store: object | None = None, *, skip_if_warm: bool = False) -> str:
    """Compile this robot's IK as a session would; returns what was built.

    ``skip_if_warm`` returns early when this setup was already compiled.

    Runs in the calling process, whose XLA backend must not have started yet
    (:func:`~almond_axol.teleop.worker.configure_ik_process` sets the worker's
    flags, which the compilation cache keys on).
    """
    from .worker import configure_ik_process

    configure_ik_process()

    import numpy as np

    from ..constants import AxolModel
    from ..kinematics.config import KinematicsConfig
    from ..kinematics.jax_cache import cache_dir, prune_damaged_entries
    from ..robot.jelly import JellyConfig, detect_jelly
    from ..settings import (
        load_store,
        resolve_gripper,
        resolve_robot_model,
        shared_axol_config,
        shared_config,
    )
    from .config import VRTeleopConfig, adopt_robot_gripper

    if store is None:
        store = load_store()
    config = shared_config(VRTeleopConfig, "teleop", "teleop", store=store)
    kinematics = shared_config(KinematicsConfig, "teleop", "kinematics", store=store)
    if kinematics.backend != "jax":
        # Mink solves a QP per call: there is nothing to compile ahead.
        return f"IK backend {kinematics.backend}: nothing to precompile"
    adopt_robot_gripper(config, shared_axol_config(store).gripper)
    # The model a session on this robot resolves (VRTeleop): Jelly when it is
    # attached and on, else the saved mount, unless one is forced.
    jelly = detect_jelly(shared_config(JellyConfig, "teleop", "jelly", store=store))
    model = resolve_robot_model(
        kinematics.robot_model,
        jelly_enabled=True if jelly is not None else None,
        mount=kinematics.mount,
    )
    kinematics = replace(kinematics, robot_model=model.value)
    if model is AxolModel.MOBILE:
        kinematics = replace(
            kinematics, gripper=resolve_gripper(kinematics.gripper or config.gripper)
        )

    directory = cache_dir()
    key = _warm_key(config, kinematics)
    if skip_if_warm:
        prune_damaged_entries(directory)
        if key in _warmed(directory):
            return f"IK already compiled for {model.value}"

    from .worker import IKWorker

    started = time.perf_counter()
    worker = IKWorker(config, kinematics)
    q_rest = worker.get_rest_q()
    worker.compute_path_trajectory(np.zeros_like(q_rest), ("zero", "rest"))
    _note_warmed(directory, key)
    gripper = f", {kinematics.gripper} gripper" if kinematics.gripper else ""
    return (
        f"IK ready for {model.value}{gripper} ({time.perf_counter() - started:.0f} s)"
    )


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``ik.warm`` subcommand."""
    parser = subparsers.add_parser(
        "ik.warm",
        help=(
            "precompile this robot's IK (its model and gripper, as teleop "
            "would run it) so the next session starts without the ~1 min "
            "first-start compile; moves nothing"
        ),
    )
    parser.set_defaults(func=run)


def run(args: object = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(warm_ik(), flush=True)


def run_background() -> None:
    """The warm-up ``axol serve`` starts: lowest priority, off the CAN cores."""
    from ..utils import affinity

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        os.nice(19)
    except (AttributeError, OSError):
        pass
    affinity.pin_off_can()
    print(warm_ik(skip_if_warm=True), flush=True)
