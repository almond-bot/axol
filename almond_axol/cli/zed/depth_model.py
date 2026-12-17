"""
axol zed.depth-model

Optimizes the ZED SDK's neural depth model for this computer's GPU, so
Teleop's 3D scene can start its depth cameras. The SDK builds that optimized
copy the first time a camera opens with the model, which takes minutes; the
camera relay refuses to wait that long and the scene says the model isn't
prepared instead (:func:`almond_axol.video.depth_specs.neural_depth_ready`).
``axol provision`` runs it (:func:`ensure`), so a robot normally never needs
it by hand.

Needs pyzed (``axol zed.install``) and no camera: the SDK optimizes the model
file on its own. Run it as the account that owns ``/usr/local/zed/resources``
(root on a robot).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any

from ...video.depth_specs import (
    SDK_DEPTH_MODE,
    ZED_RESOURCES,
    host_depth_modes,
    neural_depth_ready,
)

# zedsrc depth mode -> pyzed AI_MODELS names, newest SDK spelling first.
_AI_MODEL_NAMES: dict[str, tuple[str, ...]] = {
    "NEURAL_LIGHT": ("NEURAL_LIGHT_DEPTH",),
    "NEURAL": ("NEURAL_DEPTH",),
    "NEURAL_PLUS": ("NEURAL_PLUS_DEPTH",),
    "NEURAL_MAX": ("NEURAL_MAX_DEPTH",),
}


def _ai_model(sl: Any, mode: str) -> Any:
    """The pyzed ``AI_MODELS`` member for a zedsrc depth mode, or None."""
    models = getattr(sl, "AI_MODELS", None)
    for name in _AI_MODEL_NAMES.get(mode, ()):
        member = getattr(models, name, None)
        if member is not None:
            return member
    return None


def _optimized(sl: Any, model: Any) -> bool:
    status = sl.check_ai_model_status(model)
    # SDK 5.6 returns {"downloaded": ..., "optimized": ...}; older ones an object.
    if isinstance(status, dict):
        return bool(status.get("optimized", False))
    return bool(getattr(status, "optimized", False))


def optimize(mode: str = SDK_DEPTH_MODE, *, sl: Any = None) -> bool:
    """Optimize ``mode``'s depth model; True once it is ready to load.

    ``sl`` is the ``pyzed.sl`` module (imported when None).
    """
    ready = f"The {mode} depth model is already optimized for this computer."
    if sl is None:
        try:
            import pyzed.sl as sl  # type: ignore[import-not-found, no-redef]
        except ImportError:
            if neural_depth_ready(mode):
                print(ready)
                return True
            print(
                "ERROR: pyzed isn't installed. Run 'axol zed.install', then "
                "run this command again.",
                file=sys.stderr,
            )
            return False
    model = _ai_model(sl, mode)
    if model is None or not hasattr(sl, "optimize_ai_model"):
        if neural_depth_ready(mode):
            print(ready)
            return True
        print(
            f"ERROR: this ZED SDK can't optimize the {mode} depth model. "
            "Update the ZED SDK, then run this command again.",
            file=sys.stderr,
        )
        return False
    # Ask the SDK: an SDK update can ship a new model while the old one's
    # optimized copy is still on disk, so the files alone can't tell.
    try:
        if _optimized(sl, model):
            print(ready)
            return True
    except Exception:  # noqa: BLE001 - older SDKs: fall back to the files
        if neural_depth_ready(mode):
            print(ready)
            return True
    print(
        f"Optimizing the {mode} depth model for this GPU. This takes a few "
        "minutes and keeps the GPU busy."
    )
    start = time.monotonic()
    err = sl.optimize_ai_model(model, 0)
    if str(err).split(".")[-1] != "SUCCESS":
        print(
            f"ERROR: the ZED SDK couldn't optimize the model ({err}). Check that "
            f"you can write to {ZED_RESOURCES} (run it with sudo), then try again.",
            file=sys.stderr,
        )
        return False
    print(f"Done in {time.monotonic() - start:.0f} s.")
    return True


# Optimizing takes a few minutes on a Jetson; bound it so a stuck SDK can't
# hold up provisioning (whose own ceiling is longer).
_OPTIMIZE_TIMEOUT_S = 20 * 60.0


def ensure(mode: str | None = None) -> None:
    """``axol provision``'s step: optimize the depth models this host uses.

    ``mode`` prepares only that model. Otherwise every mode of
    :func:`~almond_axol.video.depth_specs.host_depth_modes`: a Thor's
    NEURAL_PLUS as well as :data:`SDK_DEPTH_MODE`. Only
    :data:`SDK_DEPTH_MODE` must succeed; a camera whose better model isn't
    ready runs on it.
    """
    if not ZED_RESOURCES.is_dir():
        print(f"No ZED SDK resources at {ZED_RESOURCES}; skipping the depth model.")
        return
    for each in (mode,) if mode else host_depth_modes():
        try:
            _ensure_one(each)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            if each == SDK_DEPTH_MODE or mode:
                raise
            print(
                f"WARNING: couldn't prepare the {each} depth model ({exc}). The "
                f"cameras use {SDK_DEPTH_MODE} until `axol zed.depth-model "
                f"--mode {each}` succeeds."
            )


def _ensure_one(mode: str) -> None:
    """Run :func:`optimize` for ``mode`` in a fresh interpreter; raise on failure.

    The child asks the SDK whether the model is ready (a few seconds) and
    optimizes it when not, bounded by a timeout, through ``sudo -n`` when
    this account can't write the SDK's resources.
    """
    cmd = [
        sys.executable,
        "-c",
        "import sys; from almond_axol.cli.zed.depth_model import optimize; "
        f"sys.exit(0 if optimize({mode!r}) else 1)",
    ]
    if os.geteuid() != 0 and not os.access(ZED_RESOURCES, os.W_OK):
        cmd = ["sudo", "-n", *cmd]
    result = subprocess.run(cmd, timeout=_OPTIMIZE_TIMEOUT_S, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"zed.depth-model exited with {result.returncode}")


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``zed.depth-model`` subcommand."""
    parser = subparsers.add_parser(
        "zed.depth-model",
        help="Prepare the ZED SDK's neural depth for the 3D scene (takes minutes).",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(_AI_MODEL_NAMES),
        default=None,
        help="Depth model to prepare (default: every model this computer uses).",
    )
    parser.set_defaults(func=run)


def run(args: object = None) -> None:
    """Optimize the neural depth models, exiting non-zero on failure.

    Without ``--mode``, every model this host uses; only
    :data:`SDK_DEPTH_MODE` must succeed.
    """
    mode = getattr(args, "mode", None)
    if mode:
        if not optimize(mode):
            sys.exit(1)
        return
    for each in host_depth_modes():
        if not optimize(each) and each == SDK_DEPTH_MODE:
            sys.exit(1)
