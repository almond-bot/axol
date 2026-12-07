"""
axol zed.depth-model

Optimizes the ZED SDK's neural depth model for this computer's GPU, so the
3D scene's **Neural** depth (``teleop.scene_depth``) can start with the head
camera. The SDK builds that optimized copy the first time a camera opens with
the model, which takes minutes; the camera relay refuses to wait that long and
falls back to stereo depth instead (:func:`almond_axol.video.depth_specs.neural_depth_ready`).

Needs pyzed (``axol zed.install``) and no camera: the SDK optimizes the model
file on its own. Run it as the account that owns ``/usr/local/zed/resources``
(root on a robot).
"""

from __future__ import annotations

import sys
import time
from typing import Any

from ...video.depth_specs import SDK_DEPTH_MODE, ZED_RESOURCES, neural_depth_ready

# zedsrc depth mode -> pyzed AI_MODELS names, newest SDK spelling first.
_AI_MODEL_NAMES: dict[str, tuple[str, ...]] = {
    "NEURAL_LIGHT": ("NEURAL_LIGHT_DEPTH",),
    "NEURAL": ("NEURAL_DEPTH",),
    "NEURAL_PLUS": ("NEURAL_PLUS_DEPTH",),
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
    return bool(getattr(status, "optimized", False))


def optimize(mode: str = SDK_DEPTH_MODE, *, sl: Any = None) -> bool:
    """Optimize ``mode``'s depth model; True once it is ready to load.

    ``sl`` is the ``pyzed.sl`` module (imported when None).
    """
    if neural_depth_ready(mode):
        print(f"The {mode} depth model is already optimized for this computer.")
        return True
    if sl is None:
        try:
            import pyzed.sl as sl  # type: ignore[import-not-found, no-redef]
        except ImportError:
            print(
                "ERROR: pyzed isn't installed. Run 'axol zed.install', then "
                "run this command again.",
                file=sys.stderr,
            )
            return False
    model = _ai_model(sl, mode)
    if model is None or not hasattr(sl, "optimize_ai_model"):
        print(
            f"ERROR: this ZED SDK can't optimize the {mode} depth model. "
            "Update the ZED SDK, then run this command again.",
            file=sys.stderr,
        )
        return False
    try:
        if _optimized(sl, model):
            print(f"The {mode} depth model is already optimized for this computer.")
            return True
    except Exception:  # noqa: BLE001 - older SDKs: just optimize
        pass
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


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``zed.depth-model`` subcommand."""
    parser = subparsers.add_parser(
        "zed.depth-model",
        help="Prepare the ZED SDK's neural depth for the 3D scene (takes minutes).",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(_AI_MODEL_NAMES),
        default=SDK_DEPTH_MODE,
        help="Depth model to prepare.",
    )
    parser.set_defaults(func=run)


def run(args: object = None) -> None:
    """Optimize the neural depth model, exiting non-zero on failure."""
    if not optimize(getattr(args, "mode", None) or SDK_DEPTH_MODE):
        sys.exit(1)
