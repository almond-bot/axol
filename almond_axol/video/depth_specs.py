"""Ask the video relay for the ZED SDK's neural depth from each depth camera.

The relay subprocess owns the cameras (:mod:`almond_axol.video.video_proc`).
A camera spec with a ``"depth"`` key opens with the patched ``zedsrc``
computing the SDK's neural depth (:func:`depth_modes`) on the GPU. The
camera writes each map, with the rectified left eye it belongs to, into a
:class:`~almond_axol.video.depth_frames.DepthMapWriter` block for the scene
worker. Only stereo cameras with depth (head ZED X Mini, ZED X Nano wrists)
get one; mono cameras never do.

Turning depth on is opt-in, per relay start:

1. Build the relay's ``{slot: spec}`` dict as today.
2. Call :func:`apply_depth_specs` with the slots that should feed the scene.
3. Start :class:`~almond_axol.video.video_proc.VideoRelayProcess`. Its
   :attr:`~almond_axol.video.video_proc.VideoRelayProcess.depth_sources` is
   then the ``list[DepthSourceSpec]`` to hand to
   :func:`almond_axol.scene.feed.set_depth_sources`.

The camera computes depth only while a
:class:`~almond_axol.video.depth_frames.DepthMapReader` keeps reading, so a
relay started with depth costs nothing until the scene worker attaches.

A camera that can't give neural depth still streams video. Its depth source
then carries an ``"error"`` (one of the ``NO_*`` messages below) instead of a
block, and the scene shows that message: the installed ``zedsrc`` lacks the
patch, the SDK's depth model is not optimized for this computer yet
(:func:`neural_depth_ready`), the camera writes no depth map after it opens,
or the camera could only open without GStreamer.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..scene.types import DepthSourceSpec

_logger = logging.getLogger(__name__)

DEPTH_MAX_WIDTH = 960
"""Widest depth map the camera writes (pixels) on a host without a wider limit
(:func:`depth_max_width`). The map is the capture eye divided by the smallest
whole number that brings it to this width or less: half the eye at HD1200 and
HD1080, the whole eye at SVGA (:func:`depth_dims`)."""

# Device-tree model substring -> widest depth map (pixels). A Thor writes the
# whole eye at HD1200.
_WIDTHS: tuple[tuple[str, int], ...] = (("THOR", 1920),)

DEPTH_FPS = 3
"""Rate the camera computes depth at (Hz) on a host without a faster rate
(:func:`depth_fps`): an Orin NX, or a computer that isn't a Jetson."""

# Device-tree model substring -> depth rate (Hz).
_RATES: tuple[tuple[str, int], ...] = (("THOR", 15), ("AGX ORIN", 6))
_MODEL_PATH = Path("/proc/device-tree/model")

SDK_DEPTH_MODE = "NEURAL_LIGHT"
"""The SDK's fastest neural depth: every depth camera's mode on a host without
better ones (:func:`depth_modes`), and the fallback everywhere."""

# On a Thor, the depth modes a camera asks for, best first. The relay opens
# the camera with the first one that is prepared (:func:`pick_depth_mode`).
# zedsrc computes a depth frame on its video thread, in the grab of the video
# frame it belongs to, so that frame is late by the depth's time and a mode
# must finish within a frame: NEURAL_PLUS does (under 8 ms at SVGA, under
# 17 ms at HD1200 on a Thor). NEURAL_MAX takes 66 ms at SVGA and 154 ms at
# HD1200, which would stall the video, so no camera asks for it yet.
_THOR_HEAD_MODES = ("NEURAL_PLUS", SDK_DEPTH_MODE)
_THOR_WRIST_MODES = ("NEURAL_PLUS", SDK_DEPTH_MODE)
_HEAD_CAMERA = "ZED X Mini"
_HEAD_SLOT = "overhead"

WRIST_NEAR_MM = 30
"""The nearest depth asked of a wrist camera (mm): the ZED X Nano's range is 30
mm to 2 m. zedsrc's default is 300, and a gripper lined up over a desk has its
camera 190 above it: the image showed what lay there and the depth had a hole
instead. A zedsrc without ``zed-gstreamer-depth-near.patch`` gives 100 at the
least (:func:`~almond_axol.video.gst_zed.zedsrc_nearest_mm`)."""

ZED_RESOURCES = Path("/usr/local/zed/resources")
"""Where the ZED SDK keeps its depth models and their optimized copies."""

# zedsrc depth mode -> the model file name prefix in ZED_RESOURCES.
_NEURAL_MODELS = {
    "NEURAL_LIGHT": "neural_depth_light_",
    "NEURAL": "neural_depth_",
    "NEURAL_PLUS": "neural_depth_plus_",
    "NEURAL_MAX": "neural_depth_max_",
}

# Why a depth camera gives the scene nothing (shown on the Teleop page and in
# the headset).
NO_ZEDSRC_DEPTH = (
    "This computer's camera plugin can't share neural depth. "
    "Run `axol gst.build-zed`, then restart Teleop."
)
NO_DEPTH_MODEL = (
    "The neural depth model isn't prepared on this computer. "
    "Run `axol zed.depth-model`, then restart Teleop."
)
NO_DEPTH_MAP = "This camera sent no depth. Restart Teleop."
NO_GSTREAMER = (
    "Neural depth needs the GStreamer camera pipeline. "
    "Run `axol gst.install` and `axol gst.build-zed`, then restart Teleop."
)


def _host_model(model: str | None) -> str:
    if model is not None:
        return model
    try:
        return _MODEL_PATH.read_text(errors="replace")
    except OSError:
        return ""


DEPTH_ROLES = ("head", "wrist")
"""Camera roles an operator picks a depth model for (``depth_models``)."""


def depth_role(slot: str, camera: str | None = None) -> str:
    """``"head"`` or ``"wrist"``: by ``camera``'s product name when known,
    else by the slot (the head camera is ``overhead``)."""
    head = camera == _HEAD_CAMERA if camera is not None else slot == _HEAD_SLOT
    return "head" if head else "wrist"


def depth_modes(
    slot: str,
    camera: str | None = None,
    host: str | None = None,
    choice: str | None = None,
) -> tuple[str, ...]:
    """The depth modes ``slot``'s camera asks for, best first.

    ``camera`` is its product name ("ZED X Mini"; None: decide by the slot,
    the head camera is ``overhead``). ``host`` is the device-tree model
    string (read from the host when None). A Thor runs NEURAL_PLUS; other
    hosts run :data:`SDK_DEPTH_MODE`. ``choice`` (one of
    :data:`~almond_axol.video.gst_zed.SDK_DEPTH_MODES`) is the operator's
    pick: it goes first, ahead of the host's modes. The last mode is always
    :data:`SDK_DEPTH_MODE`.
    """
    from .gst_zed import SDK_DEPTH_MODES

    if "THOR" not in _host_model(host).upper():
        modes: tuple[str, ...] = (SDK_DEPTH_MODE,)
    elif depth_role(slot, camera) == "head":
        modes = _THOR_HEAD_MODES
    else:
        modes = _THOR_WRIST_MODES
    if choice == SDK_DEPTH_MODE:
        return (SDK_DEPTH_MODE,)
    if choice in SDK_DEPTH_MODES:
        modes = (choice, *(m for m in modes if m != choice))
    return modes


def host_depth_modes(host: str | None = None) -> tuple[str, ...]:
    """Every depth mode this host's cameras may ask for, best first."""
    modes = [*depth_modes(_HEAD_SLOT, host=host), *depth_modes("", host=host)]
    return tuple(sorted(set(modes), key=modes.index))


def pick_depth_mode(
    modes: Iterable[str],
    supported: Iterable[str] | None = None,
    resources: Path = ZED_RESOURCES,
) -> str:
    """The first of ``modes`` that the camera plugin accepts and is prepared.

    ``supported`` is the set the installed ``zedsrc`` accepts (None: any).
    When none is ready, the last mode, so the scene says which model to
    prepare.
    """
    modes = tuple(modes) or (SDK_DEPTH_MODE,)
    allowed = None if supported is None else set(supported)
    for mode in modes:
        if (allowed is None or mode in allowed) and neural_depth_ready(mode, resources):
            return mode
    return modes[-1]


def depth_fps(model: str | None = None) -> int:
    """The rate the cameras compute depth at on this host's Jetson module.

    ``model`` is the device-tree model string (read from the host when
    None). Unknown hosts get :data:`DEPTH_FPS`.
    """
    key = _host_model(model).upper()
    for name, fps in _RATES:
        if name in key:
            return fps
    return DEPTH_FPS


def depth_max_width(model: str | None = None) -> int:
    """The widest depth map this host's Jetson module writes (pixels).

    ``model`` is the device-tree model string (read from the host when
    None). Unknown hosts get :data:`DEPTH_MAX_WIDTH`.
    """
    key = _host_model(model).upper()
    for name, width in _WIDTHS:
        if name in key:
            return width
    return DEPTH_MAX_WIDTH


def depth_dims(
    eye_width: int, eye_height: int, max_width: int | None = None
) -> tuple[int, int]:
    """The depth map size for a ``eye_width`` x ``eye_height`` capture.

    The eye divided by the smallest whole number that makes it at most
    ``max_width`` wide (this host's :func:`depth_max_width` when None), both
    sides even. The SDK resizes on the GPU.
    """
    limit = depth_max_width() if max_width is None else int(max_width)
    w, h = max(2, int(eye_width)), max(2, int(eye_height))
    k = max(1, math.ceil(w / max(2, limit)))
    return max(2, w // k // 2 * 2), max(2, h // k // 2 * 2)


def neural_depth_ready(
    mode: str = SDK_DEPTH_MODE, resources: Path = ZED_RESOURCES
) -> bool:
    """Whether the ZED SDK can load ``mode``'s depth model without building it.

    The SDK optimizes a neural depth model for the GPU the first time a
    camera opens with it, which takes minutes and would hold up the video.
    True when a model of ``mode``'s family and an optimized copy of one are
    both in ``resources``. The optimized copy is named after the bundle the
    SDK built it from, whose version can differ from the model file's
    (``neural_depth_plus_5.9.model2`` is optimized as
    ``.neural_depth_plus_5.8_bundle_<hash>.model2_optimized-...``).
    """
    prefix = _NEURAL_MODELS.get(mode)
    if prefix is None:
        return False

    def ours(name: str) -> bool:
        # NEURAL's prefix also matches the other models' names.
        return name[len(prefix) : len(prefix) + 1].isdigit()

    try:
        models = [m for m in resources.glob(f"{prefix}*.model2") if ours(m.name)]
        optimized = [
            o
            for o in resources.glob(f".{prefix}*.model2_optimized*")
            if ours(o.name[1:])
        ]
    except OSError:
        return False
    return bool(models and optimized)


def apply_depth_specs(
    specs: dict[str, dict[str, Any]],
    depth_slots: Iterable[str],
    choices: dict[str, str] | None = None,
) -> None:
    """Mark the relay camera specs that should also publish depth.

    ``specs`` is the relay's ``{slot: spec}`` dict (as built by
    ``cli/teleop.py::_start_video_relay``); it is changed in place. For each
    slot in ``depth_slots`` that is in ``specs`` and is a stereo camera
    (``spec["stereo"]``), sets ``spec["depth"] = {"fps": fps, "modes":
    [...]}``, with this host's rate (:func:`depth_fps`) and the camera's
    modes, best first (:func:`depth_modes`). A wrist camera's also has
    ``"near_mm"`` (:data:`WRIST_NEAR_MM`). ``choices`` maps a camera role
    (:func:`depth_role`) to the operator's model for it. The relay picks one
    when it opens the camera (:func:`pick_depth_mode`). Other slots
    are left alone; unknown or mono slots are skipped. A spec whose
    ``"model"`` names a camera without depth is skipped too.
    """
    from ..zed.models import camera_info

    fps = depth_fps()
    for slot in depth_slots:
        spec = specs.get(slot)
        if spec is None or not spec.get("stereo"):
            continue
        model = spec.get("model")
        info = camera_info(model, "stereo") if model is not None else None
        if info is not None and not info.depth:
            continue
        name = info.name if info is not None else None
        choice = (choices or {}).get(depth_role(slot, name))
        spec["depth"] = {
            "fps": fps,
            "modes": list(depth_modes(slot, name, choice=choice)),
        }
        if depth_role(slot, name) == "wrist":
            spec["depth"]["near_mm"] = WRIST_NEAR_MM


def depth_sources_from_meta(
    depth_meta: Iterable[dict[str, Any]],
) -> list[DepthSourceSpec]:
    """One :class:`DepthSourceSpec` (kind ``"depth-shm"``) per depth camera.

    ``depth_meta`` is the relay's ready-message list: each entry is the
    :attr:`~almond_axol.video.depth_frames.DepthMapWriter.meta` plus the
    camera's ``serial``, ``resolution`` and (when the caller knew it)
    ``model``. A camera that can't give depth has an ``"error"`` (a ``NO_*``
    message) and no block. The returned spec's ``shm_meta`` is that dict,
    plus what the capture side knows about the camera:

    * ``model``: product name ("ZED X Mini").
    * ``mount_link``: URDF optical frame of the left lens, or None.
    * ``baseline_m``: lens spacing (m), from the factory calibration when
      readable, else the model's nominal value, else None.
    * ``min_depth_m`` / ``max_depth_m``: the depth range to fuse (m).

    The model name comes from the spec's ``model``, else this process's last
    camera enumeration, else the calibration's baseline.
    """
    from ..zed.devices import known_device
    from ..zed.models import (
        camera_info,
        model_from_baseline,
        mount_link,
        read_stereo_calibration,
    )

    out: list[DepthSourceSpec] = []
    for meta in depth_meta:
        try:
            slot = str(meta["slot"])
            serial = int(meta["serial"])
            resolution = str(meta.get("resolution") or "HD1200")
            if not meta.get("error"):
                int(meta["width"]), int(meta["height"])
        except (KeyError, TypeError, ValueError) as exc:
            _logger.warning("depth source meta is incomplete (%s): %r", exc, meta)
            continue
        calib = read_stereo_calibration(serial, resolution)
        model = meta.get("model")
        if model is None:
            device = known_device(serial)
            model = device["model"] if device is not None else None
        info = camera_info(model, "stereo") if model is not None else None
        if info is None or info.baseline_m is None:
            info = model_from_baseline(calib.baseline_m if calib else None) or (
                info or camera_info(None, "stereo")
            )
        if not info.depth:
            continue
        shm_meta = dict(meta)
        shm_meta.update(
            {
                "model": info.name,
                "mount_link": mount_link(slot),
                "baseline_m": calib.baseline_m if calib else info.baseline_m,
                "min_depth_m": info.min_depth_m,
                "max_depth_m": info.max_depth_m,
            }
        )
        out.append(
            DepthSourceSpec(
                slot=slot,
                serial=serial,
                model_name=info.name,
                kind="depth-shm",
                shm_meta=shm_meta,
                calib_resolution=resolution,
            )
        )
    return out
