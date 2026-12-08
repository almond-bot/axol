"""Ask the video relay for the ZED SDK's neural depth from each depth camera.

The relay subprocess owns the cameras (:mod:`almond_axol.video.video_proc`).
A camera spec with a ``"depth"`` key opens with the patched ``zedsrc``
computing the SDK's neural depth (:data:`SDK_DEPTH_MODE`) on the GPU. The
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
"""Widest depth map the camera writes (pixels). The map is the capture eye
divided by the smallest whole number that brings it to this width or less:
half the eye at HD1200 and HD1080, the whole eye at SVGA (:func:`depth_dims`)."""

DEPTH_FPS = 3
"""Rate the camera computes depth at (Hz) on a host without a faster rate
(:func:`depth_fps`): an Orin NX, or a computer that isn't a Jetson."""

# Device-tree model substring -> depth rate (Hz).
_RATES: tuple[tuple[str, int], ...] = (("THOR", 15), ("AGX ORIN", 6))
_MODEL_PATH = Path("/proc/device-tree/model")

SDK_DEPTH_MODE = "NEURAL_LIGHT"
"""The ZED SDK depth mode the scene asks for: the SDK's fastest neural depth."""

ZED_RESOURCES = Path("/usr/local/zed/resources")
"""Where the ZED SDK keeps its depth models and their optimized copies."""

# zedsrc depth mode -> the model file name prefix in ZED_RESOURCES.
_NEURAL_MODELS = {
    "NEURAL_LIGHT": "neural_depth_light_",
    "NEURAL": "neural_depth_",
    "NEURAL_PLUS": "neural_depth_plus_",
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


def depth_fps(model: str | None = None) -> int:
    """The rate the cameras compute depth at on this host's Jetson module.

    ``model`` is the device-tree model string (read from the host when
    None). Unknown hosts get :data:`DEPTH_FPS`.
    """
    if model is None:
        try:
            model = _MODEL_PATH.read_text(errors="replace")
        except OSError:
            model = ""
    key = model.upper()
    for name, fps in _RATES:
        if name in key:
            return fps
    return DEPTH_FPS


def depth_dims(eye_width: int, eye_height: int) -> tuple[int, int]:
    """The depth map size for a ``eye_width`` x ``eye_height`` capture.

    The eye divided by the smallest whole number that makes it at most
    :data:`DEPTH_MAX_WIDTH` wide, both sides even. The SDK resizes on the GPU.
    """
    w, h = max(2, int(eye_width)), max(2, int(eye_height))
    k = max(1, math.ceil(w / DEPTH_MAX_WIDTH))
    return max(2, w // k // 2 * 2), max(2, h // k // 2 * 2)


def neural_depth_ready(
    mode: str = SDK_DEPTH_MODE, resources: Path = ZED_RESOURCES
) -> bool:
    """Whether the ZED SDK can load ``mode``'s depth model without building it.

    The SDK optimizes a neural depth model for the GPU the first time a
    camera opens with it, which takes minutes and would hold up the video.
    True when the model and an optimized copy of it are both in
    ``resources``.
    """
    prefix = _NEURAL_MODELS.get(mode)
    if prefix is None:
        return False
    try:
        models = sorted(resources.glob(f"{prefix}*.model2"))
    except OSError:
        return False
    for model in models:
        rest = model.name[len(prefix) :]
        if not rest[:1].isdigit():
            continue  # NEURAL's prefix also matches the LIGHT and PLUS models
        try:
            if any(resources.glob(f".{model.name}_optimized*")):
                return True
        except OSError:
            return False
    return False


def apply_depth_specs(
    specs: dict[str, dict[str, Any]], depth_slots: Iterable[str]
) -> None:
    """Mark the relay camera specs that should also publish depth.

    ``specs`` is the relay's ``{slot: spec}`` dict (as built by
    ``cli/teleop.py::_start_video_relay``); it is changed in place. For each
    slot in ``depth_slots`` that is in ``specs`` and is a stereo camera
    (``spec["stereo"]``), sets ``spec["depth"] = {"fps": fps, "mode":
    SDK_DEPTH_MODE}``, with this host's rate (:func:`depth_fps`). Other slots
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
        if model is not None and not camera_info(model, "stereo").depth:
            continue
        spec["depth"] = {"fps": fps, "mode": SDK_DEPTH_MODE}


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
