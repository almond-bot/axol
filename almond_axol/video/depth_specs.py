"""Ask the video relay for a low-rate stereo pair from each depth camera.

The relay subprocess owns the cameras (:mod:`almond_axol.video.video_proc`).
A camera spec with a ``"depth"`` key gets an extra branch that writes both
eyes, downscaled, into shared memory for the scene worker
(:mod:`almond_axol.video.depth_frames`). Only stereo cameras with depth (head
ZED X Mini, ZED X Nano wrists) get one; mono cameras never do.

Turning depth on is opt-in, per relay start:

1. Build the relay's ``{slot: spec}`` dict as today.
2. Call :func:`apply_depth_specs` with the slots that should feed the scene.
3. Start :class:`~almond_axol.video.video_proc.VideoRelayProcess`. Its
   :attr:`~almond_axol.video.video_proc.VideoRelayProcess.depth_sources` is
   then the ``list[DepthSourceSpec]`` to hand to
   :func:`almond_axol.scene.feed.set_depth_sources`.

The branch is also demand-gated: it runs only while a
:class:`~almond_axol.video.depth_frames.StereoPairReader` keeps reading, so a
relay started with depth costs nothing until the scene worker attaches.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from ..scene.types import DepthSourceSpec

_logger = logging.getLogger(__name__)

DEPTH_DIMS: tuple[int, int] = (640, 400)
"""Per-eye width and height of the shared stereo pair (pixels).

The height is for a 16:10 capture (HD1200, SVGA). The relay keeps the eye's
shape, so an HD1080 capture gets 640 x 360 (:func:`pair_dims`)."""

DEPTH_FPS = 3
"""Rate the depth branch writes pairs at (Hz)."""


def apply_depth_specs(
    specs: dict[str, dict[str, Any]], depth_slots: Iterable[str]
) -> None:
    """Mark the relay camera specs that should also publish a stereo pair.

    ``specs`` is the relay's ``{slot: spec}`` dict (as built by
    ``cli/teleop.py::_start_video_relay``); it is changed in place. For each
    slot in ``depth_slots`` that is in ``specs`` and is a stereo camera
    (``spec["stereo"]``), sets ``spec["depth"] = {"dims": DEPTH_DIMS, "fps":
    DEPTH_FPS}``. Other slots are left alone; unknown or mono slots are
    skipped. A spec whose ``"model"`` names a camera without depth is skipped
    too.
    """
    from ..zed.models import camera_info

    for slot in depth_slots:
        spec = specs.get(slot)
        if spec is None or not spec.get("stereo"):
            continue
        model = spec.get("model")
        if model is not None and not camera_info(model, "stereo").depth:
            continue
        spec["depth"] = {"dims": DEPTH_DIMS, "fps": DEPTH_FPS}


def pair_dims(
    eye_width: int, eye_height: int, dims: tuple[int, int] = DEPTH_DIMS
) -> tuple[int, int]:
    """Per-eye pair size for a ``eye_width`` x ``eye_height`` capture.

    Keeps ``dims``' width and the eye's shape; both sides even (the VIC
    scaler and NV12 want even sizes).
    """
    width = max(2, int(dims[0]) // 2 * 2)
    if eye_width <= 0 or eye_height <= 0:
        return width, max(2, int(dims[1]) // 2 * 2)
    height = max(2, int(round(width * eye_height / eye_width / 2)) * 2)
    return width, height


def depth_sources_from_meta(
    depth_meta: Iterable[dict[str, Any]],
) -> list[DepthSourceSpec]:
    """One :class:`DepthSourceSpec` per depth camera the relay opened.

    ``depth_meta`` is the relay's ready-message list: each entry is the
    :attr:`StereoPairWriter.meta` plus the camera's ``serial``,
    ``resolution`` and (when the caller knew it) ``model``. The returned
    spec's ``shm_meta`` is that dict, plus what the capture side knows about
    the camera:

    * ``model``: product name ("ZED X Mini").
    * ``mount_link``: URDF optical frame of the left lens, or None.
    * ``baseline_m``: lens spacing (m), from the factory calibration when
      readable, else the model's nominal value, else None.
    * ``K``: unrectified left-eye ``[fx, fy, cx, cy]`` at the pair size, from
      the factory calibration, or None.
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
            width, height = int(meta["width"]), int(meta["height"])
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
                "K": list(calib.scaled_K(width, height)) if calib else None,
                "min_depth_m": info.min_depth_m,
                "max_depth_m": info.max_depth_m,
            }
        )
        out.append(
            DepthSourceSpec(
                slot=slot,
                serial=serial,
                model_name=info.name,
                kind="stereo-shm",
                shm_meta=shm_meta,
                calib_resolution=resolution,
            )
        )
    return out
