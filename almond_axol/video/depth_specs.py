"""Ask the video relay for a low-rate stereo pair from each depth camera.

The relay subprocess owns the cameras (:mod:`almond_axol.video.video_proc`).
A camera spec with a ``"depth"`` key gets an extra branch that writes both
eyes, downscaled, into shared memory for the scene worker
(:mod:`almond_axol.video.depth_frames`). Only stereo cameras with depth (head
ZED X Mini, ZED X Nano wrists) get one; mono cameras never do.

Stub owned by WS2: signatures and contract only.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

DEPTH_DIMS: tuple[int, int] = (640, 400)
"""Per-eye width and height of the shared stereo pair (pixels)."""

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
    skipped.
    """
    raise NotImplementedError
