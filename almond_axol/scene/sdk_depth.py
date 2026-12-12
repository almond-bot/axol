"""Depth frames from the ZED SDK's own depth maps.

A depth camera opened with the patched ``zedsrc`` (``depth-shm``) writes the
SDK's neural depth and the rectified left eye it belongs to into shared memory
(:class:`~almond_axol.video.depth_frames.DepthMapWriter`). The scene worker
reads them with :class:`~almond_axol.video.depth_frames.DepthMapReader` and
turns each map into a :class:`~almond_axol.scene.types.DepthFrame` here: depth
outside the camera's range is dropped, and so are the pixels on a depth edge
and small specks (:func:`clean_depth`). The frame keeps the map's full size;
the fusion picks how many of its pixels to use
(:meth:`~almond_axol.scene.voxels.ChunkedScene.integrate`).

The SDK's rectified left frame is within a fraction of a degree of the left
lens's own frame (measured on a ZED X Mini: 0.1 to 0.2 degrees, the SDK
refines the lens rotation at open). The worker poses it as the left lens's
optical frame; the head camera's floor fit takes up the rest.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import DepthFrame

BACKEND_NAME = "zed-sdk"

# Depth outside this range is dropped (metres).
MIN_DEPTH_M = 0.08
MAX_DEPTH_M = 6.0
# A pixel whose 3x3 neighbourhood spans more than this fraction of its depth
# sits on a depth edge: depth there falls between the two surfaces.
EDGE_REL = 0.06
# Connected regions of fewer pixels than this (per 640x400 frame, scaled with
# the image) are specks of wrong depth.
SPECK_PX = 40

_KERNEL = np.ones((3, 3), np.uint8)


def clean_depth(
    depth: np.ndarray,
    *,
    edge_rel: float = EDGE_REL,
    speck_px: int = SPECK_PX,
    min_depth: float = 0.0,
    max_depth: float = np.inf,
) -> np.ndarray:
    """``depth`` with edge pixels and small specks set to 0 (a new array).

    * Depth outside ``[min_depth, max_depth]`` (and NaN) is dropped first.
    * A pixel whose valid 3x3 neighbours span more than ``edge_rel`` of its
      depth is on a depth edge. Such pixels get a depth between the near and
      the far surface, which shows as a fringe of points floating off every
      object's outline.
    * A region of similar depth (neighbours within 4%) smaller than
      ``speck_px`` pixels, scaled to the image size, is a mismatch.
    """
    d = np.asarray(depth, np.float32)
    lo_ok = max(float(min_depth), np.finfo(np.float32).tiny)
    valid = (d >= lo_ok) & (d <= max_depth)
    if not valid.any():
        return np.zeros(d.shape, np.float32)
    d = np.where(valid, d, np.float32(0.0))
    hi = cv2.dilate(d, _KERNEL)
    lo = cv2.erode(np.where(valid, d, np.float32(np.inf)), _KERNEL)
    hi -= lo
    keep = valid & (hi <= np.float32(edge_rel) * d)
    out = np.where(keep, d, np.float32(0.0))
    area = speck_px * out.size / (640 * 400)
    if area >= 2:
        # Group pixels into regions of continuous depth on a quantized
        # inverse depth (disparity-like) image; drop the small ones. 0 stays
        # 0: filterSpeckles leaves pixels at its new value alone.
        inv = np.minimum(np.float32(1000.0) / np.maximum(out, np.float32(1e-3)), 32000)
        inv = (inv * keep).astype(np.int16)
        # filterSpeckles: newVal 0, maxSpeckleSize, maxDiff in inv units.
        # 1000/z units: 4% of depth at 1 m is 40, at 3 m 13.
        cv2.filterSpeckles(inv, 0, int(area), 12)
        out *= inv != 0
    return out


class SdkDepth:
    """Range-limit and clean one SDK depth map into a frame."""

    backend_name = BACKEND_NAME

    def __init__(
        self,
        *,
        min_depth: float = 0.3,
        max_depth: float = MAX_DEPTH_M,
        clean: bool = True,
    ) -> None:
        self.min_depth = max(float(min_depth), MIN_DEPTH_M)
        self.max_depth = float(max_depth)
        self.clean = bool(clean)

    def frame(
        self,
        slot: str,
        t: float,
        depth: np.ndarray,
        rgb: np.ndarray,
        K: tuple[float, float, float, float],
    ) -> DepthFrame:
        """A :class:`DepthFrame` from a map in metres (0: none) and its RGB eye."""
        d = np.asarray(depth, np.float32)
        if self.clean:
            d = clean_depth(d, min_depth=self.min_depth, max_depth=self.max_depth)
        else:
            d = np.where(
                (d >= self.min_depth) & (d <= self.max_depth), d, np.float32(0.0)
            )
        h, w = d.shape
        fx, fy, cx, cy = (float(v) for v in K)
        return DepthFrame(
            slot=slot,
            t=float(t),
            depth=d,
            rgb=np.ascontiguousarray(rgb[..., :3]),
            K=(fx, fy, cx, cy),
            w=w,
            h=h,
        )
