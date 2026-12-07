"""Depth frames from the ZED SDK's own depth maps.

A camera opened with the patched ``zedsrc`` (``depth-shm``) writes the SDK's
neural depth and the rectified left eye it belongs to into shared memory
(:class:`~almond_axol.video.depth_frames.DepthMapWriter`). The scene worker
reads them with :class:`~almond_axol.video.depth_frames.DepthMapReader` and
turns each map into a :class:`~almond_axol.scene.types.DepthFrame` here, with
the same range limits, edge cleaning and 2x2 decimation as stereo matching
(:class:`~almond_axol.scene.stereo.StereoDepth`), so the fusion sees the same
kind of frame from either source.

The SDK's rectified left frame is within a fraction of a degree of the left
lens's own frame (measured on a ZED X Mini: 0.1 to 0.2 degrees, the SDK
refines the lens rotation at open). The worker poses it as the left lens's
optical frame; the head camera's floor fit takes up the rest.
"""

from __future__ import annotations

import cv2
import numpy as np

from .stereo import MIN_DEPTH_M, clean_depth, decimate_depth
from .types import DepthFrame

BACKEND_NAME = "zed-sdk"


class SdkDepth:
    """Range-limit, clean and decimate one SDK depth map into a frame."""

    backend_name = BACKEND_NAME

    def __init__(
        self,
        *,
        min_depth: float = 0.3,
        max_depth: float = 6.0,
        decimate: int = 1,
        clean: bool = True,
    ) -> None:
        self.min_depth = max(float(min_depth), MIN_DEPTH_M)
        self.max_depth = float(max_depth)
        self.decimate = 2 if decimate >= 2 else 1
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
        d = np.nan_to_num(np.asarray(depth, np.float32), nan=0.0, posinf=0.0)
        d[(d < self.min_depth) | (d > self.max_depth)] = 0.0
        if self.clean:
            d = clean_depth(d)
        fx, fy, cx, cy = (float(v) for v in K)
        if self.decimate == 2:
            d = decimate_depth(d)
            h, w = d.shape
            rgb = cv2.resize(
                np.ascontiguousarray(rgb[: 2 * h, : 2 * w, :3]),
                (w, h),
                interpolation=cv2.INTER_AREA,
            )
            fx, fy = fx / 2, fy / 2
            cx, cy = (cx + 0.5) / 2 - 0.5, (cy + 0.5) / 2 - 0.5
        h, w = d.shape
        return DepthFrame(
            slot=slot,
            t=float(t),
            depth=d,
            rgb=np.ascontiguousarray(rgb[..., :3]),
            K=(fx, fy, cx, cy),
            w=w,
            h=h,
        )
