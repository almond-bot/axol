"""The tracker: a segmenter plus depth, one estimate per frame.

:class:`Tracker` runs in the tracker process (:mod:`.worker`). It starts the
segmenter on the first frame with the prompt, then follows the target and
turns each mask into a :class:`~.types.TargetEstimate` in the torso frame
(:func:`~.geometry.place_target`):

- A frame whose mask is missing, scores under ``min_score``, shrinks under
  ``min_area`` of the first mask or grows past ``max_area`` of it (it ran
  into the background) counts as a miss. After a miss the segmenter starts
  again from the box of the last good mask (the tracker may have dropped
  the target, but it is likely still near there). What it finds there
  counts only when its box overlaps that last box (``min_overlap``, as
  intersection over union): a target that went away leaves the table under
  its box, which must not become the target.
- The first mask's area is scaled by how much nearer the target is now, so
  a camera that comes closer (a gripper going in) doesn't see it "grow".
- ``confidence`` is the segmenter's score scaled down when the mask is
  smaller than the first one (part of the target is hidden, so its middle
  moves).

:func:`decode` turns a :class:`~.types.FramePacket` into a frame: a scene
point cloud is decoded here (the JPEG and the depth), off the serve
process.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .geometry import mask_box, mask_on_grid, on_surface, place_target
from .segmenter import Segmenter
from .types import FramePacket, Prompt, Segmentation, ServoFrame, TargetEstimate

_logger = logging.getLogger(__name__)


def decode(packet: FramePacket) -> ServoFrame:
    """The frame a packet carries (decoding a scene point cloud)."""
    if packet.frame is not None:
        return packet.frame
    if packet.cloud is None:
        raise ValueError("A frame packet carries a frame or a point cloud.")
    import cv2  # noqa: PLC0415

    from ..scene.clouds import decode_cloud  # noqa: PLC0415

    cloud = decode_cloud(packet.cloud)
    bgr = cv2.imdecode(np.frombuffer(cloud.jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The camera image couldn't be read.")
    T = np.eye(4)
    if packet.T_torso_scene is not None:
        T = np.asarray(packet.T_torso_scene, np.float64)
    return ServoFrame(
        slot=cloud.slot,
        seq=int(cloud.seq),
        t=float(cloud.t),
        rgb=np.ascontiguousarray(bgr[..., ::-1]),
        depth=np.asarray(cloud.depth, np.float32),
        K=cloud.K,
        T_torso_cam=T @ np.asarray(cloud.T_scene_cam, np.float64),
    )


def _overlap(a: list[float], b: list[float]) -> float:
    """Intersection over union of two ``[x1, y1, x2, y2]`` pixel boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)  # noqa: E731
    return float(inter / (area(a) + area(b) - inter))


def _range(seg: Segmentation, frame: ServoFrame) -> float | None:
    """How far the masked part of ``frame`` is (m), or None without depth."""
    if seg.mask is None:
        return None
    z = np.asarray(frame.depth)[mask_on_grid(seg.mask, frame)]
    z = z[np.isfinite(z) & (z > 0.0)]
    return float(np.median(z)) if len(z) else None


class Tracker:
    """Follows one target through frames (see the module docs)."""

    def __init__(
        self,
        segmenter: Segmenter,
        *,
        min_score: float = 0.5,
        min_area: float = 0.2,
        max_area: float = 3.0,
        min_overlap: float = 0.3,
        min_pixels: int = 12,
    ) -> None:
        self.segmenter = segmenter
        self.min_score = min_score
        self.min_area = min_area
        self.max_area = max_area
        self.min_overlap = min_overlap
        self.min_pixels = min_pixels
        self._axis = np.array([0.0, 0.0, 1.0])
        self._reference_area = 0
        self._reference_range: float | None = None
        self._last_box: list[float] | None = None
        self._started = False
        self._flat = False

    def start(
        self, frame: ServoFrame, prompt: Prompt, axis: np.ndarray | None = None
    ) -> TargetEstimate:
        """Find the prompt's target in ``frame`` and start following it."""
        if axis is not None:
            self._axis = np.asarray(axis, np.float64)
        self._flat = prompt.flat
        self._reference_area = 0
        self._reference_range = None
        self._last_box = None
        began = time.perf_counter()
        seg = self.segmenter.start(frame, prompt)
        ms = (time.perf_counter() - began) * 1000.0
        self._started = True
        if seg.mask is not None and seg.area >= self.min_pixels:
            self._reference_area = seg.area
            self._reference_range = _range(seg, frame)
        return self._estimate(frame, seg, ms, reprompted=False)

    def update(self, frame: ServoFrame) -> TargetEstimate:
        """The target in a later frame."""
        if not self._started:
            return TargetEstimate(
                seq=frame.seq, t=frame.t, found=False, note="not started"
            )
        began = time.perf_counter()
        seg = self.segmenter.track(frame)
        reprompted = False
        if not self._good(seg, frame) and self._last_box is not None:
            last = self._last_box
            seg = self.segmenter.start(frame, Prompt(box=tuple(last)))  # type: ignore[arg-type]
            reprompted = True
            found = None if seg.mask is None else mask_box(seg.mask)
            if found is None or _overlap(found, last) < self.min_overlap:
                seg = Segmentation(None, seg.score)
        ms = (time.perf_counter() - began) * 1000.0
        if self._reference_area == 0 and self._good(seg, frame):
            self._reference_area = seg.area
            self._reference_range = _range(seg, frame)
        return self._estimate(frame, seg, ms, reprompted=reprompted)

    def _expected(self, seg: Segmentation, frame: ServoFrame) -> float:
        """The first mask's area (pixels) at the range ``seg`` is at."""
        ref = float(self._reference_area)
        now = _range(seg, frame)
        if not ref or now is None or self._reference_range is None:
            return ref
        return ref * (self._reference_range / now) ** 2

    def _good(self, seg: Segmentation, frame: ServoFrame) -> bool:
        if seg.mask is None or seg.score < self.min_score:
            return False
        area = seg.area
        if area < self.min_pixels:
            return False
        ref = self._expected(seg, frame)
        return not ref or self.min_area * ref <= area <= self.max_area * ref

    def _estimate(
        self, frame: ServoFrame, seg: Segmentation, ms: float, *, reprompted: bool
    ) -> TargetEstimate:
        out = TargetEstimate(
            seq=frame.seq,
            t=frame.t,
            found=False,
            score=float(seg.score),
            area_px=seg.area,
            reference_area_px=self._reference_area,
            reprompted=reprompted,
            segment_ms=ms,
        )
        if not self._good(seg, frame):
            out.note = "no mask" if seg.mask is None else "weak mask"
            return out
        assert seg.mask is not None
        on = on_surface(seg.mask, frame) if self._flat else frame
        placed = None if on is None else place_target(seg.mask, on, self._axis)
        if placed is None:
            out.note = "no depth on the mask"
            # Where the image shows it, for a caller that places it another
            # way (the agent's find).
            out.extra["box"] = mask_box(seg.mask)
            return out
        self._last_box = mask_box(seg.mask)
        ratio = 1.0
        if self._reference_area:
            ratio = min(1.0, seg.area / self._expected(seg, frame))
        out.found = True
        out.box = self._last_box
        out.confidence = float(max(0.0, min(1.0, seg.score * ratio)))
        out.top = TargetEstimate.vec(placed["top"])
        out.centroid = TargetEstimate.vec(placed["centroid"])
        out.normal = TargetEstimate.vec(placed["normal"])
        out.grasp_axis = TargetEstimate.vec(placed["grasp_axis"])
        out.width_m = float(placed["width_m"])  # type: ignore[arg-type]
        out.length_m = float(placed["length_m"])  # type: ignore[arg-type]
        out.points = int(placed["points"])  # type: ignore[call-overload]
        return out

    def close(self) -> None:
        try:
            self.segmenter.close()
        except Exception:  # noqa: BLE001 - closing is best effort
            _logger.debug("servo: closing the segmenter failed", exc_info=True)
