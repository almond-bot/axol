"""What the servo's perception passes around: prompts, frames, estimates.

Poses and points are in Axol's torso frame (the IK's frame, the URDF's
``root``: +X forward, +Y left, +Z up), metres. Image pixels are ``(x, y)``
from the top-left corner of the frame's colour image.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

Pose = tuple[np.ndarray, np.ndarray]
"""``(position (3,), rotation (3, 3))``, as the IK's poses."""


@dataclass(frozen=True)
class Prompt:
    """What to segment in the first frame: one of a pixel, a box or a text.

    ``point`` is ``(x, y)`` and ``box`` ``(x1, y1, x2, y2)``, in pixels of the
    frame's colour image. ``text`` is a short noun phrase ("red block").
    """

    point: tuple[float, float] | None = None
    box: tuple[float, float, float, float] | None = None
    text: str | None = None
    flat: bool = False
    """It lies in the surface round it (a hole, a slot, a mark, a button): it
    is placed on that surface, whatever depth shows inside it."""

    def __post_init__(self) -> None:
        given = sum(v is not None for v in (self.point, self.box, self.text))
        if given != 1:
            raise ValueError("A servo prompt is one of a point, a box or a text.")
        if self.text is not None and not self.text.strip():
            raise ValueError("A text prompt can't be empty.")
        for values in (self.point, self.box):
            if values is not None and not all(math.isfinite(v) for v in values):
                raise ValueError("Prompt pixels must be finite numbers.")

    def scaled(self, sx: float, sy: float) -> Prompt:
        """This prompt with its pixels scaled (pixel centres kept)."""

        def px(x: float, s: float) -> float:
            return (x + 0.5) * s - 0.5

        if self.point is not None:
            at = (px(self.point[0], sx), px(self.point[1], sy))
            return Prompt(point=at, flat=self.flat)
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            box = (px(x1, sx), px(y1, sy), px(x2, sx), px(y2, sy))
            return Prompt(box=box, flat=self.flat)
        return self

    def describe(self) -> str:
        if self.text is not None:
            return f'"{self.text}"'
        if self.point is not None:
            return f"the point ({self.point[0]:.0f}, {self.point[1]:.0f})"
        assert self.box is not None
        return "the box ({:.0f}, {:.0f}, {:.0f}, {:.0f})".format(*self.box)


@dataclass(frozen=True, eq=False)
class ServoFrame:
    """One camera frame the tracker works on.

    ``rgb`` is the colour image (``[ih, iw, 3]``). ``depth`` is metres along
    the optical +Z axis on a grid that covers the same field of view
    (``[gh, gw]``, 0: none), and ``K`` the grid's pinhole intrinsics
    ``(fx, fy, cx, cy)``. Image pixel ``(u, v)`` sits at grid position
    ``((u + 0.5) * gw / iw - 0.5, (v + 0.5) * gh / ih - 0.5)``, as in the
    scene's live point clouds. ``T_torso_cam`` places the camera's optical
    frame (+X right, +Y down, +Z out of the lens) in the torso frame.
    """

    slot: str
    seq: int
    t: float
    rgb: np.ndarray
    depth: np.ndarray
    K: tuple[float, float, float, float]
    T_torso_cam: np.ndarray

    @property
    def image_size(self) -> tuple[int, int]:
        return int(self.rgb.shape[1]), int(self.rgb.shape[0])

    @property
    def grid_size(self) -> tuple[int, int]:
        return int(self.depth.shape[1]), int(self.depth.shape[0])


@dataclass(frozen=True, eq=False)
class FramePacket:
    """A frame on its way to the tracker process.

    Either a scene point cloud (``cloud``: an ``LPC1`` message, with
    ``T_torso_scene`` to place it in the torso frame), which the tracker
    process decodes, or a ready :class:`ServoFrame` (the simulator, tests).
    ``key`` tells frames apart: a packet with the same key as the last one is
    the same frame.
    """

    key: tuple[int, int]
    cloud: bytes | None = None
    T_torso_scene: np.ndarray | None = None
    frame: ServoFrame | None = None


@dataclass(eq=False)
class Segmentation:
    """A segmenter's answer for one frame: the target's mask and a score."""

    mask: np.ndarray | None
    """``[ih, iw]`` bool at the frame's image size, or None: not found."""
    score: float = 0.0
    """0..1: how sure the segmenter is that the mask is the target."""

    @property
    def area(self) -> int:
        return 0 if self.mask is None else int(np.count_nonzero(self.mask))


def _vec(value: Any) -> list[float] | None:
    return None if value is None else [float(v) for v in np.asarray(value).ravel()]


@dataclass
class TargetEstimate:
    """Where the target is in one frame, in the torso frame.

    ``found`` is False when the segmenter had no mask for it, or the mask had
    too little depth to place it. ``top`` is the middle of the target's top
    surface as seen along the approach axis, ``centroid`` the middle of every
    point seen on it, ``normal`` the top surface's normal (toward the
    camera) and ``grasp_axis`` its narrowest direction across the approach
    axis, the way fingers would close on it (a line: its sign means
    nothing). ``width_m`` and ``length_m`` are its size along the grasp axis
    and across it.
    """

    seq: int
    t: float
    found: bool
    score: float = 0.0
    confidence: float = 0.0
    area_px: int = 0
    reference_area_px: int = 0
    box: list[float] | None = None
    centroid: list[float] | None = None
    top: list[float] | None = None
    normal: list[float] | None = None
    grasp_axis: list[float] | None = None
    width_m: float = 0.0
    length_m: float = 0.0
    points: int = 0
    reprompted: bool = False
    decode_ms: float = 0.0
    segment_ms: float = 0.0
    total_ms: float = 0.0
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TargetEstimate:
        return cls(**data)

    def array(self, name: str) -> np.ndarray | None:
        value = getattr(self, name)
        return None if value is None else np.asarray(value, np.float64)

    @staticmethod
    def vec(value: Any) -> list[float] | None:
        return _vec(value)
