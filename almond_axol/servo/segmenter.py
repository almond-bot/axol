"""Segmenters: find the target in the first frame, then follow it.

A :class:`Segmenter` answers two calls with a :class:`~.types.Segmentation`:

- ``start(frame, prompt)``: segment what the prompt points at and start
  following it (any earlier target is forgotten).
- ``track(frame)``: the same target in a later frame.

Backends, by name (:func:`make_segmenter`):

``sam3``
    Meta's SAM 3 through Hugging Face transformers (:mod:`.sam3`). Needs the
    ``sam3`` extra and access to the gated ``facebook/sam3`` weights. The
    model loads when the tracker process builds the segmenter, which is at
    the first servo.
``sam2-small``, ``sam2-tiny``
    SAM 2.1: smaller and faster, not gated, and without words
    (:mod:`.small`).
``colour``
    The connected region of the prompted pixel's colour. Only good for the
    simulator's flat-coloured world, where it lets the servo run with no
    weights.

A segmenter may also have ``everything(rgb, points, size)``, every thing
under some pixels of one image, and ``concept(rgb, words, size)``, every
instance of what words describe, with ``knows_words`` while it can answer
without loading anything. :mod:`.things` uses them to list what a
frame shows.

Tests pass their own segmenter (a factory, see
:class:`~almond_axol.servo.worker.TrackerHandle`).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .types import Prompt, Segmentation, ServoFrame

BACKENDS = ("sam3", "sam2-small", "sam2-tiny", "colour")


class Segmenter(Protocol):
    name: str

    def start(self, frame: ServoFrame, prompt: Prompt) -> Segmentation: ...
    def track(self, frame: ServoFrame) -> Segmentation: ...
    def close(self) -> None: ...


def sam3_installed() -> bool:
    """Whether SAM 3 can run: the ``sam3`` extra (transformers) in this
    environment, or the servo's GPU environment (:mod:`.gpu_env`)."""
    from . import gpu_env  # noqa: PLC0415

    if gpu_env.site_packages() is not None:
        return True
    try:
        return importlib.util.find_spec("transformers") is not None
    except (ImportError, ValueError):
        return False


def make_segmenter(name: str) -> Segmenter:
    """The segmenter called ``name`` (see the module docs)."""
    if name == "sam3":
        from .sam3 import Sam3Segmenter  # noqa: PLC0415

        return Sam3Segmenter()
    if name in ("sam2-small", "sam2-tiny"):
        from .small import SmallSegmenter  # noqa: PLC0415

        return SmallSegmenter(name)
    if name == "colour":
        return ColourSegmenter()
    raise ValueError(
        f"Unknown segmenter {name!r}. Choose one of {', '.join(BACKENDS)}."
    )


# The hue (OpenCV's 0..180) a colour's name stands for.
COLOUR_HUES = {
    "red": 0.0,
    "orange": 14.0,
    "brown": 14.0,
    "yellow": 27.0,
    "green": 60.0,
    "cyan": 90.0,
    "blue": 115.0,
    "purple": 140.0,
    "pink": 160.0,
}


def colour_in(text: str) -> float | None:
    """The hue of the first colour named in ``text``, or None."""
    for word in text.lower().replace("-", " ").split():
        hue = COLOUR_HUES.get(word.strip(".,;:!?\"'"))
        if hue is not None:
            return hue
    return None


class ColourSegmenter:
    """The region around a pixel that has its colour (see the module docs).

    ``start`` takes the hue and brightness at the prompt's pixel (a box's
    middle) and keeps the connected region of pixels close to them; ``track``
    keeps the region of that colour nearest to where the target was. A text
    prompt that names a colour ("the red block") takes the largest region of
    that colour.
    """

    name = "colour"

    def __init__(self, hue_tol: float = 12.0, sat_min: int = 60) -> None:
        self.hue_tol = hue_tol
        self.sat_min = sat_min
        self._hue: float | None = None
        self._centre: tuple[float, float] | None = None

    def _matching(self, frame: ServoFrame) -> np.ndarray:
        import cv2  # noqa: PLC0415

        assert self._hue is not None
        hsv = cv2.cvtColor(np.ascontiguousarray(frame.rgb), cv2.COLOR_RGB2HSV)
        hue = hsv[..., 0].astype(np.float32)
        diff = np.abs(hue - self._hue)
        diff = np.minimum(diff, 180.0 - diff)
        return (diff <= self.hue_tol) & (hsv[..., 1] >= self.sat_min)

    def _region(self, frame: ServoFrame, near: tuple[float, float]) -> Segmentation:
        import cv2  # noqa: PLC0415

        match = self._matching(frame).astype(np.uint8)
        count, labels, stats, centres = cv2.connectedComponentsWithStats(match, 8)
        if count <= 1:
            return Segmentation(None, 0.0)
        x, y = near
        h, w = labels.shape
        xi, yi = min(w - 1, max(0, round(x))), min(h - 1, max(0, round(y)))
        label = int(labels[yi, xi])
        if label == 0:
            d = np.hypot(centres[1:, 0] - x, centres[1:, 1] - y)
            big = stats[1:, cv2.CC_STAT_AREA] >= 6
            if not big.any():
                return Segmentation(None, 0.0)
            d[~big] = np.inf
            label = int(np.argmin(d)) + 1
        mask = labels == label
        cx, cy = centres[label]
        self._centre = (float(cx), float(cy))
        return Segmentation(mask, 1.0)

    def _largest(self, frame: ServoFrame) -> Segmentation:
        """The largest region of the colour kept in ``_hue``."""
        import cv2  # noqa: PLC0415

        match = self._matching(frame).astype(np.uint8)
        count, labels, stats, centres = cv2.connectedComponentsWithStats(match, 8)
        if count <= 1:
            self._hue = None
            return Segmentation(None, 0.0)
        label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        if int(stats[label, cv2.CC_STAT_AREA]) < 6:
            self._hue = None
            return Segmentation(None, 0.0)
        cx, cy = centres[label]
        self._centre = (float(cx), float(cy))
        return Segmentation(labels == label, 1.0)

    def start(self, frame: ServoFrame, prompt: Prompt) -> Segmentation:
        import cv2  # noqa: PLC0415

        if prompt.text is not None:
            hue = colour_in(prompt.text)
            if hue is None:
                raise ValueError(
                    "The colour segmenter finds an object by a colour's name "
                    f"({', '.join(COLOUR_HUES)}), a point or a box."
                )
            self._hue = hue
            return self._largest(frame)
        if prompt.point is not None:
            x, y = prompt.point
        else:
            assert prompt.box is not None
            x1, y1, x2, y2 = prompt.box
            x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        h, w = frame.rgb.shape[:2]
        xi, yi = min(w - 1, max(0, round(x))), min(h - 1, max(0, round(y)))
        hsv = cv2.cvtColor(np.ascontiguousarray(frame.rgb), cv2.COLOR_RGB2HSV)
        self._hue = float(hsv[yi, xi, 0])
        if int(hsv[yi, xi, 1]) < self.sat_min:
            self._hue = None
            return Segmentation(None, 0.0)
        return self._region(frame, (x, y))

    def track(self, frame: ServoFrame) -> Segmentation:
        if self._hue is None or self._centre is None:
            return Segmentation(None, 0.0)
        return self._region(frame, self._centre)

    def everything(
        self,
        rgb: np.ndarray,
        points: Sequence[tuple[float, float]],
        size: tuple[int, int],
    ) -> list[tuple[int, np.ndarray, float]]:
        """Every connected region of one of :data:`COLOUR_HUES`' colours,
        and the first of ``points`` on each (-1: none). What :meth:`start`
        follows isn't touched."""
        import cv2  # noqa: PLC0415

        image = cv2.resize(
            np.ascontiguousarray(rgb), size, interpolation=cv2.INTER_NEAREST
        )
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue = hsv[..., 0].astype(np.float32)
        hues = np.array(sorted(set(COLOUR_HUES.values())), np.float32)
        away = np.abs(hue[..., None] - hues)
        nearest = np.argmin(np.minimum(away, 180.0 - away), axis=-1)
        h, w = rgb.shape[:2]
        at = [
            (
                min(size[0] - 1, max(0, round((x + 0.5) * size[0] / w - 0.5))),
                min(size[1] - 1, max(0, round((y + 0.5) * size[1] / h - 0.5))),
            )
            for x, y in points
        ]
        out: list[tuple[int, np.ndarray, float]] = []
        for k in range(len(hues)):
            match = ((nearest == k) & (hsv[..., 1] >= self.sat_min)).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(match, 8)
            for label in range(1, count):
                if int(stats[label, cv2.CC_STAT_AREA]) < 6:
                    continue
                under = [i for i, (x, y) in enumerate(at) if labels[y, x] == label]
                out.append((under[0] if under else -1, labels == label, 1.0))
        return out

    # A colour's name is all the words it needs.
    knows_words = True

    def concept(
        self, rgb: np.ndarray, words: str, size: tuple[int, int]
    ) -> list[tuple[np.ndarray, float]]:
        """The regions of the colour ``words`` names, if any."""
        import cv2  # noqa: PLC0415

        hue = colour_in(words)
        if hue is None:
            return []
        image = cv2.resize(
            np.ascontiguousarray(rgb), size, interpolation=cv2.INTER_NEAREST
        )
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        away = np.abs(hsv[..., 0].astype(np.float32) - hue)
        match = (np.minimum(away, 180.0 - away) <= self.hue_tol) & (
            hsv[..., 1] >= self.sat_min
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            match.astype(np.uint8), 8
        )
        return [
            (labels == k, 1.0)
            for k in range(1, count)
            if int(stats[k, cv2.CC_STAT_AREA]) >= 6
        ]

    def close(self) -> None:
        self._hue = None
        self._centre = None
