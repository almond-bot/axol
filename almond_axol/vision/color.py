"""Regions of a named colour in an RGB image (no model).

Each colour is one or more HSV boxes in OpenCV's ranges (hue 0..180,
saturation and value 0..255). The defaults suit indoor light. A robot's own
ranges go in :data:`OVERRIDES` (JSON, ``{"orange": [[h0, h1, s0, s1, v0, v1],
...]}``), which replace a default colour or add a new one.

A hit is one connected region at least ``min_area`` pixels large. Its pixel is
the region's most inward pixel (furthest from its edges; of those, the one
nearest its centroid), so a ring or an L-shape gives a pixel well on the
colour, and a solid patch its middle. Its score is how much of its box the region
fills (1.0: a solid rectangle).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

# Hue in OpenCV's 0..180, saturation and value 0..255: (h0, h1, s0, s1, v0, v1).
Range = tuple[int, int, int, int, int, int]

COLORS: dict[str, tuple[Range, ...]] = {
    "red": ((0, 7, 90, 255, 60, 255), (170, 180, 90, 255, 60, 255)),
    "orange": ((8, 21, 120, 255, 140, 255),),
    "yellow": ((22, 35, 90, 255, 100, 255),),
    "green": ((36, 85, 60, 255, 40, 255),),
    "blue": ((90, 130, 80, 255, 40, 255),),
    "purple": ((131, 165, 60, 255, 40, 255),),
    # Pale red, bright: a salmon sticker dot (RGB about 182, 132, 131).
    "pink": ((0, 6, 35, 140, 130, 255), (166, 180, 35, 140, 130, 255)),
    # Dark orange: cardboard, wood.
    "brown": ((5, 25, 60, 255, 30, 139),),
    "black": ((0, 180, 0, 255, 0, 50),),
    "white": ((0, 180, 0, 40, 190, 255),),
    "gray": ((0, 180, 0, 40, 51, 189),),
}
# The robot's own ranges (see the module docs).
OVERRIDES = Path.home() / ".almond" / "vision" / "colors.json"
# The smallest region that counts, in pixels of the image searched.
MIN_AREA_PX = 150
MAX_HITS = 10


@dataclass(frozen=True)
class ColorHit:
    box: tuple[int, int, int, int]
    """``(x1, y1, x2, y2)``, pixels, the end exclusive."""
    pixel: tuple[float, float]
    area_px: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": list(self.box),
            "pixel": [round(self.pixel[0], 1), round(self.pixel[1], 1)],
            "area_px": self.area_px,
            "score": round(self.score, 3),
        }


def _valid(r: Any) -> Range:
    vals = [int(v) for v in r]
    if len(vals) != 6:
        raise ValueError("a colour range is [h0, h1, s0, s1, v0, v1]")
    h0, h1, s0, s1, v0, v1 = vals
    if not (0 <= h0 <= h1 <= 180 and 0 <= s0 <= s1 <= 255 and 0 <= v0 <= v1 <= 255):
        raise ValueError(f"colour range {vals} is outside hue 0-180, sat/value 0-255")
    return (h0, h1, s0, s1, v0, v1)


def colors(path: Path | None = None) -> dict[str, tuple[Range, ...]]:
    """The default colours with the robot's own ranges applied."""
    out = dict(COLORS)
    path = OVERRIDES if path is None else path
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return out
    except (OSError, ValueError) as exc:
        _logger.warning("vision: ignoring %s: %s", path, exc)
        return out
    if not isinstance(raw, dict):
        _logger.warning("vision: ignoring %s: not an object", path)
        return out
    for name, ranges in raw.items():
        try:
            out[str(name).lower()] = tuple(_valid(r) for r in ranges)
        except (TypeError, ValueError) as exc:
            _logger.warning("vision: ignoring colour %r in %s: %s", name, path, exc)
    return out


def ranges_for(
    color: str | None = None,
    hue: tuple[float, float] | None = None,
    table: dict[str, tuple[Range, ...]] | None = None,
) -> tuple[Range, ...]:
    """The HSV ranges for ``color``, or for a custom hue band ``hue``
    (degrees 0..360, wrapping past 360), which takes saturated colours only."""
    if hue is not None:
        a, b = (float(v) % 360.0 for v in hue)
        lo, hi = round(a / 2.0), round(b / 2.0)
        if lo <= hi:
            return ((lo, hi, 70, 255, 40, 255),)
        return ((lo, 180, 70, 255, 40, 255), (0, hi, 70, 255, 40, 255))
    table = colors() if table is None else table
    name = (color or "").strip().lower()
    if name == "grey":
        name = "gray"
    if name not in table:
        raise ValueError(
            f"No colour {color!r}. Colours: {', '.join(sorted(table))}, or give a hue range."
        )
    return table[name]


def mask(rgb: np.ndarray, ranges: tuple[Range, ...]) -> np.ndarray:
    """Pixels of ``rgb`` in any of ``ranges`` (bool, the image's size)."""
    import cv2  # noqa: PLC0415

    blurred = cv2.GaussianBlur(np.ascontiguousarray(rgb), (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    out = np.zeros(hsv.shape[:2], np.uint8)
    for h0, h1, s0, s1, v0, v1 in ranges:
        out |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    kernel = np.ones((5, 5), np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    return out > 0


def find(
    rgb: np.ndarray,
    color: str | None = None,
    *,
    hue: tuple[float, float] | None = None,
    min_area: int = MIN_AREA_PX,
    max_hits: int = MAX_HITS,
    table: dict[str, tuple[Range, ...]] | None = None,
) -> list[ColorHit]:
    """Regions of ``color`` (or ``hue``) in ``rgb``, largest first."""
    import cv2  # noqa: PLC0415

    on = mask(rgb, ranges_for(color, hue, table)).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(on, 8)
    hits: list[ColorHit] = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < max(1, int(min_area)):
            continue
        cx, cy = centroids[k]
        own = np.pad((labels[y : y + h, x : x + w] == k).astype(np.uint8), 1)
        inward = cv2.distanceTransform(own, cv2.DIST_L2, 5)[1:-1, 1:-1]
        ys, xs = np.nonzero(inward >= inward.max() - 0.5)
        near = int(np.argmin((xs + x - cx) ** 2 + (ys + y - cy) ** 2))
        hits.append(
            ColorHit(
                box=(x, y, x + w, y + h),
                pixel=(float(xs[near] + x), float(ys[near] + y)),
                area_px=area,
                score=area / float(w * h),
            )
        )
    hits.sort(key=lambda hit: -hit.area_px)
    return hits[: max(1, int(max_hits))]
