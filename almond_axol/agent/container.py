"""A box's rim, measured from a wrist camera held above it.

The survey's overhead camera looks at a box from a metre away and low: on a
robot it had found the far half of an 8 x 11 cm box, then a 2 cm strip of its
rim, with the rim 2.2 cm high instead of 5, and a part was dropped outside.
From above the box a wrist camera's depth shows the whole rim, to a
millimetre. :func:`measure` finds it there, before anything is let go:

1. The surface the box stands on is the plane most of the depth lies on
   (:func:`support`).
2. What stands highest near where the box was kept is its rim: a thin closed
   ring at one height.
3. The smallest rectangle round the ring is the box from above. It counts
   when enough of its sides is rim, and what is inside is lower.

Lengths are in metres, in the frame the points come in (z up).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# The height map's cell (m).
CELL_M = 0.002
# A box's rim is at least and at most this high above the surface.
RIM_MIN_M = 0.012
RIM_MAX_M = 0.30
# What stands at least this high (m, each in turn) is looked at as one thing:
# low walls at the first, a box among cables and tools at the others.
LEVELS_M = (RIM_MIN_M, 0.025, 0.04, 0.06, 0.10)
# A cell is rim from this share of the rim's height: a thin wall seen at a
# slant measures lower than one seen from above.
RIM_SHARE = 0.6
# A box's sides are between these.
SIDE_MIN_M = 0.03
SIDE_MAX_M = 0.60
# A side is seen when rim shows along this share of it. All four make the
# whole box; with three the fourth is where the ring's ends reach.
SIDE_SEEN = 0.35
# How far from the fitted side rim still counts as on it (m).
ON_SIDE_M = 0.008
# Of the cells seen inside the rim, at most this share is as high as it: a
# block or a lid has no opening.
FILLED_MAX = 0.25
# How thick a wall is taken to be (m).
WALL_M = 0.002
# The support plane: rounds, and how far off it a point still is on it (m).
PLANE_ROUNDS = 12
PLANE_OFF_M = 0.002
TILT_MAX_DEG = 8.0


@dataclass
class Rim:
    """A box's opening as seen from above."""

    centre: np.ndarray
    """Its middle, at the rim."""
    u: np.ndarray
    v: np.ndarray
    """Half of each side, level, the shorter first."""
    height: float
    """The rim above the surface the box stands on."""
    sides: int
    """How many of its four sides show."""
    cut: bool
    """Whether the edge of what the camera sees cuts it off: its middle is
    then further that way."""

    @property
    def whole(self) -> bool:
        return self.sides == 4 and not self.cut

    @property
    def size(self) -> tuple[float, float]:
        return 2 * float(np.linalg.norm(self.u)), 2 * float(np.linalg.norm(self.v))


def points_of(depth: np.ndarray, K: Any, T: np.ndarray) -> np.ndarray:
    """``depth``'s pixels as points, ``(h, w, 3)``, through the camera pose
    ``T``; NaN where there is none."""
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    fx, fy, cx, cy = (float(k) for k in K)
    v, u = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    points = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], -1)
    T = np.asarray(T, np.float64)
    return points @ T[:3, :3].T + T[:3, 3]


def support(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The level plane most of ``points`` (``(n, 3)``) lie on: its normal
    (up) and a point of it. None without one."""
    x = points[np.isfinite(points).all(axis=1)]
    if len(x) < 2000:
        return None
    x = x[:: max(1, len(x) // 40000)]
    # The commonest height starts it.
    z = x[:, 2]
    counts, edges = np.histogram(z, bins=max(8, int(np.ptp(z) / 0.005) + 1))
    k = int(np.argmax(counts))
    keep = np.abs(z - (edges[k] + edges[k + 1]) / 2) < 0.02
    normal = np.array([0.0, 0.0, 1.0])
    middle = x[keep].mean(axis=0)
    for _ in range(PLANE_ROUNDS):
        if keep.sum() < 500:
            return None
        middle = x[keep].mean(axis=0)
        normal = np.linalg.svd(x[keep] - middle, full_matrices=False)[2][2]
        normal = normal if normal[2] > 0 else -normal
        off = (x - middle) @ normal
        wide = 2.5 * 1.4826 * float(np.median(np.abs(off[keep])))
        keep = np.abs(off) < max(wide, PLANE_OFF_M)
    if math.degrees(math.acos(min(1.0, float(normal[2])))) > TILT_MAX_DEG:
        return None
    return normal, middle


def measure(
    points: np.ndarray, near: np.ndarray, reach: float = 0.15
) -> tuple[Rim | None, str]:
    """The rim of the box nearest ``near`` (its middle as kept), from
    ``points`` (``(h, w, 3)``, :func:`points_of`), or None and why not.
    ``reach``: how far from there any of it may be."""
    import cv2  # noqa: PLC0415

    flat = points.reshape(-1, 3)
    plane = support(flat)
    if plane is None:
        return None, "the surface it stands on doesn't show"
    normal, middle = plane
    seen = np.isfinite(flat).all(axis=1)
    x = flat[seen]
    up = (x - middle) @ normal
    near = np.asarray(near, np.float64)
    side = reach + SIDE_MAX_M / 2
    inside = (np.abs(x[:, :2] - near[:2]) < side).all(axis=1) & (up < RIM_MAX_M)
    x, up = x[inside], up[inside]
    if len(x) < 500:
        return None, "its place is out of view"
    n = int(2 * side / CELL_M) + 1
    cells = np.clip(((x[:, :2] - near[:2] + side) / CELL_M).astype(int), 0, n - 1)
    high = np.full((n, n), -np.inf)
    np.maximum.at(high, (cells[:, 1], cells[:, 0]), up)
    known = np.isfinite(high)
    # What the camera sees at all, without the holes between its pixels.
    view = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7)))
    best: tuple[float, Rim] | None = None
    why = "nothing with a rim shows there"
    for level in LEVELS_M:
        stands = (high > level).astype(np.uint8)
        stands = cv2.morphologyEx(stands, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            stands, connectivity=8
        )
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < 30:
                continue
            rim, told = _ring(
                (labels == label) & known, high, known, view, side, reach, near, plane
            )
            if rim is None:
                why = told or why
                continue
            away = float(np.linalg.norm(rim.centre[:2] - near[:2]))
            if best is None or (4 - rim.sides, away) < (4 - best[1].sides, best[0]):
                best = (away, rim)
        if best is not None and best[1].sides == 4:
            break
    if best is None:
        return None, why
    return best[1], ""


def _ring(
    here: np.ndarray,
    high: np.ndarray,
    known: np.ndarray,
    view: np.ndarray,
    side: float,
    reach: float,
    near: np.ndarray,
    plane: tuple[np.ndarray, np.ndarray],
) -> tuple[Rim | None, str]:
    """The rim one thing of the height map has (its cells ``here``), or None
    and why it has none ("" when it is only something else)."""
    import cv2  # noqa: PLC0415

    normal, middle = plane
    n = len(high)
    rim_at = float(np.percentile(high[here], 97))
    ring = here & (high > RIM_SHARE * rim_at)
    rows, cols = np.nonzero(ring)
    if len(rows) < 30:
        return None, ""
    # A few cells off it (what lies in the box and reaches its height) don't
    # stretch the rectangle: the rim is its largest piece.
    joined = cv2.dilate(ring.astype(np.uint8), np.ones((5, 5), np.uint8))
    _, pieces, sizes, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    largest = 1 + int(np.argmax(sizes[1:, cv2.CC_STAT_AREA]))
    rows, cols = np.nonzero(ring & (pieces == largest))
    (cx, cy), (a, b), angle = cv2.minAreaRect(np.c_[cols, rows].astype(np.float32))
    a, b = (a + 1) * CELL_M, (b + 1) * CELL_M
    turn = math.radians(angle)
    ax = np.array([math.cos(turn), math.sin(turn)])
    ay = np.array([-ax[1], ax[0]])
    centre = np.array([cx + 0.5, cy + 0.5]) * CELL_M - side
    if float(np.linalg.norm(centre)) > reach + math.hypot(a, b) / 2:
        return None, ""
    if min(a, b) < SIDE_MIN_M or max(a, b) > SIDE_MAX_M:
        return None, ""
    at = (np.c_[cols, rows] + 0.5) * CELL_M - side - centre
    along, across = at @ ax, at @ ay
    shown = 0
    for off, run, length in (
        (np.abs(along - a / 2), across, b),
        (np.abs(along + a / 2), across, b),
        (np.abs(across - b / 2), along, a),
        (np.abs(across + b / 2), along, a),
    ):
        steps = np.unique(
            ((run[off < ON_SIDE_M] + length / 2) / (2 * CELL_M)).astype(int)
        )
        shown += len(steps) >= SIDE_SEEN * length / (2 * CELL_M)
    if shown < 3:
        return None, "its rim shows on too few sides"
    r, c = np.mgrid[0:n, 0:n]
    rel = np.stack([c + 0.5, r + 0.5], -1) * CELL_M - side - centre
    within = (np.abs(rel @ ax) < a / 2 - 0.012) & (np.abs(rel @ ay) < b / 2 - 0.012)
    floor = high[within & known]
    if len(floor) and float((floor > RIM_SHARE * rim_at).mean()) > FILLED_MAX:
        return None, "what stands there has no opening"
    # Cut off: part of the rim is where the camera's view ends, so it may go on.
    outer = cv2.morphologyEx(
        view, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)
    )  # holes the box itself hides don't end the view
    edge = cv2.dilate((outer == 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    cut = float(edge[rows, cols].mean()) > 0.05
    half = sorted(((a / 2 - WALL_M, ax), (b / 2 - WALL_M, ay)), key=lambda e: e[0])
    mid = near[:2] + centre
    z = middle[2] - float((mid - middle[:2]) @ normal[:2]) / normal[2] + rim_at
    return (
        Rim(
            centre=np.array([mid[0], mid[1], z]),
            u=np.array([*(half[0][1] * half[0][0]), 0.0]),
            v=np.array([*(half[1][1] * half[1][0]), 0.0]),
            height=rim_at,
            sides=int(shown),
            cut=bool(cut),
        ),
        "",
    )
