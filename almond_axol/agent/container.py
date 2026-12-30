"""Where something opens upward: a box, a bowl, a cup, a tray, a bin.

A survey's camera looks at a container from a metre away and low. On a robot
it had taken a strip of a box's rim for the whole opening, and a part was
dropped beside it. From above, a wrist camera's depth shows the whole rim, to
a millimetre. :func:`measure` finds it there, before anything is let go, and
assumes nothing about its shape:

1. The surface it stands on is the plane most of the depth lies on
   (:func:`support`).
2. What stands highest near where it was kept is its rim: something that goes
   round and is lower inside.
3. The outline round the rim (its convex hull) is the container from above. It
   counts when rim shows along enough of the way round.
4. The place to let go is where there is most room all round, inside.

Lengths are in metres, in the frame the points come in (z up).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# The height map's cell (m).
CELL_M = 0.002
# A rim is at least and at most this high above the surface.
RIM_MIN_M = 0.012
RIM_MAX_M = 0.30
# What stands at least this high (m, each in turn) is looked at as one thing:
# low walls at the first, a box among cables and tools at the others.
LEVELS_M = (RIM_MIN_M, 0.025, 0.04, 0.06, 0.10)
# A cell is rim from this share of the rim's height: a thin wall seen at a
# slant measures lower than one seen from above.
RIM_SHARE = 0.6
# An opening is between these across.
ACROSS_MIN_M = 0.03
ACROSS_MAX_M = 0.60
# Rim must show along this share of the way round (what the gripper's own
# fingers hide is missing), and no one stretch longer than this share may be
# missing: past that the outline could be anything.
ROUND_SEEN = 0.55
ROUND_GAP = 0.35
# Rim is on the outline within this of it (m).
ON_ROUND_M = 0.008
# Of two places with about as much room (within this, m), the one nearer the
# middle of the opening is taken.
ROOM_TIE_M = 0.004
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
    """A container's opening as seen from above."""

    centre: np.ndarray
    """Where there is most room in it, at the rim."""
    u: np.ndarray
    v: np.ndarray
    """Half of it across and along, level, the shorter first: of the smallest
    rectangle round it."""
    height: float
    """The rim above the surface the container stands on."""
    room: float
    """How far the rim is from :attr:`centre` at the nearest."""
    seen: float
    """The share of the way round that shows as rim."""
    cut: bool
    """Whether the edge of what the camera sees cuts it off: there is more
    of it that way."""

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
    points: np.ndarray,
    near: np.ndarray,
    reach: float = 0.15,
    below: float | None = None,
) -> tuple[Rim | None, str]:
    """The opening nearest ``near`` (its middle as kept), from
    ``points`` (``(h, w, 3)``, :func:`points_of`), or None and why not.
    ``reach``: how far from there any of it may be. ``below``: nothing at
    this height (z) or over it counts: what the gripper holds hangs in front
    of the camera, higher than any rim."""
    import cv2  # noqa: PLC0415

    flat = points.reshape(-1, 3)
    if below is not None:
        flat = np.where(flat[:, 2:] < below, flat, np.nan)
    plane = support(flat)
    if plane is None:
        return None, "the surface it stands on doesn't show"
    normal, middle = plane
    seen = np.isfinite(flat).all(axis=1)
    edge = np.ones(points.shape[:2], bool)
    edge[2:-2, 2:-2] = False
    x, at_edge = flat[seen], edge.reshape(-1)[seen]
    up = (x - middle) @ normal
    near = np.asarray(near, np.float64)
    side = reach + ACROSS_MAX_M / 2
    inside = (np.abs(x[:, :2] - near[:2]) < side).all(axis=1) & (up < RIM_MAX_M)
    x, up, at_edge = x[inside], up[inside], at_edge[inside]
    if len(x) < 500:
        return None, "its place is out of view"
    n = int(2 * side / CELL_M) + 1
    cells = np.clip(((x[:, :2] - near[:2] + side) / CELL_M).astype(int), 0, n - 1)
    high = np.full((n, n), -np.inf)
    np.maximum.at(high, (cells[:, 1], cells[:, 0]), up)
    known = np.isfinite(high)
    # Where the edge of the image is: what reaches it may go on outside.
    border = np.zeros((n, n), bool)
    border[cells[at_edge, 1], cells[at_edge, 0]] = True
    # What the camera sees at all, without the holes between its pixels.
    view = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7)))
    # The view's own outline. What is dark inside it is hidden by something in
    # front (what the gripper holds, a finger, the container's own wall).
    whole = np.zeros_like(view)
    cv2.fillConvexPoly(whole, cv2.convexHull(np.argwhere(view > 0)[:, ::-1]), 1)
    hidden = (whole > 0) & ~known
    best: tuple[float, Rim] | None = None
    why = "nothing with a rim shows there"
    for level, joined in itertools.product(LEVELS_M, (False, True)):
        stands = (high > level).astype(np.uint8)
        stands = cv2.morphologyEx(stands, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if joined:
            # Pieces that meet where it is hidden are one thing.
            stands = ((stands > 0) | hidden).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            stands, connectivity=8
        )
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < 30:
                continue
            here = (labels == label) & known & (high > level)
            if int(here.sum()) < 30:
                continue
            rim, told = _ring(
                here, high, known, border, side, reach, near, plane, joined
            )
            if rim is None:
                why = told or why
                continue
            away = float(np.linalg.norm(rim.centre[:2] - near[:2]))
            if best is None or _rank(rim, away) < _rank(best[1], best[0]):
                best = (away, rim)
    if best is None:
        return None, why
    return best[1], ""


def _ring(
    here: np.ndarray,
    high: np.ndarray,
    known: np.ndarray,
    border: np.ndarray,
    side: float,
    reach: float,
    near: np.ndarray,
    plane: tuple[np.ndarray, np.ndarray],
    joined: bool,
) -> tuple[Rim | None, str]:
    """The opening one thing of the height map has (its cells ``here``), or
    None and why it has none ("" when it is only something else)."""
    import cv2  # noqa: PLC0415

    normal, middle = plane
    rim_at = float(np.percentile(high[here], 97))
    ring = here & (high > RIM_SHARE * rim_at)
    if int(ring.sum()) < 30:
        return None, ""
    if not joined:
        # A few cells off it (what lies inside and reaches its height) don't
        # stretch the outline: the rim is its largest piece.
        near_by = cv2.dilate(ring.astype(np.uint8), np.ones((5, 5), np.uint8))
        _, pieces, sizes, _ = cv2.connectedComponentsWithStats(near_by, connectivity=8)
        largest = 1 + int(np.argmax(sizes[1:, cv2.CC_STAT_AREA]))
        ring &= pieces == largest
    rows, cols = np.nonzero(ring)
    hull = cv2.convexHull(np.c_[cols, rows].astype(np.int32))
    (_, _), (a, b), angle = cv2.minAreaRect(hull.astype(np.float32))
    a, b = (a + 1) * CELL_M, (b + 1) * CELL_M
    outline = np.zeros(high.shape, np.uint8)
    cv2.fillConvexPoly(outline, hull, 1)
    ys, xs = np.nonzero(outline)
    if math.hypot(xs.mean() * CELL_M - side, ys.mean() * CELL_M - side) > (
        reach + math.hypot(a, b) / 2
    ):
        return None, ""
    if min(a, b) < ACROSS_MIN_M or max(a, b) > ACROSS_MAX_M:
        return None, ""

    # How much of the way round is rim.
    edge = np.zeros_like(outline)
    cv2.polylines(edge, [hull], True, 1)
    way = np.argwhere(edge > 0)
    off = cv2.distanceTransform((~ring).astype(np.uint8), cv2.DIST_L2, 5) * CELL_M
    middle_px = np.array([ys.mean(), xs.mean()])
    turn = np.arctan2(way[:, 0] - middle_px[0], way[:, 1] - middle_px[1])
    order = np.argsort(turn)
    on = (off[way[:, 0], way[:, 1]] <= ON_ROUND_M)[order]
    share = float(on.mean())
    if share < ROUND_SEEN or _longest_gap(on) > ROUND_GAP:
        return None, "its rim shows on too little of the way round"
    thick = np.ones((3, 3), np.uint8)
    inner = cv2.erode(outline, thick, iterations=int(round(0.010 / CELL_M))) > 0
    floor = high[inner & known]
    if len(floor) and float((floor > RIM_SHARE * rim_at).mean()) > FILLED_MAX:
        return None, "what stands there has no opening"

    # Most room all round: from the outline, and from what stands as high
    # inside it.
    free = (outline > 0) & ~(inner & known & (high > RIM_SHARE * rim_at))
    room = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * CELL_M
    most = float(room.max())
    best = np.argwhere(room >= most - ROOM_TIE_M)
    row, col = best[np.argmin(np.linalg.norm(best - middle_px, axis=1))]
    centre = np.array([col + 0.5, row + 0.5]) * CELL_M - side

    cut = int((border & ring).sum()) >= 2

    tilt = math.radians(angle)
    ax = np.array([math.cos(tilt), math.sin(tilt)])
    ay = np.array([-ax[1], ax[0]])
    half = sorted(((a / 2 - WALL_M, ax), (b / 2 - WALL_M, ay)), key=lambda e: e[0])
    mid = near[:2] + centre
    z = middle[2] - float((mid - middle[:2]) @ normal[:2]) / normal[2] + rim_at
    return (
        Rim(
            centre=np.array([mid[0], mid[1], z]),
            u=np.array([*(half[0][1] * half[0][0]), 0.0]),
            v=np.array([*(half[1][1] * half[1][0]), 0.0]),
            height=rim_at,
            room=max(0.0, most - WALL_M),
            seen=share,
            cut=bool(cut),
        ),
        "",
    )


def _rank(rim: Rim, away: float) -> tuple[bool, float, float]:
    """Which of two readings is better: whole, more of the rim seen, nearer."""
    return rim.cut, -round(rim.seen, 1), away


def _longest_gap(on: np.ndarray) -> float:
    """The longest stretch of False round the loop ``on``, as a share of it."""
    if on.all():
        return 0.0
    if not on.any():
        return 1.0
    start = int(np.argmax(on))
    longest = run = 0
    for seen in np.roll(on, -start):
        run = 0 if seen else run + 1
        longest = max(longest, run)
    return longest / len(on)
