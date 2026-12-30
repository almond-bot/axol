"""From a capture's views to a draft twin: planes, then objects on them.

1. :func:`fuse` puts every view's depth into the base frame and keeps one
   point per small voxel (its mean place and colour), within the region
   looked at plus a margin. A voxel seen only once is left out: a single
   stray depth sample is more often noise than a surface.
2. :func:`find_planes` finds the horizontal supports: heights where many
   points have an upward normal, with at least one patch at that height big
   enough to be a board or a table top. The tops of boxes standing side by
   side are at one height too, but none of them alone is that big.
3. :func:`find_objects` takes what isn't a support, splits it into connected
   pieces, and fits each one: a box (its footprint's smallest rectangle,
   from its support up to its top), a cylinder when the footprint is round,
   an open box when its middle is much lower than its rim, else its convex
   hull.

Names come from the capture (``names``: a point on each thing the head
camera's vision model found): each goes to the object it falls in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Capture, Obj, Plane, Twin

VOXEL_M = 0.005
# The region is widened by this much (m) round its sides, and this much
# below and above it.
MARGIN_M = 0.25
BELOW_M = 0.25
ABOVE_M = 0.35
# A point within this much (m) of a plane's height belongs to it.
PLANE_BAND_M = 0.008
# Normals this close to straight up count as horizontal surfaces.
UP_COS = 0.95
# A support needs one patch at least this long on its shorter side (m).
SUPPORT_SIDE_M = 0.25
SUPPORT_AREA_M2 = 0.03
# Pieces are split on a grid this fine (m); smaller ones are left out.
CLUSTER_M = 0.01
MIN_PIECE_VOXELS = 40
MIN_CELL_POINTS = 2
# Footprints seen from above are split on a grid this fine (m).
FOOTPRINT_M = 0.005
# A footprint's sides: from this percentile of its points to its mirror.
EXTENT_PCT = 0.5
# Pieces of one thing: closer than this (m), tops within this (m), colours
# this close (RGB distance, 0-1 each; a side in shade is darker).
JOIN_GAP_M = 0.012
JOIN_TOP_M = 0.01
JOIN_COLOUR = 0.2
# An open box: its middle this far below its rim, as a share of its height.
OPEN_DEPTH = 0.4
# ...and at least this wide on its narrow side (m), not taller than wide.
OPEN_MIN_M = 0.06
# A round top fills less than this of its smallest rectangle (a disc: 0.79),
# is about square, and is at least this wide (m).
ROUND_FILL = 0.87
ROUND_SQUARE = 0.8
ROUND_MIN_M = 0.02
WALL_M = 0.005
# An open box's walls: its points this close (m) to its footprint's edge.
RIM_M = 0.015
# Thinner than this and taller than that (m): a post, part of the furniture.
POST_SIDE_M = 0.05
POST_HEIGHT_M = 0.20


@dataclass
class Cloud:
    points: np.ndarray
    colours: np.ndarray
    counts: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


def bounds(capture: Capture) -> tuple[np.ndarray, np.ndarray]:
    """The region looked at, widened (module docs)."""
    c = np.asarray(capture.region["centre"], np.float64)
    h = np.asarray(capture.region["half"], np.float64)
    lo = c - h - np.array([MARGIN_M, MARGIN_M, BELOW_M])
    hi = c + h + np.array([MARGIN_M, MARGIN_M, ABOVE_M])
    lo[2] = max(lo[2], -0.05)
    return lo, hi


def fuse(capture: Capture, *, voxel: float = VOXEL_M, min_count: int = 2) -> Cloud:
    lo, hi = bounds(capture)
    pts_all, col_all = [], []
    for v in capture.views:
        p, c, _rc = v.points()
        keep = np.all((p >= lo) & (p <= hi), axis=1)
        pts_all.append(p[keep])
        col_all.append(c[keep])
    if not pts_all or not sum(len(p) for p in pts_all):
        return Cloud(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int), lo, hi)
    pts = np.concatenate(pts_all)
    col = np.concatenate(col_all)
    keys = np.floor((pts - lo) / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    n = counts.size
    mean = np.zeros((n, 3))
    np.add.at(mean, inv, pts)
    mean /= counts[:, None]
    cmean = np.zeros((n, 3))
    np.add.at(cmean, inv, col)
    cmean /= counts[:, None]
    keep = counts >= min_count
    return Cloud(mean[keep], cmean[keep], counts[keep], lo, hi)


def normals(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Each point's surface normal (unit, its sign up), from its ``k``
    nearest neighbours."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    if len(points) < 4:
        return np.tile([0.0, 0.0, 1.0], (len(points), 1))
    k = min(k, len(points))
    _d, idx = cKDTree(points).query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _w, vecs = np.linalg.eigh(cov)
    n = vecs[:, :, 0]
    n[n[:, 2] < 0] *= -1.0
    return n


def _rect(xy: np.ndarray) -> tuple[list[float], list[float], float]:
    """The smallest rectangle round ``xy``: centre, size, yaw (rad), with
    the size's first side the longer one."""
    import cv2  # noqa: PLC0415

    (cx, cy), (w, h), angle = cv2.minAreaRect(xy.astype(np.float32))
    yaw = math.radians(angle)
    if h > w:
        w, h = h, w
        yaw += math.pi / 2
    # Keep yaw in (-pi/2, pi/2]: a rectangle is the same turned half a turn.
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return [float(cx), float(cy)], [float(w), float(h)], float(yaw)


def _round_top(
    pts: np.ndarray, top: float, height: float
) -> tuple[list[float], float] | None:
    """A round top's middle and diameter, or None when its top is square.

    Seen from above, a disc fills pi/4 of the square round it and a square
    all of it: the top's convex hull against its smallest rectangle tells
    them apart even at a few centimetres, where the outline's noise is as
    big as the difference between a circle and a square."""
    import cv2  # noqa: PLC0415
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    xy = pts[pts[:, 2] > top - max(0.004, 0.15 * height), :2]
    if len(xy) < 20:
        return None
    (cx, cy), (w, h), _a = cv2.minAreaRect(xy.astype(np.float32))
    if min(w, h) < ROUND_MIN_M or min(w, h) < ROUND_SQUARE * max(w, h):
        return None
    try:
        fill = ConvexHull(xy).volume / (w * h)
    except Exception:  # noqa: BLE001 - flat or too few points
        return None
    if fill >= ROUND_FILL:
        return None
    return [float(cx), float(cy)], float((w + h) / 2)


def _robust_rect(xy: np.ndarray) -> tuple[list[float], list[float], float]:
    """:func:`_rect`'s turn, with its sides from the points' percentiles
    along it: a few noisy points at a side seen edge-on don't widen it."""
    centre, size, yaw = _rect(xy)
    if len(xy) < 50:
        return centre, size, yaw
    c, s = math.cos(-yaw), math.sin(-yaw)
    d = xy - np.asarray(centre)
    lx = d[:, 0] * c - d[:, 1] * s
    ly = d[:, 0] * s + d[:, 1] * c
    lo_x, hi_x = np.percentile(lx, [EXTENT_PCT, 100 - EXTENT_PCT])
    lo_y, hi_y = np.percentile(ly, [EXTENT_PCT, 100 - EXTENT_PCT])
    mx, my = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
    cw, sw = math.cos(yaw), math.sin(yaw)
    centre = [centre[0] + mx * cw - my * sw, centre[1] + mx * sw + my * cw]
    sx, sy = float(hi_x - lo_x), float(hi_y - lo_y)
    if sy > sx:
        sx, sy = sy, sx
        yaw = (yaw + math.pi) % math.pi - math.pi / 2
    return centre, [sx, sy], yaw


def _components(xy: np.ndarray, cell: float, grow: int = 1) -> list[np.ndarray]:
    """Index sets of ``xy`` that touch on a grid of ``cell``."""
    from scipy import ndimage  # noqa: PLC0415

    if len(xy) == 0:
        return []
    lo = xy.min(axis=0)
    ij = np.floor((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    if grow:
        grid = ndimage.binary_dilation(grid, iterations=grow)
    labels, n = ndimage.label(grid)
    lab = labels[ij[:, 0], ij[:, 1]]
    return [np.nonzero(lab == i)[0] for i in range(1, n + 1)]


def find_planes(cloud: Cloud, n: np.ndarray, *, voxel: float = VOXEL_M) -> list[Plane]:
    up = n[:, 2] > UP_COS
    z = cloud.points[:, 2]
    if not up.any():
        return []
    bins = np.arange(cloud.lo[2], cloud.hi[2] + 0.004, 0.004)
    hist, edges = np.histogram(z[up], bins=bins)
    smooth = np.convolve(hist, [1, 2, 1], mode="same")
    planes: list[Plane] = []
    area_min = SUPPORT_AREA_M2 / (voxel * voxel)
    order = np.argsort(-smooth)
    taken = np.zeros(len(smooth), bool)
    for b in order:
        if smooth[b] < area_min * 0.3 or taken[max(0, b - 3) : b + 4].any():
            continue
        zc = 0.5 * (edges[b] + edges[b + 1])
        near = up & (np.abs(z - zc) < PLANE_BAND_M)
        if near.sum() < 10:
            continue
        zc = float(np.median(z[near]))
        near = up & (np.abs(z - zc) < PLANE_BAND_M)
        idx = np.nonzero(near)[0]
        parts = _components(cloud.points[idx, :2], 0.02)
        big = []
        for part in parts:
            if len(part) * voxel * voxel < 0.004:
                continue
            _c, size, _y = _rect(cloud.points[idx[part], :2])
            big.append((part, size))
        if not any(s[1] >= SUPPORT_SIDE_M and len(p) >= area_min for p, s in big):
            continue
        keep = np.concatenate([p for p, _s in big])
        centre, size, yaw = _rect(cloud.points[idx[keep], :2])
        taken[b] = True
        planes.append(
            Plane(
                name="",
                z=zc,
                centre=centre,
                size=size,
                yaw=yaw,
                floor=zc < 0.03,
                points=int(len(keep)),
            )  # fmt: skip
        )
    planes.sort(key=lambda p: p.z)
    boards = 0
    for p in planes:
        if p.floor:
            p.name = "floor"
        else:
            boards += 1
            p.name = f"surface {boards}"
    return planes


def off_planes(cloud: Cloud, planes: list[Plane]) -> np.ndarray:
    """Which points aren't part of a plane (its top, its edge or under it)."""
    keep = np.ones(len(cloud.points), bool)
    for p in planes:
        inside = p.contains(cloud.points[:, :2], margin=0.01)
        z = cloud.points[:, 2]
        on = inside & (z < p.z + PLANE_BAND_M) & (z > p.z - p.thick - 0.01)
        if p.floor:
            on = z < p.z + PLANE_BAND_M
        keep &= ~on
    return keep


def _support(planes: list[Plane], xy: np.ndarray, bottom: float) -> Plane | None:
    """The highest plane under ``xy`` at or below ``bottom``."""
    best = None
    for p in planes:
        if p.z <= bottom + 0.02 and p.contains(xy[None], margin=0.02)[0]:
            if best is None or p.z > best.z:
                best = p
    return best


def fit_object(
    pts: np.ndarray, colours: np.ndarray, planes: list[Plane], name: str,
    *, lo: np.ndarray, hi: np.ndarray,
) -> Obj:  # fmt: skip
    """The shape for one piece (module docs)."""
    z = pts[:, 2]
    top = float(np.percentile(z, 98))
    low = float(np.percentile(z, 1))
    centre_xy, size, yaw = _robust_rect(pts[:, :2])
    support = _support(planes, np.asarray(centre_xy), low)
    bottom = support.z if support is not None else max(0.0, low)
    height = max(0.005, top - bottom)
    obj = Obj(
        name=name, kind="box",
        centre=[centre_xy[0], centre_xy[1], bottom + height / 2],
        size=[size[0], size[1], height], yaw=yaw,
        colour=[round(float(v), 3) for v in np.median(colours, axis=0)],
        on=None if support is None else support.name, points=len(pts),
    )  # fmt: skip
    # Local coordinates in its footprint.
    c, s = math.cos(-yaw), math.sin(-yaw)
    d = pts[:, :2] - np.asarray(centre_xy)
    lx = d[:, 0] * c - d[:, 1] * s
    ly = d[:, 0] * s + d[:, 1] * c
    hx, hy = size[0] / 2, size[1] / 2
    # Round: a circle fits its footprint's outline well, over a wide enough
    # arc (a camera sees half of it from one side).
    round_ = _round_top(pts, top, height)
    if round_ is not None:
        (cx_, cy_), d_ = round_
        obj.kind = "cylinder"
        obj.centre[0], obj.centre[1] = cx_, cy_
        obj.size = [d_, d_, height]
        r = np.hypot(pts[:, 0] - cx_, pts[:, 1] - cy_)
        # Open at the top (a cup, a ring): its middle lower than its rim, or
        # nothing seen there at all.
        middle = r < 0.45 * d_ / 2
        if height > 0.008 and (
            middle.sum() < 3 or top - float(np.median(z[middle])) > OPEN_DEPTH * height
        ):
            obj.kind = "cup"
    else:
        # Open: the middle of the footprint much lower than its rim.
        middle = (np.abs(lx) < 0.5 * hx) & (np.abs(ly) < 0.5 * hy)
        wide = size[1] >= OPEN_MIN_M and height < 1.5 * size[1]
        rim = (np.abs(lx) > hx - RIM_M) | (np.abs(ly) > hy - RIM_M)
        if wide and middle.sum() > 20 and height > 0.02:
            inner = float(np.median(z[middle]))
            if top - inner > OPEN_DEPTH * height:
                obj.kind = "open_box"
        elif wide and height > 0.02 and rim.mean() > 0.85:
            # Only its walls: an empty one, or what is in it was split off.
            obj.kind = "open_box"
        if obj.kind == "box":
            # A footprint the rectangle fits badly: keep the hull instead.
            cell = 0.01
            gx = np.floor((lx + hx) / cell).astype(int)
            gy = np.floor((ly + hy) / cell).astype(int)
            filled = len(set(zip(gx.tolist(), gy.tolist(), strict=True)))
            cells = max(1, math.ceil(size[0] / cell) * math.ceil(size[1] / cell))
            if filled / cells < 0.55 and len(pts) >= 30:
                obj.kind = "hull"
                hull = _hull_points(pts, bottom)
                obj.hull = hull
    # Touching the region's edge or tall: part of the furniture.
    edge = np.any(pts[:, :2] <= lo[:2] + 0.02) or np.any(pts[:, :2] >= hi[:2] - 0.02)
    post = (
        size[1] < POST_SIDE_M and size[0] < 2 * POST_SIDE_M and height > POST_HEIGHT_M
    )
    obj.free = bool(
        support is not None and not edge and not post and height < 0.5
        and size[0] < 0.6
    )  # fmt: skip
    return obj


def _hull_points(pts: np.ndarray, bottom: float) -> list[list[float]]:
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    base = pts.copy()
    base[:, 2] = bottom
    allp = np.vstack([pts, base])
    try:
        h = ConvexHull(allp)
    except Exception:  # noqa: BLE001 - flat or too few points
        return allp[:: max(1, len(allp) // 64)].round(4).tolist()
    return allp[h.vertices].round(4).tolist()


def find_objects(
    cloud: Cloud, planes: list[Plane], *, cell: float = CLUSTER_M,
    min_voxels: int = MIN_PIECE_VOXELS,
) -> list[Obj]:  # fmt: skip
    keep = off_planes(cloud, planes)
    pts, col = cloud.points[keep], cloud.colours[keep]
    if len(pts) == 0:
        return []
    from scipy import ndimage  # noqa: PLC0415

    ijk = np.floor((pts - cloud.lo) / cell).astype(int)
    count = np.zeros(ijk.max(axis=0) + 1, np.int32)
    np.add.at(count, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1)
    # A cell with a single point is more often a stray one between two
    # things than a surface: it would join them.
    grid = count >= MIN_CELL_POINTS
    labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    lab = labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    lab[~grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]]] = 0
    pieces: list[np.ndarray] = []
    for i in range(1, n + 1):
        idx = np.nonzero(lab == i)[0]
        if len(idx) < min_voxels:
            continue
        pieces += [idx[part] for part in _split_footprints(pts[idx], min_voxels)]

    def fit(idx: np.ndarray) -> Obj:
        return fit_object(pts[idx], col[idx], planes, "", lo=cloud.lo, hi=cloud.hi)

    objs = [fit(idx) for idx in pieces]
    return _rejoin(pieces, objs, fit)


def _rejoin(pieces: list[np.ndarray], objs: list[Obj], fit: Any) -> list[Obj]:
    """Pieces of one thing seen in parts (a tray's low rim): on the same
    support, as high, alike in colour and close, they are fitted again as
    one."""
    joined = True
    while joined:
        joined = False
        for i in range(len(objs)):
            a = objs[i]
            if a.on is None or not a.free:
                continue
            for j in range(i + 1, len(objs)):
                b = objs[j]
                if b.on != a.on or not b.free or abs(a.top - b.top) > JOIN_TOP_M:
                    continue
                if float(np.linalg.norm(np.subtract(a.colour, b.colour))) > JOIN_COLOUR:
                    continue
                if footprint_gap(a, b) > JOIN_GAP_M:
                    continue
                merged = np.concatenate([pieces[i], pieces[j]])
                pieces[i], objs[i] = merged, fit(merged)
                del pieces[j], objs[j]
                joined = True
                break
            if joined:
                break
    return objs


def _split_footprints(pts: np.ndarray, min_points: int) -> list[np.ndarray]:
    """``pts`` split where their footprints seen from above don't touch on a
    fine grid: two boxes a couple of centimetres apart on a shelf join on
    a 3D grid through a few noisy points, but from above the shelf between
    them shows. Crumbs go to the nearest big part."""
    parts = _components(pts[:, :2], FOOTPRINT_M, grow=0)
    big = [p for p in parts if len(p) >= min_points]
    if len(big) <= 1:
        return [np.arange(len(pts))]
    from scipy.spatial import cKDTree  # noqa: PLC0415

    owner = np.full(len(pts), -1)
    for k, p in enumerate(big):
        owner[p] = k
    loose = np.nonzero(owner < 0)[0]
    if len(loose):
        held = np.nonzero(owner >= 0)[0]
        _d, near = cKDTree(pts[held]).query(pts[loose])
        owner[loose] = owner[held[near]]
    return [np.nonzero(owner == k)[0] for k in range(len(big))]


def name_objects(
    objs: list[Obj], names: dict[str, list[float]], centre: np.ndarray
) -> None:
    """The capture's names on the objects they fall in; the rest get
    numbers, nearest the region's middle first."""
    taken: set[int] = set()
    for word, point in names.items():
        p = np.asarray(point, np.float64)
        best, dist = None, 0.12
        for i, o in enumerate(objs):
            c, s = math.cos(-o.yaw), math.sin(-o.yaw)
            d = p[:2] - np.asarray(o.centre[:2])
            lx, ly = d[0] * c - d[1] * s, d[0] * s + d[1] * c
            out = np.array([max(0.0, abs(lx) - o.size[0] / 2),
                            max(0.0, abs(ly) - o.size[1] / 2),
                            max(0.0, o.bottom - p[2], p[2] - o.top)])  # fmt: skip
            gap = float(np.linalg.norm(out))
            if gap < dist and i not in taken:
                best, dist = i, gap
        if best is not None:
            objs[best].name = word
            objs[best].words = [word]
            taken.add(best)
    order = sorted(
        range(len(objs)),
        key=lambda i: float(np.linalg.norm(np.asarray(objs[i].centre) - centre)),
    )
    k = 0
    used = {o.name for o in objs if o.name}
    for i in order:
        if not objs[i].name:
            k += 1
            while f"object {k}" in used:
                k += 1
            objs[i].name = f"object {k}"


def reconstruct(
    capture: Capture, *, voxel: float = VOXEL_M, cell: float = CLUSTER_M,
    min_voxels: int = MIN_PIECE_VOXELS, name: str | None = None,
) -> tuple[Twin, Cloud]:  # fmt: skip
    """A draft twin of ``capture``, and the fused points it came from."""
    cloud = fuse(capture, voxel=voxel)
    n = normals(cloud.points)
    planes = find_planes(cloud, n, voxel=voxel)
    objs = find_objects(cloud, planes, cell=cell, min_voxels=min_voxels)
    name_objects(objs, capture.names, np.asarray(capture.region["centre"]))
    twin = Twin(
        name=name or capture.name, planes=planes, objects=objs, lift=capture.lift,
        capture=capture.name,
    )  # fmt: skip
    return twin, cloud


def _local(o: Obj, p: np.ndarray) -> np.ndarray:
    c, s = math.cos(-o.yaw), math.sin(-o.yaw)
    d = np.atleast_2d(p)[:, :2] - np.asarray(o.centre[:2])
    return np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], axis=1)


def _corners(o: Obj) -> np.ndarray:
    c, s = math.cos(o.yaw), math.sin(o.yaw)
    hx, hy = o.size[0] / 2, o.size[1] / 2
    pts = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T + np.asarray(o.centre[:2])


def inside_share(inner: Obj, outer: Obj) -> float:
    """How much of ``inner``'s footprint (its corners and middle) is inside
    ``outer``'s."""
    pts = np.vstack([_corners(inner), [inner.centre[:2]]])
    loc = _local(outer, pts)
    ok = (np.abs(loc[:, 0]) <= outer.size[0] / 2 + 0.005) & (
        np.abs(loc[:, 1]) <= outer.size[1] / 2 + 0.005
    )
    return float(ok.mean())


def _perimeter(o: Obj, n: int = 12) -> np.ndarray:
    c = _corners(o)
    out = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        for f in np.linspace(0.0, 1.0, n, endpoint=False):
            out.append(a + (b - a) * f)
    return np.asarray(out)


def footprint_gap(a: Obj, b: Obj) -> float:
    """How far apart two footprints are (m); 0 when they overlap."""
    if inside_share(a, b) > 0 or inside_share(b, a) > 0:
        return 0.0
    pa, pb = _perimeter(a), _perimeter(b)
    return float(np.min(np.linalg.norm(pa[:, None] - pb[None], axis=2)))
