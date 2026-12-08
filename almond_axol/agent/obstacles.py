"""Room obstacles for the arm planner, seen with a depth camera.

On the real robot nothing tells the planner where the table is, so before
each planned arm move the agent looks with the head camera's depth and
turns what it sees into boxes (:class:`SceneBox`), which the planner keeps
the arms clear of (:class:`~almond_axol.kinematics.arm_ik.Obstacles`).

From one depth image, in the torso frame:

1. Points out of the arms' reach are dropped, and so are points on the
   robot itself: near an arm's collision capsules and near a gripper (and
   whatever it holds). Points are thinned to one per centimetre.
2. Up to :data:`MAX_SURFACES` level surfaces (table tops, a shelf, the
   floor) become boxes from their top down; the arms can't go under a table
   top anyway. Level points come from the depth image's normals. The lowest
   of several surfaces, well below the others, is named the floor.
3. What stands on a table becomes boxes from a height map over the table:
   neighbouring cells of a similar height make one box, which reaches down
   to the table (the camera sees only an object's top and front).
4. Everything else is grouped on a voxel grid into connected clusters. A
   large cluster (a wall, a post) is cut into tiles so its boxes stay close
   to it.

An object the gripper reaches into is not an obstacle for that move
(:func:`to_obstacles` with the move's target), the same as in the sim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..kinematics.arm_ik import Obstacles

# Where points count: the arms' reach in front of the torso (m, torso frame).
REACH_X = (0.12, 1.3)
REACH_Y = 1.2
REACH_Z = (-1.6, 1.0)
# Points this close to an arm capsule's surface are the arm.
SELF_MARGIN_M = 0.04
# Points this close to a gripper tip are the gripper, or what it holds.
TIP_CLEAR_M = 0.09
# Points are thinned to one per cell of this size first.
THIN_M = 0.01
# A surface: points within this of its height.
SURFACE_BAND_M = 0.012
# Fewest thinned points that make a surface.
MIN_SURFACE_POINTS = 300
# A surface's normal is at least this close to vertical (cosine).
LEVEL_COS = 0.9
# Smallest surface that counts (m^2); a tray on a table is an object.
MIN_SURFACE_AREA_M2 = 0.1
# Below a surface top, the box is this deep.
SURFACE_DEPTH_M = 0.6
# Clusters: voxel size, and the fewest voxels that count (rejects specks).
VOXEL_M = 0.03
MIN_CLUSTER_VOXELS = 4
# A cluster wider than this is cut into tiles of this size.
TILE_M = 0.25
# Flat surfaces looked for (a table top, the floor, a shelf).
MAX_SURFACES = 3
# Objects on a surface: the height map's cell, the fewest points in a cell
# and its neighbours, the lowest height that counts, and the height step that
# splits two boxes.
CELL_M = 0.02
MIN_CELL_POINTS = 4
MIN_HEIGHT_M = 0.012
HEIGHT_STEP_M = 0.04
# At most this many boxes (the largest are kept).
MAX_BOXES = 48
# A tip target this close to an object's box reaches into it.
REACH_INTO_M = 0.03


@dataclass
class SceneBox:
    """One obstacle, in the torso frame."""

    name: str
    kind: str
    """``surface`` (a table top or the floor), ``object`` (something on it,
    which a gripper may reach into) or ``structure`` (anything else)."""
    centre: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    half: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def contains(self, point: Any, margin: float = 0.0) -> bool:
        local = self.rotation.T @ (np.asarray(point, float) - self.centre)
        return bool(np.all(np.abs(local) <= self.half + margin))

    def corners(self) -> np.ndarray:
        """``(8, 3)`` corners, torso frame."""
        signs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            float,
        )
        return self.centre + (signs * self.half) @ self.rotation.T

    def to_dict(self) -> dict[str, Any]:
        lo = self.corners().min(axis=0)
        hi = self.corners().max(axis=0)
        return {
            "name": self.name,
            "kind": self.kind,
            "centre": [round(float(v), 3) for v in self.centre],
            "size": [round(float(2 * v), 3) for v in self.half],
            "yawDeg": round(
                math.degrees(math.atan2(self.rotation[1, 0], self.rotation[0, 0])), 1
            ),
            "top": round(float(hi[2]), 3),
            "bounds": [
                [round(float(v), 3) for v in lo],
                [round(float(v), 3) for v in hi],
            ],
        }


def frame_points(frame: Any, stride: int = 2) -> np.ndarray:
    """A depth frame's points ``(n, 3)`` in the torso frame (every
    ``stride``-th pixel). Empty without depth or a camera pose."""
    return frame_cloud(frame, stride)[0]


def frame_cloud(frame: Any, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """``(points, level)``: a depth frame's torso-frame points and whether
    each lies on a level surface (its normal within about 25 degrees of
    vertical, from the neighbouring pixels)."""
    depth = getattr(frame, "depth", None)
    T = getattr(frame, "T_torso_cam", None)
    if depth is None or T is None:
        return np.zeros((0, 3)), np.zeros(0, dtype=bool)
    d = np.asarray(depth, np.float32)[::stride, ::stride].astype(np.float64)
    h, w = d.shape
    fx, fy, cx, cy = frame.K
    vs, us = np.mgrid[0:h, 0:w]
    valid = np.isfinite(d) & (d > 0.05) & (d < 4.0)
    d = np.where(valid, d, np.nan)
    u = us * float(stride)
    v = vs * float(stride)
    cam = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], axis=-1)
    T = np.asarray(T, float)
    world = cam @ T[:3, :3].T + T[:3, 3]
    level = np.zeros((h, w), dtype=bool)
    if h > 2 and w > 2:
        du = world[1:-1, 2:] - world[1:-1, :-2]
        dv = world[2:, 1:-1] - world[:-2, 1:-1]
        n = np.cross(du, dv)
        norm = np.linalg.norm(n, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            nz = np.abs(n[..., 2]) / norm
        level[1:-1, 1:-1] = np.nan_to_num(nz, nan=0.0) >= LEVEL_COS
    return world[valid], level[valid]


def _thin(
    points: np.ndarray, level: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    if not len(points):
        return points, level
    keys = np.floor(points / cell).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    first = np.sort(first)
    return points[first], level[first]


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance ``(n,)`` from each point to the segment ``a``-``b``."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip((points - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def self_mask(
    points: np.ndarray,
    capsules: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    tips: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Which points are not on the arms and grippers."""
    keep = np.ones(len(points), dtype=bool)
    if not len(points):
        return keep
    if capsules is not None:
        for a, b, r in zip(*capsules, strict=True):
            idx = np.flatnonzero(keep)
            d = _segment_distance(points[idx], a, b)
            keep[idx[d < r + SELF_MARGIN_M]] = False
    for tip in tips or []:
        keep &= np.linalg.norm(points - np.asarray(tip, float), axis=1) >= TIP_CLEAR_M
    return keep


def _in_reach(points: np.ndarray) -> np.ndarray:
    x, y, z = points.T
    return (
        (x >= REACH_X[0])
        & (x <= REACH_X[1])
        & (np.abs(y) <= REACH_Y)
        & (z >= REACH_Z[0])
        & (z <= REACH_Z[1])
    )


def _surface(
    points: np.ndarray, level: np.ndarray
) -> tuple[SceneBox, np.ndarray] | None:
    """The largest level surface and which points lie on it, or None."""
    flat_pts = points[level]
    if len(flat_pts) < MIN_SURFACE_POINTS:
        return None
    z = flat_pts[:, 2]
    lo = float(z.min())
    bins = np.floor((z - lo) / 0.01).astype(np.int64)
    counts = np.bincount(bins)
    smooth = np.convolve(counts, np.ones(3), mode="same")
    peak = int(np.argmax(smooth))
    if smooth[peak] < MIN_SURFACE_POINTS:
        return None
    near = np.abs(z - (lo + (peak + 0.5) * 0.01)) <= 0.015
    height = float(np.median(z[near]))
    band = level & (np.abs(points[:, 2] - height) <= SURFACE_BAND_M)
    # The surface's largest connected patch, on a 3 cm grid: other things at
    # the same height elsewhere in the room are not part of it.
    import cv2
    from scipy import ndimage

    cell = 0.03
    ij = np.floor(points[:, :2] / cell).astype(np.int64)
    origin = ij[band].min(axis=0)
    ij -= origin
    size = ij[band].max(axis=0) + 1
    grid = np.zeros(size, dtype=bool)
    grid[ij[band, 0], ij[band, 1]] = True
    grid = ndimage.binary_closing(grid, iterations=2) | grid
    labels, n = ndimage.label(grid, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = ndimage.sum(grid, labels, index=np.arange(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    inside = np.all((ij >= 0) & (ij < size), axis=1)
    on = np.zeros(len(points), dtype=bool)
    on[inside] = labels[ij[inside, 0], ij[inside, 1]] == best
    on &= band
    patch = points[on]
    if len(patch) < MIN_SURFACE_POINTS:
        return None
    (cx, cy), (size_a, size_b), angle = cv2.minAreaRect(patch[:, :2].astype(np.float32))
    yaw = math.radians(angle)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    top = height + SURFACE_BAND_M / 2
    box = SceneBox(
        "table",
        "surface",
        np.array([cx, cy, top - SURFACE_DEPTH_M / 2]),
        rotation,
        np.array([size_a / 2 + 0.01, size_b / 2 + 0.01, SURFACE_DEPTH_M / 2]),
    )
    return box, on


def _area(box: SceneBox) -> float:
    return float(4 * box.half[0] * box.half[1])


def _tile(points: np.ndarray) -> list[np.ndarray]:
    """``points`` cut into tiles of :data:`TILE_M` when the cluster is wide."""
    lo, hi = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    if np.all(hi - lo <= TILE_M * 1.5):
        return [points]
    keys = np.floor((points[:, :2] - lo) / TILE_M).astype(np.int64)
    out = []
    for key in np.unique(keys, axis=0):
        part = points[np.all(keys == key, axis=1)]
        if len(part) >= 3:
            out.append(part)
    return out


def _local(table: SceneBox, points: np.ndarray) -> np.ndarray:
    return (points - table.centre) @ table.rotation


def _on_surface(table: SceneBox, points: np.ndarray) -> np.ndarray:
    """Which points stand on ``table``: above its top, inside its outline."""
    local = _local(table, points)
    return np.all(np.abs(local[:, :2]) <= table.half[:2] + 0.02, axis=1) & (
        local[:, 2] > table.half[2]
    )


def _objects_on(table: SceneBox, points: np.ndarray) -> list[SceneBox]:
    """Boxes for what stands on ``table``, from a height map over its top.

    Each box covers neighbouring cells of about the same height
    (:data:`HEIGHT_STEP_M`) and reaches down to the top, so a flat tray
    next to a tall box gets a low box of its own.
    """
    local = _local(table, points)
    height = local[:, 2] - table.half[2]
    keep = height > MIN_HEIGHT_M
    local, height = local[keep], height[keep]
    if not len(local):
        return []
    lo = -table.half[:2] - 0.02
    ij = np.floor((local[:, :2] - lo) / CELL_M).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    grid = np.zeros(shape)
    np.maximum.at(grid, (ij[:, 0], ij[:, 1]), height)
    count = np.zeros(shape, dtype=np.int64)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    from scipy import ndimage

    # A cell counts with enough points around it (a lone point is noise),
    # and a one-cell hole inside an object is filled at its neighbours' height.
    around = ndimage.convolve(count, np.ones((3, 3), dtype=np.int64), mode="constant")
    seen = (count > 0) & (around >= MIN_CELL_POINTS)
    grid[~seen] = 0.0
    occupied = seen | (ndimage.binary_closing(seen, structure=np.ones((3, 3))) & ~seen)
    grid = np.where(seen, grid, ndimage.grey_dilation(grid, size=(3, 3)) * occupied)
    covered = np.zeros(shape, dtype=bool)
    out: list[SceneBox] = []
    for flat in np.argsort(-grid, axis=None):
        i, j = np.unravel_index(flat, shape)
        if not occupied[i, j] or covered[i, j]:
            continue
        top = grid[i, j]

        def fits(rows: slice, cols: slice, top: float = top) -> bool:
            cells = occupied[rows, cols] & ~covered[rows, cols]
            return bool(cells.all() and (grid[rows, cols] >= top - HEIGHT_STEP_M).all())

        i0, i1, j0, j1 = i, i, j, j
        grown = True
        while grown:
            grown = False
            if i0 > 0 and fits(slice(i0 - 1, i0), slice(j0, j1 + 1)):
                i0 -= 1
                grown = True
            if i1 < shape[0] - 1 and fits(slice(i1 + 1, i1 + 2), slice(j0, j1 + 1)):
                i1 += 1
                grown = True
            if j0 > 0 and fits(slice(i0, i1 + 1), slice(j0 - 1, j0)):
                j0 -= 1
                grown = True
            if j1 < shape[1] - 1 and fits(slice(i0, i1 + 1), slice(j1 + 1, j1 + 2)):
                j1 += 1
                grown = True
        covered[i0 : i1 + 1, j0 : j1 + 1] = True
        if (i1 - i0 + 1) * (j1 - j0 + 1) < 2 and top < 0.03:
            continue  # a speck
        x0, x1 = lo[0] + i0 * CELL_M, lo[0] + (i1 + 1) * CELL_M
        y0, y1 = lo[1] + j0 * CELL_M, lo[1] + (j1 + 1) * CELL_M
        z0 = table.half[2]
        centre_local = np.array([(x0 + x1) / 2, (y0 + y1) / 2, z0 + top / 2])
        out.append(
            SceneBox(
                "",
                "object",
                table.centre + table.rotation @ centre_local,
                table.rotation.copy(),
                np.array([(x1 - x0) / 2, (y1 - y0) / 2, top / 2 + 0.005]),
            )
        )
    return out


def _clusters(points: np.ndarray) -> list[SceneBox]:
    """Boxes for connected clusters of points (anything off the surfaces)."""
    from scipy import ndimage

    if not len(points):
        return []
    keys = np.floor(points / VOXEL_M).astype(np.int64)
    keys -= keys.min(axis=0)
    grid = np.zeros(keys.max(axis=0) + 1, dtype=bool)
    grid[keys[:, 0], keys[:, 1], keys[:, 2]] = True
    labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    point_label = labels[keys[:, 0], keys[:, 1], keys[:, 2]]
    sizes = np.bincount(labels.ravel())
    out: list[SceneBox] = []
    for k in range(1, n + 1):
        if sizes[k] < MIN_CLUSTER_VOXELS:
            continue
        for part in _tile(points[point_label == k]):
            lo = part.min(axis=0) - VOXEL_M / 2
            hi = part.max(axis=0) + VOXEL_M / 2
            out.append(
                SceneBox("", "structure", (lo + hi) / 2, np.eye(3), (hi - lo) / 2)
            )
    return out


def boxes_from_points(
    points: np.ndarray,
    *,
    level: np.ndarray | None = None,
    capsules: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    tips: list[np.ndarray] | None = None,
) -> list[SceneBox]:
    """Obstacle boxes from torso-frame points (see the module docstring).

    ``level`` marks the points on level surfaces (:func:`frame_cloud`);
    without it any point can be part of a surface.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    level = (
        np.ones(len(points), dtype=bool)
        if level is None
        else np.asarray(level, dtype=bool).reshape(-1)
    )
    if len(points):
        keep = _in_reach(points)
        points, level = _thin(points[keep], level[keep], THIN_M)
        keep = self_mask(points, capsules, tips)
        points, level = points[keep], level[keep]
    if not len(points):
        return []
    surfaces: list[SceneBox] = []
    rest, rest_level = points, level
    for _ in range(MAX_SURFACES):
        found = _surface(rest, rest_level)
        if found is None:
            break
        surface, on = found
        if not surfaces or _area(surface) >= MIN_SURFACE_AREA_M2:
            surfaces.append(surface)
        else:
            break
        # The surface, and what lies below its top inside its outline.
        local = _local(surface, rest)
        under = np.all(np.abs(local[:, :2]) <= surface.half[:2] + 0.02, axis=1) & (
            local[:, 2] <= surface.half[2]
        )
        drop = on | under
        rest, rest_level = rest[~drop], rest_level[~drop]
    if surfaces and _area(surfaces[0]) < MIN_SURFACE_AREA_M2:
        surfaces = []
        rest = points
    # The lowest of several surfaces, well below the others, is the floor.
    surfaces.sort(key=lambda b: -float(b.centre[2]))
    tables = surfaces
    floor = None
    if len(surfaces) > 1 and surfaces[-2].centre[2] - surfaces[-1].centre[2] > 0.3:
        floor = surfaces[-1]
        tables = surfaces[:-1]
    objects: list[SceneBox] = []
    for table in tables:
        on = _on_surface(table, rest)
        objects += _objects_on(table, rest[on])
        rest = rest[~on]
    structures = _clusters(rest)
    for k, table in enumerate(tables):
        table.name = "table" if k == 0 else f"table {k + 1}"
    if floor is not None:
        floor.name = "floor"
    boxes = [*tables, *([floor] if floor is not None else [])]
    extra = sorted([*objects, *structures], key=lambda b: -float(np.prod(2 * b.half)))[
        : max(0, MAX_BOXES - len(boxes))
    ]
    n_obj = n_other = 0
    for box in sorted(extra, key=lambda b: (b.kind != "object", float(b.centre[1]))):
        if box.kind == "object":
            n_obj += 1
            box.name = f"object {n_obj}"
        else:
            n_other += 1
            box.name = f"obstacle {n_other}"
        boxes.append(box)
    return boxes


def boxes_from_frame(
    frame: Any,
    *,
    capsules: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    tips: list[np.ndarray] | None = None,
) -> list[SceneBox]:
    """Obstacle boxes seen in one depth frame (torso frame)."""
    points, level = frame_cloud(frame)
    return boxes_from_points(points, level=level, capsules=capsules, tips=tips)


def to_obstacles(boxes: list[SceneBox], target: Any | None = None) -> Obstacles:
    """The planner's obstacles: every box, except an object a tip target
    (torso frame) reaches into."""
    keep = [
        box
        for box in boxes
        if target is None
        or box.kind != "object"
        or not box.contains(target, REACH_INTO_M)
    ]
    return Obstacles.from_boxes([(b.name, b.centre, b.rotation, b.half) for b in keep])


def draw_boxes(frame: Any, boxes: list[SceneBox]) -> np.ndarray:
    """A copy of the frame's image with each box's edges drawn and named."""
    import cv2

    img = np.ascontiguousarray(frame.rgb).copy()
    colors = {
        "surface": (80, 160, 255),
        "object": (255, 170, 40),
        "structure": (230, 80, 230),
    }
    edges = [
        (0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]  # fmt: skip
    for box in boxes:
        pixels = [frame.project(p) for p in box.corners()]
        color = colors.get(box.kind, (255, 255, 255))
        for i, j in edges:
            a, b = pixels[i], pixels[j]
            if a is None or b is None:
                continue
            cv2.line(
                img,
                (int(round(a[0])), int(round(a[1]))),
                (int(round(b[0])), int(round(b[1]))),
                color,
                2,
                cv2.LINE_AA,
            )
        top = [p for p in pixels if p is not None]
        if top:
            u, v = min(top, key=lambda p: p[1])
            cv2.putText(
                img,
                box.name,
                (int(u), max(12, int(v) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return img
