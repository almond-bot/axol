"""Build, save and load maps.

A map has two layers, both in the *map frame* (the base's pose when mapping
started, +z up, floor at z = 0):

- a 3D point cloud (``cloud``, thinned to :attr:`MapConfig.cloud_voxel`) that
  :mod:`.localization` registers live scans against;
- a 2D occupancy grid (:class:`OccupancyGrid`) that :mod:`.planner` plans on.
  A cell is *occupied* when lidar points between :attr:`MapConfig.band_low`
  and :attr:`MapConfig.band_high` above the floor land in it (anything the
  robot could hit), *free* when a scan ray crossed it or the robot drove
  over it, and *unknown* otherwise.

Maps live in ``~/.almond/maps/<name>/``: ``map.npz`` (both layers, the
drive's trajectory and its keyframes), ``map.json`` (metadata), ``map.png``
(a picture of the grid) and ``waypoints.json`` (see :mod:`.waypoints`).

The trajectory keeps who drove each point (``trajectory_source``):
:data:`BY_HAND` (an operator mapping, or driving during an update) or
:data:`BY_ROBOT` (navigation, such as a tour of the map). :meth:`Map.route`
is the hand-driven part, which a tour keeps to (see :mod:`.tour`). A map
saved without it counts every point as driven by hand.

A saved map can be *updated*: a :class:`MapBuilder` made with ``base=`` the
saved map adds a new drive that started on it (see :meth:`MapBuilder.build`).
The new drive is tied to the saved keyframes by loop closure, and where it
saw a cell clearly, its view replaces the old one: furniture that moved
away is cleared, and new furniture is added. The map frame doesn't move, so
waypoints stay valid. A map saved without keyframes is updated against
keyframes made from its cloud.

An update can be *limited* (:class:`MapChanges`): only the cells it names
may change, and the map keeps its size. :mod:`.upkeep` uses this to apply the
changes the robot confirmed while navigating.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..utils.paths import almond_path
from ..utils.state_files import (
    secure_atomic_write_bytes,
    secure_atomic_write_json,
    secure_read_text,
)
from .geometry import Pose2D, inverse, pose2d, transform_points

UNKNOWN = 0
FREE = 1
OCCUPIED = 2

FORMAT_VERSION = 1

# Who drove a trajectory point (``Map.trajectory_source``).
BY_HAND = 1
BY_ROBOT = 2
# Saved keyframes keep their points thinned to this (m).
_KEYFRAME_SAVE_VOXEL = 0.1
# A map saved without keyframes gets some made from its cloud for an update:
# one every this far along its drive (m), holding the cloud this close (m).
_ANCHOR_SPACING = 1.5
_ANCHOR_RADIUS = 10.0
_ANCHOR_MAX = 300
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def maps_dir() -> Path:
    return almond_path("maps")


def map_path(name: str) -> Path:
    if not _NAME_RE.match(name):
        raise ValueError(
            f"Map name {name!r} isn't allowed. Use letters, digits, '-', '_' and '.'."
        )
    return maps_dir() / name


def list_maps() -> list[str]:
    root = maps_dir()
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "map.npz").exists())


@dataclass
class MapConfig:
    """How a map is built.

    Attributes:
        resolution:   Grid cell size (m).
        cloud_voxel:  Point spacing (m) of the saved 3D cloud.
        band_low:     Points at least this high above the floor are obstacles (m).
        band_high:    Points above this are overhead and ignored (m). Set it to
                      the robot's height.
        keyframe_distance: Add a keyframe after moving this far (m).
        keyframe_angle: ...or turning this much (deg).
        footprint_radius: Cells within this distance of the driven path are
                      marked free: the robot was there (m).
        min_hits:     Keyframes that must see something in a cell for it to
                      count as occupied.
        keyframe_frames: Frames merged into a keyframe while the robot stays
                      near it. The Mid-360 fills in its view over about a
                      second, so this makes keyframes denser.
        loop_closure: When the drive passes a place it saw earlier, correct
                      the drift between the two visits before saving
                      (see :mod:`.loops`).
        update_min_passes: When updating a map, keyframes that must see
                      through a cell to clear an obstacle the old map had.
    """

    resolution: float = 0.05
    cloud_voxel: float = 0.1
    band_low: float = 0.10
    band_high: float = 1.90
    keyframe_distance: float = 0.25
    keyframe_angle: float = 10.0
    footprint_radius: float = 0.25
    min_hits: int = 1
    keyframe_frames: int = 10
    loop_closure: bool = True
    update_min_passes: int = 2


@dataclass
class OccupancyGrid:
    """A 2D grid: ``data[row, col]`` covers the cell whose lower-left corner is
    ``(origin_x + col * resolution, origin_y + row * resolution)``."""

    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape  # type: ignore[return-value]

    def to_cell(self, x: float | np.ndarray, y: float | np.ndarray):
        col = np.floor((np.asarray(x) - self.origin_x) / self.resolution).astype(int)
        row = np.floor((np.asarray(y) - self.origin_y) / self.resolution).astype(int)
        return row, col

    def to_world(self, row, col):
        x = self.origin_x + (np.asarray(col) + 0.5) * self.resolution
        y = self.origin_y + (np.asarray(row) + 0.5) * self.resolution
        return x, y

    def inside(self, row, col) -> np.ndarray:
        h, w = self.shape
        return (
            (np.asarray(row) >= 0)
            & (np.asarray(row) < h)
            & (np.asarray(col) >= 0)
            & (np.asarray(col) < w)
        )

    def value_at(self, x: float, y: float) -> int:
        r, c = self.to_cell(x, y)
        if not self.inside(r, c):
            return UNKNOWN
        return int(self.data[r, c])

    def image(self) -> np.ndarray:
        """RGB picture (row 0 at the top, so +y points up)."""
        palette = np.array([[128, 128, 128], [250, 250, 250], [20, 20, 20]], np.uint8)
        return palette[np.flipud(self.data)]


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    """One point (the centroid) per occupied voxel."""
    if len(pts) == 0:
        return pts.reshape(0, 3)
    keys = np.floor(pts / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, pts)
    return (out / counts[:, None]).astype(np.float32)


@dataclass
class Keyframe:
    pose: np.ndarray  # T_map_base
    points: np.ndarray  # base frame, float32
    frames: int = 1


def _virtual_scan(
    pts_base: np.ndarray, band: tuple[float, float], bins: int = 720
) -> tuple[np.ndarray, np.ndarray]:
    """Per azimuth bin: range to the nearest obstacle, and the farthest
    range seen clear (floor hits or the obstacle itself)."""
    lo, hi = band
    az = np.arctan2(pts_base[:, 1], pts_base[:, 0])
    r = np.hypot(pts_base[:, 0], pts_base[:, 1])
    b = ((az + math.pi) / (2 * math.pi) * bins).astype(int) % bins
    z = pts_base[:, 2]
    obstacle = (z >= lo) & (z <= hi)
    near = np.full(bins, np.inf)
    np.minimum.at(near, b[obstacle], r[obstacle])
    floor = z < lo
    clear = np.zeros(bins)
    np.maximum.at(clear, b[floor], r[floor])
    return near, clear


@dataclass
class MapChanges:
    """Which cells of a saved map an update may change (see :class:`MapBuilder`).

    Both are boolean arrays shaped like the saved map's grid.

    Attributes:
        add:    Cells that may become occupied.
        remove: Occupied cells that may become free.
    """

    add: np.ndarray
    remove: np.ndarray


class MapBuilder:
    """Accumulate registered scans into a map (see the module docs).

    Args:
        config: How to build it. An update defaults to the saved map's.
        base: A saved map this drive updates. Scans must be in its frame.
        limit: With ``base``, the only cells the update may change. The
            updated map then keeps the saved map's grid size, and its cloud
            changes only in those cells.
    """

    def __init__(
        self,
        config: MapConfig | None = None,
        base: Map | None = None,
        limit: MapChanges | None = None,
    ) -> None:
        self.base = base
        self.limit = limit if base is not None else None
        self.config = config or (base.config if base is not None else MapConfig())
        self.keyframes: list[Keyframe] = []
        self.trajectory: list[np.ndarray] = []
        # Who drove each trajectory point (BY_HAND or BY_ROBOT).
        self.trajectory_source: list[int] = []
        # The keyframe each trajectory point was recorded under.
        self._trajectory_keyframe: list[int] = []
        self._cloud: list[np.ndarray] = []
        self._cloud_points = 0
        self._merged: np.ndarray = np.zeros((0, 3), np.float32)

    def add(
        self, pose: np.ndarray, points_base: np.ndarray, source: int = BY_HAND
    ) -> bool:
        """Offer a registered scan; returns True when it became a keyframe.
        ``source``: who drove the robot here (:data:`BY_HAND` or
        :data:`BY_ROBOT`)."""
        self.trajectory.append(pose[:3, 3].copy())
        self.trajectory_source.append(int(source))
        self._trajectory_keyframe.append(max(len(self.keyframes) - 1, 0))
        if self.keyframes:
            last = self.keyframes[-1]
            moved = np.linalg.norm(pose[:2, 3] - last.pose[:2, 3])
            dyaw = abs(pose2d(pose).heading_error_to(pose2d(last.pose)))
            if (
                moved < self.config.keyframe_distance
                and math.degrees(dyaw) < self.config.keyframe_angle
            ):
                if last.frames < self.config.keyframe_frames:
                    # Still near the keyframe: fold this scan into it.
                    rel = inverse(last.pose) @ pose
                    merged = np.concatenate(
                        [
                            last.points.astype(np.float64),
                            transform_points(rel, points_base.astype(np.float64)),
                        ]
                    )
                    last.points = voxel_downsample(merged, self.config.cloud_voxel / 2)
                    last.frames += 1
                    self._cloud.append(
                        transform_points(pose, points_base.astype(np.float64)).astype(
                            np.float32
                        )
                    )
                    self._cloud_points += len(points_base)
                    if self._cloud_points > 400_000:
                        self._compact()
                return False
        pts = voxel_downsample(
            points_base.astype(np.float64), self.config.cloud_voxel / 2
        )
        self._trajectory_keyframe[-1] = len(self.keyframes)
        self.keyframes.append(Keyframe(pose.copy(), pts))
        self._cloud.append(
            transform_points(pose, pts.astype(np.float64)).astype(np.float32)
        )
        self._cloud_points += len(pts)
        if self._cloud_points > 400_000:
            self._compact()
        return True

    def _compact(self) -> None:
        parts = [self._merged, *self._cloud]
        self._merged = voxel_downsample(
            np.concatenate(parts).astype(np.float64), self.config.cloud_voxel
        )
        self._cloud = []
        self._cloud_points = len(self._merged)

    def cloud(self) -> np.ndarray:
        self._compact()
        return self._merged

    def grid(self) -> OccupancyGrid:
        traj = np.array(self.trajectory) if self.trajectory else np.zeros((1, 3))
        return self._grid(self.keyframes, traj, self.cloud())

    def _grid(
        self,
        keyframes: list[Keyframe],
        traj: np.ndarray,
        cloud: np.ndarray,
        prior: OccupancyGrid | None = None,
    ) -> OccupancyGrid:
        cfg = self.config
        res = cfg.resolution
        if not len(traj):
            traj = np.zeros((1, 3))
        band = (cfg.band_low, cfg.band_high)
        relevant = (
            cloud[(cloud[:, 2] >= band[0]) & (cloud[:, 2] <= band[1])]
            if len(cloud)
            else cloud
        )
        xy = (
            np.concatenate([relevant[:, :2], traj[:, :2]])
            if len(relevant)
            else traj[:, :2]
        )
        lo = xy.min(axis=0) - 1.0
        hi = xy.max(axis=0) + 1.0
        if prior is not None:
            p_lo = np.array([prior.origin_x, prior.origin_y])
            p_hi = p_lo + np.array(prior.shape[::-1]) * prior.resolution
            # Line the new cells up with the old ones.
            lo = p_lo + np.floor((np.minimum(lo, p_lo) - p_lo) / res) * res
            hi = np.maximum(hi, p_hi)
        w, h = (np.ceil((hi - lo) / res).astype(int) + 1).tolist()
        grid = OccupancyGrid(
            np.zeros((h, w), np.uint8), res, float(lo[0]), float(lo[1])
        )
        hits = np.zeros((h, w), np.int32)
        passes = np.zeros((h, w), np.int32)
        for kf in keyframes:
            pts = kf.points.astype(np.float64)
            # Occupied evidence: cells this keyframe saw something in, at a
            # height the robot could hit. Counted once per keyframe.
            in_map = transform_points(kf.pose, pts)
            zb = in_map[:, 2]
            band_pts = in_map[(zb >= band[0]) & (zb <= band[1])]
            if len(band_pts):
                r, c = grid.to_cell(band_pts[:, 0], band_pts[:, 1])
                ok = grid.inside(r, c)
                np.add.at(hits.ravel(), np.unique(r[ok] * w + c[ok]), 1)
            # Free evidence: cells a ray crossed before its first obstacle.
            near, clear = _virtual_scan(transform_points(_level(kf.pose), pts), band)
            bins = len(near)
            ang = -math.pi + (np.arange(bins) + 0.5) * 2 * math.pi / bins
            yaw = pose2d(kf.pose).yaw
            ox, oy = kf.pose[0, 3], kf.pose[1, 3]
            reach = np.where(np.isfinite(near), near - res, clear)
            steps = np.arange(0.0, max(float(reach.max(initial=0.0)), 0.0), res / 2)
            if len(steps):
                rr = steps[None, :]
                valid = rr < reach[:, None]
                ex = ox + rr * np.cos(ang + yaw)[:, None]
                ey = oy + rr * np.sin(ang + yaw)[:, None]
                r, c = grid.to_cell(ex[valid], ey[valid])
                ok = grid.inside(r, c)
                np.add.at(passes.ravel(), np.unique(r[ok] * w + c[ok]), 1)
        # A low object (a table) is only hit by the few rays that dip below
        # its top, while many rays pass over it, so a modest share of
        # keyframes seeing it is enough. Things that moved away during
        # mapping (people) were seen in few keyframes and drop out.
        occupied = (hits >= cfg.min_hits) & (hits * 5 >= passes)
        grid.data[passes > 0] = FREE
        # The robot drove here, so it's free (this also covers the blind
        # spot under the lidar).
        rad = max(1, int(cfg.footprint_radius / res))
        yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        disk = (yy**2 + xx**2) <= rad**2
        tr, tc = grid.to_cell(traj[:, 0], traj[:, 1])
        driven = np.zeros((h, w), bool)
        for dr, dc in zip(yy[disk], xx[disk], strict=True):
            r, c = tr + dr, tc + dc
            ok = grid.inside(r, c)
            driven[r[ok], c[ok]] = True
        grid.data[driven] = FREE
        occupied &= ~driven
        grid.data[occupied] = OCCUPIED
        if prior is not None:
            old = np.full((h, w), UNKNOWN, np.uint8)
            r0 = int(round((prior.origin_y - grid.origin_y) / res))
            c0 = int(round((prior.origin_x - grid.origin_x) / res))
            ph, pw = prior.shape
            old[r0 : r0 + ph, c0 : c0 + pw] = prior.data
            # The new drive decides where it saw clearly; the old map elsewhere.
            decided = (
                occupied
                | driven
                | (passes >= cfg.update_min_passes)
                | ((old == UNKNOWN) & (passes > 0))
            )
            grid.data = np.where(decided, grid.data, old).astype(np.uint8)
        return grid

    def build(self, name: str = "", config: MapConfig | None = None) -> Map:
        """The map so far. With loop closure on, drift is corrected first.

        The builder keeps its own keyframes as they are, so mapping can go on
        after a save.
        """
        if self.base is not None:
            return self._build_update(name)
        traj = np.array(self.trajectory) if self.trajectory else np.zeros((0, 3))
        keyframes, cloud = self.keyframes, None
        if self.config.loop_closure and len(self.keyframes) > 1:
            closed = self._closed(traj)
            if closed is not None:
                keyframes, traj, cloud = closed
        if cloud is None:
            cloud = self.cloud()
        return Map(
            name=name,
            cloud=cloud,
            grid=self._grid(keyframes, traj, cloud),
            trajectory=traj.astype(np.float32),
            config=config or self.config,
            keyframes=list(keyframes),
            trajectory_source=self._sources(len(traj)),
        )

    def _sources(self, n: int) -> np.ndarray:
        """Who drove each of this drive's ``n`` trajectory points."""
        src = np.asarray(self.trajectory_source, np.uint8)
        if len(src) != n:
            return np.full(n, BY_HAND, np.uint8)
        return src

    def _build_update(self, name: str) -> Map:
        """The saved map with this drive added (see the module docs)."""
        base = self.base
        assert base is not None
        cfg = self.config
        traj = np.array(self.trajectory) if self.trajectory else np.zeros((0, 3))
        keyframes: list[Keyframe] = self.keyframes
        anchors = base.keyframes or anchor_keyframes(base)
        if cfg.loop_closure and keyframes and anchors:
            # Made-up keyframes already hold a wide area each.
            closed = self._closed(
                traj, anchors, fixed_neighbours=None if base.keyframes else 0
            )
            if closed is not None:
                keyframes, traj, _ = closed
        new_cloud = (
            voxel_downsample(
                np.concatenate(
                    [
                        transform_points(kf.pose, kf.points.astype(np.float64))
                        for kf in keyframes
                    ]
                ),
                cfg.cloud_voxel,
            )
            if keyframes
            else np.zeros((0, 3), np.float32)
        )
        grid = self._grid(keyframes, traj, new_cloud, prior=base.grid)
        band = (cfg.band_low, cfg.band_high)
        if self.limit is not None:
            grid, added, cleared = _limited(grid, base.grid, self.limit)
            cloud = _merge_limited(
                base.cloud, new_cloud, base.grid, added, cleared, band, cfg.cloud_voxel
            )
        else:
            cloud = _merge_clouds(base.cloud, new_cloud, grid, band, cfg.cloud_voxel)
        trajectory = np.concatenate(
            [
                np.asarray(base.trajectory, np.float32).reshape(-1, 3),
                traj.astype(np.float32),
            ]
        )
        sources = np.concatenate([base.sources(), self._sources(len(traj))])
        return Map(
            name=name,
            cloud=cloud,
            grid=grid,
            trajectory=trajectory,
            config=cfg,
            keyframes=list(base.keyframes) + list(keyframes),
            trajectory_source=sources,
        )

    def _closed(
        self,
        traj: np.ndarray,
        anchors: list[Keyframe] | None = None,
        fixed_neighbours: int | None = None,
    ) -> tuple[list[Keyframe], np.ndarray, np.ndarray] | None:
        """Keyframes, trajectory and cloud with loops closed, or None.

        ``anchors`` are a saved map's keyframes the drive is tied to; they
        don't move, and only this builder's keyframes come back.
        """
        from .loops import close_loops

        anchors = anchors or []
        result = close_loops(
            anchors + self.keyframes,
            fixed=len(anchors),
            fixed_neighbours=fixed_neighbours,
        )
        if result is None:
            return None
        poses = result[0][len(anchors) :]
        keyframes = [
            Keyframe(pose, kf.points, kf.frames)
            for kf, pose in zip(self.keyframes, poses, strict=True)
        ]
        # Move each trajectory point with the keyframe it was recorded under.
        deltas = np.array(
            [
                new.pose @ inverse(old.pose)
                for old, new in zip(self.keyframes, keyframes, strict=True)
            ]
        )
        d = deltas[np.asarray(self._trajectory_keyframe, int)]
        moved = (
            np.einsum("nij,nj->ni", d[:, :3, :3], traj.astype(np.float64)) + d[:, :3, 3]
        )
        cloud = voxel_downsample(
            np.concatenate(
                [
                    transform_points(kf.pose, kf.points.astype(np.float64))
                    for kf in keyframes
                ]
            ),
            self.config.cloud_voxel,
        )
        return keyframes, moved, cloud


def _merge_clouds(
    old: np.ndarray,
    new: np.ndarray,
    grid: OccupancyGrid,
    band: tuple[float, float],
    voxel: float,
) -> np.ndarray:
    """The old cloud without obstacles the update cleared, plus the new one."""
    old = np.asarray(old, np.float64).reshape(-1, 3)
    if len(old):
        z = old[:, 2]
        r, c = grid.to_cell(old[:, 0], old[:, 1])
        ok = grid.inside(r, c)
        cleared = np.zeros(len(old), bool)
        cleared[ok] = grid.data[r[ok], c[ok]] == FREE
        old = old[~((z >= band[0]) & (z <= band[1]) & cleared)]
    parts = [p for p in (old, np.asarray(new, np.float64).reshape(-1, 3)) if len(p)]
    if not parts:
        return np.zeros((0, 3), np.float32)
    return voxel_downsample(np.concatenate(parts), voxel)


def _limited(
    grid: OccupancyGrid, prior: OccupancyGrid, limit: MapChanges
) -> tuple[OccupancyGrid, np.ndarray, np.ndarray]:
    """The saved grid with only the changes ``limit`` allows from ``grid``.

    ``grid`` is an update's grid, which covers at least the saved one on the
    same cells. Returns the limited grid (the saved grid's size) and the
    cells it added and cleared.
    """
    r0 = int(round((prior.origin_y - grid.origin_y) / prior.resolution))
    c0 = int(round((prior.origin_x - grid.origin_x) / prior.resolution))
    h, w = prior.shape
    new = grid.data[r0 : r0 + h, c0 : c0 + w]
    old = prior.data
    added = np.asarray(limit.add, bool) & (new == OCCUPIED) & (old != OCCUPIED)
    cleared = np.asarray(limit.remove, bool) & (new == FREE) & (old == OCCUPIED)
    data = old.copy()
    data[added] = OCCUPIED
    data[cleared] = FREE
    out = OccupancyGrid(data, prior.resolution, prior.origin_x, prior.origin_y)
    return out, added, cleared


def _merge_limited(
    old: np.ndarray,
    new: np.ndarray,
    grid: OccupancyGrid,
    added: np.ndarray,
    cleared: np.ndarray,
    band: tuple[float, float],
    voxel: float,
) -> np.ndarray:
    """The old cloud without its obstacle points in ``cleared`` cells, plus
    the new cloud's points above the floor in ``added`` cells."""

    def in_cells(pts: np.ndarray, cells: np.ndarray) -> np.ndarray:
        r, c = grid.to_cell(pts[:, 0], pts[:, 1])
        ok = grid.inside(r, c)
        out = np.zeros(len(pts), bool)
        out[ok] = cells[r[ok], c[ok]]
        return out

    old = np.asarray(old, np.float64).reshape(-1, 3)
    new = np.asarray(new, np.float64).reshape(-1, 3)
    if len(old) and cleared.any():
        z = old[:, 2]
        old = old[~((z >= band[0]) & (z <= band[1]) & in_cells(old, cleared))]
    if len(new) and added.any():
        new = new[(new[:, 2] >= band[0]) & in_cells(new, added)]
    else:
        new = new[:0]
    if not len(new):
        return old.astype(np.float32)
    return voxel_downsample(np.concatenate([old, new]), voxel)


def anchor_keyframes(base: Map) -> list[Keyframe]:
    """Keyframes made from a saved map's cloud, along the drive that made it.

    For updating a map saved without keyframes: each holds the cloud around
    a point on the old drive, so loop closure can tie a new drive to it.
    """
    from scipy.spatial import cKDTree

    cloud = np.asarray(base.cloud, np.float64).reshape(-1, 3)
    if not len(cloud):
        return []
    traj = np.asarray(base.trajectory, np.float64).reshape(-1, 3)
    if not len(traj):
        traj = np.zeros((1, 3))
    travel = np.concatenate(
        [[0.0], np.cumsum(np.hypot(*np.diff(traj[:, :2], axis=0).T))]
    )
    spacing = max(_ANCHOR_SPACING, float(travel[-1]) / _ANCHOR_MAX)
    picks = [0]
    for k in range(1, len(traj)):
        if travel[k] - travel[picks[-1]] >= spacing:
            picks.append(k)
    tree = cKDTree(cloud[:, :2])
    out = []
    for k in picks:
        x, y, z = traj[k]
        near = tree.query_ball_point((x, y), _ANCHOR_RADIUS)
        if len(near) < 500:
            continue
        pose = np.eye(4)
        pose[:3, 3] = (x, y, z)
        pts = voxel_downsample(cloud[near] - (x, y, z), _KEYFRAME_SAVE_VOXEL)
        out.append(Keyframe(pose, pts))
    return out


def _level(pose: np.ndarray) -> np.ndarray:
    """Rotation-only part of ``pose`` with yaw removed (levels a base-frame scan)."""
    p2 = pose2d(pose)
    out = np.eye(4)
    c, s = math.cos(-p2.yaw), math.sin(-p2.yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    out[:3, :3] = rz @ pose[:3, :3]
    out[2, 3] = pose[2, 3]
    return out


@dataclass
class Map:
    name: str
    cloud: np.ndarray
    grid: OccupancyGrid
    trajectory: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    config: MapConfig = field(default_factory=MapConfig)
    created: float = field(default_factory=time.time)
    # The drive's keyframes (map frame), kept so the map can be updated.
    keyframes: list[Keyframe] = field(default_factory=list)
    # Who drove each trajectory point (BY_HAND or BY_ROBOT); None: all by hand.
    trajectory_source: np.ndarray | None = None

    @property
    def start(self) -> Pose2D:
        """Where mapping started: the map frame's origin."""
        return Pose2D(0.0, 0.0, 0.0)

    def sources(self) -> np.ndarray:
        """Who drove each trajectory point, one per point."""
        n = len(np.asarray(self.trajectory).reshape(-1, 3))
        src = self.trajectory_source
        if src is None or len(src) != n:
            return np.full(n, BY_HAND, np.uint8)
        return np.asarray(src, np.uint8)

    def route(self) -> np.ndarray:
        """The trajectory points driven by hand, ``(n, 2)`` map-frame x, y,
        in driving order."""
        traj = np.asarray(self.trajectory, np.float64).reshape(-1, 3)
        return traj[self.sources() == BY_HAND, :2]

    def save(self, directory: str | Path | None = None) -> Path:
        d = Path(directory) if directory is not None else map_path(self.name)
        d.mkdir(parents=True, exist_ok=True)
        import io

        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            cloud=self.cloud.astype(np.float32),
            grid=self.grid.data,
            trajectory=self.trajectory.astype(np.float32),
            trajectory_source=self.sources(),
            **_pack_keyframes(self.keyframes),
        )
        secure_atomic_write_bytes(d / "map.npz", buf.getvalue())
        meta = {
            "version": FORMAT_VERSION,
            "name": self.name,
            "created": self.created,
            "resolution": self.grid.resolution,
            "origin": [self.grid.origin_x, self.grid.origin_y],
            "config": asdict(self.config),
        }
        secure_atomic_write_json(d / "map.json", meta, sort_keys=False)
        _write_png(d / "map.png", self.grid.image())
        return d

    @classmethod
    def load(cls, name_or_path: str | Path) -> Map:
        p = Path(name_or_path)
        d = p if p.is_dir() else map_path(str(name_or_path))
        if not (d / "map.npz").exists():
            raise FileNotFoundError(
                f"No map at {d}. Make one with `axol nav.map NAME`."
            )
        meta = json.loads(secure_read_text(d / "map.json"))
        if meta.get("version") != FORMAT_VERSION:
            raise ValueError(
                f"{d} is a version {meta.get('version')} map; this build reads {FORMAT_VERSION}"
            )
        with np.load(d / "map.npz") as z:
            cloud, data, traj = z["cloud"], z["grid"], z["trajectory"]
            sources = z["trajectory_source"] if "trajectory_source" in z.files else None
            keyframes = _unpack_keyframes(z)
        known = MapConfig.__dataclass_fields__
        cfg = MapConfig(
            **{k: v for k, v in meta.get("config", {}).items() if k in known}
        )
        grid = OccupancyGrid(
            data, float(meta["resolution"]), *map(float, meta["origin"])
        )
        return cls(
            meta.get("name", d.name),
            cloud,
            grid,
            traj,
            cfg,
            float(meta.get("created", 0)),
            keyframes,
            sources,
        )


def _pack_keyframes(keyframes: list[Keyframe]) -> dict[str, np.ndarray]:
    """Keyframes as compact arrays: points thinned, in int16 centimetres."""
    if not keyframes:
        return {}
    pts = [
        voxel_downsample(np.asarray(kf.points, np.float64), _KEYFRAME_SAVE_VOXEL)
        for kf in keyframes
    ]
    cm = np.round(np.concatenate(pts) * 100.0)
    return {
        "keyframe_poses": np.array([kf.pose[:3] for kf in keyframes], np.float64),
        "keyframe_sizes": np.array([len(p) for p in pts], np.int32),
        "keyframe_frames": np.array([kf.frames for kf in keyframes], np.int32),
        "keyframe_points": np.clip(cm, -32767, 32767).astype(np.int16),
    }


def _unpack_keyframes(z) -> list[Keyframe]:  # noqa: ANN001 - an NpzFile
    if "keyframe_poses" not in z.files:
        return []
    poses, sizes = z["keyframe_poses"], z["keyframe_sizes"]
    frames, cm = z["keyframe_frames"], z["keyframe_points"]
    points = np.split(cm.astype(np.float32) / 100.0, np.cumsum(sizes)[:-1])
    out = []
    for pose34, pts, n in zip(poses, points, frames, strict=True):
        pose = np.eye(4)
        pose[:3] = pose34
        out.append(Keyframe(pose, pts.reshape(-1, 3), int(n)))
    return out


def _write_png(path: Path, rgb: np.ndarray) -> None:
    import cv2

    ok, enc = cv2.imencode(".png", rgb[:, :, ::-1])
    if ok:
        secure_atomic_write_bytes(path, enc.tobytes())
