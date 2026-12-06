"""Stop the base for obstacles the map doesn't know about.

Every scan is checked, in the base frame, for points around the base: a
*stop zone* (the footprint grown by :attr:`SafetyConfig.stop_margin`,
stretched forward along the direction of travel by the distance the base
needs to stop) and a wider *slow zone*. Points must sit between
:attr:`SafetyConfig.band_low` and :attr:`SafetyConfig.band_high` above the
floor to count, so the floor and the ceiling don't trigger it. Points on the
robot itself were removed earlier, by the odometry's ``self_box``.

Points on walls the map already has (``known``) only stop the base when they
are within :attr:`SafetyConfig.known_margin` of the footprint. The planner
already keeps the path clear of them, and a path past a wall or through a
doorway would otherwise stop for the wall it is passing. Points on obstacles
the navigation remembers (``remembered``, see :mod:`.obstacles`) are treated
the same way, with :attr:`SafetyConfig.remembered_margin`.

This is a second line of defence behind the planner, and both are behind
the E-Stop. It only sees what the lidar sees: low objects below the lidar's
field of view near the base, glass, and thin rails can be missed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from .mapping import OCCUPIED, OccupancyGrid


@dataclass
class SafetyConfig:
    """Tuning for :class:`ObstacleMonitor`.

    The footprint is the parcel Jelly's (the only Jelly with the lidar),
    measured from ``axol_parcel_jelly.urdf``: the body is 0.50 x 0.50 m, and
    Axol's arms at rest reach 0.262 m to each side.

    Attributes:
        half_length:  Half the base's length along x (m).
        half_width:   Half the base's width along y (m), arms at rest.
        stop_margin:  Clear distance kept around the footprint (m).
        slow_margin:  Beyond the stop zone, slow down within this (m).
        stop_time:    Seconds of travel added ahead of the base in the
                      direction of motion (the base needs time to stop).
        band_low:     Ignore points lower than this above the floor (m).
        band_high:    Ignore points higher than this (m).
        min_points:   Points needed in a zone to trigger it (rejects noise).
        known_tolerance: A point this close to a wall on the map is part of
                      that wall (m). Keep it at or below the gap the planner
                      leaves beside the base where it can turn
                      (``robot_radius - half_width``). In a tight stretch the
                      gap is smaller (``tight_radius - half_width``), so an
                      unmapped object that close to a wall stops the base
                      only at ``known_margin``.
        known_margin: Clear distance kept from mapped walls (m).
        remembered_margin: Clear distance kept from remembered obstacles (m).
    """

    half_length: float = 0.25
    half_width: float = 0.265
    stop_margin: float = 0.20
    slow_margin: float = 0.50
    stop_time: float = 1.5
    band_low: float = 0.08
    band_high: float = 1.90
    min_points: int = 8
    known_tolerance: float = 0.12
    known_margin: float = 0.03
    remembered_margin: float = 0.05


@dataclass
class SafetyVerdict:
    stop: bool
    slow: bool
    nearest: float  # distance (m) from the footprint edge to the closest point
    stop_points: int


class ObstacleMonitor:
    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def check(
        self,
        points_base: np.ndarray,
        vx: float = 0.0,
        vy: float = 0.0,
        known: np.ndarray | None = None,
        remembered: np.ndarray | None = None,
        unseen: np.ndarray | None = None,
    ) -> SafetyVerdict:
        """Check one scan against the motion about to be commanded.

        ``known`` marks the points that lie on walls the map already has,
        and ``remembered`` those on obstacles the planner already avoids.
        ``unseen`` are base-frame ``(x, y)`` samples of remembered obstacles
        the scan doesn't show (too low or too close for the lidar): moving
        toward one stops the base at :attr:`SafetyConfig.remembered_margin`.
        """
        cfg = self.config
        blind_stop = 0
        speed = math.hypot(vx, vy)
        if unseen is not None and len(unseen) and speed > 1e-3:
            u = np.asarray(unseen, np.float64)
            ux, uy = vx / speed, vy / speed
            along = u[:, 0] * ux + u[:, 1] * uy
            across = -u[:, 0] * uy + u[:, 1] * ux
            reach = abs(cfg.half_length * ux) + abs(cfg.half_width * uy)
            width = abs(cfg.half_length * uy) + abs(cfg.half_width * ux)
            blind_stop = int(
                (
                    (along > 0)
                    & (along <= reach + cfg.remembered_margin + speed * cfg.stop_time)
                    & (np.abs(across) <= width + cfg.remembered_margin)
                ).sum()
            )
        verdict = self._check(points_base, vx, vy, known, remembered)
        if blind_stop >= cfg.min_points:
            return SafetyVerdict(
                True, verdict.slow, verdict.nearest, verdict.stop_points + blind_stop
            )
        return verdict

    def _check(
        self,
        points_base: np.ndarray,
        vx: float,
        vy: float,
        known: np.ndarray | None,
        remembered: np.ndarray | None,
    ) -> SafetyVerdict:
        cfg = self.config
        if points_base is None or len(points_base) == 0:
            return SafetyVerdict(False, False, math.inf, 0)
        z = points_base[:, 2]
        band = (z >= cfg.band_low) & (z <= cfg.band_high)
        pts = points_base[band, :2]
        if len(pts) == 0:
            return SafetyVerdict(False, False, math.inf, 0)
        mapped = np.zeros(len(pts), bool) if known is None else np.asarray(known)[band]
        # Distance from the footprint rectangle (0 inside it).
        dx = np.maximum(np.abs(pts[:, 0]) - cfg.half_length, 0.0)
        dy = np.maximum(np.abs(pts[:, 1]) - cfg.half_width, 0.0)
        edge = np.hypot(dx, dy)
        held = (
            np.zeros(len(pts), bool)
            if remembered is None
            else np.asarray(remembered)[band] & ~mapped
        )
        new = ~mapped & ~held
        obstacle = ~mapped
        nearest = float(edge[obstacle].min()) if obstacle.any() else math.inf
        stop = np.where(
            mapped,
            edge <= cfg.known_margin,
            np.where(held, edge <= cfg.remembered_margin, edge <= cfg.stop_margin),
        )
        speed = math.hypot(vx, vy)
        if speed > 1e-3:
            # Sweep the stop zone ahead along the direction of travel.
            ux, uy = vx / speed, vy / speed
            ahead = speed * cfg.stop_time
            along = pts[:, 0] * ux + pts[:, 1] * uy
            across = -pts[:, 0] * uy + pts[:, 1] * ux
            reach = abs(cfg.half_length * ux) + abs(cfg.half_width * uy)
            width = abs(cfg.half_length * uy) + abs(cfg.half_width * ux)
            swept = (
                (along > 0)
                & (along <= reach + cfg.stop_margin + ahead)
                & (np.abs(across) <= width + cfg.stop_margin)
            )
            stop |= swept & new
        slow = new & (edge <= cfg.stop_margin + cfg.slow_margin)
        n_stop = int(stop.sum())
        return SafetyVerdict(
            n_stop >= cfg.min_points, int(slow.sum()) >= cfg.min_points, nearest, n_stop
        )


class WallField:
    """Distance from any map position to the nearest wall on a map's grid."""

    def __init__(self, grid: OccupancyGrid) -> None:
        self.grid = grid
        walls = grid.data == OCCUPIED
        self.distance = (
            distance_transform_edt(~walls) * grid.resolution
            if walls.any()
            else np.full(grid.shape, np.inf)
        )

    def near_wall(self, points_map: np.ndarray, tolerance: float) -> np.ndarray:
        """Which points lie within ``tolerance`` of a mapped wall."""
        if len(points_map) == 0:
            return np.zeros(0, bool)
        row, col = self.grid.to_cell(points_map[:, 0], points_map[:, 1])
        inside = self.grid.inside(row, col)
        out = np.zeros(len(points_map), bool)
        # A point's cell centre can sit half a cell from the point itself.
        reach = tolerance + 0.5 * self.grid.resolution
        out[inside] = self.distance[row[inside], col[inside]] <= reach
        return out
