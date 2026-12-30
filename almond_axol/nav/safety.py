"""Stop the base for obstacles the map doesn't know about.

Every scan is checked, in the base frame, for points around the base: a
*stop zone* (the footprint grown by :attr:`SafetyConfig.stop_margin`,
stretched forward along the direction of travel by the distance the base
needs to stop) and a wider *slow zone*. Only what the motion can hit stops
it: a point behind the base doesn't stop it driving away, and turning in
place stops only for points near the circle its corners sweep, so the base
can always leave a tight spot it was parked in. Points must sit between
:attr:`SafetyConfig.band_low` and :attr:`SafetyConfig.band_high` above the
floor to count, so the floor and the ceiling don't trigger it. Points on the
robot itself were removed earlier, by the odometry's ``self_box``.

Heights are measured from the floor seen in the same scan
(:func:`floor_plane`), not from the base frame's z = 0. The base sits only
about 2 cm off the floor, so low things matter. A degree of error in the
lidar's tilt, or a floor that isn't level, puts the floor several
centimetres off zero a couple of metres out: measured from z = 0, a low
object there reads as floor. When the scan shows too little floor to fit,
heights fall back to z less :attr:`SafetyConfig.unfit_margin`.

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

    The footprint is Jelly v2's (the only Jelly with the lidar),
    measured from ``axol_jelly_v2.urdf``: the body is 0.50 x 0.50 m, and
    Axol's arms at rest reach 0.262 m to each side.

    Attributes:
        half_length:  Half the base's length along x (m).
        half_width:   Half the base's width along y (m), arms at rest.
        stop_margin:  Clear distance kept around the footprint (m).
        slow_margin:  Beyond the stop zone, slow down within this (m).
        stop_time:    Seconds of travel added ahead of the base in the
                      direction of motion (the base needs time to stop).
        band_low:     Ignore points lower than this above the floor (m).
                      The deck clears the floor by about 2 cm.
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
        floor_range:  Fit the floor to points this close to the base (m).
        floor_window: ...and within this of z = 0 (m).
        floor_points: Floor points needed to fit it.
        floor_slope:  Largest floor tilt the fit accepts (rad).
        unfit_margin: Without a fitted floor, heights are z less this (m),
                      for the error in z = 0 as the floor.
        turn_margin:  Standing or turning in place, clear distance kept from
                      the circle the footprint's corners sweep (m).
        side_speed:   Beside the base, new obstacles keep ``stop_margin`` at
                      this speed (m/s) and above. Slower, the side margin
                      shrinks in proportion, toward ``remembered_margin``
                      (standing still it is ``stop_margin``), so a base
                      crawling through a narrow
                      passage may pass things a few centimetres away. Ahead
                      of the motion the full ``stop_margin`` plus
                      ``stop_time`` of travel always applies.
    """

    half_length: float = 0.25
    half_width: float = 0.265
    stop_margin: float = 0.20
    slow_margin: float = 0.50
    stop_time: float = 1.5
    band_low: float = 0.03
    band_high: float = 1.90
    min_points: int = 8
    known_tolerance: float = 0.12
    known_margin: float = 0.03
    remembered_margin: float = 0.05
    floor_range: float = 4.0
    floor_window: float = 0.10
    floor_points: int = 200
    floor_slope: float = 0.09
    unfit_margin: float = 0.05
    turn_margin: float = 0.05
    side_speed: float = 0.3


def floor_plane(
    points_base: np.ndarray, config: SafetyConfig | None = None
) -> tuple[float, float, float] | None:
    """The floor in one base-frame scan, as ``z = a*x + b*y + c``.

    A least-squares plane through the lower points near z = 0, refit a few
    times keeping points close to it (more room below, for noise, than
    above, where the bottoms of objects sit). None when the scan shows too
    little floor or the fit is steeper than :attr:`SafetyConfig.floor_slope`.
    """
    cfg = config or SafetyConfig()
    pts = np.asarray(points_base, np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    rng = np.hypot(pts[:, 0], pts[:, 1])
    near = pts[(rng <= cfg.floor_range) & (np.abs(pts[:, 2]) <= cfg.floor_window)]
    if len(near) < cfg.floor_points:
        return None
    x, y, z = near[:, 0], near[:, 1], near[:, 2]
    a = np.c_[x, y, np.ones(len(near))]
    keep = z <= np.percentile(z, 60)
    coef = np.zeros(3)
    for _ in range(5):
        if keep.sum() < cfg.floor_points:
            return None
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        res = z - (coef[0] * x + coef[1] * y + coef[2])
        spread = max(1.4826 * float(np.median(np.abs(res[keep]))), 0.003)
        keep = (res < 2.0 * spread) & (res > -4.0 * spread)
    if math.hypot(coef[0], coef[1]) > math.tan(cfg.floor_slope):
        return None
    return float(coef[0]), float(coef[1]), float(coef[2])


def floor_heights(
    points_base: np.ndarray,
    plane: tuple[float, float, float] | None,
    config: SafetyConfig | None = None,
) -> np.ndarray:
    """Each base-frame point's height above ``plane`` (see
    :func:`floor_plane`), or above z = 0 less
    :attr:`SafetyConfig.unfit_margin` without one."""
    pts = np.asarray(points_base, np.float64).reshape(-1, 3)
    if plane is None:
        cfg = config or SafetyConfig()
        return pts[:, 2] - cfg.unfit_margin
    a, b, c = plane
    return pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c)


@dataclass
class SafetyVerdict:
    stop: bool
    slow: bool
    nearest: float  # distance (m) from the footprint edge to the closest point
    stop_points: int


class ObstacleMonitor:
    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def side_margin(self, speed: float, wz: float = 0.0) -> float:
        """Clear distance (m) new obstacles keep beside the base at ``speed``
        (m/s) while it turns at ``wz`` (rad/s), see
        :attr:`SafetyConfig.side_speed`. Turning, the corners sweep sideways at
        ``wz`` times their distance from the centre: that counts as speed."""
        cfg = self.config
        corner = math.hypot(cfg.half_length, cfg.half_width)
        speed = max(abs(speed), abs(wz) * corner)
        # Standing still (or a check that doesn't say how it will move),
        # anything that close keeps it from starting off.
        if cfg.side_speed <= 0.0 or speed <= 1e-3:
            return cfg.stop_margin
        share = min(1.0, speed / cfg.side_speed)
        low = min(cfg.remembered_margin, cfg.stop_margin)
        return low + (cfg.stop_margin - low) * share

    def check(
        self,
        points_base: np.ndarray,
        vx: float = 0.0,
        vy: float = 0.0,
        known: np.ndarray | None = None,
        remembered: np.ndarray | None = None,
        unseen: np.ndarray | None = None,
        wz: float = 0.0,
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
        verdict = self._check(points_base, vx, vy, known, remembered, wz)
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
        wz: float = 0.0,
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
        speed = math.hypot(vx, vy)
        stop = np.where(
            mapped,
            edge <= cfg.known_margin,
            np.where(
                held, edge <= cfg.remembered_margin, edge <= self.side_margin(speed, wz)
            ),
        )
        if speed <= 1e-3:
            # Standing or turning in place: the footprint sweeps the circle
            # through its corners, so a point off a side, outside that
            # circle, can't be hit. Without this a chair 15 cm from the side
            # keeps a parked base from turning away from it.
            corner = math.hypot(cfg.half_length, cfg.half_width)
            centre = np.hypot(pts[:, 0], pts[:, 1])
            stop &= mapped | (centre <= corner + cfg.turn_margin)
        else:
            ux, uy = vx / speed, vy / speed
            along = pts[:, 0] * ux + pts[:, 1] * uy
            # Driving away from something close is how the base gets out of a
            # tight spot: only what is not behind the direction of travel
            # stops it (a point beside the base still does).
            rear = abs(cfg.half_length * ux) + abs(cfg.half_width * uy)
            stop &= along > -rear
            # Sweep the stop zone ahead along the direction of travel.
            ahead = speed * cfg.stop_time
            across = -pts[:, 0] * uy + pts[:, 1] * ux
            reach = abs(cfg.half_length * ux) + abs(cfg.half_width * uy)
            width = abs(cfg.half_length * uy) + abs(cfg.half_width * ux)
            # Ahead of the motion: the full margin and the stopping distance,
            # as wide as the footprint and the side margin for this speed.
            swept = (
                (along > 0)
                & (along <= reach + cfg.stop_margin + ahead)
                & (np.abs(across) <= width + self.side_margin(speed, wz))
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
