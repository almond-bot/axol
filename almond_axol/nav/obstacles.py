"""Remember obstacles the saved map doesn't have, while navigating.

The saved map is fixed: it is what the robot localizes on. Things that
appear later (a box, a parked cart) are kept here instead, on the
planner's grid, so every plan routes around them, not only the one made
after the robot was blocked.

Each localized scan adds evidence:

- *Seen:* a scan point that isn't on a mapped wall, at a height the robot
  could hit, marks its cell. A cell becomes an obstacle once it has been
  seen in :attr:`ObstacleLayerConfig.confirm_scans` scans spanning at least
  :attr:`ObstacleLayerConfig.confirm_time`. Someone walking past doesn't stay
  in one cell that long, so people mostly don't count.
- *Seen through:* a cell the lidar looks past (its rays reach something
  farther away in that direction) is clear. An obstacle seen through in
  :attr:`ObstacleLayerConfig.clear_passes` scans is removed. Given the
  lidar's position, only a ray that crossed the cell no higher than the top
  of what was seen there counts: a ray passing over a low obstacle, or no
  ray at all where the lidar can't look (low beside or behind the base),
  leaves it in place. So something seen on the way up stays remembered
  once it is too close or too low for the lidar to see.
- *Forgotten:* an obstacle nobody has looked at for
  :attr:`ObstacleLayerConfig.forget_after` is dropped.

The layer lives as long as the :class:`~almond_axol.nav.session.NavSession`
that owns it. It never changes the saved map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_BINS = 360


@dataclass
class ObstacleLayerConfig:
    """Tuning for :class:`ObstacleLayer`.

    Attributes:
        confirm_scans: Scans a cell must be seen in to count.
        confirm_time:  ...spanning at least this long (s).
        pending_timeout: A cell not yet counted starts over when unseen
                      this long (s).
        clear_passes:  Scans that see through an obstacle to remove it.
        forget_after:  Drop an obstacle nobody has seen for this long (s).
        min_range:     Without the base's heading, ignore points closer than
                      this to the base's centre (m).
        min_gap:       With the base's heading, ignore points closer than
                      this to the footprint (m): the robot itself, which the
                      odometry's self box already removes, plus noise.
        max_range:     Ignore points farther than this (m).
        keep_clear:    Without the base's heading, cells within this
                      distance of the base are cleared every scan (m). With
                      it, only cells under the footprint are: the robot is
                      standing there.
        top_margin:    A ray clears a cell only where it crosses it at most
                      this far above the top of what was seen there (m).
    """

    confirm_scans: int = 5
    confirm_time: float = 1.0
    pending_timeout: float = 2.0
    clear_passes: int = 3
    forget_after: float = 600.0
    min_range: float = 0.5
    min_gap: float = 0.05
    max_range: float = 8.0
    keep_clear: float = 0.35
    top_margin: float = 0.03


class ObstacleLayer:
    """Obstacles on a grid (see the module docs).

    Args:
        shape: Grid rows and columns.
        origin: Map-frame ``(x, y)`` of the grid's lower-left corner.
        resolution: Cell size (m).
    """

    def __init__(
        self,
        shape: tuple[int, int],
        origin: tuple[float, float],
        resolution: float,
        config: ObstacleLayerConfig | None = None,
    ) -> None:
        self.config = config or ObstacleLayerConfig()
        self.shape = shape
        self.origin = origin
        self.res = resolution
        self.seen = np.zeros(shape, np.int16)
        self.first = np.zeros(shape, np.float64)
        self.last = np.full(shape, -math.inf)
        self.passes = np.zeros(shape, np.int16)
        self.confirmed = np.zeros(shape, bool)
        # Highest point seen in each cell (map-frame z).
        self.top = np.full(shape, -math.inf)
        # Ticks whenever the confirmed set changes.
        self.version = 0

    # -- coordinates ------------------------------------------------------

    def _cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.floor((xy[:, 0] - self.origin[0]) / self.res).astype(np.int64)
        r = np.floor((xy[:, 1] - self.origin[1]) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return r, c, ok

    def _centres(self, r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                self.origin[0] + (c + 0.5) * self.res,
                self.origin[1] + (r + 0.5) * self.res,
            ],
            axis=1,
        )

    def cells(self) -> np.ndarray:
        """Centres of the obstacles, ``(n, 2)`` map-frame metres."""
        r, c = np.nonzero(self.confirmed)
        return self._centres(r, c)

    def __len__(self) -> int:
        return int(self.confirmed.sum())

    # -- evidence ---------------------------------------------------------

    def update(
        self,
        base_xy: tuple[float, float],
        points_map: np.ndarray,
        unknown: np.ndarray,
        band: tuple[float, float],
        now: float,
        *,
        yaw: float | None = None,
        footprint: tuple[float, float] | None = None,
        sensor: tuple[float, float, float] | None = None,
    ) -> bool:
        """Add one localized scan. Returns True when the obstacles changed.

        Args:
            base_xy: Where the base is (map frame).
            points_map: The scan in the map frame, ``(n, 3)``.
            unknown: Which points are not on a mapped wall.
            band: Heights (m) the robot could hit.
            yaw: The base's heading (rad). With ``footprint``, points count
                down to :attr:`ObstacleLayerConfig.min_gap` from the base,
                and only cells under it are cleared.
            footprint: The base's half length and half width (m).
            sensor: The lidar's map-frame ``(x, y, z)``. With it, a cell is
                seen through only by a ray that crossed it below the top of
                what was seen there (see the module docs).
        """
        cfg = self.config
        before = self.version
        pts = np.asarray(points_map, np.float64)
        unknown = np.asarray(unknown, bool)
        if len(pts):
            finite = np.isfinite(pts).all(axis=1)
            pts, unknown = pts[finite], unknown[finite]
        if not len(pts):
            return self._forget(now) != before
        shaped = yaw is not None and footprint is not None
        z = pts[:, 2]
        in_band = (z >= band[0]) & (z <= band[1])
        dx = pts[:, 0] - base_xy[0]
        dy = pts[:, 1] - base_xy[1]
        rng = np.hypot(dx, dy)
        az = np.arctan2(dy, dx)

        # Seen: cells holding new points at a height the robot could hit.
        hit = in_band & unknown & (rng <= cfg.max_range)
        if shaped:
            hit &= _footprint_gap(dx, dy, yaw, footprint) >= cfg.min_gap
        else:
            hit &= rng >= cfg.min_range
        r, c, ok = self._cells(pts[hit, :2])
        flat = np.unique(r[ok] * self.shape[1] + c[ok])
        hr, hc = np.divmod(flat, self.shape[1])
        if len(flat):
            stale = (now - self.last[hr, hc] > cfg.pending_timeout) & ~self.confirmed[
                hr, hc
            ]
            self.seen[hr[stale], hc[stale]] = 0
            fresh = self.seen[hr, hc] == 0
            self.first[hr[fresh], hc[fresh]] = now
            self.top[hr[fresh], hc[fresh]] = -math.inf
            np.maximum.at(self.top, (r[ok], c[ok]), z[hit][ok])
            self.seen[hr, hc] = np.minimum(self.seen[hr, hc] + 1, 10_000)
            self.last[hr, hc] = now
            self.passes[hr, hc] = 0
            count = (
                ~self.confirmed[hr, hc]
                & (self.seen[hr, hc] >= cfg.confirm_scans)
                & (now - self.first[hr, hc] >= cfg.confirm_time)
            )
            if count.any():
                self.confirmed[hr[count], hc[count]] = True
                self.version += 1

        # Seen through.
        tr, tc = np.nonzero(self.confirmed | (self.seen > 0))
        if len(tr):
            hit_now = np.zeros(self.shape, bool)
            hit_now[hr, hc] = True
            if sensor is not None:
                through = self._crossed(tr, tc, pts, sensor)
            else:
                # Per direction, how far the lidar saw clear.
                reach = _reach(rng, az, in_band, z < band[0], self.res)
                centres = self._centres(tr, tc)
                cx = centres[:, 0] - base_xy[0]
                cy = centres[:, 1] - base_xy[1]
                bins = _bin(np.arctan2(cy, cx))
                through = np.hypot(cx, cy) < reach[bins] - 0.5 * self.res
            through &= ~hit_now[tr, tc]
            if through.any():
                pr, pc = tr[through], tc[through]
                pending = ~self.confirmed[pr, pc]
                self.seen[pr[pending], pc[pending]] = 0
                kr, kc = pr[~pending], pc[~pending]
                self.passes[kr, kc] += 1
                gone = self.passes[kr, kc] >= cfg.clear_passes
                if gone.any():
                    self._drop(kr[gone], kc[gone])

        if shaped:
            self._clear_footprint(base_xy, yaw, footprint)
        else:
            self._keep_clear(base_xy)
        self._forget(now)
        return self.version != before

    def _crossed(
        self,
        tr: np.ndarray,
        tc: np.ndarray,
        pts: np.ndarray,
        sensor: tuple[float, float, float],
    ) -> np.ndarray:
        """Which of the cells ``(tr, tc)`` a ray of this scan crossed below
        the top of what was seen there, on its way to a point beyond."""
        sx, sy, sz = sensor
        px = pts[:, 0] - sx
        py = pts[:, 1] - sy
        prng = np.hypot(px, py)
        keep = prng > 1e-3
        pbin = _bin(np.arctan2(py[keep], px[keep]))
        order = np.argsort(pbin, kind="stable")
        pbin = pbin[order]
        prng = prng[keep][order]
        pz = pts[keep, 2][order]
        edges = np.arange(_BINS)
        starts = np.searchsorted(pbin, edges)
        counts_bin = np.searchsorted(pbin, edges, side="right") - starts
        centres = self._centres(tr, tc)
        cx = centres[:, 0] - sx
        cy = centres[:, 1] - sy
        cr = np.hypot(cx, cy)
        cbin = _bin(np.arctan2(cy, cx))
        counts = counts_bin[cbin]
        out = np.zeros(len(tr), bool)
        total = int(counts.sum())
        if total == 0:
            return out
        cell = np.repeat(np.arange(len(tr)), counts)
        j = np.repeat(starts[cbin] - (np.cumsum(counts) - counts), counts) + np.arange(
            total
        )
        rc = cr[cell]
        beyond = prng[j] > rc + 0.5 * self.res
        height = sz + (pz[j] - sz) * rc / np.maximum(prng[j], 1e-6)
        crossed = beyond & (height <= self.top[tr, tc][cell] + self.config.top_margin)
        out[np.unique(cell[crossed])] = True
        return out

    def hold(self, xy: np.ndarray, now: float, z: np.ndarray | None = None) -> bool:
        """Confirm the cells under ``xy`` (map frame) now, without waiting
        for more scans. Returns True when the obstacles changed.

        For points that stopped the robot: it plans around them at once.
        They clear like any other obstacle once the lidar sees through them.
        ``z`` gives the points' heights (the top of what is in each cell);
        without it any ray through the cell clears it.
        """
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if not len(xy):
            return False
        r, c, ok = self._cells(xy)
        flat = np.unique(r[ok] * self.shape[1] + c[ok])
        hr, hc = np.divmod(flat, self.shape[1])
        if not len(flat):
            return False
        if z is None:
            self.top[hr, hc] = math.inf
        else:
            np.maximum.at(self.top, (r[ok], c[ok]), np.asarray(z, np.float64)[ok])
        cfg = self.config
        self.seen[hr, hc] = np.maximum(self.seen[hr, hc], cfg.confirm_scans)
        self.first[hr, hc] = now - cfg.confirm_time
        self.last[hr, hc] = now
        self.passes[hr, hc] = 0
        new = ~self.confirmed[hr, hc]
        if not new.any():
            return False
        self.confirmed[hr, hc] = True
        self.version += 1
        return True

    def _drop(self, r: np.ndarray, c: np.ndarray) -> None:
        if not len(r):
            return
        self.confirmed[r, c] = False
        self.seen[r, c] = 0
        self.top[r, c] = -math.inf
        self.passes[r, c] = 0
        self.version += 1

    def _keep_clear(self, base_xy: tuple[float, float]) -> None:
        reach = int(math.ceil(self.config.keep_clear / self.res))
        r0, c0, ok = self._cells(np.array([base_xy], np.float64))
        if not ok[0]:
            return
        r0, c0 = int(r0[0]), int(c0[0])
        rs = slice(max(0, r0 - reach), min(self.shape[0], r0 + reach + 1))
        cs = slice(max(0, c0 - reach), min(self.shape[1], c0 + reach + 1))
        yy, xx = np.mgrid[rs, cs]
        centres = self._centres(yy.ravel(), xx.ravel())
        near = (
            np.hypot(centres[:, 0] - base_xy[0], centres[:, 1] - base_xy[1])
            <= self.config.keep_clear
        ).reshape(yy.shape)
        self.seen[rs, cs][near] = 0
        hit = near & self.confirmed[rs, cs]
        if hit.any():
            self._drop(yy[hit], xx[hit])

    def _clear_footprint(
        self, base_xy: tuple[float, float], yaw: float, footprint: tuple[float, float]
    ) -> None:
        """Clear the cells whose centre is under the base."""
        reach = int(math.ceil(math.hypot(*footprint) / self.res)) + 1
        r0, c0, ok = self._cells(np.array([base_xy], np.float64))
        if not ok[0]:
            return
        r0, c0 = int(r0[0]), int(c0[0])
        rs = slice(max(0, r0 - reach), min(self.shape[0], r0 + reach + 1))
        cs = slice(max(0, c0 - reach), min(self.shape[1], c0 + reach + 1))
        yy, xx = np.mgrid[rs, cs]
        centres = self._centres(yy.ravel(), xx.ravel())
        under = (
            _footprint_gap(
                centres[:, 0] - base_xy[0], centres[:, 1] - base_xy[1], yaw, footprint
            )
            <= 0.0
        ).reshape(yy.shape)
        self.seen[rs, cs][under] = 0
        hit = under & self.confirmed[rs, cs]
        if hit.any():
            self._drop(yy[hit], xx[hit])

    def _forget(self, now: float) -> int:
        old = self.confirmed & (now - self.last > self.config.forget_after)
        if old.any():
            self._drop(*np.nonzero(old))
        return self.version

    def clear(self) -> None:
        if self.confirmed.any():
            self.version += 1
        self.seen[:] = 0
        self.passes[:] = 0
        self.confirmed[:] = False
        self.last[:] = -math.inf
        self.top[:] = -math.inf


def _footprint_gap(
    dx: np.ndarray, dy: np.ndarray, yaw: float, footprint: tuple[float, float]
) -> np.ndarray:
    """Distance from the base's footprint rectangle (0 inside it) of points
    ``(dx, dy)`` from its centre, in the map frame."""
    c, s = math.cos(yaw), math.sin(yaw)
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    return np.hypot(
        np.maximum(np.abs(bx) - footprint[0], 0.0),
        np.maximum(np.abs(by) - footprint[1], 0.0),
    )


def _bin(az: np.ndarray) -> np.ndarray:
    return ((az + math.pi) / (2 * math.pi) * _BINS).astype(np.int64) % _BINS


def _reach(
    rng: np.ndarray, az: np.ndarray, obstacle: np.ndarray, floor: np.ndarray, res: float
) -> np.ndarray:
    """Per direction: how far the scan saw clear floor.

    Up to just short of the nearest obstacle point, or, where there is
    none, to the farthest floor point.
    """
    b = _bin(az)
    near = np.full(_BINS, np.inf)
    np.minimum.at(near, b[obstacle], rng[obstacle])
    clear = np.zeros(_BINS)
    np.maximum.at(clear, b[floor], rng[floor])
    return np.where(np.isfinite(near), near - res, clear)
