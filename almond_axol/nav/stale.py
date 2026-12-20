"""Mapped obstacles the live lidar shows are gone, for planning only.

The planner treats the saved map's occupied cells as walls. When something
the map recorded has since been moved (a chair, a box, a cart), the map
still blocks that floor until :mod:`.upkeep` confirms the change over
several drives. Until then a robot parked beside it may find no way out.

:class:`StaleCells` keeps, on the planner's grid, the mapped cells the live
scans show are empty now. :meth:`.planner.Planner.set_cleared` then plans
through them. A mapped cell is cleared when:

- *Seen through:* in :attr:`StaleConfig.passes` scans, a ray crossed it
  near the top of what the map has there (:attr:`StaleConfig.near_top`), on
  its way to a point beyond. A ray under a desk top passes below it, so it
  doesn't clear the desk. Only fixes the localizer trusts count.
- *Not hit:* no scan point at a height the robot could hit lies in the cell
  or next to it (:attr:`StaleConfig.hit_margin`), so a small pose error
  can't see through a wall's face.
- *Stood on:* cells under the base's footprint are clear: the robot is
  standing there.

A point that lands in a cleared cell blocks it again, with the cleared
cells joined to it. A cell no scan has seen through for
:attr:`StaleConfig.forget_after` is blocked again too. Nothing here changes
the saved map: that stays :mod:`.upkeep`'s job. The drive's obstacle checks
use the live points as before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .obstacles import _footprint_gap

_BINS = 1440


@dataclass
class StaleConfig:
    """Tuning for :class:`StaleCells`.

    Attributes:
        passes:       Scans that must see through a mapped cell, with no
                      point in it, before the planner drives through it.
        max_range:    Cells farther than this from the lidar stay as mapped
                      (m). Rays to farther points count.
        top_margin:   A ray sees through a cell only where it crosses it at
                      most this far above the top of what the map has there
                      (m)...
        near_top:     ...and at most this far below that top (m). Rays under
                      a desk top don't show the desk is gone: rays where its
                      top was do.
        hit_margin:   A point this close to a cell keeps it blocked (m).
        min_gap:      Points closer than this to the footprint are the robot
                      itself and don't count (m).
        forget_after: A cleared cell no scan has seen through for this long
                      is blocked again (s).
        every:        Seconds between scans used.
    """

    passes: int = 3
    max_range: float = 6.0
    top_margin: float = 0.05
    near_top: float = 0.2
    hit_margin: float = 0.05
    min_gap: float = 0.05
    forget_after: float = 120.0
    every: float = 0.2


class StaleCells:
    """Mapped cells the live scans show are empty (see the module docs).

    Args:
        occupied: The saved map's occupied cells on the planner's grid.
        top: Height (m above the floor) of what the map has in each cell.
        origin: Map-frame ``(x, y)`` of the grid's lower-left corner.
        resolution: Cell size (m).
        band_low: Lowest height the map marks obstacles at (m).
    """

    def __init__(
        self,
        occupied: np.ndarray,
        top: np.ndarray,
        origin: tuple[float, float],
        resolution: float,
        band_low: float,
        config: StaleConfig | None = None,
    ) -> None:
        self.config = config or StaleConfig()
        self.occupied = np.asarray(occupied, bool)
        self.top = np.asarray(top, np.float64)
        self.origin = origin
        self.res = float(resolution)
        self.band_low = float(band_low)
        self.shape = self.occupied.shape
        self.passes = np.zeros(self.shape, np.int16)
        self.last_pass = np.full(self.shape, -math.inf)
        self.cleared = np.zeros(self.shape, bool)
        rows, cols = np.nonzero(self.occupied)
        self._rows, self._cols = rows, cols
        self._centres = self._centre(rows, cols)
        # Ticks whenever the cleared set changes.
        self.version = 0

    @classmethod
    def for_planner(cls, planner, nav_map, config: StaleConfig | None = None):  # noqa: ANN001, ANN206
        """For a :class:`~.planner.Planner` on ``nav_map``: the map's tops
        come from its cloud, on the planner's grid."""
        band = (nav_map.config.band_low, nav_map.config.band_high)
        cloud = np.asarray(nav_map.cloud, np.float64).reshape(-1, 3)
        z = cloud[:, 2]
        pts = cloud[(z >= band[0]) & (z <= band[1])]
        top = np.full(planner.shape, -math.inf)
        if len(pts):
            r, c = planner.cell(pts[:, 0], pts[:, 1])
            ok = (r >= 0) & (r < planner.shape[0]) & (c >= 0) & (c < planner.shape[1])
            np.maximum.at(top, (r[ok], c[ok]), pts[ok, 2])
        # The cloud is sparser than the grid: a cell takes its neighbours'
        # top, and a mapped cell without any the lowest height mapped.
        top = ndimage.maximum_filter(top, size=3, mode="constant", cval=-math.inf)
        top = np.where(planner.occupied, np.maximum(top, band[0]), -math.inf)
        return cls(planner.occupied, top, planner.origin, planner.res, band[0], config)

    def _centre(self, r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                self.origin[0] + (c + 0.5) * self.res,
                self.origin[1] + (r + 0.5) * self.res,
            ],
            axis=1,
        )

    def _cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.floor((xy[:, 0] - self.origin[0]) / self.res).astype(np.int64)
        r = np.floor((xy[:, 1] - self.origin[1]) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return r, c, ok

    def update(
        self,
        points: np.ndarray,
        band: tuple[float, float],
        sensor: tuple[float, float, float],
        now: float,
        *,
        base: tuple[float, float, float],
        footprint: tuple[float, float],
    ) -> bool:
        """Add one localized scan. Returns True when the cleared cells changed.

        Args:
            points: The scan in the map frame, each with its height above
                the floor as z, ``(n, 3)``.
            band: Heights (m) the robot could hit.
            sensor: The lidar's map-frame ``(x, y)`` and height.
            now: Seconds.
            base: The base's map-frame ``(x, y, yaw)``.
            footprint: The base's half length and half width (m).
        """
        cfg = self.config
        before = self.cleared.copy()
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        bx, by, yaw = base
        gap = _footprint_gap(pts[:, 0] - bx, pts[:, 1] - by, yaw, footprint)
        sx, sy, _ = sensor
        pts = pts[gap >= cfg.min_gap]

        # Hit: cells with a point the robot could hit, and their neighbours.
        z = pts[:, 2]
        hits = pts[(z >= band[0]) & (z <= band[1])]
        hit = np.zeros(self.shape, bool)
        r, c, ok = self._cells(hits[:, :2])
        hit[r[ok], c[ok]] = True
        grow = int(math.ceil(cfg.hit_margin / self.res))
        if grow > 0 and hit.any():
            hit = ndimage.binary_dilation(hit, iterations=grow)
        if hit.any():
            self.passes[hit] = 0
            if (hit & self.cleared).any():
                # Something is back: block the whole patch it was cleared
                # with, its far side too, which the lidar can't see.
                labels, _ = ndimage.label(self.cleared, structure=np.ones((3, 3)))
                back = np.unique(labels[hit & self.cleared])
                gone = np.isin(labels, back[back > 0])
                self.cleared &= ~gone
                self.passes[gone] = 0

        # Seen through: mapped cells in range a ray crossed below their top.
        centres = self._centres
        if len(centres) and len(pts):
            near = (
                np.hypot(centres[:, 0] - sx, centres[:, 1] - sy) <= cfg.max_range
            ) & ~hit[self._rows, self._cols]
            tr, tc = self._rows[near], self._cols[near]
            if len(tr):
                top = self.top[tr, tc]
                through = _crossed(
                    centres[near],
                    np.maximum(top - cfg.near_top, self.band_low),
                    top + cfg.top_margin,
                    pts,
                    sensor,
                    self.res,
                )
                pr, pc = tr[through], tc[through]
                self.passes[pr, pc] = np.minimum(self.passes[pr, pc] + 1, 10_000)
                self.last_pass[pr, pc] = now
                self.cleared[pr, pc] |= self.passes[pr, pc] >= cfg.passes

        # Stood on: the robot is there.
        self._clear_footprint(base, footprint, now)

        old = (self.passes > 0) & (now - self.last_pass > cfg.forget_after)
        if old.any():
            self.cleared &= ~old
            self.passes[old] = 0
        self.cleared &= ~(now - self.last_pass > cfg.forget_after)
        if not np.array_equal(before, self.cleared):
            self.version += 1
            return True
        return False

    def _clear_footprint(
        self,
        base: tuple[float, float, float],
        footprint: tuple[float, float],
        now: float,
    ) -> None:
        bx, by, yaw = base
        reach = int(math.ceil(math.hypot(*footprint) / self.res)) + 1
        r, c, ok = self._cells(np.array([[bx, by]], np.float64))
        if not ok[0]:
            return
        r0, c0 = int(r[0]), int(c[0])
        rs = slice(max(0, r0 - reach), min(self.shape[0], r0 + reach + 1))
        cs = slice(max(0, c0 - reach), min(self.shape[1], c0 + reach + 1))
        yy, xx = np.mgrid[rs, cs]
        centres = self._centre(yy.ravel(), xx.ravel())
        under = (
            _footprint_gap(centres[:, 0] - bx, centres[:, 1] - by, yaw, footprint)
            <= 0.0
        ).reshape(yy.shape) & self.occupied[rs, cs]
        if under.any():
            self.cleared[yy[under], xx[under]] = True
            self.last_pass[yy[under], xx[under]] = now

    def clear(self) -> None:
        """Block every mapped cell again."""
        if self.cleared.any():
            self.version += 1
        self.cleared[:] = False
        self.passes[:] = 0
        self.last_pass[:] = -math.inf


def _crossed(
    centres: np.ndarray,
    lows: np.ndarray,
    tops: np.ndarray,
    pts: np.ndarray,
    sensor: tuple[float, float, float],
    res: float,
) -> np.ndarray:
    """Which cells (``centres``) a ray of this scan crossed between the
    cell's ``lows`` and ``tops`` on its way to a point at least a cell beyond."""
    sx, sy, sz = sensor
    px, py = pts[:, 0] - sx, pts[:, 1] - sy
    prng = np.hypot(px, py)
    keep = prng > 1e-3
    pbin = _bin(np.arctan2(py[keep], px[keep]))
    order = np.argsort(pbin, kind="stable")
    pbin, prng, pz = pbin[order], prng[keep][order], pts[keep, 2][order]
    edges = np.arange(_BINS)
    starts = np.searchsorted(pbin, edges)
    counts_bin = np.searchsorted(pbin, edges, side="right") - starts
    cx, cy = centres[:, 0] - sx, centres[:, 1] - sy
    cr = np.hypot(cx, cy)
    cbin = _bin(np.arctan2(cy, cx))
    counts = counts_bin[cbin]
    out = np.zeros(len(centres), bool)
    total = int(counts.sum())
    if total == 0:
        return out
    cell = np.repeat(np.arange(len(centres)), counts)
    j = np.repeat(starts[cbin] - (np.cumsum(counts) - counts), counts) + np.arange(
        total
    )
    rc = cr[cell]
    beyond = prng[j] > rc + res
    height = sz + (pz[j] - sz) * rc / np.maximum(prng[j], 1e-6)
    crossed = beyond & (height >= lows[cell]) & (height <= tops[cell])
    out[np.unique(cell[crossed])] = True
    return out


def _bin(az: np.ndarray) -> np.ndarray:
    return ((az + math.pi) / (2 * math.pi) * _BINS).astype(np.int64) % _BINS
