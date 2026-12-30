"""Keep a saved map up to date while the robot localizes on it.

The saved map is the fixed reference the :class:`~.localization.Localizer`
matches every scan against, so it doesn't drift. It does go stale: furniture
moves, the match weakens, and the planner keeps old obstacles and misses new
ones. :class:`MapUpkeep` fixes that slowly and safely.

Adding scans to the map in the localizer's loop would be unsafe in two ways:
each scan sits at a pose estimated from the same map, so any error is baked
in and then reinforces itself (real drift), and anything that pauses for a
moment (a person, a cart) would become a wall. Instead:

1. **Record only when the pose is trustworthy** (:meth:`MapUpkeep.offer`).
   The fix must be ``ok`` for :attr:`UpkeepConfig.settle_frames` frames in a
   row, match the map well (:attr:`~UpkeepConfig.min_match`), its own scan
   match must agree with the smoothed pose (:attr:`~UpkeepConfig.max_residual`,
   :attr:`~UpkeepConfig.max_residual_yaw`), and the base must not be turning
   or driving fast. At most one scan per :attr:`~UpkeepConfig.every` s is
   used.

2. **Collect evidence per cell, apart from the map** (:class:`ChangeLayer`),
   on a grid of :attr:`~UpkeepConfig.cell` cells in the map frame:

   - *Something new:* scan points at a height the robot could hit, farther
     than :attr:`~UpkeepConfig.known_distance` from anything on the map.
   - *Something gone:* a ray that crossed a cell the map has as occupied, below
     the top of what the map has there, on its way to a point beyond.

   Points within :attr:`~UpkeepConfig.self_radius` of the base never count:
   that is the robot and its arms. Evidence is judged per *visit*: a visit
   to a cell ends when the cell has been out of view for
   :attr:`~UpkeepConfig.visit_gap` s. A visit votes "there" when the cell was
   hit in at least :attr:`~UpkeepConfig.min_scans` scans (and seldom seen
   through), and "gone" when it was seen through that often and never hit. A
   cell changes only after :attr:`~UpkeepConfig.min_visits` agreeing visits
   whose first and last are at least :attr:`~UpkeepConfig.min_span` s apart,
   with the robot driving at least :attr:`~UpkeepConfig.min_travel` m between
   them. A visit that disagrees starts the count over. So a person or cart
   that stays for a while on one visit never counts, and a robot parked in one
   place never makes more than one visit. The evidence is saved beside the
   map (``changes.npz``), so it builds up over several sessions.

3. **Apply through the map update** (:meth:`MapUpkeep.build`): never in the
   localizer's loop. The recorded scans near the confirmed cells, with every
   unconfirmed new point taken out, go to a
   :class:`~.mapping.MapBuilder` with ``base=`` the saved map and
   ``limit=`` the confirmed cells. That ties the scans to the saved keyframes
   by loop closure and keeps the map frame, so waypoints stay valid. The new
   map must match the recorded scans at least as well as the old one, or it
   isn't used. :class:`~.session.NavSession` runs this when the robot is
   parked and not driving to a goal, and at the end of a session, then hands
   the new map to the localizer, which carries on from the same pose.

4. **Keep the previous versions** (:func:`backup_map`, :func:`restore_map`):
   before each change the map's files go to ``versions/<id>/`` in its folder.
   :attr:`~UpkeepConfig.versions` are kept. ``changes.json`` lists each
   change: when, and how many cells were added and removed.

The control panel's **Keep maps up to date** setting (``nav.map_upkeep``,
:func:`upkeep_enabled`) turns it on.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

from ..utils.state_files import (
    secure_atomic_copy_file,
    secure_atomic_write_bytes,
    secure_atomic_write_json,
    secure_list_names,
    secure_read_text,
    secure_rmdir,
    secure_unlink,
)
from .geometry import inverse, pose2d, transform_points
from .localization import MATCH_RATIO, OK, Fix
from .mapping import (
    BY_ROBOT,
    OCCUPIED,
    Map,
    MapBuilder,
    MapChanges,
    map_path,
    voxel_downsample,
)

_logger = logging.getLogger(__name__)

#: The settings key that turns map upkeep on (see :mod:`almond_axol.serve.settings`).
SETTING_KEY = "nav.map_upkeep"
#: Whether map upkeep runs when the setting was never set.
DEFAULT_ENABLED = False

_BINS = 720
_MAP_FILES = ("map.npz", "map.json", "map.png")
_HISTORY_MAX = 100
_EVIDENCE_VERSION = 1


class MapChanged(RuntimeError):
    """The map on disk isn't the version that was loaded any more."""


@dataclass
class UpkeepConfig:
    """Tuning for :class:`MapUpkeep` (see the module docs).

    Attributes:
        cell:          Evidence cell size (m), a whole number of map cells.
        min_match:     Share of the scan that must match the map
                       (:attr:`.localization.Fix.match_ratio`).
        max_residual:  Farthest this scan's own match may lie from the
                       smoothed pose (m).
        max_residual_yaw: ...and its heading (deg).
        max_turn_rate: Fastest the base may turn (deg/s).
        max_speed:     Fastest the base may drive (m/s).
        settle_frames: Trusted fixes in a row before scans are used.
        every:         Seconds between scans used.
        self_radius:   Points closer than this to the base are the robot or
                       its arms, and never count (m).
        max_range:     Points farther than this from the lidar don't count (m).
        known_distance: A point this close to an obstacle on the map is that
                       obstacle (m).
        top_margin:    A ray sees through a mapped obstacle only where it
                       crosses it at most this far above its top (m).
        visit_gap:     A visit to a cell ends after it is out of view this
                       long (s).
        min_scans:     Scans in one visit for it to vote.
        min_visits:    Agreeing visits before a cell changes.
        min_span:      Seconds from the first to the last of those visits.
        min_travel:    Metres the robot drives between two visits it counts.
        forget_after:  Evidence older than this is dropped (s).
        keyframe_distance: Recorded scans are this far apart (m)...
        keyframe_angle: ...or this far turned (deg).
        keyframe_period: ...or this long apart while parked (s).
        recorded_scans: Most scans kept for applying changes.
        scans_per_update: Most scans given to one update.
        scan_voxel:    Recorded scans are thinned to this (m).
        apply_when_still: Seconds parked and not driving to a goal before
                       confirmed changes are applied.
        max_change:    An update that changes more than this share of the
                       map's occupied cells is refused.
        match_slack:   The updated map may match the recorded scans at most
                       this much worse than the old one.
        versions:      Previous versions of the map kept.
    """

    cell: float = 0.10
    min_match: float = MATCH_RATIO
    max_residual: float = 0.05
    max_residual_yaw: float = 1.5
    max_turn_rate: float = 20.0
    max_speed: float = 0.8
    settle_frames: int = 20
    every: float = 0.5
    self_radius: float = 1.2
    max_range: float = 8.0
    known_distance: float = 0.15
    top_margin: float = 0.05
    visit_gap: float = 60.0
    min_scans: int = 3
    min_visits: int = 3
    min_span: float = 600.0
    min_travel: float = 2.0
    forget_after: float = 14 * 86400.0
    keyframe_distance: float = 0.25
    keyframe_angle: float = 10.0
    keyframe_period: float = 30.0
    recorded_scans: int = 400
    scans_per_update: int = 40
    scan_voxel: float = 0.05
    apply_when_still: float = 10.0
    max_change: float = 0.25
    match_slack: float = 0.02
    versions: int = 5


@dataclass
class _Scan:
    """A scan recorded for applying changes."""

    time: float
    pose: np.ndarray  # T_map_base
    points: np.ndarray  # base frame, float32


@dataclass
class UpkeepResult:
    """An update :meth:`MapUpkeep.build` made, ready to save with :meth:`MapUpkeep.commit`."""

    map: Map
    #: Map cells that became occupied, and that became free.
    added: int
    removed: int
    #: The changed cells, on the old map's grid.
    added_cells: np.ndarray = field(repr=False)
    removed_cells: np.ndarray = field(repr=False)
    #: How well the recorded scans match the old and the new map (0 to 1).
    match_before: float = 0.0
    match_after: float = 0.0


# -- the change layer ---------------------------------------------------------


class ChangeLayer:
    """Evidence that cells of a saved map changed (see the module docs).

    The grid has :attr:`UpkeepConfig.cell` cells with the map grid's origin.
    """

    def __init__(self, nav_map: Map, config: UpkeepConfig) -> None:
        self.config = config
        g = nav_map.grid
        self.factor = max(1, int(round(config.cell / g.resolution)))
        self.res = g.resolution * self.factor
        self.origin = (g.origin_x, g.origin_y)
        self.shape = (
            int(math.ceil(g.shape[0] / self.factor)),
            int(math.ceil(g.shape[1] / self.factor)),
        )
        shape = self.shape
        # The visit in progress, per cell.
        self.cur_first = np.full(shape, -math.inf)
        self.cur_last = np.full(shape, -math.inf)
        self.cur_new = np.zeros(shape, np.int32)  # scans with new points here
        self.cur_any = np.zeros(shape, np.int32)  # scans with any points here
        self.cur_pass = np.zeros(shape, np.int32)  # scans that saw through it
        self.cur_travel = np.zeros(shape)  # odometer when the visit began
        # Agreeing visits so far: how many, the first's start and the last's end.
        self.add_visits = np.zeros(shape, np.int16)
        self.add_first = np.full(shape, -math.inf)
        self.add_last = np.full(shape, -math.inf)
        self.add_travel = np.full(shape, -math.inf)
        self.rem_visits = np.zeros(shape, np.int16)
        self.rem_first = np.full(shape, -math.inf)
        self.rem_last = np.full(shape, -math.inf)
        self.rem_travel = np.full(shape, -math.inf)
        # Highest new point seen in each cell (m above the floor).
        self.seen_top = np.full(shape, -math.inf)
        self.set_map(nav_map)

    # -- the map it compares against ------------------------------------

    def set_map(self, nav_map: Map) -> None:
        """Compare against ``nav_map`` (the same grid, after an update)."""
        g = nav_map.grid
        self.map = nav_map
        occ = g.data == OCCUPIED
        # Distance (m) from each map cell to the nearest occupied one.
        self.distance = (
            distance_transform_edt(~occ) * g.resolution
            if occ.any()
            else np.full(g.shape, np.inf)
        ).astype(np.float32)
        f = self.factor
        padded = np.zeros((self.shape[0] * f, self.shape[1] * f), bool)
        padded[: occ.shape[0], : occ.shape[1]] = occ
        self.saved = padded.reshape(self.shape[0], f, self.shape[1], f).any(axis=(1, 3))
        # How high the map's obstacle reaches in each cell, from its cloud.
        band = (nav_map.config.band_low, nav_map.config.band_high)
        top = np.full(self.shape, -math.inf)
        cloud = np.asarray(nav_map.cloud, np.float64).reshape(-1, 3)
        z = cloud[:, 2]
        pts = cloud[(z >= band[0]) & (z <= band[1])]
        if len(pts):
            r, c, ok = self.cells(pts[:, :2])
            np.maximum.at(top, (r[ok], c[ok]), pts[ok, 2])
        self.saved_top = np.where(self.saved, np.maximum(top, band[0]), -math.inf)
        rows, cols = np.nonzero(self.saved)
        self._saved_cells = (rows, cols, self.centres(rows, cols))

    # -- coordinates ------------------------------------------------------

    def cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.floor((xy[:, 0] - self.origin[0]) / self.res).astype(np.int64)
        r = np.floor((xy[:, 1] - self.origin[1]) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return r, c, ok

    def centres(self, r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                self.origin[0] + (c + 0.5) * self.res,
                self.origin[1] + (r + 0.5) * self.res,
            ],
            axis=1,
        )

    def known(self, xy: np.ndarray) -> np.ndarray:
        """Which points lie on (near) something the map has."""
        g = self.map.grid
        r, c = g.to_cell(xy[:, 0], xy[:, 1])
        ok = g.inside(r, c)
        out = np.zeros(len(xy), bool)
        reach = self.config.known_distance + 0.5 * g.resolution
        out[ok] = self.distance[r[ok], c[ok]] <= reach
        return out

    def to_map_cells(self, cells: np.ndarray) -> np.ndarray:
        """A cell mask on the map's grid."""
        f = self.factor
        up = np.repeat(np.repeat(cells, f, axis=0), f, axis=1)
        h, w = self.map.grid.shape
        return up[:h, :w]

    def from_map_cells(self, cells: np.ndarray) -> np.ndarray:
        f = self.factor
        padded = np.zeros((self.shape[0] * f, self.shape[1] * f), bool)
        padded[: cells.shape[0], : cells.shape[1]] = cells
        return padded.reshape(self.shape[0], f, self.shape[1], f).any(axis=(1, 3))

    # -- evidence -----------------------------------------------------------

    def observe(
        self,
        base_xy: tuple[float, float],
        points: np.ndarray,
        sensor: tuple[float, float, float],
        now: float,
        travel: float,
    ) -> None:
        """Add one scan: ``points`` in the map frame, each with its height
        above the floor as z, and the lidar's map-frame position."""
        cfg = self.config
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        sx, sy, sz = sensor
        from_base = np.hypot(pts[:, 0] - base_xy[0], pts[:, 1] - base_xy[1])
        from_lidar = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
        pts = pts[(from_base >= cfg.self_radius) & (from_lidar <= cfg.max_range)]
        band = (self.map.config.band_low, self.map.config.band_high)
        z = pts[:, 2]
        in_band = (z >= band[0]) & (z <= band[1])
        band_pts = pts[in_band]
        r, c, ok = self.cells(band_pts[:, :2])
        any_flat = np.unique(r[ok] * self.shape[1] + c[ok])
        new = ok & ~self.known(band_pts[:, :2])
        new_flat = np.unique(r[new] * self.shape[1] + c[new])
        if new.any():
            np.maximum.at(self.seen_top, (r[new], c[new]), band_pts[new, 2])

        # Cells a ray of this scan saw through: mapped obstacles, and cells
        # that something new was seen in.
        sr, sc, scentre = self._saved_cells
        pending = (self.cur_new > 0) | (self.add_visits > 0)
        pr, pc = np.nonzero(pending)
        tr = np.concatenate([sr, pr])
        tc = np.concatenate([sc, pc])
        centres = np.concatenate([scentre, self.centres(pr, pc)])
        rng = np.hypot(centres[:, 0] - sx, centres[:, 1] - sy)
        near = (rng <= cfg.max_range) & (
            np.hypot(centres[:, 0] - base_xy[0], centres[:, 1] - base_xy[1])
            >= cfg.self_radius
        )
        tr, tc, centres = tr[near], tc[near], centres[near]
        if len(tr):
            flat = tr * self.shape[1] + tc
            flat, first = np.unique(flat, return_index=True)
            tr, tc, centres = tr[first], tc[first], centres[first]
            top = np.maximum(self.saved_top[tr, tc], self.seen_top[tr, tc])
            through = _crossed(centres, top + cfg.top_margin, pts, sensor, self.res)
            through &= ~np.isin(flat, any_flat)
            pass_flat = flat[through]
        else:
            pass_flat = np.zeros(0, np.int64)

        seen = np.unique(np.concatenate([any_flat, pass_flat]))
        if not len(seen):
            return
        sr_, sc_ = np.divmod(seen, self.shape[1])
        # A cell out of view for a while starts a new visit.
        ended = (self.cur_last[sr_, sc_] > -math.inf) & (
            now - self.cur_last[sr_, sc_] > cfg.visit_gap
        )
        if ended.any():
            self._close(sr_[ended], sc_[ended])
        fresh = self.cur_last[sr_, sc_] == -math.inf
        self.cur_first[sr_[fresh], sc_[fresh]] = now
        self.cur_travel[sr_[fresh], sc_[fresh]] = travel
        self.cur_last[sr_, sc_] = now
        for flat_cells, counter in (
            (any_flat, self.cur_any),
            (new_flat, self.cur_new),
            (pass_flat, self.cur_pass),
        ):
            if len(flat_cells):
                rr, cc = np.divmod(flat_cells, self.shape[1])
                counter[rr, cc] += 1

    def close_visits(self, now: float | None = None) -> None:
        """End the visits out of view for :attr:`UpkeepConfig.visit_gap`
        (every visit when ``now`` is None)."""
        open_ = self.cur_last > -math.inf
        if now is not None:
            open_ &= now - self.cur_last > self.config.visit_gap
        r, c = np.nonzero(open_)
        if len(r):
            self._close(r, c)

    def _close(self, r: np.ndarray, c: np.ndarray) -> None:
        """Count the visits in progress at cells ``(r, c)`` and start over."""
        cfg = self.config
        new, hit, through = self.cur_new[r, c], self.cur_any[r, c], self.cur_pass[r, c]
        first, last, travel = (
            self.cur_first[r, c],
            self.cur_last[r, c],
            self.cur_travel[r, c],
        )
        saved = self.saved[r, c]
        n = cfg.min_scans
        # Something new is there: hit often, seldom seen through.
        there = ~saved & (new >= n) & (through * 4 <= new)
        # It is gone: seen through often, never hit.
        empty = (through >= n) & (hit == 0)
        self._count(
            r, c, there, ~saved & empty, first, last, travel,
            self.add_visits, self.add_first, self.add_last, self.add_travel,
        )  # fmt: skip
        self._count(
            r, c, saved & empty, saved & (hit >= n), first, last, travel,
            self.rem_visits, self.rem_first, self.rem_last, self.rem_travel,
        )  # fmt: skip
        gone = ~saved & empty
        self.seen_top[r[gone], c[gone]] = -math.inf
        self.cur_first[r, c] = -math.inf
        self.cur_last[r, c] = -math.inf
        self.cur_new[r, c] = 0
        self.cur_any[r, c] = 0
        self.cur_pass[r, c] = 0

    def _count(
        self,
        r: np.ndarray,
        c: np.ndarray,
        agree: np.ndarray,
        disagree: np.ndarray,
        first: np.ndarray,
        last: np.ndarray,
        travel: np.ndarray,
        visits: np.ndarray,
        v_first: np.ndarray,
        v_last: np.ndarray,
        v_travel: np.ndarray,
    ) -> None:
        cfg = self.config
        # A visit counts only after the robot drove away and came back.
        moved = travel - v_travel[r, c] >= cfg.min_travel
        start = agree & (visits[r, c] == 0)
        more = agree & (visits[r, c] > 0) & moved
        v_first[r[start], c[start]] = first[start]
        counted = start | more
        visits[r[counted], c[counted]] += 1
        v_last[r[counted], c[counted]] = last[counted]
        v_travel[r[counted], c[counted]] = travel[counted]
        no = disagree & ~agree
        visits[r[no], c[no]] = 0
        v_first[r[no], c[no]] = -math.inf
        v_last[r[no], c[no]] = -math.inf
        v_travel[r[no], c[no]] = -math.inf

    def forget(self, now: float) -> None:
        """Drop evidence older than :attr:`UpkeepConfig.forget_after`."""
        cutoff = now - self.config.forget_after
        for visits, first, last, travel in (
            (self.add_visits, self.add_first, self.add_last, self.add_travel),
            (self.rem_visits, self.rem_first, self.rem_last, self.rem_travel),
        ):
            old = (visits > 0) & (last < cutoff)
            visits[old] = 0
            first[old] = last[old] = travel[old] = -math.inf

    def confirmed(self) -> tuple[np.ndarray, np.ndarray]:
        """Cells with enough evidence to add and to remove."""
        cfg = self.config
        # Cells never seen hold -inf - -inf = nan, which is never long enough.
        with np.errstate(invalid="ignore"):
            add = (self.add_visits >= cfg.min_visits) & (
                self.add_last - self.add_first >= cfg.min_span
            )
            rem = (self.rem_visits >= cfg.min_visits) & (
                self.rem_last - self.rem_first >= cfg.min_span
            )
        return add & ~self.saved, rem & self.saved

    def applied(self, added: np.ndarray, removed: np.ndarray) -> None:
        """Start over at cells an update changed (evidence-grid masks)."""
        done = added | removed
        for arr, empty in (
            (self.add_visits, 0),
            (self.rem_visits, 0),
            (self.add_first, -math.inf),
            (self.add_last, -math.inf),
            (self.add_travel, -math.inf),
            (self.rem_first, -math.inf),
            (self.rem_last, -math.inf),
            (self.rem_travel, -math.inf),
            (self.seen_top, -math.inf),
        ):
            arr[done] = empty

    # -- saving --------------------------------------------------------------

    _SAVED = (
        "add_visits",
        "add_first",
        "add_last",
        "add_travel",
        "rem_visits",
        "rem_first",
        "rem_last",
        "rem_travel",
        "seen_top",
    )

    def save(self, path: Path, travel: float) -> None:
        import io

        buf = io.BytesIO()
        meta = np.array(
            [
                _EVIDENCE_VERSION,
                self.map.created,
                self.res,
                self.origin[0],
                self.origin[1],
                travel,
            ]
        )
        np.savez_compressed(
            buf,
            meta=meta,
            shape=np.array(self.shape),
            **{k: getattr(self, k) for k in self._SAVED},
        )
        secure_atomic_write_bytes(path, buf.getvalue())

    def load(self, path: Path) -> float | None:
        """Take saved evidence for this version of the map. Returns the
        odometer it was saved at, or None when there was none to take."""
        try:
            if not path.exists():
                return None
            with np.load(path) as z:
                meta, shape = z["meta"], tuple(int(v) for v in z["shape"])
                if (
                    int(meta[0]) != _EVIDENCE_VERSION
                    or abs(float(meta[1]) - float(self.map.created)) > 1e-3
                    or abs(float(meta[2]) - self.res) > 1e-9
                    or shape != self.shape
                ):
                    return None
                for k in self._SAVED:
                    getattr(self, k)[...] = z[k]
            return float(meta[5])
        except (OSError, ValueError, KeyError):
            _logger.warning("could not read the map's change evidence", exc_info=True)
            return None


def _crossed(
    centres: np.ndarray,
    tops: np.ndarray,
    pts: np.ndarray,
    sensor: tuple[float, float, float],
    res: float,
) -> np.ndarray:
    """Which cells (``centres``, each with the height ``tops`` a ray must stay
    under there) a ray of this scan crossed on its way to a point beyond."""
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
    # The point lies a cell or more past the cell's centre...
    beyond = prng[j] > rc + res
    # ...and the ray to it passed low enough to hit what was there.
    height = sz + (pz[j] - sz) * rc / np.maximum(prng[j], 1e-6)
    crossed = beyond & (height <= tops[cell]) & (height >= 0.0)
    out[np.unique(cell[crossed])] = True
    return out


def _bin(az: np.ndarray) -> np.ndarray:
    return ((az + math.pi) / (2 * math.pi) * _BINS).astype(np.int64) % _BINS


# -- upkeep -------------------------------------------------------------------


class MapUpkeep:
    """Keep ``nav_map`` up to date from the fixes of a localizer on it.

    Thread-safe: :meth:`offer` runs on the localizer's thread, :meth:`build`
    and :meth:`commit` on another.

    Args:
        nav_map: The saved map the robot localizes on.
        t_base_lidar: The lidar mount.
        config: Thresholds.
        clock: Wall-clock seconds, for evidence that lasts across sessions
            (tests pass their own).
        store: Read and write the evidence, versions and history in the
            map's folder. Off for a map that isn't saved.
    """

    def __init__(
        self,
        nav_map: Map,
        t_base_lidar: np.ndarray,
        config: UpkeepConfig | None = None,
        *,
        clock=time.time,  # noqa: ANN001 - Callable[[], float]
        store: bool = True,
    ) -> None:
        self.config = config or UpkeepConfig()
        self.map = nav_map
        self.t_base_lidar = np.asarray(t_base_lidar, float)
        self.clock = clock
        self.store = bool(store and nav_map.name)
        self.layer = ChangeLayer(nav_map, self.config)
        self.scans: deque[_Scan] = deque(maxlen=self.config.recorded_scans)
        self._lock = threading.Lock()
        self._run = 0
        self._prev: tuple[float, np.ndarray] | None = None
        self._last_used = -math.inf
        self._last_scan: _Scan | None = None
        self.travel = 0.0
        # The confirmed changes and the travel at an update the scans didn't
        # confirm: a parked robot would rebuild the same update every minute
        # (several seconds of CPU each) and get the same answer.
        self._unconfirmed: tuple[bytes, float] | None = None
        self._last_xy: np.ndarray | None = None
        self._saved_at = -math.inf
        #: Fixes offered and why each was or wasn't used.
        self.counts: dict[str, int] = {}
        #: Whether the latest fix offered was used.
        self.recording = False
        self._last_change: dict | None = None
        self._pending: tuple[float, tuple[int, int]] | None = None
        if self.store:
            travel = self.layer.load(self._evidence_path())
            if travel is not None:
                self.travel = travel
            self._last_change = last_change(nav_map.name)

    # -- recording ---------------------------------------------------------

    def _count(self, why: str) -> bool:
        self.counts[why] = self.counts.get(why, 0) + 1
        self.recording = why == "used"
        return self.recording

    def offer(
        self,
        fix: Fix,
        heights: np.ndarray | None = None,
        lidar_height: float | None = None,
        now: float | None = None,
    ) -> bool:
        """Offer one fix. Returns True when its scan was used.

        ``heights`` are the scan points' heights above the floor and
        ``lidar_height`` the lidar's (see :meth:`.session.NavSession.follow`);
        the map frame's z is used without them.
        """
        cfg = self.config
        now = self.clock() if now is None else now
        pose = np.asarray(fix.pose, float)
        xy = pose[:2, 3].copy()
        if self._last_xy is None:
            self._last_xy = xy
        else:
            # Count travel in 10 cm steps, so a parked robot's jitter doesn't
            # add up; a jump (relocalized) isn't driving.
            step = float(np.linalg.norm(xy - self._last_xy))
            if step >= 0.1:
                if step < 2.0:
                    self.travel += step
                self._last_xy = xy
        prev, self._prev = self._prev, (float(fix.stamp), pose)
        if fix.state != OK:
            self._run = 0
            return self._count("not localized")
        if fix.match_ratio < cfg.min_match:
            self._run = 0
            return self._count("weak match")
        if (
            fix.residual is None
            or fix.residual > cfg.max_residual
            or fix.residual_yaw is None
            or fix.residual_yaw > math.radians(cfg.max_residual_yaw)
        ):
            self._run = 0
            return self._count("uncertain pose")
        if prev is not None and fix.stamp > prev[0]:
            dt = fix.stamp - prev[0]
            moved = pose2d(inverse(prev[1]) @ pose)
            if abs(moved.yaw) / dt > math.radians(cfg.max_turn_rate):
                self._run = 0
                return self._count("turning")
            if math.hypot(moved.x, moved.y) / dt > cfg.max_speed:
                self._run = 0
                return self._count("fast")
        self._run += 1
        if self._run < cfg.settle_frames:
            return self._count("settling")
        if now - self._last_used < cfg.every:
            return self._count("waiting")
        self._last_used = now
        points_base = np.asarray(fix.odometry.points, np.float64)
        points_map = transform_points(pose, points_base)
        sensor = (pose @ self.t_base_lidar)[:3, 3].copy()
        if heights is not None and len(heights) == len(points_map):
            points_map[:, 2] = heights
            if lidar_height is not None:
                sensor[2] = lidar_height
        with self._lock:
            self.layer.observe(
                (float(xy[0]), float(xy[1])),
                points_map,
                (float(sensor[0]), float(sensor[1]), float(sensor[2])),
                now,
                self.travel,
            )
            self.layer.close_visits(now)
            self._record(now, pose, points_base)
        if self.store and now - self._saved_at > 300.0:
            self.save_evidence(now)
        return self._count("used")

    def _record(self, now: float, pose: np.ndarray, points_base: np.ndarray) -> None:
        """Keep the scan for applying changes, spaced like map keyframes."""
        cfg = self.config
        last = self._last_scan
        if last is not None:
            moved = float(np.linalg.norm(pose[:2, 3] - last.pose[:2, 3]))
            turned = abs(pose2d(inverse(last.pose) @ pose).yaw)
            if (
                moved < cfg.keyframe_distance
                and turned < math.radians(cfg.keyframe_angle)
                and now - last.time < cfg.keyframe_period
            ):
                return
        pts = voxel_downsample(points_base, cfg.scan_voxel)
        scan = _Scan(now, pose.copy(), pts.astype(np.float32))
        self.scans.append(scan)
        self._last_scan = scan

    # -- what is pending -----------------------------------------------------

    def pending(self) -> tuple[int, int]:
        """Evidence cells confirmed to add and to remove, not yet applied."""
        with self._lock:
            add, rem = self.layer.confirmed()
        return int(add.sum()), int(rem.sum())

    def ready(self) -> bool:
        """Whether confirmed changes wait and scans that saw them are kept."""
        with self._lock:
            add, rem = self.layer.confirmed()
            if not (add.any() or rem.any()):
                return False
            if self._unconfirmed == self._attempt_key(add, rem):
                return False
            return bool(self._near(add | rem))

    def _attempt_key(self, add: np.ndarray, rem: np.ndarray) -> tuple[bytes, float]:
        """What an update attempt depends on: the confirmed cells, and how far
        the robot has driven (in the 10 cm steps :attr:`travel` counts)."""
        return np.packbits(add).tobytes() + np.packbits(rem).tobytes(), self.travel

    def _near(self, cells: np.ndarray) -> list[_Scan]:
        """Recorded scans that see some of ``cells``, newest first."""
        r, c = np.nonzero(cells)
        if not len(r) or not self.scans:
            return []
        tree = cKDTree(self.layer.centres(r, c))
        out = []
        for scan in reversed(self.scans):
            d, _ = tree.query(scan.pose[:2, 3])
            if d <= self.config.max_range:
                out.append(scan)
        return out

    def finish(self, now: float | None = None) -> None:
        """End every visit in progress (the session is ending) and save."""
        now = self.clock() if now is None else now
        with self._lock:
            self.layer.close_visits(None)
        if self.store:
            self.save_evidence(now)

    # -- applying ----------------------------------------------------------

    def build(self, now: float | None = None) -> UpkeepResult | None:
        """The map with the confirmed changes applied, or None.

        Slow (seconds): run it off the localizer's thread. Doesn't save; see
        :meth:`commit`.
        """
        cfg = self.config
        now = self.clock() if now is None else now
        with self._lock:
            self.layer.close_visits(now)
            self.layer.forget(now)
            add, rem = self.layer.confirmed()
            scans = self._near(add | rem)[: cfg.scans_per_update]
            base = self.map
            layer = self.layer
            add_cells = layer.to_map_cells(add)
            # Specks of a removed obstacle often sit in the next cell.
            rem_cells = layer.to_map_cells(binary_dilation(rem) & layer.saved)
        if not scans or not (add.any() or rem.any()):
            return None
        scans.sort(key=lambda s: s.time)
        band = (base.config.band_low, base.config.band_high)
        builder = MapBuilder(base=base, limit=MapChanges(add_cells, rem_cells))
        kept: list[tuple[np.ndarray, np.ndarray]] = []
        for scan in scans:
            pts = self._clean(scan, add_cells, rem_cells, band)
            if len(pts) >= 100:
                # Scans a few seconds apart, not a route anyone drove.
                builder.add(scan.pose, pts, source=BY_ROBOT)
                kept.append((scan.pose, pts))
        if not builder.keyframes:
            return None
        new_map = builder.build(base.name)
        old = base.grid.data
        added_cells = (new_map.grid.data == OCCUPIED) & (old != OCCUPIED)
        removed_cells = (old == OCCUPIED) & (new_map.grid.data != OCCUPIED)
        added, removed = int(added_cells.sum()), int(removed_cells.sum())
        if added + removed == 0:
            _logger.info("map upkeep: the scans didn't confirm the changes yet")
            with self._lock:
                self._unconfirmed = self._attempt_key(add, rem)
            return None
        occupied = max(int((old == OCCUPIED).sum()), 1)
        if (added + removed) / occupied > cfg.max_change:
            _logger.warning(
                "map upkeep: refused an update that changes %d of %d obstacle cells",
                added + removed,
                occupied,
            )
            return None
        before = _match(base, kept)
        after = _match(new_map, kept)
        if after < before - cfg.match_slack:
            _logger.warning(
                "map upkeep: refused an update that matches the scans worse "
                "(%.0f%% instead of %.0f%%)",
                after * 100,
                before * 100,
            )
            return None
        return UpkeepResult(
            new_map, added, removed, added_cells, removed_cells, before, after
        )

    def _clean(
        self,
        scan: _Scan,
        add_cells: np.ndarray,
        rem_cells: np.ndarray,
        band: tuple[float, float],
    ) -> np.ndarray:
        """A recorded scan without the robot, unconfirmed new things, and
        hits on what was removed."""
        pts = np.asarray(scan.points, np.float64)
        pts_map = transform_points(scan.pose, pts)
        x, y = scan.pose[0, 3], scan.pose[1, 3]
        keep = np.hypot(pts_map[:, 0] - x, pts_map[:, 1] - y) >= self.config.self_radius
        z = pts_map[:, 2]
        in_band = (z >= band[0]) & (z <= band[1])
        g = self.map.grid
        r, c = g.to_cell(pts_map[:, 0], pts_map[:, 1])
        inside = g.inside(r, c)
        allowed = np.zeros(len(pts), bool)
        allowed[inside] = add_cells[r[inside], c[inside]]
        removed = np.zeros(len(pts), bool)
        removed[inside] = rem_cells[r[inside], c[inside]]
        new = in_band & ~self.layer.known(pts_map[:, :2])
        keep &= ~(new & ~allowed) & ~(in_band & removed)
        return pts[keep]

    def commit(self, result: UpkeepResult, now: float | None = None) -> str | None:
        """Save ``result`` over the map, keeping the old version, and start
        comparing against it. Returns the backup's id (None without a store).

        Refuses (:class:`MapChanged`) when the map on disk changed since it was
        loaded (someone saved an update meanwhile).
        """
        now = self.clock() if now is None else now
        backup = None
        if self.store:
            name = self.map.name
            on_disk = _created(name)
            if on_disk is not None and abs(on_disk - self.map.created) > 1e-3:
                raise MapChanged(f"The map {name} changed on disk since it was loaded.")
            backup = backup_map(name, self.config.versions)
            result.map.save(map_path(name))
            _restore_owner(map_path(name))
            add_history(
                name,
                {
                    "time": now,
                    "kind": "update",
                    "added": result.added,
                    "removed": result.removed,
                    "backup": backup,
                },
            )
        with self._lock:
            layer = self.layer
            layer.applied(
                layer.from_map_cells(result.added_cells),
                layer.from_map_cells(result.removed_cells),
            )
            layer.set_map(result.map)
            self.map = result.map
        if self.store:
            self.save_evidence(now)
            self._last_change = last_change(self.map.name)
        self._pending = None
        _logger.info(
            "map upkeep: updated the map %s: %d cells added, %d removed "
            "(scan match %.0f%% before, %.0f%% after)",
            self.map.name,
            result.added,
            result.removed,
            result.match_before * 100,
            result.match_after * 100,
        )
        return backup

    def use_map(self, nav_map: Map) -> None:
        """Start over on another version of the map (after a restore)."""
        with self._lock:
            self.map = nav_map
            self.layer = ChangeLayer(nav_map, self.config)
            self.scans.clear()
            self._last_scan = None
        if self.store:
            self.save_evidence(self.clock())
            self._last_change = last_change(nav_map.name)
        self._pending = None

    # -- saving --------------------------------------------------------------

    def _evidence_path(self) -> Path:
        return map_path(self.map.name) / "changes.npz"

    def save_evidence(self, now: float | None = None) -> None:
        self._saved_at = self.clock() if now is None else now
        try:
            with self._lock:
                self.layer.save(self._evidence_path(), self.travel)
        except (OSError, ValueError):
            _logger.warning("could not save the map's change evidence", exc_info=True)

    def status(self) -> dict:
        """What the operator sees (see :meth:`.session.NavSession.map_upkeep_status`)."""
        stamp = time.monotonic()
        if self._pending is None or stamp - self._pending[0] > 2.0:
            self._pending = (stamp, self.pending())
        add, rem = self._pending[1]
        return {
            "recording": self.recording,
            "pending": {"added": add, "removed": rem},
            "last": self._last_change,
        }


def _match(nav_map: Map, scans: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Share of the scans' wall-height points within 0.15 m of the map."""
    cloud = np.asarray(nav_map.cloud, np.float64).reshape(-1, 3)
    band = cloud[(cloud[:, 2] > 0.3) & (cloud[:, 2] < 2.0)]
    if not len(band) or not scans:
        return 0.0
    tree = cKDTree(band)
    hits = total = 0
    for pose, pts in scans:
        p = transform_points(pose, pts)
        p = p[(p[:, 2] > 0.3) & (p[:, 2] < 2.0)]
        if not len(p):
            continue
        d, _ = tree.query(p, distance_upper_bound=0.15)
        hits += int(np.isfinite(d).sum())
        total += len(p)
    return hits / total if total else 0.0


def _created(name: str) -> float | None:
    try:
        meta = json.loads(secure_read_text(map_path(name) / "map.json"))
        return float(meta.get("created", 0.0))
    except (OSError, ValueError):
        return None


def _restore_owner(path: Path) -> None:
    """The root service hands the files back to whoever owns the maps folder."""
    try:
        from ..recording.ownership import restore_dataset_ownership

        restore_dataset_ownership(path)
    except Exception:  # noqa: BLE001 - ownership is best effort
        _logger.debug("could not restore the map's ownership", exc_info=True)


# -- the setting ----------------------------------------------------------------


def upkeep_enabled(store=None) -> bool:  # noqa: ANN001 - SettingsStore
    """Whether the **Keep maps up to date** setting is on."""
    try:
        if store is None:
            from ..settings import load_store

            store = load_store(strict=False)
        value = store.snapshot()["values"].get(SETTING_KEY)
    except Exception:  # noqa: BLE001 - a broken settings file keeps the default
        _logger.debug("could not read the map upkeep setting", exc_info=True)
        return DEFAULT_ENABLED
    return DEFAULT_ENABLED if value is None else bool(value)


# -- versions and history -------------------------------------------------------


def _versions_dir(name: str) -> Path:
    return map_path(name) / "versions"


def map_versions(name: str) -> list[str]:
    """The saved previous versions of map ``name``, newest first."""
    d = _versions_dir(name)
    try:
        names = secure_list_names(d)
    except OSError:
        return []
    return sorted(
        (v for v in names if (d / v / "map.npz").exists()),
        key=_version_key,
        reverse=True,
    )


def _version_key(version: str) -> tuple[str, int]:
    """Sort key for a version id ``YYYYMMDD-HHMMSS[-k]``: by time, then ``k``
    as a number (so ``-10`` comes after ``-9``)."""
    parts = version.split("-")
    if len(parts) == 3 and parts[2].isdigit():
        return f"{parts[0]}-{parts[1]}", int(parts[2])
    return version, 1


def backup_map(name: str, keep: int = UpkeepConfig.versions) -> str:
    """Copy map ``name``'s files to a new version. Returns its id.

    Keeps the newest ``keep`` versions.
    """
    src = map_path(name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    version = stamp
    existing = map_versions(name)
    if existing:
        # Sort after every kept version, even within the same second or
        # when the clock has stepped back (a robot without internet), so a
        # pruned id is never reused and the newest version is never pruned.
        newest, k = _version_key(existing[0])
        if (stamp, 1) <= (newest, k):
            version = f"{newest}-{k + 1}"
    dest = _versions_dir(name) / version
    for f in _MAP_FILES:
        if (src / f).exists():
            secure_atomic_copy_file(src / f, dest / f)
    for old in map_versions(name)[max(keep, 1) :]:
        _remove_version(name, old)
    return version


def _remove_version(name: str, version: str) -> None:
    d = _versions_dir(name) / version
    try:
        for f in secure_list_names(d):
            secure_unlink(d / f, missing_ok=True)
        secure_rmdir(d, missing_ok=True)
    except OSError:
        _logger.warning("could not remove map version %s", d, exc_info=True)


def restore_map(name: str, version: str, keep: int = UpkeepConfig.versions) -> str:
    """Put version ``version`` of map ``name`` back. Returns the id of the
    version saved from the map it replaced, so the restore can be undone too."""
    if version not in map_versions(name):
        raise FileNotFoundError(f"Map {name} has no saved version {version}.")
    backup = backup_map(name, keep + 1)
    src = _versions_dir(name) / version
    dest = map_path(name)
    for f in _MAP_FILES:
        if (src / f).exists():
            secure_atomic_copy_file(src / f, dest / f)
    _restore_owner(dest)
    for old in map_versions(name)[max(keep, 1) :]:
        _remove_version(name, old)
    add_history(
        name,
        {
            "time": time.time(),
            "kind": "restore",
            "version": version,
            "backup": backup,
        },
    )
    return backup


def _history_path(name: str) -> Path:
    return map_path(name) / "changes.json"


def map_history(name: str) -> list[dict]:
    """The changes made to map ``name`` by upkeep and restores, oldest first."""
    try:
        p = _history_path(name)
        if not p.exists():
            return []
        entries = json.loads(secure_read_text(p)).get("entries", [])
        return [e for e in entries if isinstance(e, dict)]
    except (OSError, ValueError, AttributeError):
        return []


def add_history(name: str, entry: dict) -> None:
    entries = (map_history(name) + [entry])[-_HISTORY_MAX:]
    try:
        secure_atomic_write_json(_history_path(name), {"entries": entries})
    except (OSError, ValueError):
        _logger.warning("could not save the map's change list", exc_info=True)


def last_change(name: str) -> dict | None:
    """The newest change to map ``name``, and whether it can be undone."""
    entries = map_history(name)
    if not entries:
        return None
    last = dict(entries[-1])
    backup = last.get("backup")
    last["canUndo"] = bool(
        last.get("kind") == "update" and backup and backup in map_versions(name)
    )
    return last


def undo_last_change(name: str) -> str:
    """Put back the version from before the newest upkeep change. Returns the
    restored version's id."""
    last = last_change(name)
    if last is None or not last.get("canUndo"):
        raise RuntimeError(f"There is no map change to undo on {name}.")
    version = str(last["backup"])
    restore_map(name, version)
    return version


__all__ = [
    "ChangeLayer",
    "MapUpkeep",
    "UpkeepConfig",
    "UpkeepResult",
    "add_history",
    "backup_map",
    "last_change",
    "map_history",
    "map_versions",
    "restore_map",
    "undo_last_change",
    "upkeep_enabled",
]
