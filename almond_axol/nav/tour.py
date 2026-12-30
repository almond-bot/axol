"""A tour of a saved map: places to stop so the lidar sees all of it again.

Updating a saved map (the control panel's **Update map**) needs the lidar to
see again what the map shows. :func:`plan_tour` picks *viewpoints* that
together see it, and orders them to keep the drive short. :class:`MapTour`
drives a :class:`~.session.NavSession` to them one at a time, with the
session's planner, obstacle checks and speed limits, then drives back to
where it started. The viewpoints are rough aims, not places to stand on: one
counts as visited once the robot comes within :attr:`TourConfig.arrive_radius`
of it, or once the lidar has seen most of what it was picked to see on the
way (:class:`Coverage`). One it can't reach or stays blocked on for
:attr:`TourConfig.blocked_skip` s is skipped.

**The route.** A saved map keeps where it was driven by hand
(:meth:`~.mapping.Map.route`: the mapping drive, and drives by hand while
updating it). The tour keeps to that route: the planner may only use floor
within :attr:`TourConfig.route_width` of it (:func:`route_corridor`,
:meth:`~.planner.Planner.set_allowed`), the viewpoints are on it, and what
the tour aims to see is what can be seen from it. Floor nobody drove stays
undriven: the lidar doesn't see cables and other low clutter below
:attr:`~.mapping.MapConfig.band_low`, so the map shows them as free floor,
and the route the operator drove is what kept clear of them. A robot that
starts off the route joins it in a straight line, at most
:attr:`TourConfig.route_join` away. A map saved without a route (or with
none driven by hand) is toured over all its reachable floor, as below.

How the viewpoints are picked (all on the planner's grid, see
:class:`~.planner.Planner`):

1. *Reachable floor*: the planner's traversable cells joined to where the
   robot is (on a route, the route's corridor).
2. *What to see*: mapped floor up to the base's radius past the reachable
   floor, and the mapped walls that border it, on cells
   :attr:`TourConfig.cell` wide. On a route: what the lidar sees from
   points along it.
3. *Candidates*: reachable cells with room to turn, about
   :attr:`TourConfig.spacing` apart (on a route: points along it, that far
   apart). From each, 2D rays reach out to
   :attr:`TourConfig.sight_range` and stop at the first mapped wall. What
   they cross is what the lidar sees from there.
4. *Greedy cover*: start from what the robot sees where it is, then add the
   candidate that sees the most still unseen cells, until
   :attr:`TourConfig.coverage` of them are seen, no candidate adds
   :attr:`TourConfig.min_gain` of them, or there are
   :attr:`TourConfig.max_viewpoints`.
5. *Order*: drive distances along the floor (Dijkstra on the reachable
   cells), nearest first from the robot, then improved with 2-opt.

The 2D rays are a stand-in for the Mid-360: it sees over low furniture the
grid marks as walls, so the tour is conservative there.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .geometry import Pose2D

_logger = logging.getLogger(__name__)

# Tour states, as the control panel shows them.
PLANNING = "planning"
DRIVING = "driving"
RETURNING = "returning"
DONE = "done"
STOPPED = "stopped"

# A viewpoint's state.
TODO = "todo"
VISITED = "done"
SKIPPED = "skipped"


@dataclass
class TourConfig:
    """Tuning for :func:`plan_tour` and :class:`MapTour`.

    Attributes:
        sight_range:  How far the lidar sees well enough to map (m). The
                      Mid-360 reaches much farther, but far walls get few
                      points per scan.
        spacing:      Distance between candidate viewpoints (m).
        cell:         Size of the cells that count as seen (m).
        rays:         Rays cast from each candidate.
        coverage:     Share of what the map shows the tour aims to see.
        min_gain:     A viewpoint must see at least this share of it that
                      no other viewpoint sees.
        max_viewpoints: Most viewpoints in one tour.
        max_candidates: Most candidates checked. A large map spaces them
                      wider.
        blocked_skip: Seconds blocked on the way to a viewpoint before the
                      tour skips it.
        arrive_radius: A viewpoint counts as visited once the robot is this
                      close to it (m). The lidar sees metres around, so the
                      robot needn't stand on the spot.
        seen_share:   A viewpoint counts as visited once the lidar has seen
                      this share of what it was picked to see, on the way to
                      it or to another one.
        observe_step: Distance (m) the robot moves between updates of what
                      the lidar has seen.
        route_width:  How far from the route driven by hand the base's
                      centre may go (m). The base reaches 0.36 m past its
                      centre, so it stays over floor the base covered then,
                      give or take a few centimetres.
        route_gap:    Route points further apart than this (m) are separate
                      drives, not joined by a line.
        route_join:   Farthest the robot may start from the route (m). It
                      joins it in a straight line.
        home_radius:  Back at the start once this close to it (m).
        home_tries:   Times the drive back to the start is planned again
                      when it fails.
    """

    sight_range: float = 5.0
    spacing: float = 0.5
    cell: float = 0.1
    rays: int = 180
    coverage: float = 0.97
    min_gain: float = 0.005
    max_viewpoints: int = 40
    max_candidates: int = 1500
    blocked_skip: float = 8.0
    arrive_radius: float = 0.75
    seen_share: float = 0.75
    observe_step: float = 0.3
    route_width: float = 0.3
    route_gap: float = 0.5
    route_join: float = 1.5
    home_radius: float = 0.3
    home_tries: int = 2


# Drivable floor (m²) below which a robot that could reach more of the map
# is taken as wedged in a tight spot rather than in a small map.
TIGHT_SPOT_M2 = 2.0


class TightSpot(RuntimeError):
    """The robot stands where no path leads out to the rest of the floor."""


class OffRoute(RuntimeError):
    """The robot is too far from the route the map was driven on."""


def _route_samples(route: np.ndarray, step: float, gap: float) -> np.ndarray:
    """Points along ``route`` (``(n, 2)``) at most ``step`` apart, with
    stretches joined only where consecutive points are within ``gap``."""
    route = np.asarray(route, np.float64).reshape(-1, 2)
    if len(route) < 2:
        return route
    out = [route[:1]]
    for a, b in zip(route[:-1], route[1:], strict=True):
        d = float(np.hypot(*(b - a)))
        if d <= gap and d > step:
            n = int(math.ceil(d / step))
            t = np.arange(1, n + 1)[:, None] / n
            out.append(a + t * (b - a))
        else:
            out.append(b[None])
    return np.concatenate(out)


def _mark(planner: Any, xy: np.ndarray) -> np.ndarray:
    """The planner's cells holding any of the points ``xy``."""
    mask = np.zeros(planner.shape, bool)
    if not len(xy):
        return mask
    r, c = planner.cell(xy[:, 0], xy[:, 1])
    h, w = planner.shape
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    mask[r[ok], c[ok]] = True
    return mask


def route_corridor(
    planner: Any,
    route: np.ndarray,
    start: tuple[float, float],
    config: TourConfig | None = None,
) -> np.ndarray:
    """The cells (the planner's grid) a tour keeps to: within
    :attr:`TourConfig.route_width` of ``route`` (``(n, 2)`` map-frame points
    driven by hand, in order), and of the straight way from ``start`` to it.

    Raises :class:`OffRoute` when ``start`` is more than
    :attr:`TourConfig.route_join` from the route.
    """
    cfg = config or TourConfig()
    res = float(planner.res)
    pts = _route_samples(route, 0.5 * res, cfg.route_gap)
    here = np.asarray(start, np.float64)
    d = np.hypot(pts[:, 0] - here[0], pts[:, 1] - here[1])
    k = int(np.argmin(d))
    if d[k] > cfg.route_join:
        raise OffRoute(
            f"The robot is {d[k]:.1f} m from the route the map was driven on. "
            "Drive it back onto that route, then press Start tour."
        )
    join = _route_samples(np.stack([here, pts[k]]), 0.5 * res, math.inf)
    marked = _mark(planner, np.concatenate([pts, join]))
    near = ndimage.distance_transform_edt(~marked) * res
    return near <= cfg.route_width + 0.5 * res


def _route_candidates(
    planner: Any, route: np.ndarray, pool: np.ndarray, config: TourConfig
) -> list[tuple[int, int]]:
    """Cells of ``pool`` on ``route``, about :attr:`TourConfig.spacing` apart
    along it (wider on a long route, to keep under
    :attr:`TourConfig.max_candidates`)."""
    pts = _route_samples(route, 0.5 * float(planner.res), config.route_gap)
    if not len(pts):
        return []
    steps = np.hypot(*np.diff(pts, axis=0).T) if len(pts) > 1 else np.zeros(0)
    along = np.concatenate([[0.0], np.cumsum(np.minimum(steps, config.route_gap))])
    spacing = config.spacing
    while along[-1] / spacing > config.max_candidates:
        spacing *= 1.4
    picks = np.unique(np.floor(along / spacing).astype(int), return_index=True)[1]
    r, c = planner.cell(pts[picks, 0], pts[picks, 1])
    h, w = pool.shape
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for rr, cc in zip(np.asarray(r).tolist(), np.asarray(c).tolist(), strict=True):
        if 0 <= rr < h and 0 <= cc < w and pool[rr, cc] and (rr, cc) not in seen:
            seen.add((rr, cc))
            out.append((rr, cc))
    return out


@dataclass
class TourPlan:
    """The viewpoints to visit, in order, and how much of the map they see.

    ``coverage`` is the share of the floor and walls (see the module docs)
    seen from the start and the viewpoints together.
    """

    viewpoints: list[tuple[float, float]]
    coverage: float
    targets: int
    length: float
    sight: Coverage | None = None
    """What the lidar sees along the way, to tick viewpoints off early."""


class Coverage:
    """What the tour has seen, and what each viewpoint was picked to see.

    :meth:`observe` marks what the lidar sees from where the robot is (the
    same 2D rays the plan used). A viewpoint whose share of new cells is
    mostly seen already, on the way to another one, needs no visit.
    """

    def __init__(
        self,
        sight: _Sight,
        to_coarse: Callable[[float, float], tuple[float, float]],
        covered: np.ndarray,
        gains: list[np.ndarray],
    ) -> None:
        self._sight = sight
        self._to_coarse = to_coarse
        self.covered = covered.copy()
        self.gains = gains

    def observe(self, x: float, y: float) -> None:
        self.covered[self._sight.seen(*self._to_coarse(x, y))] = True

    def seen_share(self, i: int) -> float:
        """Share of viewpoint ``i``'s own cells seen so far."""
        gain = self.gains[i]
        return float(self.covered[gain].mean()) if len(gain) else 1.0

    @property
    def share(self) -> float:
        return float(self.covered.mean()) if len(self.covered) else 1.0


def _reachable(planner: Any, start: tuple[float, float]) -> np.ndarray:
    """The cells a path from ``start`` reaches (fine grid).

    A robot parked closer to something than a path may come (at a desk, say)
    drives out the way the planner lets it, through the free cells around
    it, so the floor it joins is the one a path takes, not merely the
    nearest traversable cell, which can be a sliver behind the desk."""
    if hasattr(planner, "drivable_from"):
        drivable = np.asarray(planner.drivable_from(start), bool)
    else:
        drivable = np.asarray(planner.traversable, bool)
    if not drivable.any():
        return np.zeros_like(drivable)
    labels, _ = ndimage.label(drivable, structure=np.ones((3, 3), bool))
    r, c = (int(v) for v in planner.cell(start[0], start[1]))
    h, w = drivable.shape
    if 0 <= r < h and 0 <= c < w and labels[r, c]:
        label = labels[r, c]
    else:
        # Not even the start's surroundings are free (a fix inside a wall):
        # take the nearest drivable cell.
        rr, cc = np.nonzero(drivable)
        k = int(np.argmin((rr - r) ** 2 + (cc - c) ** 2))
        label = labels[rr[k], cc[k]]
    reach = labels == label
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    area = float(reach.sum()) * float(planner.res) ** 2
    if area < TIGHT_SPOT_M2 and sizes.max() > reach.sum():
        # Wedged in a pocket the planner can't leave: touring the pocket
        # would "finish" at once and leave the map as it was.
        raise TightSpot(
            "The robot is too close to something to drive the tour. Drive "
            "it out to open floor, then press Start tour."
        )
    return reach


def _coarse(mask: np.ndarray, k: int) -> np.ndarray:
    """Cells ``k`` times larger: set where any fine cell is."""
    h, w = mask.shape
    H, W = -(-h // k), -(-w // k)
    pad = np.zeros((H * k, W * k), bool)
    pad[:h, :w] = mask
    return pad.reshape(H, k, W, k).any(axis=(1, 3))


class _Sight:
    """What 2D rays see on a coarse grid (see the module docs)."""

    def __init__(
        self, walls: np.ndarray, targets: np.ndarray, res: float, config: TourConfig
    ) -> None:
        self.walls = walls
        self.target_index = np.full(walls.shape, -1, np.int64)
        tr, tc = np.nonzero(targets)
        self.target_index[tr, tc] = np.arange(len(tr))
        self.count = len(tr)
        angles = np.linspace(0.0, 2 * math.pi, config.rays, endpoint=False)
        step = 0.5  # half a cell, so a ray doesn't skip a wall
        steps = np.arange(1, int(math.ceil(config.sight_range / res / step)) + 1)
        d = steps * step
        self._dx = np.cos(angles)[:, None] * d[None, :]
        self._dy = np.sin(angles)[:, None] * d[None, :]

    def seen(self, row: float, col: float) -> np.ndarray:
        """Indices of the targets seen from ``(row, col)`` (coarse cells)."""
        h, w = self.walls.shape
        rr = np.floor(row + self._dy).astype(np.int64)
        cc = np.floor(col + self._dx).astype(np.int64)
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        rr_c, cc_c = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
        stop = self.walls[rr_c, cc_c] | ~inside
        # Each ray sees up to and including the first wall it meets.
        first = np.where(stop.any(axis=1), stop.argmax(axis=1), stop.shape[1])
        upto = np.arange(stop.shape[1])[None, :] <= first[:, None]
        idx = self.target_index[rr_c, cc_c]
        hit = idx[upto & inside & (idx >= 0)]
        here = (
            self.target_index[int(row), int(col)]
            if 0 <= row < h and 0 <= col < w
            else -1
        )
        if here >= 0:
            hit = np.append(hit, here)
        return np.unique(hit)


def _order(
    points: list[tuple[int, int]], start: tuple[int, int], floor: np.ndarray, res: float
) -> tuple[list[int], float]:
    """Visit order of ``points`` (coarse cells) from ``start``: nearest first
    along the floor, then 2-opt. Returns the order and its length (m)."""
    if not points:
        return [], 0.0
    h, w = floor.shape
    node = np.full(floor.shape, -1, np.int64)
    fr, fc = np.nonzero(floor)
    node[fr, fc] = np.arange(len(fr))
    rows, cols, costs = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = fr + dr, fc + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        ok[ok] &= floor[r2[ok], c2[ok]]
        rows.append(node[fr[ok], fc[ok]])
        cols.append(node[r2[ok], c2[ok]])
        costs.append(np.full(int(ok.sum()), math.hypot(dr, dc) * res))
    n = len(fr)
    graph = coo_matrix(
        (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()

    def nearest_node(p: tuple[int, int]) -> int:
        r, c = p
        if 0 <= r < h and 0 <= c < w and node[r, c] >= 0:
            return int(node[r, c])
        k = int(np.argmin((fr - r) ** 2 + (fc - c) ** 2))
        return k

    stops = [nearest_node(start)] + [nearest_node(p) for p in points]
    dist = dijkstra(graph, directed=False, indices=stops)[:, stops]
    # Viewpoints the floor doesn't join count as far, not impossible.
    far = np.nanmax(dist[np.isfinite(dist)]) * 10 + 1 if np.isfinite(dist).any() else 1
    dist = np.where(np.isfinite(dist), dist, far)
    left = set(range(1, len(stops)))
    route = [0]
    while left:
        here = route[-1]
        nxt = min(left, key=lambda j: dist[here, j])
        route.append(nxt)
        left.remove(nxt)
    # 2-opt on the open path (the start stays first).
    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 1):
            for j in range(i + 1, len(route)):
                a, b = route[i - 1], route[i]
                c = route[j]
                d = route[j + 1] if j + 1 < len(route) else None
                before = dist[a, b] + (dist[c, d] if d is not None else 0.0)
                after = dist[a, c] + (dist[b, d] if d is not None else 0.0)
                if after < before - 1e-9:
                    route[i : j + 1] = route[i : j + 1][::-1]
                    improved = True
    length = float(sum(dist[a, b] for a, b in zip(route, route[1:], strict=False)))
    return [k - 1 for k in route[1:]], length


def plan_tour(
    planner: Any,
    start: tuple[float, float],
    config: TourConfig | None = None,
    route: np.ndarray | None = None,
) -> TourPlan:
    """Viewpoints that see the map's reachable floor and walls from ``start``
    (map-frame metres), in driving order. With ``route`` (the points driven
    by hand, the planner kept to its corridor), the viewpoints are on it and
    see what can be seen from it. See the module docs."""
    cfg = config or TourConfig()
    res = float(planner.res)
    reach = _reachable(planner, start)
    if not reach.any():
        return TourPlan([], 0.0, 0, 0.0)
    on_route = route is not None and len(route) > 0
    to_reach = ndimage.distance_transform_edt(~reach) * res
    if on_route:
        # Mapped floor in sight range: what the route sees of it is
        # worked out below.
        area = np.asarray(planner.known_free, bool) & (to_reach <= cfg.sight_range)
    else:
        # Floor within the base's radius of the reachable floor, and the
        # walls bordering it.
        radius = float(planner.config.robot_radius)
        area = np.asarray(planner.known_free, bool) & (to_reach <= radius + 0.5 * res)
    to_area = ndimage.distance_transform_edt(~area) * res
    occupied = np.asarray(planner.occupied, bool)
    border = occupied & (to_area <= 1.5 * res + 1e-9)

    k = max(1, int(round(cfg.cell / res)))
    cres = res * k
    walls = _coarse(occupied, k)
    wall_targets = _coarse(border, k)
    floor_targets = _coarse(area, k) & ~walls
    sight = _Sight(walls, wall_targets | floor_targets, cres, cfg)
    if not sight.count:
        return TourPlan([], 0.0, 0, 0.0)

    # Candidates: reachable cells with room to turn, about `spacing` apart.
    roomy = reach & np.asarray(planner.roomy, bool)
    pool = roomy if roomy.any() else reach
    rr, cc = np.nonzero(pool)
    cand: list[tuple[int, int]] = []
    if on_route:
        assert route is not None
        clear = reach & np.asarray(planner.traversable, bool)
        cand = _route_candidates(planner, route, pool & clear, cfg) or (
            _route_candidates(planner, route, clear, cfg)
        )
    if not cand:
        spacing = cfg.spacing
        while True:
            stride = max(1, int(round(spacing / res)))
            pick = (rr % stride == stride // 2) & (cc % stride == stride // 2)
            if pick.sum() <= cfg.max_candidates or stride * res > 10.0:
                break
            spacing *= 1.4
        cand = list(zip(rr[pick].tolist(), cc[pick].tolist(), strict=True))
    if not cand:
        # A small patch of floor: its middle.
        mid = len(rr) // 2
        cand = [(int(rr[mid]), int(cc[mid]))]

    def coarse_rc(r: float, c: float) -> tuple[float, float]:
        return (r + 0.5) / k, (c + 0.5) / k

    sr, sc = (float(v) for v in planner.cell(start[0], start[1]))
    if on_route:
        # Aim to see only what the route sees: from the start and each
        # point along it.
        index = sight.target_index
        tr, tc = np.nonzero(index >= 0)
        spots = [(sr, sc), *cand]
        hit = np.zeros(sight.count, bool)
        for r, c in spots:
            hit[sight.seen(*coarse_rc(r, c))] = True
        keep = np.zeros(walls.shape, bool)
        keep[tr, tc] = hit[index[tr, tc]]
        sight = _Sight(walls, keep, cres, cfg)
        if not sight.count:
            return TourPlan([], 0.0, 0, 0.0)
    covered = np.zeros(sight.count, bool)
    covered[sight.seen(*coarse_rc(sr, sc))] = True
    at_start = covered.copy()
    seen = [sight.seen(*coarse_rc(r, c)) for r, c in cand]
    chosen: list[int] = []
    gained: list[np.ndarray] = []
    min_gain = max(1, int(math.ceil(cfg.min_gain * sight.count)))
    while covered.mean() < cfg.coverage and len(chosen) < cfg.max_viewpoints:
        gains = np.array([int((~covered[s]).sum()) for s in seen])
        best = int(np.argmax(gains))
        if gains[best] < min_gain:
            break
        chosen.append(best)
        gained.append(seen[best][~covered[seen[best]]])
        covered[seen[best]] = True

    floor = _coarse(reach, k)
    picks = [cand[i] for i in chosen]
    order, length = _order(
        [(r // k, c // k) for r, c in picks],
        (int(sr) // k, int(sc) // k),
        floor,
        cres,
    )
    viewpoints = []
    for i in order:
        x, y = planner.world(picks[i][0], picks[i][1])
        viewpoints.append((round(float(x), 3), round(float(y), 3)))

    def to_coarse(x: float, y: float) -> tuple[float, float]:
        r, c = (float(v) for v in planner.cell(x, y))
        return coarse_rc(r, c)

    model = Coverage(sight, to_coarse, at_start, [gained[i] for i in order])
    return TourPlan(viewpoints, float(covered.mean()), sight.count, length, model)


def _reason(message: str | None) -> str:
    """A session's message as the end of a sentence."""
    text = (message or "no path leads there").strip().rstrip(".")
    return text[:1].lower() + text[1:] if text else "no path leads there"


def _in_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="nav-tour-plan", daemon=True).start()


def map_route(nav: Any) -> np.ndarray:
    """The route ``nav``'s map was driven on by hand, ``(n, 2)`` (empty
    without one)."""
    route = getattr(getattr(nav, "map", None), "route", None)
    if route is None:
        return np.zeros((0, 2))
    return np.asarray(route(), np.float64).reshape(-1, 2)


class MapTour:
    """Drive a :class:`~.session.NavSession` through a tour of its map.

    :meth:`start` plans on a thread. :meth:`step`, called after each fix the
    session follows (on the same thread), starts the drive once the plan is
    ready, then drives to one viewpoint after another and back to where it
    started (see the module docs). Anything else that ends the drive (Stop,
    the operator taking the controls, the robot getting lost) ends the tour,
    which :meth:`stop` does too. :meth:`go_back` drives a stopped tour back
    to its start.

    Args:
        nav: The session that drives.
        config: Tuning.
        plan: Plans the tour (tests swap it).
        run: Runs the planning off the caller's thread (tests run it in place).
        route: Where the map was driven by hand (``(n, 2)``, see
            :meth:`~.mapping.Map.route`); None takes it from ``nav``'s map,
            and an empty one tours all the reachable floor.
    """

    def __init__(
        self,
        nav: Any,
        config: TourConfig | None = None,
        *,
        plan: Callable[..., TourPlan] = plan_tour,
        run: Callable[[Callable[[], None]], None] = _in_thread,
        route: np.ndarray | None = None,
    ) -> None:
        self.nav = nav
        self.config = config or TourConfig()
        self._plan = plan
        self._run = run
        self._lock = threading.RLock()
        self.state = PLANNING
        self.message = "Planning a route that covers the map."
        self.viewpoints: list[tuple[float, float]] = []
        self.marks: list[str] = []
        self.coverage: float | None = None
        self.notes: list[str] = []
        self.route = (
            map_route(nav)
            if route is None
            else np.asarray(route, np.float64).reshape(-1, 2)
        )
        # Where the tour started, which it drives back to.
        self.home: Pose2D | None = None
        self._planned: TourPlan | None = None
        self._plan_error: str | None = None
        # The viewpoint driven to.
        self._next = 0
        self._driving = False
        self._sight: Coverage | None = None
        self._observed_at: tuple[float, float] | None = None
        # The floor the drive keeps to (the route's corridor), and the
        # planner it was given to.
        self._corridor: np.ndarray | None = None
        self._kept: Any = None
        # Drives back to the start that failed, and how far from the start
        # the spot it aims for is (m).
        self._home_fails = 0
        self._home_slack = 0.0
        self._finished = ""

    # -- control (any thread) ---------------------------------------------

    @property
    def active(self) -> bool:
        """Planning or driving (to a viewpoint, or back to the start)."""
        return self.state in (PLANNING, DRIVING, RETURNING)

    @property
    def on_route(self) -> bool:
        """Whether the tour keeps to the route the map was driven on."""
        return len(self.route) > 0

    def add_route(self, points: np.ndarray) -> None:
        """Count ``points`` (``(n, 2)``, driven by hand during this update)
        as route too, once they cover :attr:`TourConfig.spacing` or more (a
        robot parked while the update found it drove nowhere). Call before
        :meth:`start`."""
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        if len(pts) < 2:
            return
        steps = np.hypot(*np.diff(pts, axis=0).T)
        if float(np.sum(steps[steps <= self.config.route_gap])) < self.config.spacing:
            return
        self.route = np.concatenate([self.route, pts])

    def start(self) -> None:
        """Plan from where the robot is now. The drive starts in :meth:`step`.

        Raises RuntimeError (:class:`OffRoute` among them) when it can't."""
        pose = self.nav.status().pose
        if pose is None:
            raise RuntimeError("The robot isn't on the map yet.")
        planner = self.nav.planner
        start = (float(pose.x), float(pose.y))
        self.home = Pose2D(float(pose.x), float(pose.y), float(pose.yaw))
        route = self.route if self.on_route else None
        if route is not None:
            self._corridor = route_corridor(planner, route, start, self.config)
            self._keep(planner)
            _logger.info(
                "map tour: keeping to the route driven by hand (%d points)", len(route)
            )
        else:
            _logger.warning(
                "map tour: the map has no route driven by hand; "
                "the tour may drive anywhere on the map"
            )

        def work() -> None:
            try:
                if route is None:
                    plan = self._plan(planner, start, self.config)
                else:
                    plan = self._plan(planner, start, self.config, route=route)
            except TightSpot as exc:
                with self._lock:
                    self._plan_error = str(exc)
                return
            except Exception as exc:  # noqa: BLE001 - reported to the operator
                _logger.exception("planning the map tour failed")
                with self._lock:
                    self._plan_error = f"Couldn't plan the tour: {exc}"
                return
            with self._lock:
                self._planned = plan

        self._run(work)

    def stop(self, message: str = "Tour stopped.") -> bool:
        """End the tour and stop the drive. Returns whether it was going."""
        with self._lock:
            if not self.active:
                return False
            self.state = STOPPED
            self.message = message
            driving, self._driving = self._driving, False
            if driving and self.nav.navigating:
                self.nav.cancel(message)
            self._release()
        _logger.info("map tour: stopped: %s", message)
        return True

    @property
    def can_go_back(self) -> bool:
        """Whether :meth:`go_back` can drive back to the start now."""
        with self._lock:
            return self.state in (STOPPED, DONE) and self._away()

    def go_back(self) -> bool:
        """Drive a tour that ended back to where it started, on the route.
        Returns whether it set off."""
        with self._lock:
            if not self.can_go_back:
                return False
            self._home_fails = 0
            self._finished = ""
            self._keep(self.nav.planner)
            self._drive_home()
        return True

    # -- the route's corridor ------------------------------------------------

    def _keep(self, planner: Any) -> None:
        """Keep ``planner``'s paths to the route's corridor."""
        if self._corridor is None or not hasattr(planner, "set_allowed"):
            return
        planner.set_allowed(self._corridor)
        self._kept = planner

    def _release(self) -> None:
        """Let the planner use all the floor again."""
        kept, self._kept = self._kept, None
        if kept is not None:
            kept.set_allowed(None)

    def _rekeep(self) -> None:
        """Keep the corridor on a planner the session swapped in."""
        if self._kept is not None and self.nav.planner is not self._kept:
            self._kept.set_allowed(None)
            self._keep(self.nav.planner)

    # -- the drive (the session's thread) ------------------------------------

    def step(self) -> bool:
        """Follow the drive after a fix. Returns whether the tour changed."""
        with self._lock:
            if self.state == PLANNING:
                return self._take_plan()
            if self.state == RETURNING:
                self._rekeep()
                return self._follow_home()
            if self.state != DRIVING:
                return False
            self._rekeep()
            return self._follow()

    def _take_plan(self) -> bool:
        if self._plan_error is not None:
            self.state = STOPPED
            self.message = self._plan_error
            self._release()
            return True
        plan = self._planned
        if plan is None:
            return False
        self.viewpoints = list(plan.viewpoints)
        self.marks = [TODO] * len(self.viewpoints)
        self.coverage = plan.coverage
        self._sight = plan.sight
        _logger.info(
            "map tour: %d viewpoints, %.0f m, %.0f%% seen: %s",
            len(self.viewpoints),
            plan.length,
            100.0 * plan.coverage,
            ", ".join(f"({x:.2f}, {y:.2f})" for x, y in self.viewpoints),
        )
        if not self.viewpoints:
            self.state = DONE
            self.message = "The robot sees the whole map from here."
            self._release()
            return True
        self.state = DRIVING
        self._drive_next()
        return True

    def _name(self, i: int) -> str:
        return f"viewpoint {i + 1}"

    def _seen_enough(self, i: int) -> bool:
        sight = self._sight
        return sight is not None and sight.seen_share(i) >= self.config.seen_share

    def _drive_next(self) -> None:
        """Drive to the next viewpoint the lidar still needs, or finish."""
        for j, mark in enumerate(self.marks):
            if mark == TODO and self._seen_enough(j):
                self.marks[j] = VISITED
        i = next((j for j, m in enumerate(self.marks) if m == TODO), None)
        if i is None:
            self._finish()
            return
        pose = self.nav.status().pose
        x, y = self.viewpoints[i]
        if pose is not None:
            # Face the way it travels, so it doesn't turn on arrival.
            yaw = math.atan2(y - pose.y, x - pose.x)
        else:
            yaw = 0.0
        self._next = i
        self._driving = True
        self.message = f"Going to {self._name(i)}."
        self.nav.goto([Pose2D(x, y, yaw)], names=[self._name(i)])

    def _skip(self, i: int, why: str) -> None:
        self.marks[i] = SKIPPED
        self.notes.append(f"Skipped {self._name(i)}: {why}.")
        _logger.info("map tour: skipped %s: %s", self._name(i), why)

    def _finish(self) -> None:
        """All viewpoints dealt with: drive back to the start."""
        total = len(self.viewpoints)
        visited = self.marks.count(VISITED)
        self._finished = f"Visited {visited} of {total} viewpoints."
        _logger.info("map tour: %s", self._finished)
        if self._away():
            self._home_fails = 0
            self._drive_home()
            return
        self._done("Done. " + self._finished)

    def _done(self, message: str) -> None:
        self._driving = False
        self.state = DONE
        self.message = message
        if self.nav.navigating:
            self.nav.cancel(self.message)
        self._release()

    def _away(self) -> bool:
        """Whether the robot is further from the start than
        :attr:`TourConfig.home_radius` (or than the clear spot beside it the
        drive back aims for)."""
        home = self.home
        pose = self.nav.status().pose
        if home is None or pose is None:
            return False
        reach = max(self.config.home_radius, self._home_slack)
        return math.hypot(pose.x - home.x, pose.y - home.y) > reach

    def _home_goal(self) -> Pose2D:
        """Where the drive back aims: the start, or, when the robot started
        closer to something than a path may end (parked at a desk), the
        nearest clear spot beside it."""
        home = self.home
        assert home is not None
        self._home_slack = 0.0
        planner = self.nav.planner
        clear = getattr(planner, "traversable", None)
        if clear is None or planner.is_clear(home.x, home.y):
            return home
        rr, cc = np.nonzero(np.asarray(clear, bool))
        if not len(rr):
            return home
        x, y = planner.world(rr, cc)
        d = np.hypot(np.asarray(x) - home.x, np.asarray(y) - home.y)
        k = int(np.argmin(d))
        if d[k] > 1.0:
            return home
        self._home_slack = float(d[k]) + 0.5 * float(planner.res)
        return Pose2D(float(np.asarray(x)[k]), float(np.asarray(y)[k]), home.yaw)

    def _drive_home(self) -> None:
        goal = self._home_goal()
        self.state = RETURNING
        self._driving = True
        self.message = "Returning to the start."
        _logger.info("map tour: returning to (%.2f, %.2f)", goal.x, goal.y)
        self.nav.goto([goal], names=["the start"])

    def _follow_home(self) -> bool:
        from .session import ARRIVED, BLOCKED, FAILED

        st = self.nav.status()
        if st.goal is not None:
            if not self._away():
                self._arrived_home()
                return True
            waited = st.waited or 0.0
            if st.state == BLOCKED and waited > self.config.blocked_skip:
                return self._home_failed("something stayed in the way")
            return False
        if st.state == ARRIVED or not self._away():
            self._arrived_home()
            return True
        if st.state == FAILED:
            return self._home_failed(_reason(st.message))
        # Stopped by something else: Stop, the operator, or lost.
        self._driving = False
        self.state = STOPPED
        self.message = st.message or "Tour stopped."
        self._release()
        return True

    def _arrived_home(self) -> None:
        if self._finished:
            self._done(f"Done. {self._finished} Back at the start.")
        else:
            self._done("Back at the start.")
        _logger.info("map tour: back at the start")

    def _home_failed(self, why: str) -> bool:
        self._home_fails += 1
        if self._home_fails <= self.config.home_tries:
            if self.nav.navigating:
                self.nav.cancel("Trying again.")
            self._drive_home()
            return True
        self._driving = False
        self.state = STOPPED
        pose = self.nav.status().pose
        where = (
            ""
            if pose is None or self.home is None
            else (
                f" It stopped {math.hypot(pose.x - self.home.x, pose.y - self.home.y):.1f}"
                " m from it."
            )
        )
        self.message = (
            f"Couldn't drive back to the start: {why}.{where}"
            " Clear the way and press Return to start, or drive it back by hand."
        )
        if self.nav.navigating:
            self.nav.cancel(self.message)
        self._release()
        _logger.info("map tour: %s", self.message)
        return True

    def _observe(self, pose: Any) -> None:
        """Mark what the lidar sees from here, every few tens of centimetres."""
        if self._sight is None or pose is None:
            return
        last = self._observed_at
        if (
            last is not None
            and math.hypot(pose.x - last[0], pose.y - last[1])
            < self.config.observe_step
        ):
            return
        self._observed_at = (pose.x, pose.y)
        self._sight.observe(pose.x, pose.y)

    def _follow(self) -> bool:
        from .session import ARRIVED, BLOCKED, FAILED

        st = self.nav.status()
        self._observe(st.pose)
        i = self._next
        if st.goal is not None:
            pose = st.pose
            near = pose is not None and (
                math.hypot(
                    pose.x - self.viewpoints[i][0], pose.y - self.viewpoints[i][1]
                )
                <= self.config.arrive_radius
            )
            if near or self._seen_enough(i):
                # Close enough, or already seen on the way: on to the next.
                self.marks[i] = VISITED
                self._drive_next()
                return True
            waited = st.waited or 0.0
            if st.state == BLOCKED and waited > self.config.blocked_skip:
                self._skip(i, "something stayed in the way")
                self._drive_next()
                return True
            return False
        # The session's drive to this viewpoint ended.
        if st.state == ARRIVED:
            self.marks[i] = VISITED
            self._drive_next()
            return True
        if st.state == FAILED:
            self._skip(i, "the robot can't reach it")
            self._drive_next()
            return True
        # Stopped by something else: Stop, the operator, or lost.
        self._driving = False
        self.state = STOPPED
        self.message = st.message or "Tour stopped."
        self._release()
        return True

    # -- status --------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """For the control panel (see :mod:`almond_axol.serve.nav_api`)."""
        with self._lock:
            going = self.state == DRIVING
            return {
                "state": self.state,
                "message": self.message,
                "onRoute": self.on_route,
                "canReturn": self.state in (STOPPED, DONE) and self._away(),
                "total": len(self.viewpoints),
                "done": self.marks.count(VISITED),
                "skipped": self.marks.count(SKIPPED),
                "next": self._next if going else None,
                "viewpoints": [
                    {"x": x, "y": y, "state": m}
                    for (x, y), m in zip(self.viewpoints, self.marks, strict=True)
                ],
                "notes": self.notes[-3:],
                "coverage": None
                if self.coverage is None
                else round(float(self.coverage), 3),
            }

    def key(self) -> tuple[Any, ...]:
        """What, when changed, viewers should hear at once."""
        with self._lock:
            return (
                self.state,
                self.message,
                self._next,
                tuple(self.marks),
                len(self.notes),
            )
