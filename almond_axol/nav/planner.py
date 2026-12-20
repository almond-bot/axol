"""Plan collision-free paths on a map's occupancy grid.

The grid is resampled to :attr:`PlannerConfig.resolution` and the cheapest
8-connected path is found with SciPy's Dijkstra on a sparse graph (compiled
code, so large maps plan in well under a second).

The base is square, so two radii matter:

- :attr:`PlannerConfig.robot_radius`: where walls are at least this far,
  the base can turn on the spot (it reaches its corners). Cells like that
  are *roomy*.
- :attr:`PlannerConfig.tight_radius`: the hard limit. A base lined up with
  the walls it passes fits through cells this far from them, which is how
  it gets through doorways and gaps narrower than its turning circle.

Cells between the two radii are *tight*. They cost extra, so a path only
uses them when the roomy way round is much longer, and
:meth:`Planner.tight_spans` tells the :class:`~.controller.PathFollower`
where they are so it lines the base up before it enters one. Cells near
obstacles cost more, so paths keep to the middle of corridors and doorways,
tight ones included. The raw cell path is then shortened with line-of-sight
checks into a few straight segments, only through cells with plenty of room.

Distances to mapped walls are measured from each planning cell's centre to
the edge of the nearest occupied map cell, exactly, so a wall anywhere in
its map cell is never closer than the planner thinks. Obstacles seen live
(:meth:`Planner.set_obstacles`) and remembered ones (:meth:`Planner.set_layer`)
always keep the roomy radius or more: only mapped walls allow tight passages.

Unknown cells are not driven through: a robot should only go where the map
has seen floor.

Mapped cells the live lidar shows are empty now (:meth:`Planner.set_cleared`,
from :class:`~.stale.StaleCells`) are planned through as floor, until a scan
shows something there again. :attr:`Planner.occupied` and
:attr:`Planner.map_distance` stay the saved map's.

A drive can be kept to some of the floor (:meth:`Planner.set_allowed`): a
tour of the map (:mod:`.tour`) keeps to the route the map was driven on, so
it never crosses floor nobody drove, such as cables the lidar can't see.

A robot parked in a pocket of mapped furniture (Axol at a desk, tables
behind it) may leave between mapped things closer than the tight radius,
down to half its width, within :attr:`PlannerConfig.escape_reach` of where
it stands: it got in that way (:meth:`Planner.drivable_from`).

When there is no path, :meth:`Planner.blockers` says what is in the way and
where, and from which layer: the saved map, an obstacle seen now, a
remembered one, or floor the map hasn't seen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .mapping import FREE, OCCUPIED, OccupancyGrid


class NoPath(RuntimeError):
    """No collision-free path between the two points."""


#: The second sentence of :class:`NoPath` when nothing more is known.
NO_PATH = "No clear path to the goal. Something blocks every way there."

# Kinds of :class:`Blocker`.
MAPPED = "map"
LIVE = "live"
REMEMBERED = "remembered"
UNKNOWN = "unknown"
ROUTE = "route"


@dataclass
class Blocker:
    """What keeps a path from the goal (see :meth:`Planner.blocker`).

    Attributes:
        kind:  :data:`MAPPED` (something on the saved map), :data:`LIVE` (an
               obstacle seen now), :data:`REMEMBERED` (one seen earlier),
               :data:`UNKNOWN` (floor the map hasn't seen) or :data:`ROUTE`
               (off the floor the drive is kept to).
        point: Map-frame ``(x, y)`` of the thing in the way, or of the
               unknown floor.
        where: Map-frame ``(x, y)`` where the way stops fitting.
        size:  For :data:`MAPPED`, how many planning cells the mapped thing
               it belongs to covers (touching cells count as one thing): a
               table is small, a wall joined to the room's walls large.
    """

    kind: str
    point: tuple[float, float]
    where: tuple[float, float]
    size: int = 0
    #: For :data:`MAPPED`, which mapped thing (see :meth:`Planner.thing`).
    thing: int = 0


@dataclass
class PlannerConfig:
    """Tuning for :class:`Planner`.

    The defaults fit Jelly v2 with Axol's arms at rest: 0.50 x
    0.53 m (half 0.25 x 0.265, see :class:`~.safety.SafetyConfig`).

    Attributes:
        robot_radius: Where obstacles are at least this far from the base's
                      centre, it can turn on the spot (m). Jelly v2's
                      corners reach 0.364 m, plus a 3 cm margin. Live and
                      remembered obstacles always keep at least this.
        tight_radius: Closest the base's centre may come to a mapped wall
                      (m), lined up with the path: half its width (0.265)
                      plus a 5 cm side margin. Measured to the edge of the
                      wall's map cell, so the true gap is up to one map cell
                      (5 cm) wider.
        clearance:    Extra distance (m) beyond ``robot_radius`` the path
                      prefers to keep from obstacles.
        clearance_cost: How strongly the path avoids that extra distance.
        tight_cost:   Extra cost per metre in tight cells (closer than
                      ``robot_radius``), rising to twice this at
                      ``tight_radius``. With 6, a doorway too narrow to turn
                      in is used only if the roomy way is a few metres longer.
        resolution:   Planning cell size (m). The map's own 5 cm: on
                      coarser cells only the centre's distance counts, which
                      loses up to half a cell each side of a doorway.
        layer_resolution: Cell size (m) of the remembered obstacles (see
                      :attr:`Planner.layer_shape`). Coarser than the plan,
                      so a cell collects enough lidar returns to confirm.
        start_escape: Distance (m) around the start the robot may cross even
                      if it is closer to an obstacle than ``robot_radius``
                      (it is already there).
        escape_reach: Up to this far (m) from the start, a robot parked in a
                      tight spot may leave between mapped things it fits
                      between lined up with no side margin
                      (``escape_radius``): that is how it got in.
        escape_radius: Closest the base's centre may come to a mapped wall
                      within ``escape_reach`` of the start (m): half its
                      width. Measured to the edge of the wall's map cell, so
                      the true gap is up to one map cell (5 cm) wider.
        escape_cost:  Extra cost per metre in those cells, on top of
                      ``tight_cost``, so a path squeezes out only when it must.
        layer_clearance: Extra distance (m) beyond ``robot_radius`` the path
                      must keep from remembered obstacles (see
                      :meth:`Planner.set_layer`). They can be people who
                      stood still, so they get more room than walls: 0.6 m
                      from the base's centre in all, where there is room
                      (see ``layer_cost``).
        layer_tight_radius: Closest the base's centre may come to a
                      remembered obstacle (m), lined up with the path like a
                      doorway: half the base's width (0.265), the obstacle
                      monitor's 5 cm remembered margin, and the most an
                      obstacle can reach past the centre of the planning
                      cell it fills (half a 5 cm cell, on the diagonal).
        layer_comfort_radius: A path that comes this close to a remembered
                      obstacle (m) is legal but crowded: the session plans
                      again (see :meth:`Planner.path_crowded`), so it takes
                      the room it has once more of an obstacle is seen.
        layer_cost:   Extra cost per metre closer than ``layer_clearance``
                      to a remembered obstacle, rising to twice this at
                      ``layer_tight_radius``. Like ``tight_cost``, the robot
                      squeezes past one only if the roomy way is a few metres
                      longer. Without it, a box left near a narrow way made
                      the planner drop the remembered obstacles, so the robot
                      drove up to the box and waited for it to move.
    """

    robot_radius: float = 0.39
    tight_radius: float = 0.315
    clearance: float = 0.30
    clearance_cost: float = 4.0
    tight_cost: float = 6.0
    resolution: float = 0.05
    layer_resolution: float = 0.1
    start_escape: float = 0.4
    escape_reach: float = 1.5
    escape_radius: float = 0.265
    escape_cost: float = 10.0
    layer_clearance: float = 0.21
    layer_tight_radius: float = 0.35
    layer_comfort_radius: float = 0.38
    layer_cost: float = 6.0


# Slack for comparing distances that land on the grid's lattice.
_EPS = 1e-6


_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class Planner:
    def __init__(
        self, grid: OccupancyGrid, config: PlannerConfig | None = None
    ) -> None:
        self.config = config or PlannerConfig()
        self.source = grid
        res = self.config.resolution
        k = max(1, int(round(res / grid.resolution)))
        h, w = grid.shape
        H, W = -(-h // k), -(-w // k)
        pad = np.zeros((H * k, W * k), np.uint8)
        pad[:h, :w] = grid.data
        blocks = pad.reshape(H, k, W, k)
        self.occupied = (blocks == OCCUPIED).any(axis=(1, 3))
        self.known_free = (blocks == FREE).sum(axis=(1, 3)) * 2 >= k * k
        self.res = grid.resolution * k
        self.origin = (grid.origin_x, grid.origin_y)
        self.shape = (H, W)
        self._k = k
        self.map_distance = _wall_distance(
            grid.data == OCCUPIED, k, (H, W), grid.resolution
        )
        # Mapped cells the live scans show are empty (set_cleared), and the
        # map as planned with them taken out.
        self.cleared = np.zeros_like(self.occupied)
        self.walls = self.occupied
        self.wall_distance = self.map_distance
        self.floor = self.known_free
        # The remembered obstacles' grid: same origin, cells layer_k times
        # the planning cell.
        self.layer_k = max(1, int(round(self.config.layer_resolution / self.res)))
        self.layer_shape = (-(-H // self.layer_k), -(-W // self.layer_k))
        self.layer_res = self.res * self.layer_k
        self._extra = np.zeros_like(self.occupied)
        self._layer = np.zeros_like(self.occupied)
        self.layer_distance = np.full(self.shape, np.inf)
        # The only cells a path may use (set_allowed), or None for all.
        self.allowed: np.ndarray | None = None
        self._update()

    # -- layers ---------------------------------------------------------

    def _update(self) -> None:
        cfg = self.config
        blocked = self._blocked()
        dynamic = self._extra | self._layer
        if dynamic.any():
            near_dynamic = np.maximum(
                ndimage.distance_transform_edt(~dynamic) * self.res - 0.5 * self.res,
                0.0,
            )
        else:
            near_dynamic = np.full(self.shape, np.inf)
        # Live obstacles get the roomy radius, centre to centre on the
        # planning grid; remembered ones the current layer radius.
        if self._extra.any():
            centres = ndimage.distance_transform_edt(~self._extra) * self.res
        else:
            centres = np.full(self.shape, np.inf)
        # Clearance from anything: drives the cost and the roomy test.
        self.distance = np.minimum(self.wall_distance, near_dynamic)
        # Clear of live and remembered obstacles, whatever the walls allow.
        self._dynamic_ok = (
            self.floor
            & ~blocked
            & (centres > cfg.robot_radius)
            & (self.layer_distance > self._layer_radius)
        )
        self.traversable = self._dynamic_ok & (
            self.wall_distance >= cfg.tight_radius - _EPS
        )
        if self.allowed is not None:
            self.traversable &= self.allowed
        # Room to turn on the spot.
        self.roomy = self.distance > cfg.robot_radius

    @property
    def _layer_radius(self) -> float:
        """Closest a path may come to a remembered obstacle (m)."""
        return self.config.layer_tight_radius

    def _blocked(self) -> np.ndarray:
        return self.walls | self._extra | self._layer

    def set_cleared(self, mask: np.ndarray | None) -> None:
        """Plan through these mapped cells (on this planner's grid): the live
        scans show them empty (see :class:`~.stale.StaleCells`).

        Only planning changes. :attr:`occupied` and :attr:`map_distance`
        stay the saved map's.
        """
        if mask is None or not (mask := np.asarray(mask, bool) & self.occupied).any():
            self.cleared = np.zeros_like(self.occupied)
            self.walls = self.occupied
            self.wall_distance = self.map_distance
            self.floor = self.known_free
        else:
            k = self._k
            h, w = self.source.shape
            fine = np.kron(mask, np.ones((k, k), bool))[:h, :w]
            walls = (self.source.data == OCCUPIED) & ~fine
            self.cleared = mask
            self.walls = self.occupied & ~mask
            self.wall_distance = _wall_distance(
                walls, k, self.shape, self.source.resolution
            )
            self.floor = self.known_free | mask
        self._update()

    def set_allowed(self, mask: np.ndarray | None) -> None:
        """Keep paths to these cells (on this planner's grid), or to all the
        floor with None. The cells around the start a path may always cross
        (:meth:`drivable_from`) still apply."""
        self.allowed = None if mask is None else np.asarray(mask, bool).copy()
        self._update()

    def set_layer(self, mask: np.ndarray | None) -> None:
        """Replace the remembered obstacles (an :class:`~.obstacles.ObstacleLayer`
        on :attr:`layer_shape` cells, or on this planner's grid)."""
        if mask is not None and mask.shape == self.layer_shape != self.shape:
            k = self.layer_k
            mask = np.kron(mask, np.ones((k, k), bool))[
                : self.shape[0], : self.shape[1]
            ]
        if mask is None or not mask.any():
            self._layer[:] = False
            self.layer_distance = np.full(self.shape, np.inf)
        else:
            self._layer[:] = mask
            self.layer_distance = (
                ndimage.distance_transform_edt(~self._layer) * self.res
            )
        self._update()

    def near_layer(self, xy: np.ndarray, tolerance: float) -> np.ndarray:
        """Which map-frame points lie within ``tolerance`` of a remembered obstacle."""
        out = np.zeros(len(xy), bool)
        if not len(xy) or not self._layer.any():
            return out
        r, c = self.cell(xy[:, 0], xy[:, 1])
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        # A point can sit half a cell from its cell's centre.
        out[ok] = self.layer_distance[r[ok], c[ok]] <= tolerance + 0.5 * self.res
        return out

    def path_crowded(
        self, path: list[tuple[float, float]], here: tuple[float, float]
    ) -> bool:
        """Whether the path ahead of ``here`` comes closer to a remembered
        obstacle than :attr:`PlannerConfig.layer_comfort_radius`."""
        return self.path_blocked(path, here, self.config.layer_comfort_radius)

    def path_blocked(
        self,
        path: list[tuple[float, float]],
        here: tuple[float, float],
        radius: float | None = None,
    ) -> bool:
        """Whether a remembered obstacle now sits on the path ahead of ``here``
        (closer than ``radius``, by default the closest a path may come).

        The part of the path behind the robot, and the stretch within
        :attr:`PlannerConfig.start_escape` of it, are not checked.
        """
        if len(path) < 2 or not self._layer.any():
            return False
        pts = [np.asarray(path[0], float)]
        for a, b in zip(path, path[1:], strict=False):
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / (0.5 * self.res))))
            t = np.arange(1, n + 1)[:, None] / n
            pts.extend(a + t * (b - a))
        samples = np.array(pts)
        d = np.hypot(samples[:, 0] - here[0], samples[:, 1] - here[1])
        ahead = samples[int(np.argmin(d)) :]
        ahead = ahead[
            np.hypot(ahead[:, 0] - here[0], ahead[:, 1] - here[1])
            > self.config.start_escape
        ]
        if not len(ahead):
            return False
        r, c = self.cell(ahead[:, 0], ahead[:, 1])
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        room = self._layer_radius if radius is None else radius
        return bool((self.layer_distance[r[ok], c[ok]] <= room).any())

    def set_obstacles(self, xy: np.ndarray | None) -> None:
        """Replace the temporary obstacles (map-frame points seen live)."""
        self._extra[:] = False
        if xy is not None and len(xy):
            r, c = self.cell(xy[:, 0], xy[:, 1])
            ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
            self._extra[r[ok], c[ok]] = True
        self._update()

    # -- coordinates ------------------------------------------------------

    def cell(self, x, y):
        c = np.floor((np.asarray(x) - self.origin[0]) / self.res).astype(int)
        r = np.floor((np.asarray(y) - self.origin[1]) / self.res).astype(int)
        return r, c

    def world(self, r, c):
        return (
            self.origin[0] + (np.asarray(c) + 0.5) * self.res,
            self.origin[1] + (np.asarray(r) + 0.5) * self.res,
        )

    def _in(self, r: int, c: int) -> bool:
        return 0 <= r < self.shape[0] and 0 <= c < self.shape[1]

    def is_clear(self, x: float, y: float) -> bool:
        r, c = self.cell(x, y)
        return bool(self._in(int(r), int(c)) and self.traversable[r, c])

    def clearance_at(self, x: float, y: float) -> float:
        r, c = self.cell(x, y)
        return float(self.distance[r, c]) if self._in(int(r), int(c)) else 0.0

    def is_roomy(self, xy: np.ndarray) -> np.ndarray:
        """Which map-frame points have room for the base to turn on the spot."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        r, c = self.cell(xy[:, 0], xy[:, 1])
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        out = np.zeros(len(xy), bool)
        out[ok] = self.roomy[r[ok], c[ok]]
        return out

    def tight_spans(
        self, path: list[tuple[float, float]], merge: float = 0.15
    ) -> list[tuple[float, float]]:
        """Stretches of ``path`` with no room to turn, as ``(start, end)``
        distances along it (m).

        Spans less than ``merge`` apart are joined: there is no time to turn
        between them.
        """
        if len(path) < 2:
            return [] if not path or self.is_roomy(path).all() else [(0.0, 0.0)]
        pts = np.asarray(path, float)
        step = 0.25 * self.res
        xy, s = [pts[:1]], [np.zeros(1)]
        done = 0.0
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            length = float(np.hypot(*(b - a)))
            n = max(1, int(math.ceil(length / step)))
            t = np.arange(1, n + 1) / n
            xy.append(a + t[:, None] * (b - a))
            s.append(done + t * length)
            done += length
        xy_all, s_all = np.concatenate(xy), np.concatenate(s)
        tight = ~self.is_roomy(xy_all)
        spans: list[tuple[float, float]] = []
        start = None
        for i, flag in enumerate(tight):
            if flag and start is None:
                # From halfway back to the last roomy sample.
                start = 0.0 if i == 0 else 0.5 * (s_all[i - 1] + s_all[i])
            elif not flag and start is not None:
                end = 0.5 * (s_all[i - 1] + s_all[i])
                if spans and start - spans[-1][1] < merge:
                    spans[-1] = (spans[-1][0], float(end))
                else:
                    spans.append((float(start), float(end)))
                start = None
        if start is not None:
            if spans and start - spans[-1][1] < merge:
                spans[-1] = (spans[-1][0], float(done))
            else:
                spans.append((float(start), float(done)))
        return spans

    # -- planning ---------------------------------------------------------

    def drivable_from(self, start: tuple[float, float]) -> np.ndarray:
        """The cells a path from ``start`` may use: the traversable cells,
        plus the free cells within :attr:`PlannerConfig.start_escape` of the
        start and the start's own cell, so the robot can leave a tight spot
        it is already in. Up to :attr:`PlannerConfig.escape_reach` from the
        start it may also pass mapped walls as close as
        :attr:`PlannerConfig.escape_radius`: a robot parked in a pocket
        leaves the way it came in."""
        ok = self.traversable.copy()
        sr, sc = (int(v) for v in self.cell(*start))
        if not self._in(sr, sc):
            return ok
        esc = int(math.ceil(self.config.start_escape / self.res))
        r0, r1 = max(0, sr - esc), min(self.shape[0], sr + esc + 1)
        c0, c1 = max(0, sc - esc), min(self.shape[1], sc + esc + 1)
        blocked = self._blocked()
        yy, xx = np.mgrid[r0:r1, c0:c1]
        near = (yy - sr) ** 2 + (xx - sc) ** 2 <= esc**2
        ok[r0:r1, c0:c1] |= (
            near & ~blocked[r0:r1, c0:c1] & (self.distance[r0:r1, c0:c1] > self.res)
        )
        # The robot is there, however close it stands to something.
        ok[sr, sc] = True
        self._escape(ok, sr, sc)
        return ok

    def _escape(self, ok: np.ndarray, sr: int, sc: int) -> None:
        """Add to ``ok`` the cells within :attr:`PlannerConfig.escape_reach`
        of the start that the base reaches from it between mapped walls no
        closer than :attr:`PlannerConfig.escape_radius`, and clear of live and
        remembered obstacles."""
        cfg = self.config
        reach = int(math.ceil(cfg.escape_reach / self.res))
        if reach <= 0:
            return
        r0, r1 = max(0, sr - reach), min(self.shape[0], sr + reach + 1)
        c0, c1 = max(0, sc - reach), min(self.shape[1], sc + reach + 1)
        win = (slice(r0, r1), slice(c0, c1))
        yy, xx = np.mgrid[r0:r1, c0:c1]
        within = (yy - sr) ** 2 + (xx - sc) ** 2 <= reach**2
        fits = (
            within
            & self._dynamic_ok[win]
            & (self.wall_distance[win] >= cfg.escape_radius - _EPS)
        )
        if self.allowed is not None:
            fits &= self.allowed[win]
        fits |= ok[win] & within
        labels, _ = ndimage.label(fits, structure=np.ones((3, 3), bool))
        here = labels[sr - r0, sc - c0]
        if here:
            ok[win] |= labels == here

    def plan(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """A path from ``start`` to ``goal`` (map-frame metres).

        Raises :class:`NoPath` when there is none.
        """
        cfg = self.config
        sr, sc = (int(v) for v in self.cell(*start))
        gr, gc = (int(v) for v in self.cell(*goal))
        if not self._in(sr, sc):
            raise NoPath("The robot is outside the map.")
        ok = self.drivable_from(start)
        # A robot parked close to something may turn in place or drive along
        # it or away from it in that tight spot, but not closer to it.
        if not self._in(gr, gc) or not (
            self.traversable[gr, gc]
            or (
                ok[gr, gc] and self.distance[gr, gc] >= self.distance[sr, sc] - self.res
            )
        ):
            raise NoPath(
                "The goal is too close to an obstacle or outside the mapped area."
            )

        H, W = self.shape
        idx = np.arange(H * W).reshape(H, W)
        dist, pred = dijkstra(
            self._graph(ok, self._node_cost()),
            indices=idx[sr, sc],
            return_predecessors=True,
        )
        target = idx[gr, gc]
        if not np.isfinite(dist[target]):
            raise NoPath(NO_PATH)
        cells = _trace(pred, target, idx[sr, sc], W)
        # Shortcuts must keep half the preferred clearance, so a shortened path
        # still keeps to the middle of a corridor. Through a tight stretch a
        # shortcut may not come closer to a wall than the cell path did, so
        # it straightens the cells' steps but stays centred.
        strict = ok & (self.distance > cfg.robot_radius + 0.5 * cfg.clearance)
        path = self._shortcut(cells, ok, strict)
        pts = [tuple(map(float, self.world(r, c))) for r, c in path]
        pts[0] = (float(start[0]), float(start[1]))
        pts[-1] = (float(goal[0]), float(goal[1]))
        return pts

    def _node_cost(self) -> np.ndarray:
        """Cost per metre of driving through each cell."""
        cfg = self.config
        extra = np.clip(
            (cfg.robot_radius + cfg.clearance - self.distance)
            / max(cfg.clearance, 1e-6),
            0,
            1,
        )
        # Tight cells cost extra, and more the closer they are to the hard
        # limit, so a tight path still keeps to the middle of a doorway.
        tight = ~self.roomy
        depth = np.clip(
            (cfg.robot_radius - self.distance)
            / max(cfg.robot_radius - cfg.tight_radius, 1e-6),
            0,
            1,
        )
        node_cost = (
            1.0 + cfg.clearance_cost * extra + cfg.tight_cost * tight * (1.0 + depth)
        )
        # Closer to a mapped wall than the tight limit: only to leave a spot
        # it was parked in (see drivable_from).
        node_cost = node_cost + cfg.escape_cost * (
            self.wall_distance < cfg.tight_radius - _EPS
        )
        if self._layer.any():
            # Closer than the usual room to a remembered obstacle costs
            # extra, more the closer, like a tight doorway.
            room = cfg.robot_radius + cfg.layer_clearance
            close = self.layer_distance < room
            squeeze = np.clip(
                (room - self.layer_distance) / max(room - cfg.layer_tight_radius, 1e-6),
                0,
                1,
            )
            node_cost = node_cost + cfg.layer_cost * close * (1.0 + squeeze)
        return node_cost

    def _graph(self, ok: np.ndarray, node_cost: np.ndarray) -> csr_matrix:
        """The 8-connected graph of the ``ok`` cells, weighted by ``node_cost``."""
        H, W = self.shape
        idx = np.arange(H * W).reshape(H, W)
        rows, cols, weights = [], [], []
        for dr, dc in _NEIGHBOURS:
            src_r = slice(max(0, -dr), H - max(0, dr))
            src_c = slice(max(0, -dc), W - max(0, dc))
            dst_r = slice(max(0, dr), H + min(0, dr) or None)
            dst_c = slice(max(0, dc), W + min(0, dc) or None)
            both = ok[src_r, src_c] & ok[dst_r, dst_c]
            if dr and dc:
                # No cutting corners: a diagonal step needs both cells beside it.
                both &= ok[dst_r, src_c] & ok[src_r, dst_c]
            ia = idx[src_r, src_c][both]
            ib = idx[dst_r, dst_c][both]
            step = math.hypot(dr, dc) * self.res
            ca = node_cost.ravel()[ia]
            cb = node_cost.ravel()[ib]
            rows.append(ia)
            cols.append(ib)
            weights.append(step * 0.5 * (ca + cb))
        return csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(H * W, H * W),
        )

    def blocker(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> Blocker | None:
        """The first of :meth:`blockers`, or None."""
        found = self.blockers(start, goal)
        return found[0] if found else None

    def blockers(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> list[Blocker]:
        """What keeps :meth:`plan` from finding a path: empty when it finds
        one (or the start or goal is off the map).

        Plans again with every cell allowed, at a high cost for the cells a
        path may not use, and lists what keeps that path out of each such
        cell, nearest the start first: the thing that leaves it no room, and
        which layer it comes from. A goal the base doesn't fit at lists what
        crowds the goal.
        """
        sr, sc = (int(v) for v in self.cell(*start))
        gr, gc = (int(v) for v in self.cell(*goal))
        if not (self._in(sr, sc) and self._in(gr, gc)):
            return []
        try:
            self.plan(start, goal)
            return []
        except NoPath:
            pass
        ok = self.drivable_from(start)
        H, W = self.shape
        if not (
            self.traversable[gr, gc]
            or (
                ok[gr, gc] and self.distance[gr, gc] >= self.distance[sr, sc] - self.res
            )
        ):
            return self._why(gr, gc, (sr, sc))
        idx = np.arange(H * W).reshape(H, W)
        # Each cell a path may not use costs as much as a long drive, so the
        # path crosses as few as it can, and going through something costs
        # far more than squeezing past it.
        cost = np.where(ok, self._node_cost(), 1000.0 / self.res)
        cost = np.where(self._blocked(), 20_000.0 / self.res, cost)
        _, pred = dijkstra(
            self._graph(np.ones(self.shape, bool), cost),
            indices=idx[sr, sc],
            return_predecessors=True,
        )
        out: list[Blocker] = []
        seen: set[tuple[str, tuple[float, float]]] = set()
        for r, c in _trace(pred, idx[gr, gc], idx[sr, sc], W):
            if ok[r, c]:
                continue
            for b in self._why(r, c, (sr, sc)):
                if (b.kind, b.point) not in seen:
                    seen.add((b.kind, b.point))
                    out.append(b)
        return out

    def approach(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> tuple[list[tuple[float, float]], list[Blocker]] | None:
        """Where to drive to look at what blocks the way, when :meth:`plan`
        finds no path: the drivable start of the path :meth:`blockers`
        takes (the one that crosses the fewest cells a path may not use),
        up to the last cell it may use before the first it may not, and
        what blocks it there. None when that start is shorter than
        ``start_escape`` (the robot already stands at it), when a path
        exists, or when the start or goal is off the map.

        Seen from closer, a mapped thing that is gone clears
        (:class:`~.stale.StaleCells`) and a remembered one the lidar sees
        through drops, so the plan after it can go on.
        """
        sr, sc = (int(v) for v in self.cell(*start))
        gr, gc = (int(v) for v in self.cell(*goal))
        if not (self._in(sr, sc) and self._in(gr, gc)):
            return None
        try:
            self.plan(start, goal)
            return None
        except NoPath:
            pass
        ok = self.drivable_from(start)
        H, W = self.shape
        idx = np.arange(H * W).reshape(H, W)
        cost = np.where(ok, self._node_cost(), 1000.0 / self.res)
        cost = np.where(self._blocked(), 20_000.0 / self.res, cost)
        _, pred = dijkstra(
            self._graph(np.ones(self.shape, bool), cost),
            indices=idx[sr, sc],
            return_predecessors=True,
        )
        cells = _trace(pred, idx[gr, gc], idx[sr, sc], W)
        if not cells:
            return None
        first = next((i for i, (r, c) in enumerate(cells) if not ok[r, c]), None)
        if first is None:
            return None
        lead = cells[:first]
        if not lead:
            return None
        # Stop where the base can turn on the spot to look: drivable, with
        # room for its corners all round (the planner's lined-up rule doesn't
        # hold once it turns), and not a cell only the start's escape lets it
        # use, so the stop holds when it plans again.
        while len(lead) > 1 and not (
            self.traversable[lead[-1]] and self.roomy[lead[-1]]
        ):
            lead.pop()
        end_r, end_c = lead[-1]
        if math.hypot(end_r - sr, end_c - sc) * self.res < self.config.start_escape:
            return None
        strict = ok & (
            self.distance > self.config.robot_radius + 0.5 * self.config.clearance
        )
        path = self._shortcut(lead, ok, strict)
        pts = [tuple(map(float, self.world(r, c))) for r, c in path]
        pts[0] = (float(start[0]), float(start[1]))
        r, c = cells[first]
        return pts, self._why(r, c, (sr, sc))

    def _near(
        self, mask: np.ndarray, r: int, c: int, reach: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ``mask`` cells within ``reach`` (m) of cell ``(r, c)``: rows,
        columns and centre distances."""
        k = int(math.ceil(reach / self.res)) + 1
        r0, c0 = max(0, r - k), max(0, c - k)
        rows, cols = np.nonzero(mask[r0 : r + k + 1, c0 : c + k + 1])
        rows, cols = rows + r0, cols + c0
        d = np.hypot(rows - r, cols - c) * self.res
        keep = d <= reach + _EPS
        return rows[keep], cols[keep], d[keep]

    def thing(self, label: int) -> tuple[slice, slice, np.ndarray]:
        """The cells of one mapped thing (a :attr:`Blocker.thing`): a window
        of the grid around it and its mask there."""
        labels, _ = self._things()
        rows, cols = np.nonzero(labels == label)
        if not len(rows):
            return slice(0, 0), slice(0, 0), np.zeros((0, 0), bool)
        win = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        return win[0], win[1], labels[win] == label

    def _things(self) -> tuple[np.ndarray, np.ndarray]:
        """The mapped walls as separate things: a label per cell, and each
        label's size in cells."""
        cached = getattr(self, "_things_cache", None)
        if cached is not None and cached[0] is self.walls:
            return cached[1], cached[2]
        labels, n = ndimage.label(self.walls, structure=np.ones((3, 3), bool))
        sizes = np.bincount(labels.ravel(), minlength=n + 1)
        self._things_cache = (self.walls, labels, sizes)
        return labels, sizes

    def _why(self, r: int, c: int, start: tuple[int, int]) -> list[Blocker]:
        """Why a path from the ``start`` cell may not use cell ``(r, c)``:
        each rule it breaks, live obstacles first, then remembered ones,
        then the map."""
        cfg = self.config
        where = tuple(float(v) for v in self.world(r, c))
        if not (self.floor[r, c] or self.walls[r, c]):
            return [Blocker(UNKNOWN, where, where)]  # type: ignore[arg-type]
        if self.allowed is not None and not self.allowed[r, c]:
            return [Blocker(ROUTE, where, where)]  # type: ignore[arg-type]
        near = math.hypot(r - start[0], c - start[1]) * self.res <= cfg.escape_reach
        wall_room = cfg.escape_radius if near else cfg.tight_radius
        out = []
        for kind, mask, room in (
            (LIVE, self._extra, cfg.robot_radius),
            (REMEMBERED, self._layer, self._layer_radius),
        ):
            if not mask.any():
                continue
            rows, cols, d = self._near(mask, r, c, room)
            for i in np.argsort(d, kind="stable"):
                if d[i] <= room:
                    point = tuple(float(v) for v in self.world(rows[i], cols[i]))
                    out.append(Blocker(kind, point, where))  # type: ignore[arg-type]
        # Mapped walls closer than the room, and the things across the
        # narrow spot from them: either may be what is gone. One point per
        # thing, its nearest.
        rows, cols, d = self._near(self.walls, r, c, 2.0 * wall_room)
        # Walls are measured to the edge of their map cell.
        d = np.maximum(d - 0.5 * self.res, 0.0)
        if len(d) and d.min() < wall_room - _EPS:
            labels, sizes = self._things()
            taken: set[int] = set()
            for i in np.argsort(d, kind="stable"):
                label = int(labels[rows[i], cols[i]])
                if label in taken:
                    continue
                taken.add(label)
                point = tuple(float(v) for v in self.world(rows[i], cols[i]))
                out.append(
                    Blocker(MAPPED, point, where, int(sizes[label]), label)  # type: ignore[arg-type]
                )
        # Empty for a cell that is only cut off from a tight start: the cell
        # that cuts it off is listed for itself.
        return out

    def _line_ok(
        self,
        a: tuple[int, int],
        b: tuple[int, int],
        ok: np.ndarray,
        strict: np.ndarray,
        floor: float,
    ) -> bool:
        """Whether the straight line from cell ``a`` to ``b`` is all ``strict``,
        or all ``ok`` and at least ``floor`` from obstacles."""
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
        rr = np.round(np.linspace(a[0], b[0], n)).astype(int)
        cc = np.round(np.linspace(a[1], b[1], n)).astype(int)
        if strict[rr, cc].all():
            return True
        return bool(ok[rr, cc].all() and self.distance[rr, cc].min() >= floor - _EPS)

    def _shortcut(
        self, cells: list[tuple[int, int]], ok: np.ndarray, strict: np.ndarray
    ) -> list[tuple[int, int]]:
        """Join each cell to the farthest one it sees along the path.

        A line sees a cell if it stays on ``strict`` cells, or on ``ok``
        cells no closer to an obstacle than the path between them. The
        search runs forward and stops a metre of path past the last cell in
        sight, so a long path costs a few line checks per cell.
        """
        if len(cells) <= 2:
            return cells
        give_up = max(2, int(math.ceil(1.0 / self.res)))
        out = [cells[0]]
        i = 0
        n = len(cells)
        while i < n - 1:
            best = i + 1
            j = i + 1
            floor = min(self.distance[cells[i]], self.distance[cells[j]])
            while j + 1 < n and j - best < give_up:
                j += 1
                floor = min(floor, self.distance[cells[j]])
                if self._line_ok(cells[i], cells[j], ok, strict, floor):
                    best = j
            out.append(cells[best])
            i = best
        return out


def _wall_distance(
    walls: np.ndarray, k: int, shape: tuple[int, int], resolution: float
) -> np.ndarray:
    """Distance (m) from each planning cell's centre to the nearest occupied
    map cell's edge (``walls``, on the map's grid).

    The distance transform measures between map cell centres. For a point
    on a corner between four map cells, the distance to the nearest
    occupied cell's *square* is the smallest of those four cells' centre
    distances, exactly. With an even ``k`` every planning cell's centre is
    such a corner.
    """
    H, W = shape
    if not walls.any():
        return np.full(shape, np.inf)
    d = ndimage.distance_transform_edt(~walls)
    h, w = d.shape
    pad = np.full((H * k, W * k), np.inf)
    pad[:h, :w] = d
    blocks = pad.reshape(H, k, W, k)
    m = k // 2
    if k % 2 == 0:
        centre = blocks[:, m - 1 : m + 1, :, m - 1 : m + 1].min(axis=(1, 3))
    else:
        # The centre is a map cell's centre: half a cell to its edge.
        centre = np.maximum(blocks[:, m, :, m] - 0.5, 0.0)
    return centre * resolution


def _trace(pred: np.ndarray, target: int, source: int, W: int) -> list[tuple[int, int]]:
    """The cells of Dijkstra's path from ``source`` to ``target``."""
    cells = []
    node = target
    while node >= 0 and node != source:
        cells.append(divmod(int(node), W))
        node = pred[node]
    cells.append(divmod(int(source), W))
    cells.reverse()
    return cells


def path_length(path: list[tuple[float, float]]) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False)))
