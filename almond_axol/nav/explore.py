"""Short moves that help a lost robot find itself on the map.

When searching the saved map and a turn in place don't find the robot
(:meth:`~.session.NavSession.find`), it drives a few short moves and searches
again after each one. Where it is on the saved map is unknown, so it steers
only by what the lidar showed it lately: :class:`LocalView` keeps that, in the
odometry frame of one odometry run (see
:attr:`~.odometry.OdometryResult.epoch`), and :func:`choose_move` picks the
next move from it.

A move must have room: the floor along it must have been seen, and nothing
seen may lie within the obstacle monitor's stop zone of the base along the
whole move, with the distance the base needs to stop. Of the moves that
qualify it prefers

- open directions: a long clear way ahead, and long views to the sides of it,
  where moving shows more of the room;
- new viewpoints: away from every spot it already searched from. A move
  that ends near one isn't made at all.

Every move stays within :attr:`ExploreConfig.reach` of where the first one
started.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import Pose2D, pose2d
from .safety import SafetyConfig


@dataclass
class ExploreConfig:
    """Tuning for the moves a lost robot makes to find itself.

    Attributes:
        moves:     Most moves before it gives up. One more is allowed to
                   check a match found on the last one.
        step:      Longest move (m).
        min_step:  Shortest move worth making (m).
        reach:     Every move ends within this of where the first started (m).
        min_new:   Every move ends at least this far from each spot it
                   searched from (m): nearer, it sees nothing new.
        speed:     Driving speed (m/s).
        look_turn: Turn in place after each move, to see more around (rad).
        headings:  Directions tried around the robot.
        view_range: Views longer than this count as fully open (m).
        timeout:   Most time the moves may take in all (s).
    """

    moves: int = 4
    step: float = 0.5
    min_step: float = 0.3
    reach: float = 1.5
    min_new: float = 0.25
    speed: float = 0.15
    look_turn: float = math.pi / 2
    headings: int = 24
    view_range: float = 4.0
    timeout: float = 180.0


@dataclass
class Move:
    """One move :func:`choose_move` picked."""

    #: Direction of travel in the odometry frame (rad).
    heading: float
    #: How far to go (m).
    distance: float
    #: Turn to face the direction first. Otherwise it moves sideways
    #: (the base has omni wheels), where it has no room to turn.
    face: bool
    #: How far it could go along it before the obstacle monitor would stop
    #: it (m).
    clear: float
    score: float


class _Cells:
    """A growing set of occupied 2D cells, :attr:`voxel` apart."""

    _BIAS = 1 << 30

    def __init__(self, voxel: float) -> None:
        self.voxel = voxel
        self._keys: set[int] = set()
        self._parts: list[np.ndarray] = []
        self._all: np.ndarray | None = None

    def clear(self) -> None:
        self._keys.clear()
        self._parts = []
        self._all = None

    def add(self, xy: np.ndarray) -> None:
        if not len(xy):
            return
        cells = np.floor(xy / self.voxel).astype(np.int64) + self._BIAS
        keys = np.unique((cells[:, 0] << 31) | cells[:, 1])
        new = [k for k in keys.tolist() if k not in self._keys]
        if not new:
            return
        self._keys.update(new)
        k = np.asarray(new, np.int64)
        idx = np.stack([k >> 31, k & ((1 << 31) - 1)], axis=1) - self._BIAS
        self._parts.append((idx + 0.5) * self.voxel)
        self._all = None

    def points(self) -> np.ndarray:
        if self._all is None:
            self._all = np.concatenate(self._parts) if self._parts else np.zeros((0, 2))
            self._parts = [self._all] if len(self._all) else []
        return self._all


class LocalView:
    """What the lidar showed around the robot lately, in the odometry frame.

    Keeps the points the base could hit (``obstacles``) and every return
    (``seen``: something was seen there, so the way to it was open at the
    ray's height), thinned to :attr:`voxel`, from a scan each time the base
    moved or turned a little. Points of another odometry run don't line up,
    so a new epoch starts it over.
    """

    def __init__(
        self,
        safety: SafetyConfig | None = None,
        *,
        voxel: float = 0.05,
        every_m: float = 0.1,
        every_rad: float = math.radians(5.0),
    ) -> None:
        self.safety = safety or SafetyConfig()
        self.voxel = voxel
        self.every_m = every_m
        self.every_rad = every_rad
        self.epoch: int | None = None
        self.scans = 0
        self._hits = _Cells(voxel)
        self._seen = _Cells(voxel)
        self._last: Pose2D | None = None

    def clear(self) -> None:
        self._hits.clear()
        self._seen.clear()
        self._last = None
        self.scans = 0

    def add(self, t_odom_base: np.ndarray, level_base: np.ndarray, epoch: int) -> bool:
        """Keep one scan: ``level_base`` is base-frame x, y and height above
        the floor. Returns True when the epoch changed and the view started
        over."""
        restarted = self.epoch is not None and epoch != self.epoch
        if epoch != self.epoch:
            self.clear()
            self.epoch = epoch
        pose = pose2d(t_odom_base)
        last = self._last
        if last is not None:
            moved = math.hypot(pose.x - last.x, pose.y - last.y)
            turned = abs(math.remainder(pose.yaw - last.yaw, 2 * math.pi))
            if moved < self.every_m and turned < self.every_rad:
                return restarted
        pts = np.asarray(level_base, np.float64).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if not len(pts):
            return restarted
        self._last = pose
        self.scans += 1
        cfg = self.safety
        z = pts[:, 2]
        band = (z >= cfg.band_low) & (z <= cfg.band_high)
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        xy = np.stack(
            [
                pose.x + c * pts[:, 0] - s * pts[:, 1],
                pose.y + s * pts[:, 0] + c * pts[:, 1],
            ],
            axis=1,
        )
        self._hits.add(xy[band])
        self._seen.add(xy)
        return restarted

    def _points(self) -> tuple[np.ndarray, np.ndarray]:
        return self._hits.points(), self._seen.points()

    @property
    def obstacles(self) -> np.ndarray:
        """``(n, 2)`` odometry-frame points the base could hit."""
        return self._points()[0]

    @property
    def seen(self) -> np.ndarray:
        """``(n, 2)`` odometry-frame points of every return."""
        return self._points()[1]

    def obstacles_base(self, pose: Pose2D, height: float = 0.5) -> np.ndarray:
        """The obstacles in the base frame at ``pose`` (odometry frame), as
        ``(n, 3)`` points ``height`` above the floor, for the obstacle
        monitor."""
        pts = self.obstacles
        if not len(pts):
            return np.zeros((0, 3))
        dx, dy = pts[:, 0] - pose.x, pts[:, 1] - pose.y
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        out = np.empty((len(pts), 3))
        out[:, 0] = c * dx + s * dy
        out[:, 1] = -s * dx + c * dy
        out[:, 2] = height
        return out


def _extents(rel: float, safety: SafetyConfig) -> tuple[float, float]:
    """How far the footprint reaches ahead along a direction ``rel`` (rad,
    base frame) and to either side of it, as the obstacle monitor measures."""
    ux, uy = math.cos(rel), math.sin(rel)
    reach = abs(safety.half_length * ux) + abs(safety.half_width * uy)
    width = abs(safety.half_length * uy) + abs(safety.half_width * ux)
    return reach, width


def clear_along(
    view: LocalView,
    here: Pose2D,
    heading: float,
    rel: float,
    safety: SafetyConfig,
    speed: float,
) -> tuple[float, float]:
    """How far the base at ``here`` can move along ``heading`` (odometry
    frame) with its body turned ``rel`` from it, before the obstacle monitor
    would stop it: ``(clear, seen)``.

    ``clear`` is the way to the first obstacle in the swept corridor, less the
    stop margin and the distance the base needs to stop at ``speed``.
    ``seen`` is how far along the corridor the lidar saw floor or anything
    else, less the stop margin. Something within the stop zone beside the
    base, not behind it, makes ``clear`` negative.
    """
    reach, width = _extents(rel, safety)
    ux, uy = math.cos(heading), math.sin(heading)
    lane = width + safety.stop_margin
    hits = view.obstacles
    clear = math.inf
    if len(hits):
        dx, dy = hits[:, 0] - here.x, hits[:, 1] - here.y
        along = dx * ux + dy * uy
        across = -dx * uy + dy * ux
        ahead = (np.abs(across) <= lane) & (along > -reach)
        if ahead.any():
            clear = float(along[ahead].min()) - reach
    clear -= safety.stop_margin + speed * safety.stop_time
    seen = view.seen
    far = 0.0
    if len(seen):
        dx, dy = seen[:, 0] - here.x, seen[:, 1] - here.y
        along = dx * ux + dy * uy
        across = -dx * uy + dy * ux
        lane_seen = (np.abs(across) <= width) & (along > 0)
        if lane_seen.any():
            far = float(along[lane_seen].max())
    return clear, far - reach - safety.stop_margin


def _view(view: LocalView, here: Pose2D, heading: float, cfg: ExploreConfig) -> float:
    """How open the view is around ``heading`` from ``here``: the mean, over
    directions up to 45 degrees either side, of the farthest return within
    7.5 degrees of each (capped at :attr:`ExploreConfig.view_range`), as a
    share of that range."""
    seen = view.seen
    if not len(seen):
        return 0.0
    dx, dy = seen[:, 0] - here.x, seen[:, 1] - here.y
    rng = np.hypot(dx, dy)
    bearing = np.arctan2(dy, dx)
    total = 0.0
    offsets = np.radians([-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0])
    for off in offsets:
        gap = np.abs(np.remainder(bearing - heading - off + math.pi, 2 * math.pi))
        near = np.abs(gap - math.pi) <= math.radians(7.5)
        if near.any():
            total += min(float(rng[near].max()), cfg.view_range)
    return total / (len(offsets) * cfg.view_range)


def _within(
    start: tuple[float, float], here: Pose2D, heading: float, reach: float
) -> float:
    """How far along ``heading`` from ``here`` stays within ``reach`` of ``start``."""
    ux, uy = math.cos(heading), math.sin(heading)
    px, py = here.x - start[0], here.y - start[1]
    b = px * ux + py * uy
    c = px * px + py * py - reach * reach
    disc = b * b - c
    if disc < 0.0:
        return 0.0
    return max(0.0, -b + math.sqrt(disc))


def choose_move(
    view: LocalView,
    here: Pose2D,
    *,
    start: tuple[float, float],
    visited: list[tuple[float, float]],
    can_turn: bool,
    config: ExploreConfig | None = None,
    safety: SafetyConfig | None = None,
    avoid: list[float] | None = None,
) -> Move | None:
    """The next move for a lost robot at ``here`` (odometry frame), or None
    when none has room. See the module docs.

    ``start`` is where the first move began and ``visited`` every spot it
    searched from. Without ``can_turn`` it only moves within 45 degrees of
    the way it faces, sideways if need be. ``avoid`` lists headings (rad)
    that were tried from here and stopped.
    """
    cfg = config or ExploreConfig()
    safety = safety or SafetyConfig()
    avoid = avoid or []
    best: Move | None = None
    for k in range(cfg.headings):
        heading = math.remainder(2 * math.pi * k / cfg.headings, 2 * math.pi)
        turn = math.remainder(heading - here.yaw, 2 * math.pi)
        if any(
            abs(math.remainder(heading - a, 2 * math.pi)) < math.radians(20.0)
            for a in avoid
        ):
            continue
        if can_turn:
            rel = 0.0
        elif abs(turn) <= math.radians(45.0):
            rel = turn
        else:
            continue
        clear, seen = clear_along(view, here, heading, rel, safety, cfg.speed)
        room = min(clear, seen, _within(start, here, heading, cfg.reach))
        distance = min(cfg.step, room)
        if distance < cfg.min_step:
            continue
        ex = here.x + distance * math.cos(heading)
        ey = here.y + distance * math.sin(heading)
        new = (
            min(math.hypot(ex - vx, ey - vy) for vx, vy in visited)
            if visited
            else cfg.step
        )
        if new < cfg.min_new:
            continue
        score = (
            min(clear, cfg.view_range) / cfg.view_range
            + _view(view, here, heading, cfg)
            + min(new / cfg.step, 1.0)
            # Of two alike, the one it turns less for.
            - 0.05 * abs(turn) / math.pi
        )
        if best is None or score > best.score:
            best = Move(heading, distance, can_turn, clear, score)
    return best
