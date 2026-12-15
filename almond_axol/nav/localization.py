"""Localize the base on a saved map.

:class:`Localizer` runs :class:`~.odometry.LidarOdometry` for a smooth pose
every frame and registers each scan against the map's 3D cloud to remove the
odometry's drift::

    T_map_base = T_map_odom · T_odom_base

Each scan that matches the map well moves ``T_map_odom`` part of the way
(:attr:`LocalizerConfig.correction_rate`) toward that scan's match. One
scan's match against the map scatters by a centimetre or more, and taking
each one whole made a parked robot's pose (and every map drawn around the
robot) jitter by up to 4 cm per scan. The correction only has to follow the
odometry's slow drift, so it is smoothed; odometry carries the motion. The
first fix, and the first after the robot was lost, are taken whole. When
scans stop matching (the robot was carried somewhere else, or the map is out of
date) the state goes to ``lost`` and navigation stops.

The starting pose comes from :meth:`Localizer.initialize`. It matches the
last :attr:`LocalizerConfig.init_frames` scans stacked together (the Mid-360
fills in its view over about a second), first around a guess (by default
where the robot was last localized, else the map's origin), then over the
whole map: a 2D correlation of the scan's wall-height points against the
map's walls ranks every free cell and heading, and the best few are refined
in 3D. A pose away from the guess wins only by a clear margin.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import correlate
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..lidar.stream import ImuSample, LidarFrame
from ..utils.state_files import secure_atomic_write_json, secure_read_text
from .geometry import Pose2D, inverse, planar_matrix, pose2d, transform_points
from .mapping import FREE, Map, list_maps, map_path, voxel_downsample
from .odometry import LidarOdometry, OdometryConfig, OdometryResult, _gicp

_logger = logging.getLogger(__name__)

OK = "ok"
WEAK = "weak"
LOST = "lost"
INITIALIZING = "initializing"


@dataclass
class LocalizerConfig:
    """Tuning for :class:`Localizer`.

    Attributes:
        map_voxel:     Map cloud spacing used for matching (m).
        max_correspondence: Farthest a point may match (m).
        good_ratio:    Share of a scan's wall-height points that land on the map
                       (within ``score_distance``) for a trusted fix. Floor
                       and ceiling points are left out: every building has
                       them, so they match anywhere.
        lost_ratio:    Below this for ``lost_frames`` frames, the robot is lost.
        score_distance: How close (m) a point must land to the map to count.
        lost_frames:   Consecutive poor frames before ``lost``.
        every:         Register to the map every N frames (odometry fills in).
        search_radius: How far from the guess :meth:`Localizer.initialize`
                       looks (m).
        search_step:   Spacing of the position search (m).
        yaw_steps:     Headings tried when the heading is unknown.
        init_frames:   Recent scans stacked for :meth:`Localizer.initialize`.
        global_search: Search the whole map when no good match is found near
                       the guess.
        global_resolution: Cell size of the whole-map search (m).
        global_yaw_step: Heading spacing of the whole-map search (deg).
        global_range:  Scan points farther than this are left out of the
                       whole-map search (m).
        global_candidates: Best whole-map poses refined in 3D.
        wall_sigma:    How quickly a point's score falls off with its
                       distance from a wall in the whole-map search (m).
        global_margin: How much better a match away from the guess must
                       score to be taken over the one near it.
        correction_rate: Share of the way each matched scan moves the map
                       correction toward its match (1 takes every match
                       whole). 0.1 at 10 scans per second settles in about a
                       second.
    """

    map_voxel: float = 0.1
    max_correspondence: float = 0.6
    good_ratio: float = 0.60
    lost_ratio: float = 0.35
    score_distance: float = 0.15
    lost_frames: int = 10
    every: int = 1
    search_radius: float = 1.0
    search_step: float = 0.5
    yaw_steps: int = 12
    threads: int = 4
    init_frames: int = 10
    global_search: bool = True
    global_resolution: float = 0.1
    global_yaw_step: float = 5.0
    global_range: float = 12.0
    global_candidates: int = 8
    wall_sigma: float = 0.15
    global_margin: float = 0.05
    correction_rate: float = 0.1


@dataclass
class Fix:
    """The localizer's answer for one frame.

    ``residual`` and ``residual_yaw`` (m, rad) are how far this scan's own
    match against the map lies from ``pose``, the smoothed pose. They are
    None when the frame wasn't matched against the map.
    """

    stamp: float
    pose: np.ndarray  # T_map_base
    state: str
    match_ratio: float
    odometry: OdometryResult
    residual: float | None = None
    residual_yaw: float | None = None

    @property
    def pose2d(self) -> Pose2D:
        return pose2d(self.pose)


class Localizer:
    def __init__(
        self,
        nav_map: Map,
        t_base_lidar: np.ndarray,
        config: LocalizerConfig | None = None,
        odometry: OdometryConfig | None = None,
    ) -> None:
        self.sg = _gicp()
        self.config = config or LocalizerConfig()
        self.odometry = LidarOdometry(t_base_lidar, odometry)
        self._field: tuple[np.ndarray, np.ndarray, float, float] | None = None
        self.use_map(self.prepare_map(nav_map))
        self.t_map_odom = np.eye(4)
        self.state = INITIALIZING
        self._poor = 0
        self._frames = 0
        self.last: Fix | None = None
        # (T_odom_base, points in the base frame) of the latest scans.
        self._recent: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=max(self.config.init_frames, 1)
        )

    # -- the map -------------------------------------------------------

    def prepare_map(self, nav_map: Map) -> MapIndex:
        """Everything matching needs from ``nav_map``. Safe on any thread."""
        cloud = nav_map.cloud.astype(np.float64)
        target, tree = self.sg.preprocess_points(
            cloud,
            downsampling_resolution=self.config.map_voxel,
            num_neighbors=10,
            num_threads=self.config.threads,
        )
        # Wall-height map points, for scoring a match (see LocalizerConfig).
        band = cloud[(cloud[:, 2] > 0.3) & (cloud[:, 2] < 2.0)]
        band = band if len(band) else cloud
        return MapIndex(nav_map, target, tree, band, cKDTree(band))

    def use_map(self, index: MapIndex) -> None:
        """Localize on another version of the map from the next frame on.

        The new map must share the old one's frame (an update of it): the
        pose carries on as it was, with no jump. Call it on the thread that
        calls :meth:`update`; :meth:`prepare_map` does the slow part anywhere.
        """
        self.map = index.map
        self.target, self.tree = index.target, index.tree
        self._band, self._structure = index.band, index.structure
        self._field = None

    @property
    def scans(self) -> int:
        """Recent scans ready to stack for :meth:`initialize`."""
        return len(self._recent)

    def guess(self) -> Pose2D:
        """Where to look first: the last localized pose, else the map's origin."""
        return load_last_pose(self.map.name) or self.map.start

    def observe(
        self, frame: LidarFrame, imu: list[ImuSample] | None = None
    ) -> OdometryResult:
        """Track one frame with odometry only, and keep it for :meth:`initialize`."""
        odo = self.odometry.update(frame, imu)
        self._remember(odo)
        return odo

    def _remember(self, odo: OdometryResult) -> None:
        if len(odo.points):
            self._recent.append((odo.pose.copy(), np.asarray(odo.points, np.float64)))

    def _stacked(self, odo: OdometryResult) -> np.ndarray:
        """The recent scans in the current base frame."""
        to_base = inverse(odo.pose)
        clouds = [transform_points(to_base @ pose, pts) for pose, pts in self._recent]
        if len(clouds) <= 1:
            return np.asarray(odo.points, np.float64)
        return voxel_downsample(np.concatenate(clouds), 0.05).astype(np.float64)

    # -- matching ------------------------------------------------------

    def _source(self, points_base: np.ndarray):
        src, _ = self.sg.preprocess_points(
            points_base.astype(np.float64),
            downsampling_resolution=max(self.config.map_voxel * 2, 0.2),
            num_neighbors=10,
            num_threads=self.config.threads,
        )
        return src

    def match(
        self, source, guess: np.ndarray, max_corr: float | None = None, iters: int = 30
    ):
        res = self.sg.align(
            self.target,
            source,
            self.tree,
            guess,
            registration_type="GICP",
            max_correspondence_distance=max_corr or self.config.max_correspondence,
            num_threads=self.config.threads,
            max_iterations=iters,
        )
        ratio = res.num_inliers / max(source.size(), 1)
        return res.T_target_source, ratio, bool(res.converged)

    def score(
        self,
        t_map_base: np.ndarray,
        points_base: np.ndarray,
        distance: float | None = None,
    ) -> float:
        """Share of the scan's wall-height points within ``score_distance`` of the map."""
        z = points_base[:, 2]
        pts = points_base[(z > 0.3) & (z < 2.0)]
        if len(pts) < 50:
            return 0.0
        if len(pts) > 2000:
            pts = pts[:: len(pts) // 2000]
        d, _ = self._structure.query(
            transform_points(t_map_base, pts.astype(np.float64)),
            distance_upper_bound=distance or self.config.score_distance,
        )
        return float(np.isfinite(d).mean())

    def _state_for(self, score: float) -> str:
        cfg = self.config
        return (
            OK if score >= cfg.good_ratio else WEAK if score >= cfg.lost_ratio else LOST
        )

    # -- start ---------------------------------------------------------

    def initialize(
        self,
        frame: LidarFrame,
        imu: list[ImuSample] | None = None,
        guess: Pose2D | None = None,
        *,
        know_heading: bool = False,
    ) -> Fix:
        """Find the robot on the map from one scan (it should be still).

        Searches positions within :attr:`LocalizerConfig.search_radius` of
        ``guess`` and, unless ``know_heading``, every
        360/:attr:`~LocalizerConfig.yaw_steps` degrees of heading. Returns a
        fix whose ``state`` is ``ok`` when the best match is trustworthy.
        """
        guess = guess or self.guess()
        odo = self.observe(frame, imu)
        # The odometry frame is levelled from the IMU; keep that roll/pitch.
        level = odo.pose.copy()
        level[:3, 3] = 0.0
        pts = self._stacked(odo)
        best = self.locate(pts if len(pts) else frame.xyz, level, guess, know_heading)
        t_map_base, ratio = best
        self.t_map_odom = t_map_base @ inverse(odo.pose)
        self.state = self._state_for(ratio)
        self._poor = 0
        fix = Fix(odo.stamp, t_map_base, self.state, ratio, odo)
        self.last = fix
        _logger.info(
            "localized at %s (match %.0f%%, %s)", fix.pose2d, ratio * 100, self.state
        )
        return fix

    def locate(
        self,
        pts: np.ndarray,
        level: np.ndarray,
        guess: Pose2D | None = None,
        know_heading: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Where scan ``pts`` (base frame) was taken on the map, and how well
        it matches (see :meth:`score`). Doesn't change the localizer.

        ``level`` is the base's orientation with roll and pitch from the IMU
        (any heading, no translation); a candidate pose is ``planar_matrix(x,
        y, yaw) @ level``. The search is :meth:`initialize`'s: around
        ``guess`` (default :meth:`guess`), then over the whole map.
        """
        cfg = self.config
        guess = guess or self.guess()
        pts = np.asarray(pts, np.float64)
        source = self._source(pts)
        yaws = (
            [guess.yaw]
            if know_heading
            else [
                guess.yaw + 2 * math.pi * k / cfg.yaw_steps
                for k in range(cfg.yaw_steps)
            ]
        )
        n = int(round(cfg.search_radius / cfg.search_step))
        offsets = [
            (dx * cfg.search_step, dy * cfg.search_step)
            for dx in range(-n, n + 1)
            for dy in range(-n, n + 1)
            if math.hypot(dx, dy) <= n + 1e-9
        ]
        # Coarse pass: a thinned scan, a few iterations from every candidate,
        # ranked with a loose score. Then refine the best few properly.
        coarse, _ = self.sg.preprocess_points(
            pts, downsampling_resolution=0.5, num_neighbors=10, num_threads=cfg.threads
        )
        ranked = []
        for yaw in yaws:
            for dx, dy in offsets:
                init = planar_matrix(guess.x + dx, guess.y + dy, yaw) @ level
                t, _, _ = self.match(coarse, init, max_corr=1.5, iters=10)
                ranked.append((self.score(t, pts, distance=0.3), t))
        ranked.sort(key=lambda item: -item[0])
        best = (np.eye(4), -1.0)
        for _, t in ranked[:3]:
            best = max(best, self._refine(source, t, pts), key=lambda b: b[1])
        if cfg.global_search:
            # Look everywhere too: a similar-looking spot near the guess can
            # match well. A pose elsewhere wins only by a clear margin, since
            # the robot is usually where it was left.
            near = best
            for x, y, yaw in self.global_candidates(transform_points(level, pts)):
                init = planar_matrix(x, y, yaw) @ level
                t, _, _ = self.match(coarse, init, max_corr=1.5, iters=10)
                t, s = self._refine(source, t, pts)
                far = np.linalg.norm(t[:2, 3] - near[0][:2, 3]) > 0.5
                if s > best[1] and (not far or s > near[1] + cfg.global_margin):
                    best = (t, s)
        return best

    def _refine(
        self, source, t: np.ndarray, pts: np.ndarray
    ) -> tuple[np.ndarray, float]:
        t, _, _ = self.match(source, t, max_corr=1.0, iters=20)
        t, _, _ = self.match(source, t, iters=40)
        return t, self.score(t, pts)

    def _wall_field(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """How close each cell is to a wall (1 on one), and where the robot fits.

        At :attr:`LocalizerConfig.global_resolution`, over the map's grid.
        Built once, on the first whole-map search.
        """
        if self._field is None:
            cfg = self.config
            grid = self.map.grid
            res = cfg.global_resolution
            ox, oy = grid.origin_x, grid.origin_y
            h = max(int(math.ceil(grid.shape[0] * grid.resolution / res)), 1)
            w = max(int(math.ceil(grid.shape[1] * grid.resolution / res)), 1)
            walls = np.zeros((h, w), bool)
            rows = np.floor((self._band[:, 1] - oy) / res).astype(int)
            cols = np.floor((self._band[:, 0] - ox) / res).astype(int)
            inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
            walls[rows[inside], cols[inside]] = True
            d = distance_transform_edt(~walls) * res if walls.any() else np.inf
            field = np.exp(-0.5 * (np.asarray(d) / cfg.wall_sigma) ** 2)
            # Candidate cells: free space on the map's grid.
            cy, cx = np.mgrid[0:h, 0:w]
            gr, gc = grid.to_cell(ox + (cx + 0.5) * res, oy + (cy + 0.5) * res)
            ok = grid.inside(gr, gc)
            free = np.zeros((h, w), bool)
            free[ok] = grid.data[gr[ok], gc[ok]] == FREE
            self._field = (
                np.broadcast_to(field, (h, w)).astype(np.float32),
                free,
                ox,
                oy,
            )
        return self._field

    def global_candidates(
        self, points_level: np.ndarray
    ) -> list[tuple[float, float, float]]:
        """The best ``(x, y, yaw)`` on the whole map for a levelled scan.

        ``points_level`` is the scan in a frame with the base's roll and pitch
        (and any heading) taken out; a candidate pose is then
        ``planar_matrix(x, y, yaw) @ level``. Each free cell and heading is
        scored by how close the scan's wall-height points land to the map's
        walls, as one FFT correlation per heading.
        """
        cfg = self.config
        field, free, ox, oy = self._wall_field()
        if not free.any():
            return []
        res = cfg.global_resolution
        z = points_level[:, 2]
        flat = points_level[(z > 0.3) & (z < 2.0), :2]
        flat = flat[np.hypot(flat[:, 0], flat[:, 1]) < cfg.global_range]
        if len(flat) < 50:
            return []
        # One point per cell, so dense nearby walls don't outvote the rest.
        flat = np.unique(np.round(flat / res), axis=0) * res
        r = int(math.ceil(cfg.global_range / res)) + 1
        found: list[tuple[float, float, float, float]] = []
        per_yaw = max(cfg.global_candidates * 3, 10)
        for yaw in np.arange(0.0, 2 * math.pi, math.radians(cfg.global_yaw_step)):
            score = wall_scores(field, flat, float(yaw), res, r)
            score = np.where(free, score, -np.inf).ravel()
            k = min(per_yaw, score.size)
            for i in np.argpartition(-score, k - 1)[:k]:
                if np.isfinite(score[i]):
                    row, col = divmod(int(i), field.shape[1])
                    x = ox + (col + 0.5) * res
                    y = oy + (row + 0.5) * res
                    found.append((float(score[i]) / len(flat), x, y, float(yaw)))
        found.sort(key=lambda f: -f[0])
        picked: list[tuple[float, float, float]] = []
        for _, x, y, yaw in found:
            if all(
                math.hypot(x - px, y - py) > 0.5
                or abs(math.remainder(yaw - pyaw, 2 * math.pi)) > math.radians(20)
                for px, py, pyaw in picked
            ):
                picked.append((x, y, yaw))
                if len(picked) >= cfg.global_candidates:
                    break
        return picked

    def set_pose(self, pose: Pose2D) -> None:
        """Declare where the robot is now (operator override)."""
        current = self.odometry.pose
        level = current.copy()
        level[:3, 3] = 0.0
        level = planar_matrix(0, 0, -pose2d(current).yaw) @ level
        self.t_map_odom = (
            planar_matrix(pose.x, pose.y, pose.yaw) @ level @ inverse(current)
        )
        self.state = WEAK
        self._poor = 0

    # -- tracking ------------------------------------------------------

    def update(
        self,
        frame: LidarFrame,
        imu: list[ImuSample] | None = None,
        prior: np.ndarray | None = None,
    ) -> Fix:
        cfg = self.config
        odo = self.odometry.update(frame, imu, prior)
        self._remember(odo)
        self._frames += 1
        predicted = self.t_map_odom @ odo.pose
        ratio = self.last.match_ratio if self.last else 0.0
        matched: np.ndarray | None = None
        if self._frames % max(cfg.every, 1) == 0 and len(odo.points) >= 100:
            source = self._source(odo.points)
            t, _, converged = self.match(source, predicted)
            matched = t if converged else None
            ratio = self.score(t, odo.points)
            jump = np.linalg.norm(t[:2, 3] - predicted[:2, 3])
            if converged and ratio >= cfg.lost_ratio and jump < 1.0:
                rate = 1.0 if self.state == LOST else cfg.correction_rate
                self.t_map_odom = blend_pose(
                    self.t_map_odom, t @ inverse(odo.pose), rate
                )
            if ratio >= cfg.good_ratio:
                self._poor = 0
                self.state = OK
            elif ratio >= cfg.lost_ratio:
                self._poor = 0
                self.state = WEAK if self.state != LOST else LOST
            else:
                self._poor += 1
                if self._poor >= cfg.lost_frames:
                    self.state = LOST
        pose = self.t_map_odom @ odo.pose
        fix = Fix(odo.stamp, pose, self.state, ratio, odo)
        if matched is not None:
            gap = inverse(pose) @ matched
            fix.residual = float(np.hypot(gap[0, 3], gap[1, 3]))
            fix.residual_yaw = float(abs(math.atan2(gap[1, 0], gap[0, 0])))
        self.last = fix
        return fix


def blend_pose(current: np.ndarray, target: np.ndarray, rate: float) -> np.ndarray:
    """Move a rigid transform ``rate`` of the way toward another (1 returns ``target``)."""
    if rate >= 1.0:
        return target.copy()
    delta = target @ inverse(current)
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(
        Rotation.from_matrix(delta[:3, :3]).as_rotvec() * rate
    ).as_matrix()
    step[:3, 3] = delta[:3, 3] * rate
    return step @ current


def wall_scores(
    field: np.ndarray, points: np.ndarray, yaw: float, res: float, reach: int
) -> np.ndarray:
    """Score a 2D scan at every cell of ``field`` for one heading.

    ``score[row, col]`` sums ``field`` under each of ``points`` (``(n, 2)``,
    metres) turned by ``yaw`` and placed with the robot at that cell's
    centre. Points farther than ``reach`` cells are dropped. One FFT
    correlation does every cell at once.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    ix = np.round((c * points[:, 0] - s * points[:, 1]) / res).astype(int)
    iy = np.round((s * points[:, 0] + c * points[:, 1]) / res).astype(int)
    keep = (np.abs(ix) <= reach) & (np.abs(iy) <= reach)
    kernel = np.zeros((2 * reach + 1, 2 * reach + 1), np.float32)
    np.add.at(kernel, (iy[keep] + reach, ix[keep] + reach), 1.0)
    return correlate(field, kernel, mode="same", method="fft")


@dataclass
class MapIndex:
    """A map ready to match against (see :meth:`Localizer.prepare_map`)."""

    map: Map
    target: object
    tree: object
    band: np.ndarray
    structure: cKDTree


# -- remembering where the robot was -----------------------------------------


def _last_pose_path(map_name: str):
    return map_path(map_name) / "last_pose.json"


def save_last_pose(map_name: str, pose: Pose2D) -> None:
    try:
        secure_atomic_write_json(_last_pose_path(map_name), pose.as_dict())
    except (OSError, ValueError):
        _logger.debug("could not save the last pose", exc_info=True)


def load_last_pose(map_name: str) -> Pose2D | None:
    try:
        p = _last_pose_path(map_name)
        if not p.exists():
            return None
        d = json.loads(secure_read_text(p))
        return Pose2D(float(d["x"]), float(d["y"]), float(d["yaw"]))
    except (OSError, ValueError, KeyError):
        return None


# -- which saved map is the robot on? -----------------------------------------

#: Share of wall-height points that must land on a saved map for
#: :func:`find_map` to take it: stricter than a trusted fix
#: (:attr:`LocalizerConfig.good_ratio`), since a wrong map is worse than none.
FIND_MAP_RATIO = 0.7
#: How long (s) :func:`find_map` keeps trying maps.
FIND_MAP_BUDGET_S = 20.0


@dataclass
class MapMatch:
    """A saved map the robot is on, from :func:`find_map`."""

    name: str
    #: ``T_map_base`` when the scans were taken.
    pose: np.ndarray
    #: The match's score (see :meth:`Localizer.score`).
    match: float


def maps_by_use() -> list[str]:
    """Saved maps, the one localized on most recently first."""

    def last_used(name: str) -> float:
        try:
            return _last_pose_path(name).stat().st_mtime
        except (OSError, ValueError):
            return 0.0

    return sorted(list_maps(), key=lambda name: (-last_used(name), name))


def find_map(
    points_base: np.ndarray,
    level: np.ndarray,
    t_base_lidar: np.ndarray,
    names: Iterable[str] | None = None,
    *,
    min_match: float = FIND_MAP_RATIO,
    budget_s: float = FIND_MAP_BUDGET_S,
    load: Callable[[str], Map] = Map.load,
    localizer: Callable[[Map, np.ndarray], Localizer] = Localizer,
    stop: Callable[[], bool] = lambda: False,
    scores: dict[str, float] | None = None,
) -> MapMatch | None:
    """The saved map the robot is on, from a scan, or None.

    ``points_base`` is about a second of scans stacked in the base frame and
    ``level`` the base's IMU-levelled orientation (see :meth:`Localizer.locate`).
    Each map (``names``, default :func:`maps_by_use`) is searched around
    where the robot was last on it and then whole; the best match at or above
    ``min_match`` wins. Stops trying more maps after ``budget_s`` or once
    ``stop()`` is true. ``scores`` is filled with each tried map's score, so
    a caller can say how close a search that found nothing came.
    """
    start = time.monotonic()
    best: MapMatch | None = None
    for name in maps_by_use() if names is None else names:
        if stop() or time.monotonic() - start > budget_s:
            break
        try:
            loc = localizer(load(name), t_base_lidar)
            pose, score = loc.locate(points_base, level)
        except Exception:  # noqa: BLE001 - a broken map is skipped
            _logger.warning("could not try map %s", name, exc_info=True)
            continue
        _logger.info("map %s matches %.0f%%", name, score * 100)
        if scores is not None:
            scores[name] = float(score)
        if score >= min_match and (best is None or score > best.match):
            best = MapMatch(name, np.asarray(pose, float), float(score))
    return best
