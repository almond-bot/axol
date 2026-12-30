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

Until a match is good enough the localizer isn't localized, and keeps
looking by itself: :meth:`Localizer.update` runs :meth:`Localizer.search` on
the recent scans, with growing waits between searches and more effort in each
of the first few, until one finds the robot. One bar decides
everywhere (here, choosing a map, finding which map the robot is on, finding
the robot again): :data:`MATCH_RATIO` of the scan on the map, and no other
place on the map scoring about as well (:data:`MATCH_MARGIN`).

A search ranks every free cell and heading of the map by a 2D correlation of
the scan's wall-height points with the map's walls, then registers the best
ones in 3D, with the guess (where the robot was last) and the best pose's
counterparts turned by 90 and 180 degrees: rooms look alike turned around. It
leaves out what is within :attr:`LocalizerConfig.near_clutter` of the robot:
people, carts and the robot's own arms are not on the map, hide what is, and
made the true pose score below one turned around.

Tracking is more lenient than finding (people walk by), but when the match
stays under the bar for some seconds a search checks the whole map in the
background, and the localizer moves to a clearly better place if there is one.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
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

#: Share of a scan's wall-height points that must land on a saved map for the
#: robot to count as found on it. Used by everything that matches a map.
MATCH_RATIO = 0.80
#: The same when the robot sees only what is right by it. People standing around
#: it can line up with walls somewhere on the map: on real scans such wrong
#: poses reached 89%, and the right ones with nobody there mostly score 97%.
#: With a clear view no wrong pose reached 75%.
MATCH_RATIO_NEAR = 0.95
#: How much better a match must score than the best one anywhere else on the
#: map: nearer than this, the two places can't be told apart. A match that
#: leaves little of the scan unexplained needs less (see :func:`match_margin`).
MATCH_MARGIN = 0.05


def match_margin(score: float) -> float:
    """How far a match of ``score`` must lead the best one elsewhere.

    Half of what the match leaves unexplained, so the other place leaves at
    least half as much again: 100% against 96% is clear, 82% against 79% is
    not. At most :data:`MATCH_MARGIN`, and at least 1%.
    """
    return min(MATCH_MARGIN, max(0.01, 0.5 * (1.0 - score)))


# One long-lived thread for every search: small_gicp's OpenMP runtime can crash
# on macOS when a new thread starts parallel work after an earlier one exited.
_SEARCH_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="map-search")


# Seconds between INFO lines about searches that fall short, after the first
# few (each of those is logged): a robot that isn't found says why in the log
# at least this often.
_MISS_LOG_EVERY = 60.0

# Iterations a search runs in one call to small_gicp (see Localizer._register).
_SEARCH_STEP = 2


@dataclass(frozen=True)
class SearchPlan:
    """How hard one search looks (see :meth:`Localizer.search`)."""

    yaw_step: float  # heading spacing of the whole-map ranking (deg)
    candidates: int  # ranked poses registered roughly
    refine: int  # best of those registered fully


#: Searches in a row use these in order, then keep to the last.
SEARCH_PLANS = (
    SearchPlan(5.0, 12, 5),
    SearchPlan(5.0, 30, 10),
    SearchPlan(2.5, 60, 16),
)


@dataclass
class LocalizerConfig:
    """Tuning for :class:`Localizer`.

    Attributes:
        map_voxel:     Map cloud spacing used for matching (m).
        max_correspondence: Farthest a point may match (m).
        good_ratio:    While tracking, share of a scan's wall-height points
                       that land on the map (within ``score_distance``) for
                       a good frame. Floor and ceiling points are left out:
                       every building has them, so they match anywhere.
                       Finding the robot takes :data:`MATCH_RATIO`.
        lost_ratio:    Below this for ``lost_frames`` frames, the robot is lost.
        score_distance: How close (m) a point must land to the map to count.
        lost_frames:   Consecutive poor frames before ``lost``.
        every:         Register to the map every N frames (odometry fills in).
        near_clutter:  Points this close to the robot (m, across the floor)
                       are left out of searches and scores: what is there is
                       mostly people and things that aren't on the map.
        min_points:    Fewest wall-height points past ``near_clutter``, and
        min_view:      least share of the directions around the robot they
                       must cover. With less (a small room, or people all
                       around), the near points are used too, and a match
                       takes :data:`MATCH_RATIO_NEAR`.
        init_frames:   Scans to gather before the first search.
        stack_frames:  Most recent scans a search stacks together.
        gather_frames: The same while gathering a view all around (see
                       :meth:`Localizer.gather`), which keeps a scan only
                       every few degrees of turn or every 20 cm.
        search_radius: How far from the guess (m) a search also looks for the
                       best pose near it.
        global_resolution: Cell size of the whole-map search (m).
        global_range:  Scan points farther than this are left out of the
                       whole-map search (m).
        wall_sigma:    How quickly a point's score falls off with its
                       distance from a wall in the whole-map search (m).
        search_wait:   Wait (s) after the first search that finds nothing. It
                       doubles each time.
        search_wait_max: Longest wait between searches (s).
        check_after:   While tracking, seconds the match must stay under
                       :data:`MATCH_RATIO` before a search checks the whole
                       map.
        check_wait:    Wait (s) before the next such check. It doubles each
                       time while the match stays low.
        check_wait_max: Longest wait between checks (s).
        switch_margin: How much better a checked pose must score than the
                       tracked one to move to it.
        background:    Run searches after the first on their own thread, so
                       tracking goes on meanwhile.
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
    near_clutter: float = 1.5
    min_points: int = 100
    min_view: float = 0.25
    threads: int = 4
    init_frames: int = 10
    stack_frames: int = 40
    gather_frames: int = 120
    search_radius: float = 1.5
    global_resolution: float = 0.1
    global_range: float = 12.0
    wall_sigma: float = 0.15
    search_wait: float = 1.0
    search_wait_max: float = 15.0
    check_after: float = 5.0
    check_wait: float = 10.0
    check_wait_max: float = 60.0
    switch_margin: float = 0.10
    background: bool = True
    correction_rate: float = 0.1


@dataclass
class Match:
    """A search's answer: the best pose on the map (see :meth:`Localizer.search`)."""

    #: ``T_map_base`` when the scans were taken.
    pose: np.ndarray
    #: Share of the scan on the map there (see :meth:`Localizer.score`).
    score: float
    #: The best score anywhere else on the map.
    rival: float = 0.0
    #: The operator (or whoever gave the guess) said the robot is about here.
    confirmed: bool = False
    #: The scan shows only what is right by the robot (see
    #: :attr:`LocalizerConfig.near_clutter`).
    near_only: bool = False

    @property
    def accepted(self) -> bool:
        """Whether the robot is found. The one place that decides it."""
        if self.score < (MATCH_RATIO_NEAR if self.near_only else MATCH_RATIO):
            return False
        return self.confirmed or self.score - self.rival >= match_margin(self.score)


@dataclass
class _Candidate:
    """A match found while gathering, to check from another spot (see
    :meth:`Localizer.gather`)."""

    t_map_odom: np.ndarray
    score: float
    at: np.ndarray  # T_odom_base when the scans were taken
    stamp: float  # the newest scan's stamp
    epoch: int  # the odometry's epoch (see OdometryResult.epoch)


# How far (m) and how much (rad) the base must move or turn, and the fewest
# scans it must take since, before a match is checked again.
_CHECK_MOVE = 0.2
_CHECK_TURN = math.radians(45.0)
_CHECK_SCANS = 3


@dataclass
class Fix:
    """The localizer's answer for one frame.

    ``residual`` and ``residual_yaw`` (m, rad) are how far this scan's own
    match against the map lies from ``pose``, the smoothed pose. They are
    None when the frame wasn't matched against the map.
    ``moved`` is True on the one fix where tracking jumped to a better place
    on the map.
    """

    stamp: float
    pose: np.ndarray  # T_map_base
    state: str
    match_ratio: float
    odometry: OdometryResult
    residual: float | None = None
    residual_yaw: float | None = None
    moved: bool = False

    @property
    def localized(self) -> bool:
        """Whether ``pose`` is where the robot is. If not, it is only a guess
        and must not be used."""
        return self.state in (OK, WEAK)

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
        self.use_map(self.prepare_map(nav_map))
        self.t_map_odom = np.eye(4)
        self.state = INITIALIZING
        self._poor = 0
        self._frames = 0
        self.last: Fix | None = None
        # (T_odom_base, points in the base frame, stamp) of the latest scans,
        # all of one odometry epoch (see OdometryResult.epoch).
        self._recent: deque[tuple[np.ndarray, np.ndarray, float]] = deque(
            maxlen=self._keep(gathering=False)
        )
        self._epoch: int | None = None
        # Whether the guess to look at first (``t_map_odom``'s pose until the
        # robot is found) is known to be about right.
        self._told = False
        # A search just fell short (see :meth:`update`).
        self._missed = False
        # Searches since the robot was last localized, when the next may
        # start, where the last one ran (T_odom_base) and how well it matched.
        self.searches = 0
        self._search_at = -math.inf
        self._searched_from: np.ndarray | None = None
        self._last_match: float = 0.0
        # The running search. Its answer is (job, match, T_odom_base of the
        # scans, how well the tracked pose matches them); an answer for
        # another job is dropped.
        self._job = 0
        self._searching: Future | None = None
        self._answer: tuple[int, Match, np.ndarray, float] | None = None
        # How long to wait between checks of a low match while tracking.
        self._check_wait = self.config.check_wait
        # While the base turns to look all around (see gather): the least
        # turn (rad) between two scans kept for a search.
        self._spread: float | None = None
        # While gathering with confirm (see gather): a match to check from
        # another spot, and whether search_now asked for that.
        self._confirm = False
        self._candidate: _Candidate | None = None
        self._check_due = False
        self._search_stamp = 0.0
        #: Searches (and checks) that ended, found or not.
        self.finished = 0
        # When a search that fell short was last logged at INFO (s, the
        # scans' stamps), and the best match since then.
        self._miss_logged = -math.inf
        self._best_miss = 0.0
        self._best_bar = MATCH_RATIO
        self._place(self.guess())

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
        pose carries on as it was, with no jump. :meth:`prepare_map` does the
        slow part.
        """
        # One reference, read once per use: a search may be running.
        self._index = index

    @property
    def map(self) -> Map:
        return self._index.map

    @property
    def scans(self) -> int:
        """Recent scans ready to stack for a search."""
        return len(self._recent)

    def guess(self) -> Pose2D:
        """Where to look first: the last localized pose, else the map's origin."""
        return load_last_pose(self.map.name) or self.map.start

    def observe(
        self, frame: LidarFrame, imu: list[ImuSample] | None = None
    ) -> OdometryResult:
        """Track one frame with odometry only, and keep it for a search."""
        odo = self.odometry.update(frame, imu)
        self._remember(odo)
        return odo

    def _keep(self, *, gathering: bool) -> int:
        """How many recent scans to keep."""
        cfg = self.config
        most = cfg.gather_frames if gathering else cfg.stack_frames
        return max(most, cfg.init_frames, 1)

    def _remember(self, odo: OdometryResult) -> None:
        epoch = getattr(odo, "epoch", 0)
        if epoch != self._epoch:
            if self._epoch is not None and self._recent:
                # The odometry started over: its poses don't line up with
                # the scans kept so far, so a search of both would be wrong.
                _logger.info(
                    "lidar odometry started over: dropped %d stacked scans",
                    len(self._recent),
                )
            self._epoch = epoch
            self._recent.clear()
            self._searched_from = None
            self._candidate = None
        if not len(odo.points) or not getattr(odo, "tracked", True):
            # A scan odometry didn't register has a guessed pose only.
            return
        if self._spread is not None and self._recent:
            last = self._recent[-1][0]
            turn = abs(
                math.remainder(pose2d(odo.pose).yaw - pose2d(last).yaw, 2 * math.pi)
            )
            moved = float(np.linalg.norm(odo.pose[:2, 3] - last[:2, 3]))
            if turn < self._spread and moved < 0.2:
                return
        pts = np.asarray(odo.points, np.float32)
        if self._spread is not None:
            # Many scans are kept while gathering: thin each one as the
            # stack is thinned (see _stacked).
            pts = voxel_downsample(pts, 0.05).astype(np.float32)
        self._recent.append((odo.pose.copy(), pts, float(odo.stamp)))

    def gather(self, spread: float | None, *, confirm: bool = False) -> None:
        """Gather a view all around for the next search while the base turns
        in place or moves, or end that with None.

        With ``spread`` (rad), a scan is kept only once the base has turned
        that far, or moved 20 cm, since the last one kept, so the stacked
        scans (up to :attr:`LocalizerConfig.gather_frames`) cover the whole
        turn and the moves, and no search starts until :meth:`search_now`.
        ``gather(None)`` searches at once with them, at the usual bar, and
        goes back to searching by itself.

        With ``confirm``, a match at the bar found while gathering isn't
        taken at once: it must hold again once the base has moved or turned
        (see :meth:`search_now`).
        """
        self._spread = spread
        keep = self._keep(gathering=spread is not None)
        if self._recent.maxlen != keep:
            self._recent = deque(self._recent, maxlen=keep)
        self._confirm = confirm and spread is not None
        if not self._confirm:
            self._candidate = None
        self._check_due = False
        if self.localized:
            return
        self._search_at = math.inf if spread is not None else -math.inf
        if spread is None:
            self._searched_from = None

    def search_now(self) -> None:
        """While gathering, search the scans gathered so far on the next
        frame, or check a match found earlier from where the base is now."""
        if self.localized:
            return
        self._search_at = -math.inf
        self._searched_from = None
        self._check_due = self._candidate is not None

    @property
    def candidate(self) -> float | None:
        """The score of a match waiting to be checked from another spot."""
        cand = self._candidate
        return None if cand is None else cand.score

    @property
    def best_match(self) -> float:
        """The best score a search reached since the robot was last found."""
        return self._best_miss

    @property
    def best_bar(self) -> float:
        """The score :attr:`best_match` needed: :data:`MATCH_RATIO`, or
        :data:`MATCH_RATIO_NEAR` when only what was near the robot was in
        view."""
        return self._best_bar

    def _note_best(self, score: float, near_only: bool) -> None:
        if score > self._best_miss:
            self._best_miss = score
            self._best_bar = MATCH_RATIO_NEAR if near_only else MATCH_RATIO

    @property
    def searching(self) -> bool:
        """Whether a search is running, or due on the next frame."""
        return self._busy or self._answer is not None

    @property
    def localized(self) -> bool:
        """Whether the robot is found on the map."""
        return self.state in (OK, WEAK)

    def _stacked(self, odo: OdometryResult) -> tuple[np.ndarray, np.ndarray]:
        """The recent scans in the current base frame, and the base's
        orientation with roll and pitch from the IMU."""
        to_base = inverse(odo.pose)
        recent = list(self._recent)
        if self._spread is None:
            recent = recent[-max(self.config.stack_frames, 1) :]
        clouds = [transform_points(to_base @ pose, pts) for pose, pts, _ in recent]
        level = odo.pose.copy()
        level[:3, 3] = 0.0
        if len(clouds) <= 1:
            return np.asarray(odo.points, np.float64), level
        return voxel_downsample(np.concatenate(clouds), 0.05).astype(np.float64), level

    # -- matching ------------------------------------------------------

    def _source(self, points_base: np.ndarray, spacing: float | None = None):
        src, _ = self.sg.preprocess_points(
            points_base.astype(np.float64),
            downsampling_resolution=spacing or max(self.config.map_voxel * 2, 0.2),
            num_neighbors=10,
            num_threads=self.config.threads,
        )
        return src

    def match(
        self, source, guess: np.ndarray, max_corr: float | None = None, iters: int = 30
    ):
        index = self._index
        res = self.sg.align(
            index.target,
            source,
            index.tree,
            guess,
            registration_type="GICP",
            max_correspondence_distance=max_corr or self.config.max_correspondence,
            num_threads=self.config.threads,
            max_iterations=iters,
        )
        ratio = res.num_inliers / max(source.size(), 1)
        return res.T_target_source, ratio, bool(res.converged)

    def _past_clutter(self, points_base: np.ndarray) -> tuple[np.ndarray, bool]:
        """The points past :attr:`LocalizerConfig.near_clutter`, and False; or
        all of them, and True, when the rest shows too little to tell where the
        robot is."""
        cfg = self.config
        x, y, z = points_base[:, 0], points_base[:, 1], points_base[:, 2]
        far = x * x + y * y > cfg.near_clutter**2
        walls = far & (z > 0.3) & (z < 2.0)
        if np.count_nonzero(walls) < cfg.min_points:
            return points_base, True
        tens = np.floor(np.degrees(np.arctan2(y[walls], x[walls])) / 10.0)
        if len(np.unique(tens)) < cfg.min_view * 36:
            return points_base, True
        return points_base[far], False

    def score(
        self,
        t_map_base: np.ndarray,
        points_base: np.ndarray,
        distance: float | None = None,
    ) -> float:
        """Share of the scan's wall-height points within ``score_distance`` of
        the map, leaving out what is right by the robot (``near_clutter``)."""
        points_base, _ = self._past_clutter(points_base)
        z = points_base[:, 2]
        pts = points_base[(z > 0.3) & (z < 2.0)]
        if len(pts) < 50:
            return 0.0
        if len(pts) > 2000:
            pts = pts[:: len(pts) // 2000]
        d, _ = self._index.structure.query(
            transform_points(t_map_base, pts.astype(np.float64)),
            distance_upper_bound=distance or self.config.score_distance,
        )
        return float(np.isfinite(d).mean())

    # -- searching -----------------------------------------------------

    def search(
        self,
        pts: np.ndarray,
        level: np.ndarray,
        guess: Pose2D | None = None,
        *,
        told: bool = False,
        effort: int = 0,
        stop: Callable[[], bool] = lambda: False,
    ) -> Match:
        """Where on the whole map scan ``pts`` (base frame) was taken.

        ``level`` is the base's orientation with roll and pitch from the IMU
        (any heading, no translation); a candidate pose is ``planar_matrix(x,
        y, yaw) @ level``. ``guess`` (default :meth:`guess`) is looked at
        first, but a better match anywhere else wins; ``told`` says it is known
        to be about right, which settles a tie. ``effort`` picks one of
        :data:`SEARCH_PLANS`. Doesn't change the localizer, so it can run on
        another thread while :meth:`update` goes on.
        """
        plan = SEARCH_PLANS[min(effort, len(SEARCH_PLANS) - 1)]
        guess = guess or self.guess()
        # The guess is the base's heading; the scan has the heading of level.
        turn = pose2d(level).yaw
        at = Pose2D(guess.x, guess.y, guess.yaw - turn)
        # Leaves only far points, so scoring them below finds no more to drop.
        pts, near_only = self._past_clutter(np.asarray(pts, np.float64))
        if len(pts) < 50:
            return Match(at.matrix() @ level, 0.0)
        source, rough = self._source(pts), self._source(pts, 0.5)
        ranking = self._rank(transform_points(level, pts), plan.yaw_step)
        starts = [at, Pose2D(at.x, at.y, at.yaw + math.pi)]
        if ranking is not None:
            starts += ranking.near(at, self.config.search_radius)
            starts += ranking.best(plan.candidates)

        def roughly(starts: list[Pose2D]) -> list[tuple[float, np.ndarray]]:
            found: list[tuple[float, np.ndarray]] = []
            for p in starts:
                if stop():
                    break
                t = self._register(rough, p.matrix() @ level, 1.5, 10)
                found.append((self.score(t, pts, distance=0.3), t))
            return sorted(found, key=lambda f: -f[0])

        refined: list[tuple[float, np.ndarray]] = []

        def refine(found: list[tuple[float, np.ndarray]], most: int) -> None:
            tried: list[np.ndarray] = []
            for loose, t in found:
                if len(tried) >= most or loose < found[0][0] - 0.25 or stop():
                    break
                if any(_same_place(t, other, 0.2, 5.0) for other in tried):
                    continue
                tried.append(t)
                t, score = self._refine(source, t, pts)
                refined.append((score, t))

        if told:
            refine(roughly([at]), 1)
        refine(roughly(starts), plan.refine)
        if ranking is not None and refined:
            # The best pose's counterparts: the same room, turned around.
            best = max(refined, key=lambda r: r[0])[1]
            p = pose2d(best)
            turned = ranking.turned(Pose2D(p.x, p.y, p.yaw - turn))
            refine(roughly(turned), len(turned))
        if not refined:
            return Match(at.matrix() @ level, 0.0)
        score, best = max(refined, key=lambda r: r[0])
        confirmed = False
        if told:
            # The operator's word settles which of several good matches.
            here = guess.matrix()
            near = [
                r
                for r in refined
                if _same_place(here, r[1], self.config.search_radius, 45.0)
            ]
            if near:
                held = max(near, key=lambda r: r[0])
                if held[0] >= score - MATCH_MARGIN:
                    (score, best), confirmed = held, True
        rival = max(
            (s for s, t in refined if not _same_place(t, best, 0.5, 20.0)),
            default=0.0,
        )
        return Match(
            np.asarray(best, float), float(score), float(rival), confirmed, near_only
        )

    def _refine(
        self, source, t: np.ndarray, pts: np.ndarray
    ) -> tuple[np.ndarray, float]:
        t = self._register(source, t, 1.0, 20)
        t = self._register(source, t, self.config.max_correspondence, 40)
        return t, self.score(t, pts)

    def _register(
        self, source, t: np.ndarray, max_corr: float, iters: int
    ) -> np.ndarray:
        """:meth:`match` in short steps. small_gicp holds Python's lock while
        it runs, and a poor start takes every iteration: in one call that
        stalled the server's other threads, the ones that drive Jelly too."""
        for _ in range(0, iters, _SEARCH_STEP):
            t, _, converged = self.match(
                source, t, max_corr=max_corr, iters=_SEARCH_STEP
            )
            if converged:
                break
        return t

    def _wall_field(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """How close each cell is to a wall (1 on one), and where the robot fits.

        At :attr:`LocalizerConfig.global_resolution`, over the map's grid.
        Built once per map, on the first search.
        """
        index = self._index
        if index.field is None:
            cfg = self.config
            grid = index.map.grid
            res = cfg.global_resolution
            ox, oy = grid.origin_x, grid.origin_y
            h = max(int(math.ceil(grid.shape[0] * grid.resolution / res)), 1)
            w = max(int(math.ceil(grid.shape[1] * grid.resolution / res)), 1)
            walls = np.zeros((h, w), bool)
            rows = np.floor((index.band[:, 1] - oy) / res).astype(int)
            cols = np.floor((index.band[:, 0] - ox) / res).astype(int)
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
            index.field = (
                np.broadcast_to(field, (h, w)).astype(np.float32),
                free,
                ox,
                oy,
            )
        return index.field

    def _rank(self, points_level: np.ndarray, yaw_step: float) -> _Ranking | None:
        """Every free spot and heading on the map, scored for a levelled scan.

        ``points_level`` is the scan in a frame with the base's roll and pitch
        (and any heading) taken out; a candidate pose is then
        ``planar_matrix(x, y, yaw) @ level``. Each free cell and heading is
        scored by how close the scan's wall-height points land to the map's
        walls, as one FFT correlation per heading.
        """
        cfg = self.config
        field, free, ox, oy = self._wall_field()
        if not free.any():
            return None
        res = cfg.global_resolution
        z = points_level[:, 2]
        flat = points_level[(z > 0.3) & (z < 2.0), :2]
        flat = flat[np.hypot(flat[:, 0], flat[:, 1]) < cfg.global_range]
        if len(flat) < 50:
            return None
        # One point per cell, so dense nearby walls don't outvote the rest.
        flat = np.unique(np.round(flat / res), axis=0) * res
        reach = int(math.ceil(cfg.global_range / res)) + 1
        yaws = np.arange(0.0, 2 * math.pi - 1e-6, math.radians(yaw_step))
        # Only the best cell of each half-metre block is kept, per heading.
        n = 5
        h, w = (-(-size // n) for size in field.shape)
        shape = (len(yaws), h, w)
        scores = np.full(shape, -np.inf, np.float32)
        x, y = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        padded = np.full((h * n, w * n), -np.inf, np.float32)
        for k, yaw in enumerate(yaws):
            got = wall_scores(field, flat, float(yaw), res, reach)
            padded[: field.shape[0], : field.shape[1]] = np.where(free, got, -np.inf)
            blocks = padded.reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, n * n)
            cell = blocks.argmax(axis=2)
            scores[k] = np.take_along_axis(blocks, cell[..., None], 2)[..., 0]
            x[k] = ox + (np.arange(w)[None, :] * n + cell % n + 0.5) * res
            y[k] = oy + (np.arange(h)[:, None] * n + cell // n + 0.5) * res
        return _Ranking(scores, x, y, yaws)

    # -- finding the robot ---------------------------------------------

    def initialize(
        self,
        frame: LidarFrame,
        imu: list[ImuSample] | None = None,
        guess: Pose2D | None = None,
    ) -> Fix:
        """Find the robot on the map now, waiting for the answer.

        For a one-off fix (the robot should be still). Searches harder and
        harder until one finds it. ``guess`` is where the caller knows the
        robot to be, roughly: it settles a tie. The fix isn't
        :attr:`~Fix.localized` when no search finds the robot; :meth:`update`
        then keeps looking.
        """
        self.look(guess, told=guess is not None)
        odo = self.observe(frame, imu)
        for _ in SEARCH_PLANS:
            self._start_search(odo, wait=True)
            fix = self._take_search(odo)
            if fix is not None:
                return fix
        return self._unfound(odo)

    def look(self, guess: Pose2D | None = None, *, told: bool = False) -> None:
        """Forget where the robot is and find it again, starting at ``guess``
        (default :meth:`guess`).

        ``told`` says the guess is known to be about right (the operator gave
        it), so it settles which of two places alike it is. The next
        :meth:`update` searches at once.
        """
        self._job += 1
        self._answer = None
        self._told = told and guess is not None
        if self.state != INITIALIZING:
            _logger.info("looking for the robot on the map (was %s)", self.state)
        self._miss_logged = -math.inf
        self._best_miss = 0.0
        self._best_bar = MATCH_RATIO
        self._candidate = None
        self.state = INITIALIZING
        self.searches = 0
        self._search_at = -math.inf
        self._searched_from = None
        self._last_match = 0.0
        self._place(guess or self.guess())

    def stop(self) -> None:
        """Give up a running search: the localizer is no longer used."""
        self._job += 1
        self._answer = None

    def _place(self, pose: Pose2D) -> None:
        """Put the current odometry pose at ``pose`` on the map."""
        current = self.odometry.pose
        level = planar_matrix(0, 0, -pose2d(current).yaw) @ current
        level[:3, 3] = 0.0
        self.t_map_odom = pose.matrix() @ level @ inverse(current)

    def _start_over(self) -> None:
        """Track and gather scans afresh, the robot staying where it is
        thought to be. The recent scans are put together by odometry: when
        that went wrong, so did every search of them."""
        here = pose2d(self.t_map_odom @ self.odometry.pose)
        self.odometry.restart()
        self._recent.clear()
        self._searched_from = None
        self._place(here)

    def set_pose(self, pose: Pose2D) -> None:
        """The operator says where the robot is. The next frame checks it
        against the map; it counts once the scan matches there."""
        self.look(pose, told=True)

    def _start_search(self, odo: OdometryResult, *, wait: bool) -> None:
        """Search the stacked scans, on another thread unless ``wait``."""
        pts, level = self._stacked(odo)
        here = self.t_map_odom @ odo.pose
        localized = self.state in (OK, WEAK)
        told = self._told and not localized
        effort = 1 if localized else self.searches
        job, pose = self._job, odo.pose.copy()
        self.searches += 1
        self._searched_from = pose
        self._search_stamp = float(odo.stamp)

        def run() -> None:
            try:
                match = self.search(
                    pts,
                    level,
                    pose2d(here),
                    told=told,
                    effort=effort,
                    stop=lambda: job != self._job,
                )
                held = self.score(here, pts) if localized else 0.0
            except Exception:  # noqa: BLE001 - look again later
                _logger.exception("searching the map failed")
                match, held = Match(here, 0.0), 1.0
            if job == self._job:
                self._answer = (job, match, pose, held)

        if wait:
            run()
            return
        self._searching = _SEARCH_WORKER.submit(run)

    @property
    def _busy(self) -> bool:
        return self._searching is not None and not self._searching.done()

    def _take_search(self, odo: OdometryResult) -> Fix | None:
        """Take a finished search's answer. Returns the fix when it found the
        robot (or found it somewhere better)."""
        answer, self._answer = self._answer, None
        if answer is None or answer[0] != self._job:
            return None
        _, match, at, held = answer
        where = pose2d(match.pose)
        localized = self.state in (OK, WEAK)
        if localized:
            here = self.t_map_odom @ at
            if (
                not match.accepted
                or _same_place(match.pose, here, 0.5, 20.0)
                or match.score < held + self.config.switch_margin
            ):
                return None
            _logger.warning(
                "the robot is at %s on the map (match %.0f%%), not at %s (%.0f%%)",
                where,
                match.score * 100,
                pose2d(here),
                held * 100,
            )
        else:
            self.finished += 1
            self._last_match = match.score
            self._note_best(match.score, match.near_only)
            if not match.accepted:
                cfg = self.config
                wait = cfg.search_wait * 2 ** min(self.searches - 1, 10)
                self._search_at = odo.stamp + min(wait, cfg.search_wait_max)
                if self._spread is not None:
                    # Gathering: the next search waits for search_now.
                    self._search_at = math.inf
                loud = (
                    self.searches <= 5
                    or odo.stamp - self._miss_logged >= _MISS_LOG_EVERY
                )
                _logger.log(
                    logging.INFO if loud else logging.DEBUG,
                    "not localized after %d searches: the best match is %.0f%% at "
                    "%s, %.0f%% elsewhere, and a match needs %.0f%%%s",
                    self.searches,
                    match.score * 100,
                    where,
                    match.rival * 100,
                    (MATCH_RATIO_NEAR if match.near_only else MATCH_RATIO) * 100,
                    " (only what is near the robot is in view)"
                    if match.near_only
                    else "",
                )
                if loud:
                    self._miss_logged = odo.stamp
                self._missed = True
                return None
            if self._confirm and not self._confirmed_by(match, at):
                return None
            _logger.info(
                "localized at %s (match %.0f%%) after %d searches",
                where,
                match.score * 100,
                self.searches,
            )
        return self._take(match.pose @ inverse(at), match.score, odo, moved=localized)

    def _take(
        self, t_map_odom: np.ndarray, score: float, odo: OdometryResult, moved: bool
    ) -> Fix:
        """The robot is found: track it from ``t_map_odom``."""
        self._best_miss = 0.0
        self._candidate = None
        self._check_due = False
        self.t_map_odom = t_map_odom
        self.state = OK
        self.searches = 0
        self._told = False
        self._poor = 0
        self._good_frame(odo)
        fix = Fix(
            odo.stamp,
            self.t_map_odom @ odo.pose,
            OK,
            score,
            odo,
            moved=moved,
        )
        self.last = fix
        return fix

    # -- checking a match from another spot ------------------------------

    def _moved_since(self, cand: _Candidate, pose: np.ndarray) -> bool:
        """Whether the base moved or turned enough since ``cand`` was found
        to look at the map from another spot."""
        moved = float(np.linalg.norm(pose[:2, 3] - cand.at[:2, 3]))
        turned = abs(
            math.remainder(pose2d(pose).yaw - pose2d(cand.at).yaw, 2 * math.pi)
        )
        return moved >= _CHECK_MOVE or turned >= _CHECK_TURN

    def _confirmed_by(self, match: Match, at: np.ndarray) -> bool:
        """While gathering with confirm: whether ``match`` (of scans whose
        newest was taken at odometry pose ``at``) puts the robot where a
        match found from another spot did. If not, it becomes the match to
        check next."""
        cand = self._candidate
        if (
            cand is not None
            and cand.epoch == self._epoch
            and self._moved_since(cand, at)
            and _same_place(cand.t_map_odom @ at, match.pose, 0.3, 10.0)
        ):
            _logger.info(
                "the match at %s held from another spot (%.0f%%, then %.0f%%)",
                pose2d(match.pose),
                cand.score * 100,
                match.score * 100,
            )
            return True
        _logger.info(
            "a match of %.0f%% at %s: checking it from another spot",
            match.score * 100,
            pose2d(match.pose),
        )
        self._candidate = _Candidate(
            match.pose @ inverse(at),
            match.score,
            at.copy(),
            self._search_stamp,
            self._epoch if self._epoch is not None else 0,
        )
        self._search_at = math.inf
        return False

    def _check_candidate(self, odo: OdometryResult) -> Fix | None:
        """Check the match waiting from another spot: register the scans
        taken since it was found, starting where it puts the robot now. The
        fix when it holds at the usual bar."""
        cand = self._candidate
        assert cand is not None
        since = [(p, pts) for p, pts, t in self._recent if t > cand.stamp]
        if len(since) < _CHECK_SCANS or not self._moved_since(cand, odo.pose):
            # Not from another spot yet: search_now searches as usual.
            return None
        self._check_due = False
        to_base = inverse(odo.pose)
        pts = np.concatenate([transform_points(to_base @ p, q) for p, q in since])
        pts = voxel_downsample(pts, 0.05).astype(np.float64)
        predicted = cand.t_map_odom @ odo.pose
        far, near_only = self._past_clutter(pts)
        score = 0.0
        t = predicted
        if len(far) >= 50:
            t, score = self._refine(self._source(far), predicted, pts)
        held = (
            _same_place(t, predicted, 0.3, 10.0)
            and Match(t, score, near_only=near_only).accepted
        )
        self._last_match = score
        self._note_best(score, near_only)
        if not held:
            _logger.info(
                "the match at %s didn't hold from another spot (%.0f%%)",
                pose2d(predicted),
                score * 100,
            )
            self._candidate = None
            return None
        _logger.info(
            "localized at %s (match %.0f%%, then %.0f%% from another spot)",
            pose2d(t),
            cand.score * 100,
            score * 100,
        )
        self.finished += 1
        return self._take(t @ inverse(odo.pose), score, odo, moved=False)

    def _unfound(self, odo: OdometryResult) -> Fix:
        """A fix that says the robot isn't localized."""
        fix = Fix(
            odo.stamp, self.t_map_odom @ odo.pose, self.state, self._last_match, odo
        )
        self.last = fix
        return fix

    def _look(self, odo: OdometryResult) -> Fix:
        """One frame while not localized: start the next search when due."""
        cfg = self.config
        if self._busy or self.scans < cfg.init_frames:
            return self._unfound(odo)
        due = odo.stamp >= self._search_at
        if not due and self._searched_from is not None and self._spread is None:
            # Somewhere new: the last search's wait doesn't apply.
            moved = np.linalg.norm(odo.pose[:2, 3] - self._searched_from[:2, 3])
            due = moved > 1.0
        if due:
            # The robot stands still before the first fix, so wait for that
            # search; later ones leave the frames coming.
            first = self.searches == 0 and self.state == INITIALIZING
            self._start_search(odo, wait=first or not cfg.background)
            fix = self._take_search(odo)
            if fix is not None:
                return fix
        return self._unfound(odo)

    # -- tracking ------------------------------------------------------

    def update(
        self,
        frame: LidarFrame,
        imu: list[ImuSample] | None = None,
        prior: np.ndarray | None = None,
    ) -> Fix:
        """The robot's pose at this frame. While it isn't localized, gathers
        scans and searches for it; the fix says so (:attr:`Fix.localized`)."""
        cfg = self.config
        odo = self.odometry.update(frame, imu, prior)
        self._remember(odo)
        self._frames += 1
        found = self._take_search(odo)
        if found is not None:
            return found
        if self._missed:
            self._missed = False
            if self.searches >= 2 and self._spread is None:
                # The first miss may want only more scans. After that, the way
                # they were put together may be what is wrong. Not while
                # gathering a view all around (see gather).
                self._start_over()
        if (
            self._candidate is not None
            and self._check_due
            and not self.localized
            and not self._busy
        ):
            found = self._check_candidate(odo)
            if found is not None:
                return found
        if self.state == INITIALIZING:
            return self._look(odo)
        predicted = self.t_map_odom @ odo.pose
        ratio = self.last.match_ratio if self.last else 0.0
        matched: np.ndarray | None = None
        if self._frames % max(cfg.every, 1) == 0 and len(odo.points) >= 100:
            source = self._source(odo.points)
            t, _, converged = self.match(source, predicted)
            matched = t if converged else None
            ratio = self.score(t, odo.points)
            near = converged and np.linalg.norm(t[:2, 3] - predicted[:2, 3]) < 1.0
            if self.state == LOST:
                # Back where it was lost (someone stood in the way): found
                # again, by the same bar as any search.
                _, near_only = self._past_clutter(odo.points)
                if not near or not Match(t, ratio, near_only=near_only).accepted:
                    return self._look(odo)
                _logger.info(
                    "found again where it was lost (match %.0f%%)", ratio * 100
                )
                self._job += 1
                self.searches = 0
                self.state = OK
                self._good_frame(odo)
                self.t_map_odom = t @ inverse(odo.pose)
            elif near and ratio >= cfg.lost_ratio:
                self.t_map_odom = blend_pose(
                    self.t_map_odom, t @ inverse(odo.pose), cfg.correction_rate
                )
            if ratio >= cfg.good_ratio:
                self._poor = 0
                self.state = OK
            elif ratio >= cfg.lost_ratio:
                self._poor = 0
                self.state = WEAK
            else:
                self._poor += 1
                if self._poor >= cfg.lost_frames:
                    _logger.info("lost on the map (match %.0f%%)", ratio * 100)
                    self._job += 1
                    self.state = LOST
                    self.searches = 0
                    self._search_at = -math.inf
                    self._start_over()
            if self.state != LOST:
                self._check(odo, ratio)
        elif self.state == LOST:
            return self._look(odo)
        pose = self.t_map_odom @ odo.pose
        fix = Fix(odo.stamp, pose, self.state, ratio, odo)
        if matched is not None:
            gap = inverse(pose) @ matched
            fix.residual = float(np.hypot(gap[0, 3], gap[1, 3]))
            fix.residual_yaw = float(abs(math.atan2(gap[1, 0], gap[0, 0])))
        self.last = fix
        return fix

    def _good_frame(self, odo: OdometryResult) -> None:
        """The pose matches: the next check is :attr:`check_after` away."""
        self._check_wait = self.config.check_wait
        self._search_at = odo.stamp + self.config.check_after

    def _check(self, odo: OdometryResult, ratio: float) -> None:
        """Search the whole map once the tracked match stays under the bar."""
        cfg = self.config
        if ratio >= MATCH_RATIO:
            self._good_frame(odo)
        elif odo.stamp >= self._search_at and not self._busy:
            self._start_search(odo, wait=not cfg.background)
            self._search_at = odo.stamp + self._check_wait
            self._check_wait = min(self._check_wait * 2, cfg.check_wait_max)


@dataclass
class _Ranking:
    """The best cell of each half-metre block of a map, per heading."""

    scores: np.ndarray  # (heading, row, column), -inf where the robot can't be
    x: np.ndarray
    y: np.ndarray
    yaws: np.ndarray

    def _turn(self, yaw: float) -> np.ndarray:
        """How far each heading is from ``yaw`` (rad)."""
        return np.abs((self.yaws - yaw + math.pi) % (2 * math.pi) - math.pi)

    def _pick(self, scores: np.ndarray, headings: np.ndarray) -> Pose2D | None:
        """The best pose of ``scores``, a cut of some ``headings``."""
        if not scores.size:
            return None
        k, row, col = np.unravel_index(int(scores.argmax()), scores.shape)
        if not np.isfinite(scores[k, row, col]):
            return None
        h = headings[k]
        return Pose2D(
            float(self.x[h, row, col]),
            float(self.y[h, row, col]),
            float(self.yaws[h]),
        )

    def best(self, n: int) -> list[Pose2D]:
        """The ``n`` best poses, each half a metre or 20 degrees from the others."""
        left = self.scores.copy()
        every = np.arange(len(self.yaws))
        picked: list[Pose2D] = []
        while len(picked) < n:
            p = self._pick(left, every)
            if p is None:
                break
            picked.append(p)
            k = np.nonzero(self._turn(p.yaw) < math.radians(20))[0]
            close = np.hypot(self.x[k] - p.x, self.y[k] - p.y) < 0.5
            left[k] = np.where(close, -np.inf, left[k])
        return picked

    def near(self, at: Pose2D, radius: float, sectors: int = 6) -> list[Pose2D]:
        """The best pose within ``radius`` of ``at`` facing each way."""
        turns = [2 * math.pi * k / sectors for k in range(sectors)]
        return self._around(at, radius, turns, math.pi / sectors)

    def turned(self, at: Pose2D, radius: float = 4.0) -> list[Pose2D]:
        """The best poses around ``at`` turned by 180 and 90 degrees."""
        turns = [math.pi, math.pi / 2, -math.pi / 2]
        return self._around(at, radius, turns, math.radians(15))

    def _around(
        self, at: Pose2D, radius: float, turns: list[float], spread: float
    ) -> list[Pose2D]:
        found = []
        for turn in turns:
            k = np.nonzero(self._turn(at.yaw + turn) <= spread + 1e-6)[0]
            close = np.hypot(self.x[k] - at.x, self.y[k] - at.y) <= radius
            found.append(self._pick(np.where(close, self.scores[k], -np.inf), k))
        return [p for p in found if p is not None]


def _same_place(a: np.ndarray, b: np.ndarray, metres: float, degrees: float) -> bool:
    """Whether two ``T_map_base`` are within ``metres`` and ``degrees``."""
    gap = inverse(a) @ b
    turn = abs(math.atan2(gap[1, 0], gap[0, 0]))
    return math.hypot(gap[0, 3], gap[1, 3]) < metres and turn < math.radians(degrees)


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
    # Made by the first search (see :meth:`Localizer._wall_field`).
    field: tuple[np.ndarray, np.ndarray, float, float] | None = None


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
    budget_s: float = FIND_MAP_BUDGET_S,
    load: Callable[[str], Map] = Map.load,
    localizer: Callable[[Map, np.ndarray], Localizer] = Localizer,
    stop: Callable[[], bool] = lambda: False,
    scores: dict[str, float] | None = None,
    effort: int = 0,
) -> MapMatch | None:
    """The saved map the robot is on, from a scan, or None.

    ``points_base`` is about a second of scans stacked in the base frame and
    ``level`` the base's IMU-levelled orientation (see :meth:`Localizer.locate`).
    Each map (``names``, default :func:`maps_by_use`) is searched with
    ``effort`` (see :meth:`Localizer.search`); the best match that finds the
    robot (:attr:`Match.accepted`) wins. Stops trying more maps after
    ``budget_s`` or once ``stop()`` is true. ``scores`` is filled with each
    tried map's score, so a caller can say how close a search that found
    nothing came.
    """
    start = time.monotonic()
    best: MapMatch | None = None
    for name in maps_by_use() if names is None else names:
        if stop() or time.monotonic() - start > budget_s:
            break
        try:
            loc = localizer(load(name), t_base_lidar)
            match = loc.search(points_base, level, effort=effort, stop=stop)
        except Exception:  # noqa: BLE001 - a broken map is skipped
            _logger.warning("could not try map %s", name, exc_info=True)
            continue
        _logger.info(
            "map %s matches %.0f%% (%.0f%% elsewhere on it)",
            name,
            match.score * 100,
            match.rival * 100,
        )
        if scores is not None:
            scores[name] = match.score
        if match.accepted and (best is None or match.score > best.match):
            best = MapMatch(name, match.pose, match.score)
    return best
