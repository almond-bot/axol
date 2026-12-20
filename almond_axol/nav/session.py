"""One navigation session: localize on a map and drive to waypoints.

:class:`NavSession` wires the pieces together::

    lidar frames ──> Localizer ──> pose on the map
                                   │
           goal ──> Planner ──> path ──> PathFollower ──> command
                                   ObstacleMonitor ──┘ (stop / slow)
                                                     │
                                       drive thread ──> Jelly.set_command

:meth:`NavSession.step` processes one frame and is what tests drive
directly. :meth:`NavSession.start` runs it on a thread over a live
:class:`~almond_axol.lidar.LidarStream`. A caller that localizes on its own
(the control panel's live map) hands each fix to :meth:`NavSession.follow`
instead, and reads the command to send with :meth:`NavSession.drive_command`.

When it finds no way to a goal, or the way stays blocked for
:attr:`NavConfig.look_after` s, it turns once on the spot to look all around
(where it has room to), then plans again: the lift, the arms and the body
hide part of the lidar's view. When it still can't go, the message says what
blocks the way and where (:meth:`~.planner.Planner.blockers`).

:meth:`NavSession.find` finds a lost robot on the map again on request (the
agent asks before it moves the base): a search at once, as Find robot does,
then a turn in place that keeps a scan every few degrees, so the next search
sees all around, at the usual bar. If that doesn't find it, a few short moves
steered by what the lidar sees (:mod:`.explore`), each followed by a search
of every scan gathered so far. A match found after a move counts once it
holds again from another spot.

For the control panel it also answers without driving: :meth:`NavSession.preview`
plans a path and estimates the time, and :meth:`NavSession.status` reports
the whole route, the stop it is on, the time left and, while it waits,
where it is blocked and for how long.

The drive thread re-sends the latest command at 25 Hz, but only while it is
fresh (computed from a fix less than :attr:`NavConfig.command_fresh` s ago).
If localization or the lidar stalls, it sends one stop and then nothing, so
Jelly's own command timeout stops the wheels. That keeps the rule
:meth:`almond_axol.robot.jelly.Jelly.set_command` sets: never re-send a stale
command.

With a :class:`~.upkeep.MapUpkeep` (``upkeep=``), each fix also feeds the map's
change evidence. Once the robot has been parked, not driving to a goal, for
:attr:`~.upkeep.UpkeepConfig.apply_when_still` s and confirmed changes wait,
a thread builds and saves the updated map. The next fix while no goal is set
switches the localizer, planner and wall field to it, with no pose jump: the
map frame is the same. :meth:`NavSession.finish_map_upkeep` applies what is
left at the end of a session, and :meth:`NavSession.undo_map_change` puts the
previous version back.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy import ndimage

from ..lidar.stream import ImuSample, LidarFrame
from .controller import DriveCommand, DriveConfig, PathFollower
from .explore import ExploreConfig, LocalView, Move, choose_move
from .geometry import Pose2D, pose2d, transform_points
from .localization import (
    LOST,
    MATCH_RATIO,
    OK,
    Fix,
    Localizer,
    LocalizerConfig,
    save_last_pose,
)
from .mapping import Map
from .obstacles import ObstacleLayer, ObstacleLayerConfig
from .odometry import OdometryConfig
from .planner import (
    LIVE,
    MAPPED,
    NO_PATH,
    REMEMBERED,
    UNKNOWN,
    Blocker,
    NoPath,
    Planner,
    PlannerConfig,
    path_length,
)
from .safety import (
    ObstacleMonitor,
    SafetyConfig,
    WallField,
    floor_heights,
    floor_plane,
)
from .stale import StaleCells, StaleConfig
from .waypoints import NavWaypoints

# Map upkeep (building, saving and preparing a map) runs on one long-lived
# thread for the whole process. small_gicp's OpenMP runtime can crash on macOS
# when a new thread starts parallel work after an earlier one has exited.
_UPKEEP_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nav-map-upkeep")

if TYPE_CHECKING:
    from .upkeep import MapUpkeep

_logger = logging.getLogger(__name__)

# Seconds between checks for map changes to apply, and between tries.
_UPKEEP_CHECK = 5.0
_UPKEEP_RETRY = 60.0

IDLE = "idle"
LOCALIZING = "localizing"
DRIVING = "driving"
BLOCKED = "blocked"
ARRIVED = "arrived"
FAILED = "failed"
STOPPED = "stopped"
NOT_LOCALIZED = "not localized"

LOOKING = "Finding the robot on the map..."
STILL_LOOKING = (
    "Still looking for the robot on the map. Give the lidar a clear view, or "
    "drive to another spot on the map."
)


class Drive(Protocol):
    def set_command(self, vx: float, vy: float, wz: float, lift: int = 0) -> None: ...


@dataclass
class NavConfig:
    drive: DriveConfig = field(default_factory=DriveConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    localizer: LocalizerConfig = field(default_factory=LocalizerConfig)
    odometry: OdometryConfig = field(default_factory=OdometryConfig)
    command_fresh: float = 0.25
    drive_rate: float = 25.0
    # Seconds stopped for something before planning around it.
    replan_after: float = 1.5
    give_up_after: float = 60.0
    # What stopped the robot: new points this close (m) to the base. They
    # join the remembered obstacles, so the plan gives them the same room.
    obstacle_radius: float = 1.5
    obstacles: ObstacleLayerConfig = field(default_factory=ObstacleLayerConfig)
    # Remember obstacles that aren't on the map, so every plan avoids them.
    remember_obstacles: bool = True
    # Seconds between handing changed obstacles to the planner.
    obstacle_update_period: float = 0.5
    # Plan through mapped obstacles the live scans show are gone (see
    # .stale). The saved map doesn't change.
    clear_stale: bool = True
    stale: StaleConfig = field(default_factory=StaleConfig)
    # Drop the goal when the robot gets lost, instead of driving on to it
    # once it is found again.
    stop_when_lost: bool = False
    # Turn in place once per goal to look all around before giving up: when
    # no way is found from where it stands, or the way stays blocked for
    # look_after s. The lift, the arms and the body hide part of the lidar's
    # view, and what was hidden can show a way (see NavSession._start_look).
    look_around: bool = True
    look_after: float = 3.0
    # With no way to the goal, drive to the spot nearest what blocks the
    # way to look from there, once per spot (see NavSession._plan_approach).
    approach: bool = True
    # In tight spots it slows with the clearance it has: to crawl_speed
    # (m/s) where the nearest thing is at the remembered margin, rising to
    # full speed at crawl_clearance (m) past it. Slower, the obstacle
    # monitor keeps a smaller margin beside the base (SafetyConfig.side_speed).
    crawl_speed: float = 0.08
    # With no way found, it keeps still and plans again for this long (s)
    # before it says it can't reach the goal: a scan that briefly shows
    # something in the way (right after remembered obstacles are cleared,
    # a person walking past) doesn't end the drive.
    no_path_grace: float = 3.0
    crawl_clearance: float = 0.3
    # How far it turns (rad), how fast (rad/s), and the most it takes (s).
    look_turn: float = 2.0 * math.pi
    look_speed: float = 0.4
    look_timeout: float = 30.0
    # Finding the robot on the map on request (NavSession.find): search for
    # find_turn_after s, then turn in place once to see all around, keeping
    # a scan every find_spread_deg of the turn, then search for find_wait s.
    find_turn_after: float = 6.0
    find_spread_deg: float = 9.0
    find_wait: float = 20.0
    # Then a few short moves, searching again after each (see .explore).
    # moves=0 turns them off.
    explore: ExploreConfig = field(default_factory=ExploreConfig)
    # A scan point this close (m) to a mapped thing, in the last seen_for
    # s, counts as the lidar seeing it now.
    seen_tolerance: float = 0.15
    seen_for: float = 30.0


@dataclass
class RouteStop:
    """One stop of a route: a saved waypoint (``waypoint``) or a picked point.

    ``label`` names a picked point given a name, such as a tour's
    "viewpoint 3", and is None otherwise.
    """

    waypoint: str | None
    pose: Pose2D
    label: str | None = None


@dataclass
class NavStatus:
    state: str
    message: str
    pose: Pose2D | None
    localization: str
    match_ratio: float
    goal: str | None
    remaining: float
    path: list[tuple[float, float]]
    command: tuple[float, float, float]
    nearest_obstacle: float
    # Names of the stops still to come after this one.
    queue: list[str]
    # Every stop of the route, and the index of the one it is going to.
    route: list[RouteStop] = field(default_factory=list)
    stop: int = 0
    loop: bool = False
    # Seconds to the current stop, while going to one.
    eta: float | None = None
    # Map-frame point that stopped it, and seconds it has waited, while blocked.
    blocked_at: tuple[float, float] | None = None
    waited: float | None = None
    # Keeping the map up to date (see NavSession.map_upkeep_status), or None.
    map_upkeep: dict | None = None
    # Finding the robot on the map on request (NavSession.find).
    finding: bool = False


@dataclass
class Preview:
    """A planned path that nobody drives (see :meth:`NavSession.preview`)."""

    ok: bool
    path: list[tuple[float, float]]
    length: float
    eta: float | None
    message: str | None


@dataclass
class _Find:
    """Finding the robot on the map on request (see NavSession.find)."""

    # "search", "turn", "check" (a search of what was gathered), "pick",
    # "move", "look" (a turn after a move) or "face" (a turn before one).
    phase: str
    at: float  # when the phase began
    yaw: float = 0.0  # heading at the last frame while turning (rad)
    turned: float = 0.0
    # When the moves began, from where, and the spots it searched from
    # (odometry frame).
    since: float | None = None
    start: tuple[float, float] | None = None
    visited: list[tuple[float, float]] = field(default_factory=list)
    # Moves made and how far they went in all (m); the best match so far.
    moves: int = 0
    distance: float = 0.0
    best: float = 0.0
    # The move under way, where it began, and headings tried from here that
    # were stopped.
    move: Move | None = None
    origin: tuple[float, float] = (0.0, 0.0)
    avoid: list[float] = field(default_factory=list)
    picks: int = 0
    # The localizer's finished searches when a check began.
    finished: int = 0
    # How far a look turns (rad, signed), and the side the next turns.
    goal: float = 0.0
    side: float = 1.0
    # Why no move was found, for the message.
    stuck: bool = False
    # The score the best match needed (see Localizer.best_bar).
    bar: float = MATCH_RATIO


@dataclass
class _Look:
    """A turn in place to look all around (see NavSession._start_look)."""

    yaw: float  # heading at the last fix (rad)
    since: float
    turned: float = 0.0  # how far it has turned so far (rad)


@dataclass
class _Goal:
    name: str
    pose: Pose2D
    # The saved waypoint this goal is, or None for a picked point.
    waypoint: str | None = None
    # The name a picked point was given (see NavSession.goto), or None.
    label: str | None = None
    # How near counts as arrived (m), or None for DriveConfig.goal_tolerance.
    tolerance: float | None = None


# Driving averages this share of the top speed, with ramps and slow-downs.
_CRUISE = 0.85


def travel_time(
    path: list[tuple[float, float]],
    drive: DriveConfig,
    start_yaw: float | None = None,
    end_yaw: float | None = None,
) -> float:
    """About how long (s) driving ``path`` takes, turns included."""
    turn = 0.0
    length = 0.0
    headings: list[float] = []
    if len(path) >= 2:
        steps = np.diff(np.asarray(path, float), axis=0)
        lengths = np.hypot(steps[:, 0], steps[:, 1])
        keep = lengths > 1e-6
        headings = np.arctan2(steps[keep, 1], steps[keep, 0]).tolist()
        length = float(lengths.sum())
    if start_yaw is not None:
        headings.insert(0, start_yaw)
    if end_yaw is not None:
        headings.append(end_yaw)
    for a, b in zip(headings, headings[1:], strict=False):
        turn += abs(math.remainder(b - a, 2 * math.pi))
    speed = max(drive.max_speed * _CRUISE, 1e-6)
    return length / speed + turn / max(drive.max_turn, 1e-6)


# Driving this far (m) from where it first stopped counts as headway: a stop
# zone that flickers clear while the base creeps does not restart the wait.
STUCK_HEADWAY_M = 0.3
# Planning again for a path that is legal but crowded happens at most this
# often (s): in a passage that really is narrow, the new path is the same.
CROWD_REPLAN_S = 2.0


def _gap_ahead(
    level_base: np.ndarray, heading: float, safety: SafetyConfig, depth: float = 0.8
) -> float | None:
    """The free width (m) across ``heading`` (rad, base frame) the scan shows
    ahead of the base, up to ``depth`` past its front, or None when one side
    shows nothing in that window."""
    if level_base is None or not len(level_base):
        return None
    z = level_base[:, 2]
    pts = level_base[(z >= safety.band_low) & (z <= safety.band_high), :2]
    if not len(pts):
        return None
    ux, uy = math.cos(heading), math.sin(heading)
    along = pts[:, 0] * ux + pts[:, 1] * uy
    across = -pts[:, 0] * uy + pts[:, 1] * ux
    front = abs(safety.half_length * ux) + abs(safety.half_width * uy)
    window = (along > -front) & (along < front + depth)
    left = across[window & (across > 0)]
    right = -across[window & (across < 0)]
    if not len(left) or not len(right):
        return None
    return float(left.min() + right.min())


def _blocker(
    pose: Pose2D,
    points_base: np.ndarray,
    points_map: np.ndarray,
    known: np.ndarray,
    unseen: np.ndarray,
    safety: SafetyConfig,
) -> tuple[float, float] | None:
    """Where the robot is blocked: the closest point that isn't a mapped
    wall, in the map frame. Falls back to the closest remembered obstacle the
    lidar can't see (``unseen``, base frame)."""
    z = points_base[:, 2]
    band = (z >= safety.band_low) & (z <= safety.band_high) & ~known
    if band.any():
        pts = points_base[band, :2]
        dx = np.maximum(np.abs(pts[:, 0]) - safety.half_length, 0.0)
        dy = np.maximum(np.abs(pts[:, 1]) - safety.half_width, 0.0)
        i = int(np.argmin(np.hypot(dx, dy)))
        x, y = points_map[band][i, :2]
        return (round(float(x), 3), round(float(y), 3))
    if len(unseen):
        bx, by = unseen[int(np.argmin(np.hypot(unseen[:, 0], unseen[:, 1])))]
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return (
            round(pose.x + c * bx - s * by, 3),
            round(pose.y + s * bx + c * by, 3),
        )
    return None


class NavSession:
    def __init__(
        self,
        nav_map: Map,
        t_base_lidar: np.ndarray,
        *,
        drive: Drive | None = None,
        config: NavConfig | None = None,
        initial_pose: Pose2D | None = None,
        localizer: Localizer | None = None,
        upkeep: MapUpkeep | None = None,
    ) -> None:
        self.config = config or NavConfig()
        self.map = nav_map
        self.t_base_lidar = t_base_lidar
        self.localizer = localizer or Localizer(
            nav_map, t_base_lidar, self.config.localizer, self.config.odometry
        )
        self.planner = Planner(nav_map.grid, self.config.planner)
        self.monitor = ObstacleMonitor(self.config.safety)
        self.walls = WallField(nav_map.grid)
        self.obstacles = ObstacleLayer(
            self.planner.layer_shape,
            self.planner.origin,
            self.planner.layer_res,
            self.config.obstacles,
        )
        self._layer_pushed = -1
        self._layer_pushed_at = -math.inf
        self.stale = StaleCells.for_planner(self.planner, nav_map, self.config.stale)
        self._stale_pushed = 0
        self._stale_pushed_at = -math.inf
        self._stale_at = -math.inf
        self.waypoints = (
            NavWaypoints.load(nav_map.name) if nav_map.name else NavWaypoints("")
        )
        self.drive = drive
        self.initial_pose = initial_pose

        self._lock = threading.RLock()
        self.state = LOCALIZING
        self.message = LOOKING
        # The route, and the index of the stop it is going to.
        self._route: list[_Goal] = []
        self._stop = 0
        self._loop = False
        # A route that failed, which retry() picks up again: (route, stop, loop).
        self._resume: tuple[list[_Goal], int, bool] | None = None
        self._blocked_at: tuple[float, float] | None = None
        self._waited: float | None = None
        self._unseen_last = np.zeros((0, 2))
        # Finding the robot on the map on request, and a request not taken yet.
        self._find: _Find | None = None
        self._find_request = False
        # What the lidar showed lately while finding the robot (see .explore).
        self._view = LocalView(self.config.safety)
        # How the last find ended without finding the robot, shown until it
        # is found or asked to find it again.
        self._find_failed: str | None = None
        # Turning in place to look all around, and whether it already did
        # for this goal.
        self._look: _Look | None = None
        self._looked = False
        # With no way to the goal, the spot it drives to for a closer look at
        # what blocks it (see _plan), and the spots it already looked from.
        self._probe: tuple[float, float] | None = None
        self._probed: list[tuple[float, float]] = []
        # Where it first stopped since it last made headway, and when: a
        # way that stays blocked counts from then, however often the stop
        # zone flickers clear (see follow).
        self._stuck_since: float | None = None
        self._stuck_at: tuple[float, float] | None = None
        # Since when no plan was found (see NavConfig.no_path_grace), and the
        # last spot to look from it told the log about.
        self._no_plan_since: float | None = None
        self._probe_said: tuple[float, float] | None = None
        # When it last planned again for a crowded path (see _remember).
        self._crowd_replan_at = -math.inf
        # Why the last plan failed: (start, goal, NoPath text).
        self._no_path: tuple[tuple[float, float], tuple[float, float], str] | None = (
            None
        )
        # The latest scan in the map frame, with heights above the floor,
        # and when a scan last had a point the robot could hit in each
        # planner cell.
        self._last_level: np.ndarray | None = None
        self._hit_at = np.full(self.planner.shape, -math.inf)
        self._now = -math.inf
        self._goal: _Goal | None = None
        self._follower: PathFollower | None = None
        self.path: list[tuple[float, float]] = []
        self._blocked_since: float | None = None
        self._last_replan = 0.0
        self.fix: Fix | None = None
        self._cmd = (0.0, 0.0, 0.0)
        self._cmd_time = -math.inf
        self._nearest = math.inf
        self._remaining = 0.0
        self._saved_pose_at = 0.0
        self._pending_pose: Pose2D | None = None
        self.last_points: np.ndarray | None = None  # latest scan, map frame

        # Keeping the map up to date (see the module docs).
        self.upkeep = upkeep
        #: Ticks each time the session switches to another version of the map.
        self.map_version = 0
        # A new version of the map, ready to switch to: (map, localizer's
        # index, planner, wall field).
        self._map_swap: tuple | None = None
        self._upkeep_job: Future | None = None
        self._upkeep_checked = -math.inf
        self._upkeep_tried = -math.inf
        self._upkeep_error: str | None = None
        # Where the robot has stood still since when: (pose, now).
        self._still: tuple[Pose2D, float] | None = None

        self._halt = threading.Event()
        self._threads: list[threading.Thread] = []

    # -- goals (any thread) ---------------------------------------------

    def _resolve(self, target: str | Pose2D, name: str | None = None) -> _Goal:
        if isinstance(target, Pose2D):
            # Messages read "Going to the goal (3.2 m)." for a picked point.
            return _Goal(name or "the goal", target, label=name)
        return _Goal(target, self.waypoints.get(target).pose, waypoint=target)

    def goto(
        self,
        targets: list[str | Pose2D],
        loop: bool = False,
        names: list[str] | None = None,
        tolerance: float | None = None,
    ) -> None:
        """Drive to each target in turn (waypoint names or poses).

        With ``loop``, it starts over at the first after the last. ``names``
        names the poses in messages ("Going to viewpoint 3"), in order.
        ``tolerance`` (m): how near each target counts as arrived, for a short
        exact move (the robot backing out with something in its grippers);
        None keeps :attr:`DriveConfig.goal_tolerance`.
        """
        named = list(names or [])
        named += [None] * (len(targets) - len(named))
        goals = [self._resolve(t, n) for t, n in zip(targets, named, strict=False)]
        if tolerance is not None:
            goals = [replace(g, tolerance=float(tolerance)) for g in goals]
        if not goals:
            return
        with self._lock:
            self._start_route(goals, 0, loop)

    def _start_route(self, goals: list[_Goal], stop: int, loop: bool) -> None:
        self._route = goals
        self._loop = loop
        self._resume = None
        self._stop = stop
        self._go_to_stop()

    def find(self) -> None:
        """Find the robot on the map again, as Find robot does, and turn in
        place to see all around if that doesn't find it soon. Then a few
        short moves, a search after each (see :mod:`.explore`).

        For a robot that is lost or not found yet (pushed by hand, or after
        the power or the lidar came back). A match counts only at the usual
        bar (:data:`~.localization.MATCH_RATIO`), and one found after a move
        only once it holds again from another spot. Nothing happens when the
        robot is on the map. :attr:`finding` says whether it is still at it;
        the status message says how far it got and how it ended.
        """
        with self._lock:
            fix = self.fix
            if fix is not None and fix.localized and self.state != NOT_LOCALIZED:
                return
            self._find_request = True

    @property
    def finding(self) -> bool:
        """Whether a :meth:`find` is under way."""
        with self._lock:
            return self._find_request or self._find is not None

    def _end_find(self, now: float) -> None:
        if self._find is None:
            return
        self._find = None
        self._view.clear()
        self.localizer.gather(None)
        self._set_command(0.0, 0.0, 0.0, now)

    def cancel(self, message: str = "Stopped.") -> None:
        with self._lock:
            self._find_request = False
            if self._find is not None:
                self._end_find(time.monotonic())
            self._drop_route()
            self._resume = None
            self._set_command(0.0, 0.0, 0.0)
            if self.state not in (LOCALIZING, NOT_LOCALIZED):
                self.state = STOPPED
            self.message = message

    def retry(self) -> bool:
        """Look for a way again now. Returns False when there is nothing to retry.

        While going somewhere, it plans again from where the robot is and
        starts the wait over. After a stop it couldn't reach or gave up on,
        it picks the route up again at that stop.
        """
        with self._lock:
            if self._goal is not None:
                self._follower = None
                self._blocked_since = None
                self._blocked_at = None
                self._waited = None
                self.path = []
                if self.state == BLOCKED:
                    self.state = DRIVING
                self.message = f"Looking for a way to {self._goal.name} again."
                return True
            if self._resume is None:
                return False
            route, stop, loop = self._resume
            self._start_route(route, stop, loop)
            return True

    def _drop_route(self) -> None:
        self._route = []
        self._stop = 0
        self._look = None
        self._goal = None
        self._follower = None
        self.path = []
        self._blocked_since = None
        self._blocked_at = None
        self._waited = None

    def _fail(self) -> None:
        """Drop the route after a stop it can't reach, so retry() can resume it."""
        resume = (self._route, self._stop, self._loop) if self._route else None
        self._drop_route()
        self._resume = resume

    def set_pose(self, pose: Pose2D) -> None:
        """Tell the localizer where the robot is (applied on the next frame)."""
        with self._lock:
            self._pending_pose = pose

    def add_waypoint(self, name: str, pose: Pose2D | None = None) -> Pose2D:
        """Save a waypoint at ``pose``, or where the robot is when None.

        A pose given must be on clear floor the map shows.
        """
        if pose is None:
            fix = self.fix
            if fix is None or not fix.localized:
                raise RuntimeError(
                    "The robot isn't on the map, so there's no position to save."
                )
            pose = fix.pose2d
        else:
            self._check_spot(pose)
        self.waypoints.set(name, pose)
        self.waypoints.save()
        return pose

    def update_waypoint(
        self, name: str, new_name: str | None = None, pose: Pose2D | None = None
    ) -> Pose2D:
        """Rename a waypoint, move it, or both. A new pose must be on clear floor."""
        if pose is not None:
            self._check_spot(pose)
        wp = self.waypoints.update(name, new_name=new_name, pose=pose)
        self.waypoints.save()
        return wp.pose

    def delete_waypoint(self, name: str) -> None:
        self.waypoints.remove(name)
        self.waypoints.save()

    def spot_is_clear(self, x: float, y: float) -> bool:
        """Whether the map shows clear floor at ``(x, y)`` the base fits on.

        Only the saved map counts: remembered obstacles come and go.
        """
        p = self.planner
        r, c = (int(v) for v in p.cell(x, y))
        if not (0 <= r < p.shape[0] and 0 <= c < p.shape[1]):
            return False
        return bool(
            p.known_free[r, c]
            and not p.occupied[r, c]
            and p.map_distance[r, c] >= p.config.tight_radius
        )

    def _check_spot(self, pose: Pose2D) -> None:
        if not all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw)):
            raise ValueError("Waypoint coordinates must be finite numbers.")
        if not self.spot_is_clear(pose.x, pose.y):
            raise ValueError(
                "That spot is outside the map or too close to something. "
                "Pick a clear spot on the floor."
            )

    def clear_obstacles(self) -> None:
        """Forget the remembered obstacles. A drive plans again without them."""
        with self._lock:
            self.obstacles.clear()
            self.obstacles.version += 1
            self._layer_pushed = self.obstacles.version
            self._layer_pushed_at = -math.inf
            self.planner.set_layer(None)
            self.planner.set_obstacles(None)
            if self._goal is not None:
                self._follower = None

    def preview(
        self, target: str | Pose2D, start: str | Pose2D | None = None
    ) -> Preview:
        """Plan a path to ``target`` without driving or changing the drive.

        From where the robot is, or from ``start`` (to preview a later leg
        of a route). Raises KeyError for a waypoint that doesn't exist.
        """
        goal = self._resolve(target)
        origin = None if start is None else self._resolve(start).pose
        with self._lock:
            if origin is None:
                fix = self.fix
                if fix is None or not fix.localized:
                    return Preview(
                        False,
                        [],
                        0.0,
                        None,
                        "The robot isn't on the map yet. It keeps looking by "
                        "itself. Wait until it is found.",
                    )
                origin = fix.pose2d
            a, b = (origin.x, origin.y), (goal.pose.x, goal.pose.y)
            note = None
            try:
                path = self.planner.plan(a, b)
            except NoPath as exc:
                path = self._plan_through_remembered(a, b)
                if path is None:
                    why = self._explain(a, b, str(exc))
                    return Preview(
                        False, [], 0.0, None, f"Can't reach {goal.name}: {why}"
                    )
                note = (
                    "Remembered obstacles block the way. The robot drives up "
                    "to them and waits."
                )
            drive = self.config.drive
            return Preview(
                True,
                path,
                path_length(path),
                travel_time(path, drive, origin.yaw, goal.pose.yaw),
                note,
            )

    def _go_to_stop(self) -> None:
        goal = self._route[self._stop]
        self._goal = goal
        self._look = None
        self._looked = False
        self._probe = None
        self._probed = []
        self._stuck_since = None
        self._stuck_at = None
        self._no_plan_since = None
        self._probe_said = None
        self._follower = None
        self._blocked_since = None
        self._blocked_at = None
        self._waited = None
        self.state = DRIVING
        self.message = f"Going to {goal.name}."

    def _next_goal(self) -> None:
        nxt = self._stop + 1
        if nxt >= len(self._route):
            if not (self._loop and self._route):
                self._drop_route()
                return
            nxt = 0
        self._stop = nxt
        self._go_to_stop()

    # -- per-frame logic -------------------------------------------------

    def set_base_speed(self, linear: float, angular: float) -> None:
        """Set the base's speed (m/s) and turn rate (rad/s) at a full command.

        Commands are sent normalized, so these must match the base that
        drives, or every speed and turn comes out scaled by the mismatch.
        """
        if not (linear > 0.0 and angular > 0.0):
            raise ValueError("base speeds must be positive")
        with self._lock:
            self.config.drive.base_max_linear = float(linear)
            self.config.drive.base_max_angular = float(angular)

    def _set_command(
        self, vx: float, vy: float, wz: float, now: float | None = None
    ) -> None:
        self._cmd = self.config.drive.normalize(vx, vy, wz)
        self._cmd_time = time.monotonic() if now is None else now

    def _plan(self, pose: Pose2D) -> bool:
        assert self._goal is not None
        start, end = (pose.x, pose.y), (self._goal.pose.x, self._goal.pose.y)
        self._probe = None
        try:
            path = self.planner.plan(start, end)
        except NoPath as exc:
            if self._plan_approach(start, end):
                return True
            path = self._plan_through_remembered(start, end)
            if path is None:
                self.path = []
                self._follower = None
                self._no_path = (start, end, str(exc))
                self.message = f"Can't reach {self._goal.name}: {exc}"
                return False
        self.path = path
        self._remaining = path_length(path)
        # Where the base has no room to turn, it lines up with the path.
        drive = self.config.drive
        if self._goal.tolerance is not None:
            drive = replace(drive, goal_tolerance=self._goal.tolerance)
        self._follower = PathFollower(
            path,
            self._goal.pose.yaw,
            drive,
            tight=self.planner.tight_spans(path),
        )
        self.message = f"Going to {self._goal.name} ({path_length(path):.1f} m)."
        return True

    def _plan_approach(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> bool:
        """With no way to the goal, drive closer to what blocks the way.

        The way that crosses the fewest blocked cells (see
        :meth:`.planner.Planner.approach`) starts on open floor. The robot
        drives that open part, up to the last spot it may stand before the
        first blocked cell, and plans again from there: from closer, the
        lidar sees past what blocked its view, a mapped thing that is gone
        clears and a remembered one it sees through drops. Each spot is
        driven to once per goal, so it doesn't go back and forth.
        """
        assert self._goal is not None
        if not self.config.approach:
            return False
        found = self.planner.approach(start, end)
        if found is None:
            return False
        path, why = found
        stop = path[-1]
        reach = self.config.planner.start_escape
        if any(math.dist(stop, p) < reach for p in self._probed):
            return False
        # A spot it already stands at shows nothing new.
        if math.dist(stop, start) < reach:
            return False
        self._probe = (float(stop[0]), float(stop[1]))
        self.path = path
        self._remaining = path_length(path)
        self._follower = PathFollower(
            path, None, self.config.drive, tight=self.planner.tight_spans(path)
        )
        detail = self._describe(why) if why else None
        where = f" near ({stop[0]:.1f}, {stop[1]:.1f})"
        self.message = (
            f"No clear way to {self._goal.name} yet. Going closer to look at "
            f"what blocks it{where}." + (f" {detail}" if detail else "")
        )
        said = self._probe_said
        if said is None or math.dist(said, self._probe) > reach:
            self._probe_said = self._probe
            _logger.info("nav: %s", self.message)
        return True

    def _plan_through_remembered(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> list[tuple[float, float]] | None:
        """A path that ignores the remembered obstacles, if only they block it.

        A remembered obstacle can be a person who stopped in a doorway. The
        robot then drives up to it and waits, as it does for anything new in
        its way, instead of giving up on the goal.
        """
        if not self.obstacles.confirmed.any():
            return None
        self.planner.set_layer(None)
        try:
            return self.planner.plan(start, end)
        except NoPath:
            return None
        finally:
            self.planner.set_layer(self.obstacles.confirmed)

    def step(
        self,
        frame: LidarFrame,
        imu: list[ImuSample] | None = None,
        now: float | None = None,
    ) -> DriveCommand | None:
        """Process one frame. Returns the command it set, if driving."""
        now = time.monotonic() if now is None else now
        with self._lock:
            pending, self._pending_pose = self._pending_pose, None
        if pending is not None:
            self._apply_pose(pending)
        elif self.fix is None and self.initial_pose is not None:
            self.localizer.look(self.initial_pose, told=True)
            self.initial_pose = None
        return self.follow(self.localizer.update(frame, imu), now)

    def _apply_pose(self, pose: Pose2D) -> None:
        self.localizer.set_pose(pose)
        with self._lock:
            self.message = "Position set. Checking it against the map..."

    def _not_localized(self, fix: Fix, now: float) -> None:
        """Hold still while the localizer looks for the robot."""
        with self._lock:
            self.fix = fix
            self.last_points = None
            if self._goal is not None or self.state == DRIVING:
                self._set_command(0.0, 0.0, 0.0, now)
            self._look = None
            if self.config.stop_when_lost:
                self._drop_route()
            if fix.state == LOST:
                self.state = NOT_LOCALIZED
                self.message = (
                    "Lost on the map. Stopped. Looking for the robot again. Give "
                    "the lidar a clear view."
                )
            else:
                searched = self.localizer.searches > 0
                self.state = NOT_LOCALIZED if searched else LOCALIZING
                self.message = STILL_LOOKING if searched else LOOKING
                if searched and fix.match_ratio > 0.0:
                    # Say how close the search came, and what helps.
                    self.message = (
                        "Still looking for the robot on the map: the best match "
                        f"is {round(fix.match_ratio * 100)}%, and it needs "
                        f"{round(MATCH_RATIO * 100)}%. Turn the robot so the "
                        "lidar sees walls the map has, or press Find robot."
                    )
            if self._find_failed is not None:
                self.message = self._find_failed
            if self._find_request:
                self._find_request = False
                self._find_failed = None
                if self._find is None:
                    self._find = _Find("search", now)
                    # Search again at once, from the start, as Find robot does.
                    self.localizer.look()
            if self._find is not None:
                self._find_step(fix, now)

    def _find_step(self, fix: Fix, now: float) -> None:
        """One frame of :meth:`find` while the robot isn't found."""
        cfg = self.config
        f = self._find
        assert f is not None
        points = fix.odometry.points.astype(np.float64)
        plane = floor_plane(points, cfg.safety)
        level_base = points.copy()
        level_base[:, 2] = floor_heights(points, plane, cfg.safety)
        odo = getattr(fix.odometry, "pose", None)
        t_odom_base = fix.pose if odo is None else np.asarray(odo, np.float64)
        here = pose2d(t_odom_base)
        best = float(getattr(self.localizer, "best_match", fix.match_ratio))
        if best > f.best:
            f.best = best
            f.bar = float(getattr(self.localizer, "best_bar", MATCH_RATIO))
        restarted = self._view.add(
            t_odom_base, level_base, int(getattr(fix.odometry, "epoch", 0))
        )
        yaw = here.yaw
        if f.phase == "search":
            self.message = LOOKING
            if now - f.at < cfg.find_turn_after:
                return
            self.localizer.gather(math.radians(cfg.find_spread_deg))
            if self._room_to_turn(level_base):
                f.phase, f.at, f.yaw = "turn", now, yaw
            else:
                self._find_check(now)
        if f.phase == "turn":
            f.turned += abs(math.remainder(yaw - f.yaw, 2 * math.pi))
            f.yaw = yaw
            verdict = self.monitor.check(level_base, 0.0, 0.0)
            if (
                f.turned < cfg.look_turn
                and not verdict.stop
                and now - f.at < cfg.look_timeout
            ):
                self.message = "Turning in place to look all around for the robot."
                self._set_command(0.0, 0.0, cfg.look_speed, now)
                return
            self._set_command(0.0, 0.0, 0.0, now)
            self._find_check(now)
        if f.since is not None:
            if now - f.since > cfg.explore.timeout:
                self._find_give_up(now)
                return
            if restarted and f.phase in ("move", "face", "look"):
                # The odometry started over: what it saw no longer lines up.
                # Stop, and look around again from here.
                _logger.info("finding the robot: lidar odometry started over")
                self._set_command(0.0, 0.0, 0.0, now)
                if f.phase == "move":
                    moved = math.hypot(here.x - f.origin[0], here.y - f.origin[1])
                    if moved >= 0.1:
                        f.moves += 1
                        f.distance += moved
                f.move = None
                self._find_look(now, yaw, level_base, here)
                return
            if not getattr(fix.odometry, "tracked", True) and f.phase in (
                "move",
                "face",
                "look",
            ):
                # Odometry didn't place this scan: hold still until it does.
                self._set_command(0.0, 0.0, 0.0, now)
                return
        if f.phase == "check":
            loc = self.localizer
            done = getattr(loc, "finished", f.finished + 1) > f.finished and not (
                getattr(loc, "searching", False)
            )
            if not done and now - f.at < cfg.find_wait:
                self.message = self._find_progress("Searching the map.")
                return
            self._find_after_check(now, here, level_base)
            if self._find is None or f.phase != "pick":
                return
        if f.phase == "pick":
            self._find_pick(now, here, level_base)
        if f.phase == "face":
            self._find_face(now, here, level_base)
        if f.phase == "move":
            self._find_move(now, here, level_base)
        if f.phase == "look":
            self._find_turn(now, here, level_base)

    # -- finding the robot: moves ----------------------------------------------

    def _find_check(self, now: float) -> None:
        """Search what was gathered so far."""
        f = self._find
        assert f is not None
        loc = self.localizer
        f.phase, f.at = "check", now
        f.finished = int(getattr(loc, "finished", 0))
        self.message = self._find_progress("Searching the map.")
        search_now = getattr(loc, "search_now", None)
        if search_now is not None:
            search_now()

    def _find_after_check(
        self, now: float, here: Pose2D, level_base: np.ndarray
    ) -> None:
        """A search came back without finding the robot: move, or give up."""
        cfg = self.config
        f = self._find
        assert f is not None
        if cfg.explore.moves <= 0:
            self._find_give_up(now)
            return
        if f.since is None:
            # The moves begin: a match found from now on must hold again
            # from another spot.
            f.since, f.start = now, (here.x, here.y)
            f.visited = [(here.x, here.y)]
            self.localizer.gather(math.radians(cfg.find_spread_deg), confirm=True)
        else:
            f.visited.append((here.x, here.y))
        pending = getattr(self.localizer, "candidate", None) is not None
        # One more move to check a match found on the last one.
        if f.moves >= cfg.explore.moves + (1 if pending else 0):
            self._find_give_up(now)
            return
        f.phase, f.at, f.avoid = "pick", now, []

    def _find_pick(self, now: float, here: Pose2D, level_base: np.ndarray) -> None:
        cfg = self.config
        f = self._find
        assert f is not None
        f.picks += 1
        seen = np.vstack([level_base, self._view.obstacles_base(here)])
        can_turn = self._room_to_turn(seen)
        move = None
        if f.picks <= 3 * cfg.explore.moves + 3 and f.start is not None:
            move = choose_move(
                self._view,
                here,
                start=f.start,
                visited=f.visited,
                can_turn=can_turn,
                config=cfg.explore,
                safety=cfg.safety,
                avoid=f.avoid,
            )
        if move is None:
            f.stuck = True
            self._find_give_up(now)
            return
        _logger.info(
            "finding the robot: moving %.2f m toward %.0f deg (%.2f m clear)",
            move.distance,
            math.degrees(move.heading),
            move.clear,
        )
        f.move, f.origin, f.at = move, (here.x, here.y), now
        f.phase = "face" if move.face else "move"

    def _find_face(self, now: float, here: Pose2D, level_base: np.ndarray) -> None:
        """Turn to face the move."""
        cfg = self.config
        f = self._find
        assert f is not None and f.move is not None
        error = math.remainder(f.move.heading - here.yaw, 2 * math.pi)
        if abs(error) < math.radians(4.0):
            self._set_command(0.0, 0.0, 0.0, now)
            f.phase, f.at = "move", now
            return
        seen = np.vstack([level_base, self._view.obstacles_base(here)])
        if self.monitor.check(seen, 0.0, 0.0).stop or now - f.at > cfg.look_timeout:
            self._set_command(0.0, 0.0, 0.0, now)
            f.avoid.append(f.move.heading)
            f.phase = "pick"
            self._find_pick(now, here, level_base)
            return
        self.message = self._find_progress("Turning to face the next move.")
        wz = math.copysign(min(cfg.look_speed, max(0.1, 1.5 * abs(error))), error)
        self._set_command(0.0, 0.0, wz, now)

    def _find_move(self, now: float, here: Pose2D, level_base: np.ndarray) -> None:
        """Drive the move, stopping for anything in the way."""
        cfg = self.config
        ex = cfg.explore
        f = self._find
        assert f is not None and f.move is not None and f.start is not None
        move = f.move
        moved = math.hypot(here.x - f.origin[0], here.y - f.origin[1])
        left = move.distance - moved
        speed = min(ex.speed, max(0.05, left))
        rel = math.remainder(move.heading - here.yaw, 2 * math.pi)
        vx, vy = speed * math.cos(rel), speed * math.sin(rel)
        seen = np.vstack([level_base, self._view.obstacles_base(here)])
        verdict = self.monitor.check(seen, vx, vy)
        self._nearest = verdict.nearest
        out = math.hypot(here.x - f.start[0], here.y - f.start[1]) > ex.reach + 0.05
        late = now - f.at > move.distance / ex.speed * 2.0 + 5.0
        if left > 0.02 and not verdict.stop and not out and not late:
            self.message = self._find_progress("Moving a little to see more.")
            self._set_command(vx, vy, 0.0, now)
            return
        self._set_command(0.0, 0.0, 0.0, now)
        f.move = None
        if moved < 0.1:
            # Stopped before it got anywhere: try another way from here.
            f.avoid.append(move.heading)
            f.phase = "pick"
            self._find_pick(now, here, level_base)
            return
        f.moves += 1
        f.distance += moved
        _logger.info(
            "finding the robot: moved %.2f m (%d moves, %.2f m in all)%s",
            moved,
            f.moves,
            f.distance,
            ", stopped for something in the way" if verdict.stop else "",
        )
        self._find_look(now, here.yaw, level_base, here)

    def _find_look(
        self, now: float, yaw: float, level_base: np.ndarray, here: Pose2D
    ) -> None:
        """Turn a little to see more from here, then search; or search now
        where it has no room to turn."""
        cfg = self.config
        f = self._find
        assert f is not None
        seen = np.vstack([level_base, self._view.obstacles_base(here)])
        if cfg.explore.look_turn <= 0.0 or not self._room_to_turn(seen):
            self._find_check(now)
            return
        f.phase, f.at, f.yaw, f.turned = "look", now, yaw, 0.0
        f.goal = f.side * cfg.explore.look_turn
        f.side = -f.side

    def _find_turn(self, now: float, here: Pose2D, level_base: np.ndarray) -> None:
        """Keep turning to look around, then search."""
        cfg = self.config
        f = self._find
        assert f is not None
        f.turned += abs(math.remainder(here.yaw - f.yaw, 2 * math.pi))
        f.yaw = here.yaw
        seen = np.vstack([level_base, self._view.obstacles_base(here)])
        if (
            f.turned < abs(f.goal)
            and not self.monitor.check(seen, 0.0, 0.0).stop
            and now - f.at < cfg.look_timeout
        ):
            self.message = self._find_progress("Turning to look around.")
            self._set_command(0.0, 0.0, math.copysign(cfg.look_speed, f.goal), now)
            return
        self._set_command(0.0, 0.0, 0.0, now)
        self._find_check(now)

    def _find_tally(self) -> str:
        """How far the moves got: "moved 3 times, 1.2 m in all, best match
        74%, needs 80%"."""
        f = self._find
        assert f is not None
        times = "time" if f.moves == 1 else "times"
        moved = f"moved {f.moves} {times}, {f.distance:.1f} m in all"
        best = round(f.best * 100)
        if f.best >= f.bar:
            # A match at the bar from one spot only.
            return f"{moved}, a {best}% match didn't hold from another spot"
        return f"{moved}, best match {best}%, needs {round(f.bar * 100)}%"

    def _find_progress(self, doing: str) -> str:
        f = self._find
        assert f is not None
        if f.since is None:
            return LOOKING
        cand = getattr(self.localizer, "candidate", None)
        if cand is not None:
            return (
                f"Found a likely match ({round(cand * 100)}%). Checking it from "
                f"another spot. {doing}"
            )
        return f"Still looking: {self._find_tally()}. {doing}"

    def _find_give_up(self, now: float) -> None:
        f = self._find
        assert f is not None
        if f.since is None:
            best = round(f.best * 100)
            text = (
                f"Couldn't find the robot on the map: the best match is {best}%, "
                f"and it needs {round(f.bar * 100)}%. Drive it where the "
                "lidar sees walls the map has, then try again."
            )
        else:
            room = (
                " There's no clear floor to move to."
                if f.stuck and f.moves < self.config.explore.moves
                else ""
            )
            text = (
                f"Couldn't find the robot on the map: {self._find_tally()}.{room} "
                "Drive the robot to a spot with walls in view, or press Find robot."
            )
        _logger.info("finding the robot: gave up. %s", text)
        self._end_find(now)
        self._find_failed = self.message = text

    def _room_to_turn(self, level_base: np.ndarray) -> bool:
        """Whether the scan shows the circle the base's corners sweep clear,
        with the obstacle monitor's turning margin."""
        safety = self.config.safety
        reach = math.hypot(safety.half_length, safety.half_width) + safety.turn_margin
        z = level_base[:, 2]
        band = (z >= safety.band_low) & (z <= safety.band_high)
        close = np.hypot(level_base[band, 0], level_base[band, 1]) <= reach
        # As many points as stop the obstacle monitor: one is noise.
        return int(close.sum()) < safety.min_points

    def _found_elsewhere(self, now: float) -> None:
        """The robot was driving from the wrong place on the map: stop."""
        with self._lock:
            if self._goal is None and self.state != DRIVING:
                return
            self._drop_route()
            self._set_command(0.0, 0.0, 0.0, now)
            self.state = STOPPED
            self.message = (
                "Stopped: the robot was in another place on the map than it "
                "thought. Choose where to go again."
            )

    def follow(self, fix: Fix, now: float | None = None) -> DriveCommand | None:
        """Plan and steer from one fix. Returns the command it set, if driving.

        :meth:`step` calls this after localizing a frame. A caller that runs
        its own :class:`Localizer` calls it directly with each fix.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            pending, self._pending_pose = self._pending_pose, None
        if pending is not None:
            # Set by the operator while someone else localizes (the panel's
            # live map, on its thread): the next fix starts from it.
            self._apply_pose(pending)
        if self._map_swap is not None:
            self._take_map_swap()
        if not fix.localized:
            self._not_localized(fix, now)
            return None
        with self._lock:
            self._find_failed = None
            if self._find is not None or self._find_request:
                self._find_request = False
                self._end_find(now)
                self.message = "Found the robot on the map."
        if fix.moved:
            self._found_elsewhere(now)
        pose = fix.pose2d
        points_base = fix.odometry.points.astype(np.float64)
        points_map = transform_points(fix.pose, points_base)
        # Heights above the floor this scan shows (see .safety), for the
        # obstacle monitor and the remembered obstacles alike. The map
        # frame's heights carry the fix's height and tilt error: a few
        # centimetres there put a low obstacle below the band, so it would
        # stop the robot without ever being remembered or planned around.
        safety = self.config.safety
        plane = floor_plane(points_base, safety)
        heights = floor_heights(points_base, plane, safety)
        lidar_height = float(
            floor_heights(self.t_base_lidar[None, :3, 3], plane, safety)[0]
        )
        level = points_map.copy()
        level[:, 2] = heights
        level_base = points_base.copy()
        level_base[:, 2] = heights
        if self.upkeep is not None:
            self._keep_map(fix, heights, lidar_height, now)
        with self._lock:
            if self.state == LOCALIZING:
                self.state = DRIVING if self._goal else IDLE
                self.message = "Ready."
            self.fix = fix
            self.last_points = points_map.astype(np.float32)
            self._last_level = level
            self._note_hits(level, now)
            if (
                now - self._saved_pose_at > 2.0
                and fix.match_ratio >= MATCH_RATIO
                and self.map.name
            ):
                save_last_pose(self.map.name, pose)
                self._saved_pose_at = now
            if self.state == NOT_LOCALIZED:
                if fix.state != OK:
                    # Wait for a clear match before driving again.
                    if self._goal is not None:
                        self._set_command(0.0, 0.0, 0.0, now)
                    return None
                self.state = DRIVING if self._goal else IDLE
                # It may not be where the path was planned from.
                self._follower = None
                self.message = "Localized." if not self._goal else self.message
            known = self.walls.near_wall(points_map, self.config.safety.known_tolerance)
            if fix.state == OK and self.config.clear_stale:
                self._clear_stale(pose, fix.pose, level, now, lidar_height)
            if fix.state == OK and self.config.remember_obstacles:
                self._remember(pose, fix.pose, level, known, now, lidar_height)
            if self._goal is None:
                if self.state == DRIVING:
                    self.state = IDLE
                return None
            if self._look is not None:
                return self._look_step(pose, level_base, level, known, now)
            if self._follower is None and not self._plan(pose):
                name = self._goal.name
                if self._start_look(
                    pose, level_base, level, now, f"No way to {name} found yet."
                ):
                    return self._look_step(pose, level_base, level, known, now)
                if self._no_plan_since is None:
                    self._no_plan_since = now
                if now - self._no_plan_since < self.config.no_path_grace:
                    self._set_command(0.0, 0.0, 0.0, now)
                    self.message = f"No way to {name} found yet. Checking again."
                    return None
                self._set_command(0.0, 0.0, 0.0, now)
                self.state = FAILED
                if self._no_path is not None:
                    self.message = (
                        f"Can't reach {name}: {self._explain(*self._no_path)}"
                    )
                self._fail()
                return None
            assert self._follower is not None
            self._no_plan_since = None

            # Obstacle check against the motion we're about to command, at
            # the speed the clearance here allows.
            limit = self._clearance_limit(pose)
            preview = self._follower.command(pose, speed_limit=limit)
            # Remembered obstacles get the small margin only while the path
            # goes around them. One on the path (no way around was found)
            # gets the full stop zone, like anything new.
            remembered = None
            if not self.planner.path_blocked(self.path, (pose.x, pose.y)):
                remembered = self.planner.near_layer(
                    points_map[:, :2], self.config.safety.known_tolerance
                )
            self._unseen_last = self._unseen_obstacles(pose, level)
            verdict = self.monitor.check(
                level_base,
                preview.vx,
                preview.vy,
                wz=preview.wz,
                known=known,
                remembered=remembered,
                unseen=self._unseen_last,
            )
            self._nearest = verdict.nearest
            if verdict.stop and not preview.arrived:
                self._set_command(0.0, 0.0, 0.0, now)
                if self._blocked_since is None:
                    self._blocked_since = now
                if self._stuck_since is None:
                    self._stuck_since = now
                    self._stuck_at = (pose.x, pose.y)
                self.state = BLOCKED
                waited = now - self._blocked_since
                stuck = now - self._stuck_since
                self._waited = waited
                self._blocked_at = _blocker(
                    pose, level_base, points_map, known, self._unseen_last, safety
                )
                self.message = f"Something is in the way. Waiting ({waited:.0f} s)."
                if waited > self.config.look_after and self._start_look(
                    pose, level_base, level, now, "Still blocked."
                ):
                    return None
                if stuck > self.config.give_up_after:
                    self.state = FAILED
                    self.message = self._gave_up(pose, level_base)
                    _logger.info("nav: %s", self.message)
                    self._fail()
                elif (
                    waited > self.config.replan_after
                    and now - self._last_replan > self.config.replan_after
                ):
                    self._last_replan = now
                    self._replan_around(level[~known], pose, now)
                return None
            if self._blocked_since is not None:
                self._blocked_since = None
                self._blocked_at = None
                self._waited = None
                self.state = DRIVING
                self.message = f"Going to {self._goal.name}."
            if (
                self._stuck_at is not None
                and math.dist(self._stuck_at, (pose.x, pose.y)) > STUCK_HEADWAY_M
            ):
                self._stuck_since = None
                self._stuck_at = None
            if verdict.slow:
                limit = min(limit, 0.5 * self.config.drive.max_speed)
            cmd = self._follower.command(pose, speed_limit=limit)
            self._remaining = cmd.remaining
            if cmd.arrived and self._probe is not None:
                # At the spot to look from: plan again with what it sees
                # now. It may turn to look all around once more here.
                self._set_command(0.0, 0.0, 0.0, now)
                self._probed.append(self._probe)
                self._probe = None
                self._follower = None
                self._looked = False
                self._stuck_since = None
                self._stuck_at = None
                self.path = []
                self.message = f"Looking for a way to {self._goal.name} from here."
                return None
            if cmd.arrived:
                self._set_command(0.0, 0.0, 0.0, now)
                name = self._goal.name
                self.planner.set_obstacles(None)
                self._next_goal()
                if self._goal is None:
                    self._remaining = 0.0
                    self.state = ARRIVED
                    self.message = f"Arrived at {name}."
                    self.path = []
                return cmd
            self._set_command(cmd.vx, cmd.vy, cmd.wz, now)
            return cmd

    def _clearance_limit(self, pose: Pose2D) -> float:
        """Top speed (m/s) for the clearance at ``pose``: the nearest
        obstacle the last scan showed, and the mapped walls beside the base."""
        cfg = self.config
        top = cfg.drive.max_speed
        crawl = min(cfg.crawl_speed, top)
        if cfg.crawl_clearance <= 0.0:
            return top
        wall = self.planner.clearance_at(pose.x, pose.y) - cfg.safety.half_width
        near = min(self._nearest, wall)
        if not math.isfinite(near):
            return top
        share = (near - cfg.safety.remembered_margin) / cfg.crawl_clearance
        return crawl + (top - crawl) * min(1.0, max(0.0, share))

    def _gave_up(self, pose: Pose2D, level_base: np.ndarray) -> str:
        """Why it gave up on a way that stayed blocked: what blocks every
        way there when the plan finds none, else what stopped it and how
        wide the gap there is next to what the base needs."""
        assert self._goal is not None
        name = self._goal.name
        start, end = (pose.x, pose.y), (self._goal.pose.x, self._goal.pose.y)
        try:
            self.planner.plan(start, end)
        except NoPath as exc:
            return f"Gave up on {name}: {self._explain(start, end, str(exc))}"
        at = self._blocked_at
        where = "" if at is None else f" at ({at[0]:.1f}, {at[1]:.1f})"
        text = f"Gave up on {name}: the way stayed blocked{where}."
        gap = _gap_ahead(level_base, self._cmd_heading(), self.config.safety)
        if gap is not None:
            cfg = self.config.safety
            text += (
                f" The gap the lidar sees there is {gap:.2f} m. The base is "
                f"{2 * cfg.half_width:.2f} m wide and keeps {cfg.stop_margin:.2f} m "
                "on each side from things it hasn't passed before."
            )
        return text

    def _cmd_heading(self) -> float:
        """The direction (rad, base frame) the path leads from here."""
        if self._follower is None or self.fix is None:
            return 0.0
        preview = self._follower.command(self.fix.pose2d)
        if math.hypot(preview.vx, preview.vy) < 1e-6:
            return 0.0
        return math.atan2(preview.vy, preview.vx)

    # -- looking all around ------------------------------------------------

    def _can_look(
        self, pose: Pose2D, level_base: np.ndarray, level: np.ndarray
    ) -> bool:
        """Whether the base may turn a full circle on the spot now.

        Nothing the map has, the lidar sees or the robot remembers may lie in
        the circle its corners sweep, with the obstacle monitor's turning
        margin for what the lidar sees. Mapped walls are measured to their
        cell's edge, so half a map cell less counts.
        """
        cfg = self.config
        if not cfg.look_around or self._looked:
            return False
        safety = cfg.safety
        corner = math.hypot(safety.half_length, safety.half_width)
        p = self.planner
        r, c = (int(v) for v in p.cell(pose.x, pose.y))
        if not (0 <= r < p.shape[0] and 0 <= c < p.shape[1]):
            return False
        if p.wall_distance[r, c] < corner - 0.5 * p.res:
            return False
        if not self._room_to_turn(level_base):
            return False
        reach = corner + safety.turn_margin
        unseen = self._unseen_obstacles(pose, level)
        return not np.any(np.hypot(unseen[:, 0], unseen[:, 1]) <= reach)

    def _start_look(
        self,
        pose: Pose2D,
        level_base: np.ndarray,
        level: np.ndarray,
        now: float,
        why: str,
    ) -> bool:
        """Turn in place to look all around, once per goal, if it may.

        Axol's lift, arms and body hide part of the lidar's view, mostly
        behind it, and the lidar's pattern fills in over time. A full turn
        shows that floor: mapped things that are gone clear (:mod:`.stale`)
        and remembered ones it sees through drop. Then it plans again.
        """
        if not self._can_look(pose, level_base, level):
            return False
        self._look = _Look(pose.yaw, now)
        self._follower = None
        self.path = []
        self.state = DRIVING
        self._blocked_since = None
        self._blocked_at = None
        self._waited = None
        self.message = f"{why} Turning in place to look all around."
        return True

    def _look_step(
        self,
        pose: Pose2D,
        level_base: np.ndarray,
        level: np.ndarray,
        known: np.ndarray,
        now: float,
    ) -> DriveCommand | None:
        """Keep turning, or stop and plan again once it has looked all around."""
        cfg = self.config
        look = self._look
        assert look is not None and self._goal is not None
        look.turned += abs(math.remainder(pose.yaw - look.yaw, 2 * math.pi))
        look.yaw = pose.yaw
        done = look.turned >= cfg.look_turn or now - look.since > cfg.look_timeout
        if not done:
            self._unseen_last = self._unseen_obstacles(pose, level)
            verdict = self.monitor.check(
                level_base, 0.0, 0.0, known=known, unseen=self._unseen_last
            )
            self._nearest = verdict.nearest
            # Something came close: stop turning.
            done = verdict.stop
        if done:
            self._look = None
            self._looked = True
            self._follower = None
            self._set_command(0.0, 0.0, 0.0, now)
            self.message = f"Looked all around. Looking for a way to {self._goal.name}."
            return None
        self._set_command(0.0, 0.0, cfg.look_speed, now)
        return DriveCommand(0.0, 0.0, cfg.look_speed, self._remaining, False)

    # -- explaining a failed plan ---------------------------------------------

    def _explain(
        self, start: tuple[float, float], goal: tuple[float, float], text: str
    ) -> str:
        """``text`` (a :class:`NoPath` message) with what blocks the way."""
        if text == NO_PATH:
            head = "No clear path to the goal."
        elif text.startswith("The goal is too close"):
            head = text
        else:
            return text
        try:
            found = self.planner.blockers(start, goal)
        except Exception:  # noqa: BLE001 - the plain message still helps
            _logger.exception("nav: explaining a failed plan failed")
            found = []
        detail = self._describe(found)
        if detail is None:
            return text
        return f"{head} {detail}"

    def _describe(self, found: list[Blocker]) -> str | None:
        """What an operator reads about what blocks the way (see
        :meth:`.planner.Planner.blockers`): something on the saved map the
        lidar doesn't see now first, as the operator can fix that, then
        obstacles seen now, then remembered ones."""
        # Furniture before walls: a small thing on the map is more likely gone.
        mapped = sorted((b for b in found if b.kind == MAPPED), key=lambda b: b.size)
        mapped = mapped[:50]
        if mapped and self._last_level is not None:
            checked: set[int] = set()
            for b in mapped:
                if b.thing in checked:
                    continue
                checked.add(b.thing)
                if not self._sees_thing(b):
                    x, y = b.point
                    return (
                        f"The saved map has something at ({x:.1f}, {y:.1f}) that "
                        "the lidar doesn't see now. If it's gone, press Update "
                        "map, or drive the robot clear with the controller."
                    )
        for b in found:
            x, y = b.point
            at = f"({x:.1f}, {y:.1f})"
            if b.kind == LIVE:
                return f"Something the lidar sees at {at} is in the way."
            if b.kind == REMEMBERED:
                return (
                    f"Something the robot saw earlier at {at} is in the way. If "
                    "it's gone, press Clear remembered obstacles."
                )
            if b.kind == UNKNOWN:
                return (
                    f"The way crosses floor the map hasn't seen, near {at}. "
                    "Update the map there."
                )
        if mapped:
            x, y = mapped[0].point
            if self._last_level is None:
                return f"The saved map has something at ({x:.1f}, {y:.1f}) in the way."
            wx, wy = mapped[0].where
            return f"The way is blocked or too narrow at ({wx:.1f}, {wy:.1f})."
        return None

    def _note_hits(self, level: np.ndarray, now: float) -> None:
        """Note the planner cells this scan has points the robot could hit in."""
        safety = self.config.safety
        z = level[:, 2]
        pts = level[(z >= safety.band_low) & (z <= safety.band_high)]
        p = self.planner
        if self._hit_at.shape != p.shape:
            self._hit_at = np.full(p.shape, -math.inf)
        r, c = p.cell(pts[:, 0], pts[:, 1])
        ok = (r >= 0) & (r < p.shape[0]) & (c >= 0) & (c < p.shape[1])
        self._hit_at[r[ok], c[ok]] = now
        self._now = now

    def _sees_thing(self, b: Blocker) -> bool:
        """Whether a recent scan hit the mapped thing ``b`` is part of,
        anywhere: its far side is out of the lidar's view."""
        if self._sees(b.point):
            return True
        p = self.planner
        rows, cols, mask = p.thing(b.thing)
        if not mask.size:
            return False
        k = int(math.ceil(self.config.seen_tolerance / p.res))
        r0, c0 = max(0, rows.start - k), max(0, cols.start - k)
        hit = self._hit_at[r0 : rows.stop + k, c0 : cols.stop + k] >= (
            self._now - self.config.seen_for
        )
        near = np.zeros(hit.shape, bool)
        near[rows.start - r0 : rows.stop - r0, cols.start - c0 : cols.stop - c0] = mask
        near = ndimage.binary_dilation(near, iterations=max(k, 1))
        return bool((hit & near).any())

    def _sees(self, point: tuple[float, float]) -> bool | None:
        """Whether a scan in the last :attr:`NavConfig.seen_for` s had a point
        the robot could hit at ``point`` (None before the first scan)."""
        if self._last_level is None:
            return None
        cfg = self.config
        p = self.planner
        r, c = (int(v) for v in p.cell(*point))
        k = int(math.ceil(cfg.seen_tolerance / p.res))
        r0, c0 = max(0, r - k), max(0, c - k)
        recent = (
            self._hit_at[r0 : r + k + 1, c0 : c + k + 1] >= self._now - cfg.seen_for
        )
        return bool(recent.any())

    def _remember(
        self,
        pose: Pose2D,
        t_map_base: np.ndarray,
        points_map: np.ndarray,
        known: np.ndarray,
        now: float,
        lidar_height: float,
    ) -> None:
        """Add a scan to the remembered obstacles. Replan if one blocks the path.

        ``points_map`` is the scan in the map frame with each point's height
        above the floor, and ``lidar_height`` the lidar's (see :meth:`follow`).
        """
        cfg = self.config
        band = (cfg.safety.band_low, cfg.safety.band_high)
        sensor = (np.asarray(t_map_base, np.float64) @ self.t_base_lidar)[:3, 3]
        sensor[2] = lidar_height
        self.obstacles.update(
            (pose.x, pose.y),
            points_map,
            ~known,
            band,
            now,
            yaw=pose.yaw,
            footprint=(cfg.safety.half_length, cfg.safety.half_width),
            sensor=(float(sensor[0]), float(sensor[1]), float(sensor[2])),
        )
        version = self.obstacles.version
        if version == self._layer_pushed:
            return
        if now - self._layer_pushed_at < cfg.obstacle_update_period:
            return
        self._layer_pushed = version
        self._layer_pushed_at = now
        self.planner.set_layer(self.obstacles.confirmed)
        here = (pose.x, pose.y)
        if (
            self._goal is not None
            and self._follower is not None
            and self._probe is None
            and not self.planner.path_blocked(self.path, here)
            and self.planner.path_crowded(self.path, here)
            and now - self._crowd_replan_at > CROWD_REPLAN_S
        ):
            # Legal but close to something only partly seen when it was
            # planned: plan again, quietly, to take the room there is.
            self._crowd_replan_at = now
            message = self.message
            if self._plan(pose):
                self.message = message
            return
        if (
            self._goal is not None
            and self._follower is not None
            and self.planner.path_blocked(self.path, here)
        ):
            if self._plan(pose):
                if self._probe is None:
                    self.message = f"Found a way around. Going to {self._goal.name}."
            else:
                self._set_command(0.0, 0.0, 0.0, now)

    def _clear_stale(
        self,
        pose: Pose2D,
        t_map_base: np.ndarray,
        points_map: np.ndarray,
        now: float,
        lidar_height: float,
    ) -> None:
        """Hand the planner the mapped cells this scan shows are empty.

        ``points_map`` is the scan in the map frame with each point's height
        above the floor, and ``lidar_height`` the lidar's (see :meth:`follow`).
        """
        cfg = self.config
        if now - self._stale_at < cfg.stale.every:
            return
        self._stale_at = now
        sensor = (np.asarray(t_map_base, np.float64) @ self.t_base_lidar)[:3, 3]
        self.stale.update(
            points_map,
            (cfg.safety.band_low, cfg.safety.band_high),
            (float(sensor[0]), float(sensor[1]), float(lidar_height)),
            now,
            base=(pose.x, pose.y, pose.yaw),
            footprint=(cfg.safety.half_length, cfg.safety.half_width),
        )
        if self.stale.version == self._stale_pushed:
            return
        if now - self._stale_pushed_at < cfg.obstacle_update_period:
            return
        self._stale_pushed = self.stale.version
        self._stale_pushed_at = now
        self.planner.set_cleared(self.stale.cleared)

    def _unseen_obstacles(self, pose: Pose2D, points_map: np.ndarray) -> np.ndarray:
        """Remembered obstacles near the base that this scan doesn't show,
        as base-frame ``(x, y)`` samples (nine per cell), for the obstacle
        monitor: low beside or behind the base the lidar can't see them."""
        layer = self.obstacles
        reach = self.config.obstacle_radius
        r, c = np.nonzero(layer.confirmed)
        if not len(r):
            return np.zeros((0, 2))
        centres = layer._centres(r, c)
        near = np.hypot(centres[:, 0] - pose.x, centres[:, 1] - pose.y) < reach
        if not near.any():
            return np.zeros((0, 2))
        r, c, centres = r[near], c[near], centres[near]
        cfg = self.config.safety
        z = points_map[:, 2]
        live = points_map[(z >= cfg.band_low) & (z <= cfg.band_high), :2]
        seen = np.zeros(len(r), bool)
        if len(live):
            lr, lc, ok = layer._cells(live)
            shown = set((lr[ok] * layer.shape[1] + lc[ok]).tolist())
            seen = np.isin(r * layer.shape[1] + c, list(shown))
        centres = centres[~seen]
        if not len(centres):
            return np.zeros((0, 2))
        step = layer.res / 3.0
        offsets = np.array(
            [(i * step, j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        )
        xy = (centres[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
        dx, dy = xy[:, 0] - pose.x, xy[:, 1] - pose.y
        cy, sy = math.cos(pose.yaw), math.sin(pose.yaw)
        return np.stack([cy * dx + sy * dy, -sy * dx + cy * dy], axis=1)

    def obstacle_cells(self) -> np.ndarray:
        """The remembered obstacles' centres, ``(n, 2)`` map-frame metres."""
        with self._lock:
            return self.obstacles.cells()

    @property
    def obstacle_version(self) -> int:
        return self.obstacles.version

    def _replan_around(self, points_map: np.ndarray, pose: Pose2D, now: float) -> None:
        """Plan around what stopped the robot.

        The new points near the base become remembered obstacles straight
        away. The path then keeps the room remembered obstacles get, which
        is outside the obstacle monitor's stop zone, so the robot can drive
        it.
        """
        cfg = self.config.safety
        z = points_map[:, 2]
        near = (
            np.hypot(points_map[:, 0] - pose.x, points_map[:, 1] - pose.y)
            < self.config.obstacle_radius
        )
        held = near & (z >= cfg.band_low) & (z <= cfg.band_high)
        if self.obstacles.hold(points_map[held, :2], now, z[held]):
            self._layer_pushed = self.obstacles.version
            self._layer_pushed_at = now
            self.planner.set_layer(self.obstacles.confirmed)
        waiting = self.message
        if self._plan(pose) and not self.planner.path_blocked(
            self.path, (pose.x, pose.y)
        ):
            if self._probe is None:
                self.message = f"Found a way around. Going to {self._goal.name}."
        else:
            # No way around yet: keep waiting on the current route.
            self.message = waiting

    # -- keeping the map up to date ------------------------------------------

    def _keep_map(
        self, fix: Fix, heights: np.ndarray, lidar_height: float, now: float
    ) -> None:
        """Feed the fix to the map's upkeep, and apply confirmed changes once
        the robot is parked and not driving to a goal (see the module docs)."""
        up = self.upkeep
        assert up is not None
        try:
            up.offer(fix, heights, lidar_height)
        except Exception:  # noqa: BLE001 - upkeep must never stop navigation
            _logger.exception("map upkeep failed on a scan")
            return
        pose = fix.pose2d
        still = self._still
        if (
            still is None
            or math.hypot(pose.x - still[0].x, pose.y - still[0].y) > 0.05
            or abs(pose.heading_error_to(still[0])) > math.radians(2.0)
        ):
            self._still = (pose, now)
            return
        if (
            now - still[1] < up.config.apply_when_still
            or now - self._upkeep_checked < _UPKEEP_CHECK
            or now - self._upkeep_tried < _UPKEEP_RETRY
            or fix.state != OK
            or self._goal is not None
            or self.state not in (IDLE, ARRIVED, STOPPED)
            or self._map_swap is not None
            or self.upkeep_busy
        ):
            return
        self._upkeep_checked = now
        if not up.ready():
            return
        self._upkeep_tried = now
        self._run_upkeep(self._apply_map_changes)

    @property
    def upkeep_busy(self) -> bool:
        """Whether a map update or restore is running."""
        job = self._upkeep_job
        return job is not None and not job.done()

    def _run_upkeep(self, work) -> None:  # noqa: ANN001 - Callable[[], None]
        self._upkeep_job = _UPKEEP_WORKER.submit(work)

    def wait_for_upkeep(self) -> None:
        """Wait for the map update or restore in progress, if any."""
        job = self._upkeep_job
        if job is not None and not _on_upkeep_worker():
            wait_futures([job])

    def _apply_map_changes(self, switch: bool = True) -> dict | None:
        """Build, save and (with ``switch``) switch to the updated map. Runs
        off the localizer's thread. Returns what changed, or None."""
        from .upkeep import MapChanged

        up = self.upkeep
        assert up is not None
        try:
            result = up.build()
            if result is None:
                return None
            prepared = self._prepare(result.map) if switch else None
            try:
                up.commit(result)
            except MapChanged:
                # The session before this one saved its last update after this
                # one had loaded the map. Go on from that version: what was
                # seen since is found again.
                if switch:
                    newer = Map.load(self.map.name)
                    prepared = self._prepare(newer)
                    up.use_map(newer)
                    with self._lock:
                        self._map_swap = prepared
                _logger.info("map upkeep: %s was updated meanwhile", self.map.name)
                return None
        except Exception as exc:  # noqa: BLE001 - reported, navigation goes on
            _logger.exception("map upkeep: updating the map failed")
            self._upkeep_error = f"The map wasn't updated: {exc}"
            return None
        self._upkeep_error = None
        if prepared is not None:
            with self._lock:
                self._map_swap = prepared
        return {"added": result.added, "removed": result.removed}

    def _prepare(self, nav_map: Map) -> tuple:
        """What switching to ``nav_map`` needs, made off the localizer's thread."""
        return (
            nav_map,
            self.localizer.prepare_map(nav_map),
            Planner(nav_map.grid, self.config.planner),
            WallField(nav_map.grid),
        )

    def _take_map_swap(self) -> None:
        """Switch to the new version of the map, once no goal is set.

        Runs on the localizer's thread. The map frame is the same, so the
        pose carries on without a jump.
        """
        with self._lock:
            swap = self._map_swap
            if swap is None or self._goal is not None:
                return
            self._map_swap = None
            nav_map, index, planner, walls = swap
            self.localizer.use_map(index)
            self.map = nav_map
            if planner.layer_shape == self.planner.layer_shape:
                if self.obstacles.confirmed.any():
                    planner.set_layer(self.obstacles.confirmed)
            else:
                self.obstacles = ObstacleLayer(
                    planner.layer_shape,
                    planner.origin,
                    planner.layer_res,
                    self.config.obstacles,
                )
                self._layer_pushed = -1
            self.planner = planner
            self.walls = walls
            self.stale = StaleCells.for_planner(planner, nav_map, self.config.stale)
            self._stale_pushed = 0
            self.map_version += 1
        _logger.info("navigating on the updated map %s", nav_map.name)

    def finish_map_upkeep(self, wait: bool = True) -> dict | None:
        """End the session's map upkeep: count the visits in progress, save
        the evidence and apply confirmed changes.

        With ``wait``, returns what changed (``{"added", "removed"}`` map
        cells) or None. Without it, the update runs on a thread.
        """
        up = self.upkeep
        if up is None:
            return None
        if not wait:
            self._upkeep_job = _UPKEEP_WORKER.submit(self.finish_map_upkeep)
            return None
        if not _on_upkeep_worker():
            # Behind any update in progress, on the upkeep thread.
            return _UPKEEP_WORKER.submit(self.finish_map_upkeep).result()
        try:
            up.finish()
            if not up.ready():
                return None
        except Exception:  # noqa: BLE001 - the session is ending anyway
            _logger.exception("map upkeep: finishing failed")
            return None
        return self._apply_map_changes(switch=False)

    def undo_map_change(self) -> None:
        """Put back the version of the map from before the newest automatic
        change, and switch to it. Runs on a thread.

        Raises ``RuntimeError`` (a message for the operator) when there is
        nothing to undo or the robot is driving.
        """
        from .upkeep import last_change, undo_last_change

        up = self.upkeep
        name = self.map.name
        if up is None or not name:
            raise RuntimeError("This map isn't kept up to date automatically.")
        if self.navigating:
            raise RuntimeError("Stop the robot first, then undo the map change.")
        if self.upkeep_busy or self._map_swap is not None:
            raise RuntimeError("The map is being updated. Try again in a moment.")
        last = last_change(name)
        if last is None or not last.get("canUndo"):
            raise RuntimeError("There is no map change to undo.")

        def work() -> None:
            try:
                undo_last_change(name)
                restored = Map.load(name)
                prepared = self._prepare(restored)
                up.use_map(restored)
            except Exception as exc:  # noqa: BLE001 - reported to the operator
                _logger.exception("undoing the map change failed")
                self._upkeep_error = f"The map change wasn't undone: {exc}"
                return
            self._upkeep_error = None
            with self._lock:
                self._map_swap = prepared

        self._run_upkeep(work)

    def map_upkeep_status(self) -> dict | None:
        """Keeping the map up to date, for the operator, or None when off::

            {"recording": bool, "pending": {"added", "removed"},
             "last": None | {"time", "kind", "added", "removed", "canUndo"},
             "busy": bool, "error": str | None}

        ``pending`` counts cells confirmed but not applied yet.
        """
        up = self.upkeep
        if up is None:
            return None
        out = up.status()
        out["busy"] = self.upkeep_busy or self._map_swap is not None
        out["error"] = self._upkeep_error
        return out

    # -- driving -----------------------------------------------------------

    @property
    def navigating(self) -> bool:
        """Whether a goal is set (driving, blocked, or waiting for a fix)."""
        with self._lock:
            return self._goal is not None

    def drive_command(
        self, now: float | None = None
    ) -> tuple[float, float, float] | None:
        """The normalized base command to send now, or None when not navigating.

        A command older than :attr:`NavConfig.command_fresh` comes back as a
        stop: the lidar or localization stalled, so the base must not keep
        going on an old command. The caller's own link to Jelly decides what
        happens when nothing is sent at all.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            cmd, age = self._cmd, now - self._cmd_time
            active = self._goal is not None or any(abs(v) > 1e-6 for v in cmd)
        if not active:
            return None
        if age > self.config.command_fresh:
            return (0.0, 0.0, 0.0)
        return cmd

    # -- status ------------------------------------------------------------

    def status(self) -> NavStatus:
        with self._lock:
            fix = self.fix
            route = self._route
            going = self._goal is not None
            later = route[self._stop + 1 :] if going else []
            if going and self._loop:
                later = later + route[: self._stop + 1]
            eta = None
            if going and self.state != BLOCKED:
                speed = max(self.config.drive.max_speed * _CRUISE, 1e-6)
                eta = round(self._remaining / speed, 1)
            return NavStatus(
                state=self.state,
                message=self.message,
                # Before the robot is first found, its pose is only a guess.
                pose=fix.pose2d
                if fix and (fix.localized or fix.state == LOST)
                else None,
                localization=fix.state if fix else LOCALIZING,
                match_ratio=fix.match_ratio if fix else 0.0,
                goal=self._goal.name if self._goal else None,
                remaining=self._remaining if self._goal else 0.0,
                path=list(self.path),
                command=self._cmd,
                nearest_obstacle=self._nearest,
                queue=[g.name for g in later],
                route=[RouteStop(g.waypoint, g.pose, g.label) for g in route],
                stop=self._stop if going else 0,
                loop=self._loop if going else False,
                eta=eta,
                blocked_at=self._blocked_at,
                waited=self._waited,
                map_upkeep=self.map_upkeep_status(),
                finding=self._find_request or self._find is not None,
            )

    # -- threads -------------------------------------------------------------

    def start(self, stream) -> None:  # noqa: ANN001 - LidarStream-like
        self._halt.clear()
        t = threading.Thread(
            target=self._frame_loop, args=(stream,), name="nav-frames", daemon=True
        )
        self._threads = [t]
        if self.drive is not None:
            self._threads.append(
                threading.Thread(target=self._drive_loop, name="nav-drive", daemon=True)
            )
        for th in self._threads:
            th.start()

    def stop(self) -> None:
        self.cancel()
        self._halt.set()
        for th in self._threads:
            th.join(2.0)
        self._threads = []

    def _frame_loop(self, stream) -> None:  # noqa: ANN001
        last_end = None
        try:
            for frame in stream.frames():
                if self._halt.is_set():
                    return
                end = frame.stamp + frame.duration
                imu = stream.imu_between(
                    last_end if last_end is not None else end - 1.0, end + 0.005
                )
                last_end = end
                self.step(frame, imu)
        except Exception as exc:  # noqa: BLE001 - reported to the operator
            _logger.exception("navigation stopped")
            with self._lock:
                self._set_command(0.0, 0.0, 0.0)
                self.state = FAILED
                self.message = f"Navigation stopped: {exc}"
                self._drop_route()

    def _drive_loop(self) -> None:
        assert self.drive is not None
        period = 1.0 / self.config.drive_rate
        sent_stop = False
        while not self._halt.is_set():
            with self._lock:
                cmd, age = self._cmd, time.monotonic() - self._cmd_time
                active = self._goal is not None or any(abs(v) > 1e-6 for v in cmd)
            if age <= self.config.command_fresh and active:
                self.drive.set_command(*cmd)
                sent_stop = all(abs(v) < 1e-6 for v in cmd)
            elif not sent_stop:
                self.drive.set_command(0.0, 0.0, 0.0)
                sent_stop = True
            time.sleep(period)
        self.drive.set_command(0.0, 0.0, 0.0)


def _on_upkeep_worker() -> bool:
    return threading.current_thread().name.startswith("nav-map-upkeep")
