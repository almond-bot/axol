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

The drive thread re-sends the latest command at 25 Hz, but only while it is
fresh (computed from a fix less than :attr:`NavConfig.command_fresh` s ago).
If localization or the lidar stalls, it sends one stop and then nothing, so
Jelly's own command timeout stops the wheels. That keeps the rule
:meth:`almond_axol.robot.jelly.Jelly.set_command` sets: never re-send a stale
command.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..lidar.stream import ImuSample, LidarFrame
from .controller import DriveCommand, DriveConfig, PathFollower
from .geometry import Pose2D, transform_points
from .localization import LOST, OK, Fix, Localizer, LocalizerConfig, save_last_pose
from .mapping import Map
from .obstacles import ObstacleLayer, ObstacleLayerConfig
from .odometry import OdometryConfig
from .planner import NoPath, Planner, PlannerConfig, path_length
from .safety import (
    ObstacleMonitor,
    SafetyConfig,
    WallField,
    floor_heights,
    floor_plane,
)
from .waypoints import NavWaypoints

_logger = logging.getLogger(__name__)

IDLE = "idle"
LOCALIZING = "localizing"
DRIVING = "driving"
BLOCKED = "blocked"
ARRIVED = "arrived"
FAILED = "failed"
STOPPED = "stopped"
NOT_LOCALIZED = "not localized"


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
    # Drop the goal when the robot gets lost, instead of driving on to it
    # once it is found again.
    stop_when_lost: bool = False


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
    queue: list[str]


@dataclass
class _Goal:
    name: str
    pose: Pose2D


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
        self.waypoints = (
            NavWaypoints.load(nav_map.name) if nav_map.name else NavWaypoints("")
        )
        self.drive = drive
        self.initial_pose = initial_pose

        self._lock = threading.RLock()
        self.state = LOCALIZING
        self.message = "Finding the robot on the map..."
        self._queue: list[_Goal] = []
        self._loop = False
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

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # -- goals (any thread) ---------------------------------------------

    def goto(self, targets: list[str | Pose2D], loop: bool = False) -> None:
        """Drive to each target in turn (waypoint names or poses)."""
        goals = []
        for t in targets:
            if isinstance(t, Pose2D):
                # Messages read "Going to the goal (3.2 m)." for a picked point.
                goals.append(_Goal("the goal", t))
            else:
                goals.append(_Goal(t, self.waypoints.get(t).pose))
        if not goals:
            return
        with self._lock:
            self._queue = goals
            self._loop = loop
            self._next_goal()

    def cancel(self, message: str = "Stopped.") -> None:
        with self._lock:
            self._queue = []
            self._goal = None
            self._follower = None
            self.path = []
            self._set_command(0.0, 0.0, 0.0)
            if self.state not in (LOCALIZING, NOT_LOCALIZED):
                self.state = STOPPED
            self.message = message

    def set_pose(self, pose: Pose2D) -> None:
        """Tell the localizer where the robot is (applied on the next frame)."""
        with self._lock:
            self._pending_pose = pose

    def add_waypoint(self, name: str) -> Pose2D:
        """Save the robot's current pose as a waypoint."""
        fix = self.fix
        if fix is None or fix.state == LOST:
            raise RuntimeError("The robot isn't localized, so there's no pose to save.")
        pose = fix.pose2d
        self.waypoints.set(name, pose)
        self.waypoints.save()
        return pose

    def _next_goal(self) -> None:
        if not self._queue:
            self._goal = None
            self._follower = None
            return
        goal = self._queue.pop(0)
        if self._loop:
            self._queue.append(goal)
        self._goal = goal
        self._follower = None
        self.state = DRIVING
        self.message = f"Going to {goal.name}."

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
        try:
            path = self.planner.plan(start, end)
        except NoPath as exc:
            path = self._plan_through_remembered(start, end)
            if path is None:
                self.path = []
                self._follower = None
                self.message = f"Can't reach {self._goal.name}: {exc}"
                return False
        self.path = path
        # Where the base has no room to turn, it lines up with the path.
        self._follower = PathFollower(
            path,
            self._goal.pose.yaw,
            self.config.drive,
            tight=self.planner.tight_spans(path),
        )
        self.message = f"Going to {self._goal.name} ({path_length(path):.1f} m)."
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
        if self.state == LOCALIZING or self.fix is None:
            if self.localizer.scans + 1 < self.localizer.config.init_frames:
                # Gather about a second of scans before searching the map.
                self.localizer.observe(frame, imu)
                return None
            fix = self.localizer.initialize(frame, imu, self.initial_pose)
            with self._lock:
                self.fix = fix
                if fix.state != OK:
                    self.state = NOT_LOCALIZED
                    self.message = (
                        "Can't find the robot on the map. Set its pose, or drive it "
                        "to where mapping started."
                    )
                else:
                    self.state = IDLE
                    self.message = "Ready."
            return None
        if pending is not None:
            self.localizer.set_pose(pending)
        return self.follow(self.localizer.update(frame, imu), now)

    def follow(self, fix: Fix, now: float | None = None) -> DriveCommand | None:
        """Plan and steer from one fix. Returns the command it set, if driving.

        :meth:`step` calls this after localizing a frame. A caller that runs
        its own :class:`Localizer` calls it directly with each fix.
        """
        now = time.monotonic() if now is None else now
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
        with self._lock:
            if self.state == LOCALIZING:
                self.state = IDLE if fix.state == OK else NOT_LOCALIZED
                self.message = "Ready." if fix.state == OK else self.message
            self.fix = fix
            self.last_points = points_map.astype(np.float32)
            if now - self._saved_pose_at > 2.0 and fix.state == OK and self.map.name:
                save_last_pose(self.map.name, pose)
                self._saved_pose_at = now
            if fix.state == LOST:
                if self._goal is not None or self.state == DRIVING:
                    self._set_command(0.0, 0.0, 0.0, now)
                if self.config.stop_when_lost:
                    self._goal, self._follower, self._queue, self.path = (
                        None,
                        None,
                        [],
                        [],
                    )
                self.state = NOT_LOCALIZED
                self.message = (
                    "Lost on the map. Stopped. Set the robot's pose to continue."
                )
                return None
            if self.state == NOT_LOCALIZED:
                if fix.state != OK:
                    # Wait for a clear match before driving again.
                    if self._goal is not None:
                        self._set_command(0.0, 0.0, 0.0, now)
                    return None
                self.state = DRIVING if self._goal else IDLE
                self.message = "Localized." if not self._goal else self.message
            known = self.walls.near_wall(points_map, self.config.safety.known_tolerance)
            if fix.state == OK and self.config.remember_obstacles:
                self._remember(pose, fix.pose, level, known, now, lidar_height)
            if self._goal is None:
                if self.state == DRIVING:
                    self.state = IDLE
                return None
            if self._follower is None and not self._plan(pose):
                self._set_command(0.0, 0.0, 0.0, now)
                self.state = FAILED
                self._queue = []
                self._goal = None
                return None
            assert self._follower is not None

            # Obstacle check against the motion we're about to command.
            preview = self._follower.command(pose)
            # Remembered obstacles get the small margin only while the path
            # goes around them. One on the path (no way around was found)
            # gets the full stop zone, like anything new.
            remembered = None
            if not self.planner.path_blocked(self.path, (pose.x, pose.y)):
                remembered = self.planner.near_layer(
                    points_map[:, :2], self.config.safety.known_tolerance
                )
            verdict = self.monitor.check(
                level_base,
                preview.vx,
                preview.vy,
                known=known,
                remembered=remembered,
                unseen=self._unseen_obstacles(pose, level),
            )
            self._nearest = verdict.nearest
            if verdict.stop and not preview.arrived:
                self._set_command(0.0, 0.0, 0.0, now)
                if self._blocked_since is None:
                    self._blocked_since = now
                self.state = BLOCKED
                waited = now - self._blocked_since
                self.message = f"Something is in the way. Waiting ({waited:.0f} s)."
                if waited > self.config.give_up_after:
                    self.state = FAILED
                    self.message = (
                        f"Gave up on {self._goal.name}: the way stayed blocked."
                    )
                    self._goal, self._follower, self._queue, self.path = (
                        None,
                        None,
                        [],
                        [],
                    )
                elif (
                    waited > self.config.replan_after
                    and now - self._last_replan > self.config.replan_after
                ):
                    self._last_replan = now
                    self._replan_around(level[~known], pose, now)
                return None
            if self._blocked_since is not None:
                self._blocked_since = None
                self.state = DRIVING
                self.message = f"Going to {self._goal.name}."
            limit = self.config.drive.max_speed * (0.5 if verdict.slow else 1.0)
            cmd = self._follower.command(pose, speed_limit=limit)
            self._remaining = cmd.remaining
            if cmd.arrived:
                self._set_command(0.0, 0.0, 0.0, now)
                name = self._goal.name
                self.planner.set_obstacles(None)
                self._next_goal()
                if self._goal is None:
                    self.state = ARRIVED
                    self.message = f"Arrived at {name}."
                    self.path = []
                return cmd
            self._set_command(cmd.vx, cmd.vy, cmd.wz, now)
            return cmd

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
        if (
            self._goal is not None
            and self._follower is not None
            and self.planner.path_blocked(self.path, (pose.x, pose.y))
        ):
            if self._plan(pose):
                self.message = f"Found a way around. Going to {self._goal.name}."
            else:
                self._set_command(0.0, 0.0, 0.0, now)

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
            self.message = f"Found a way around. Going to {self._goal.name}."
        else:
            # No way around yet: keep waiting on the current route.
            self.message = waiting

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
            return NavStatus(
                state=self.state,
                message=self.message,
                pose=fix.pose2d if fix else None,
                localization=fix.state if fix else LOCALIZING,
                match_ratio=fix.match_ratio if fix else 0.0,
                goal=self._goal.name if self._goal else None,
                remaining=self._remaining if self._goal else 0.0,
                path=list(self.path),
                command=self._cmd,
                nearest_obstacle=self._nearest,
                queue=[g.name for g in self._queue],
            )

    # -- threads -------------------------------------------------------------

    def start(self, stream) -> None:  # noqa: ANN001 - LidarStream-like
        self._stop.clear()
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
        self._stop.set()
        for th in self._threads:
            th.join(2.0)
        self._threads = []

    def _frame_loop(self, stream) -> None:  # noqa: ANN001
        last_end = None
        try:
            for frame in stream.frames():
                if self._stop.is_set():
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
                self._goal, self._follower, self._queue = None, None, []

    def _drive_loop(self) -> None:
        assert self.drive is not None
        period = 1.0 / self.config.drive_rate
        sent_stop = False
        while not self._stop.is_set():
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
