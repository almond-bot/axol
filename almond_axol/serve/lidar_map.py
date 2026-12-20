"""A live 3D map for the control panel's Sensors page.

:class:`LiveMap` turns lidar frames into the robot's pose and a map to draw
it in, in one of two ways:

- **live** (``source=None``): lidar odometry from where the robot is when
  the map starts. The map grows as the robot drives. It also feeds the
  same :class:`~almond_axol.nav.mapping.MapBuilder` as ``axol nav.map``, so
  :meth:`LiveMap.save` can save it as a map ``axol nav.run`` drives on.
- **saved map** (``source="office"``): localizes on a map made with
  ``axol nav.map``, like ``axol nav.run``, and draws that map. The localizer
  keeps looking for the robot until it has a good match
  (:mod:`almond_axol.nav.localization`). It also runs
  a :class:`~almond_axol.nav.session.NavSession` on each fix (:attr:`LiveMap.nav`),
  so Jog can drive the robot to a goal on the map (see ``lidar_link``).
- **update** (``source="office", update=True``): finds the robot on the
  saved map, then maps on from there in the saved map's frame, like a live
  map. :meth:`LiveMap.save` saves the saved map with the new drive added
  (see :class:`~almond_axol.nav.mapping.MapBuilder`'s ``base``). It runs a
  ``NavSession`` on the saved map too, fed with the update's own poses, so
  the robot can drive to goals and tour the map (:attr:`LiveMap.tour`, see
  :mod:`almond_axol.nav.tour`) while it updates.

The map is kept as a set of occupied voxels (:data:`VOXEL` apart), so the
panel only needs the voxels that are new since the last update. Viewers get
it as binary messages (see :func:`encode_map_chunk`); :class:`~.lidar_link.LidarHub`
runs this on its own thread and sends them.
"""

from __future__ import annotations

import logging
import math
import struct
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# The nav package is loaded here, at import, on the server's main thread.
# Its modules import one another (the package imports .mapping, which other
# submodules import too), and two threads loading it for the first time at
# once deadlock in Python's import locks: the live map starting on its
# thread while a request lists the saved maps raised "deadlock detected by
# _ModuleLock('almond_axol.nav.mapping')", so the map never started and the
# 3D scene lost its lidar pose. small_gicp stays lazy (nav.odometry).
from .. import nav as _nav  # noqa: F401
from ..lidar.stream import ImuSample, LidarFrame

MAP_MAGIC = b"LDM1"
_MAP_HEADER = struct.Struct("<4sIII")
# Flag on a map chunk: drop everything you have first (a full snapshot).
REPLACE = 1

VOXEL = 0.06
MAX_VOXELS = 1_500_000
# The live map adds a scan after the robot moves or turns this much, and
# every scan for the first few seconds while the lidar fills in its view.
_INSERT_DISTANCE = 0.2
_INSERT_ANGLE = math.radians(8.0)
_INSERT_FIRST = 30
_TRAIL_STEP = 0.1
_TRAIL_MAX = 20_000
# Scans of a live map stacked to find which saved map the robot is on: the
# fewest to search with, and the most kept (more fills in what is hidden).
MATCH_SCANS = 10
MATCH_SCANS_MAX = 40
# Most remembered obstacles sent to the panel.
_OBSTACLES_MAX = 20_000
# Map states whose pose is good enough to place other sensors' data (the 3D
# scene) on the map. "ok" follows only from a match over the bar every match
# must meet (nav.localization.MATCH_RATIO).
POSE_GOOD_STATES = ("ok", "mapping", "updating")
# Map states of a saved map the robot isn't found on (yet, or any more). The
# pose is only a guess.
LOOKING_STATES = ("initializing", "lost")
_BIAS = 1 << 20
_MASK = (1 << 21) - 1


def encode_map_chunk(epoch: int, points: np.ndarray, *, replace: bool) -> bytes:
    """Pack map points (metres, map frame) as int16 centimetres."""
    cm = np.round(np.asarray(points, np.float64) * 100.0)
    cm = cm[np.all(np.abs(cm) < 32_000, axis=1)].astype("<i2")
    flags = REPLACE if replace else 0
    return (
        _MAP_HEADER.pack(MAP_MAGIC, epoch & 0xFFFFFFFF, flags, len(cm)) + cm.tobytes()
    )


def decode_map_chunk(buf: bytes) -> tuple[int, bool, np.ndarray]:
    """Inverse of :func:`encode_map_chunk` (for tests and tools)."""
    magic, epoch, flags, n = _MAP_HEADER.unpack_from(buf)
    if magic != MAP_MAGIC:
        raise ValueError("not a map chunk")
    pts = np.frombuffer(buf, "<i2", n * 3, _MAP_HEADER.size).reshape(n, 3)
    return epoch, bool(flags & REPLACE), pts.astype(np.float32) / 100.0


def _yaw(pose: np.ndarray) -> float:
    return math.atan2(pose[1, 0], pose[0, 0])


class SteadyPose:
    """The pose the Teleop page and the 3D scene are given: held while the
    robot stands still.

    With Jelly parked, odometry still re-registers every scan and its pose
    moves by a few millimetres from scan to scan, with single-scan spikes of
    2 to 3 cm (measured on a Thor: 5 mm rms forward-back, 62 mm peak to peak
    over 3 minutes). Drawn as is, the robot and its scan shake on the map, and
    every depth frame the scene fuses lands a little off. Once the last
    :attr:`settle` poses sit within :attr:`spread_m` and :attr:`spread_rad`
    of each other, this holds their mean; a pose more than :attr:`release_m`
    or :attr:`release_rad` from it lets go and follows the raw pose again.
    Navigation and the map builder keep the raw pose.
    """

    settle = 10
    spread_m = 0.03
    spread_rad = math.radians(0.5)
    release_m = 0.04
    release_rad = math.radians(1.0)

    def __init__(self) -> None:
        self.held: np.ndarray | None = None
        self._recent: deque[np.ndarray] = deque(maxlen=self.settle)

    def reset(self) -> None:
        self.held = None
        self._recent.clear()

    def update(self, pose: np.ndarray) -> np.ndarray:
        """The pose to show for this scan's raw ``pose``."""
        pose = np.asarray(pose, float)
        self._recent.append(pose)
        if self.held is not None:
            moved = float(np.linalg.norm(pose[:3, 3] - self.held[:3, 3]))
            turned = abs(math.remainder(_yaw(pose) - _yaw(self.held), 2 * math.pi))
            if moved <= self.release_m and turned <= self.release_rad:
                return self.held
            self.held = None
            self._recent.clear()
            self._recent.append(pose)
            return pose
        if len(self._recent) < self.settle:
            return pose
        xyz = np.array([p[:3, 3] for p in self._recent])
        centre = xyz.mean(axis=0)
        yaws = np.array([_yaw(p) for p in self._recent])
        turns = np.array([math.remainder(y - yaws[-1], 2 * math.pi) for y in yaws])
        if (
            np.linalg.norm(xyz - centre, axis=1).max() <= self.spread_m
            and np.abs(turns - turns.mean()).max() <= self.spread_rad
        ):
            held = pose.copy()
            held[:3, 3] = centre
            self.held = held
            return held
        return pose


def _update_navigator(nav_map: Any, t_base_lidar: np.ndarray, localizer: Any) -> Any:
    """Navigation while updating a saved map: on the saved map, without
    keeping it up to date (the update saves it)."""
    from ..nav.session import NavConfig, NavSession

    return NavSession(
        nav_map,
        t_base_lidar,
        localizer=localizer,
        config=NavConfig(stop_when_lost=True),
    )


def _navigator(nav_map: Any, t_base_lidar: np.ndarray, localizer: Any) -> Any:
    """Navigation on a saved map, fed by the live map's own localizer.

    With the **Keep maps up to date** setting on, it also keeps the map up
    to date (see :mod:`almond_axol.nav.upkeep`).
    """
    from ..nav.session import NavConfig, NavSession
    from ..nav.upkeep import MapUpkeep, upkeep_enabled

    upkeep = None
    if nav_map.name and upkeep_enabled():
        upkeep = MapUpkeep(nav_map, t_base_lidar)
    return NavSession(
        nav_map,
        t_base_lidar,
        localizer=localizer,
        config=NavConfig(stop_when_lost=True),
        upkeep=upkeep,
    )


class LiveMap:
    """The robot's pose and a voxel map, from lidar frames. See the module docs.

    Args:
        t_base_lidar: The lidar mount (4x4 ``T_base_lidar``).
        source: A saved map's name to localize on, or None to map live.
        voxel: Spacing of the drawn map (m).
        odometry: Builds the odometry (tests swap it).
        localizer: Builds the localizer from a loaded map (tests swap it).
        load_map: Loads a saved map by name.
        builder: Builds the navigation map a live map can save (tests swap
            it). An update calls it with ``base=`` the saved map.
        navigator: Builds the navigation for a saved map from ``(map, mount,
            localizer)``, for an update too. Defaults to a ``NavSession``
            when the map and localizer are the real ones, else none.
        guess: On a saved map, where to look for the robot first (a
            ``Pose2D``), such as where :func:`~almond_axol.nav.localization.find_map`
            found it. Default: where it was last localized on the map.
    """

    def __init__(
        self,
        t_base_lidar: np.ndarray,
        source: str | None = None,
        *,
        voxel: float = VOXEL,
        max_voxels: int = MAX_VOXELS,
        odometry: Callable[[np.ndarray], Any] | None = None,
        localizer: Callable[[Any, np.ndarray], Any] | None = None,
        load_map: Callable[[str], Any] | None = None,
        builder: Callable[[], Any] | None = None,
        navigator: Callable[[Any, np.ndarray, Any], Any] | None = None,
        update: bool = False,
        start: np.ndarray | None = None,
        guess: Any = None,
    ) -> None:
        self.source = source
        # A new map's frame: where the robot is in it at the first scan
        # (None: the first scan is the origin). A simulated lidar starts the
        # map at the sim base's pose, so the map lines up with the sim world.
        self._start = (
            np.asarray(start, float) if start is not None and source is None else None
        )
        self.updating = bool(update and source is not None)
        self.nav: Any = None
        # A tour of the saved map while updating it (see .nav_api), stepped
        # after each fix navigation follows.
        self.tour: Any = None
        self.voxel = voxel
        self.max_voxels = max_voxels
        self.pose: np.ndarray | None = None
        # ``pose`` held still while the robot stands still: what the page
        # draws and the 3D scene places depth with (see SteadyPose).
        self._steady = SteadyPose()
        self.shown_pose: np.ndarray | None = None
        # Host time.monotonic() at the middle of the scan ``pose`` is for.
        self.stamp: float | None = None
        self.state = "starting"
        self.match: float | None = None
        self.frames = 0
        self.distance = 0.0
        self.full = False
        self.trail: list[tuple[float, float, float]] = []
        self._keys: set[int] = set()
        self._pending: list[np.ndarray] = []
        self._last_insert: np.ndarray | None = None
        self._odometry = None
        self._localizer = None
        self._builder = None
        self._base_map: Any = None
        self._t_base_lidar = t_base_lidar
        self._make_odometry: Callable[[np.ndarray], Any] | None = None
        self._make_builder: Callable[..., Any] | None = None
        # T_map_odom once an update has found the robot.
        self._offset: np.ndarray | None = None
        self._mapped_pose = np.eye(4)
        self._guess = guess if source is not None else None
        # The navigation's map version drawn, and whether the drawing was
        # redone since the hub last asked (a kept-up-to-date map changed).
        self._nav_version = 0
        self._redrawn = False
        # A live map's latest odometry pose (T_odom_base) and recent scans
        # (pose, points in the base frame), for :meth:`match_scans`.
        self.odom_pose: np.ndarray | None = None
        self._recent: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=MATCH_SCANS_MAX
        )
        if source is None:
            if odometry is None:
                from ..nav.odometry import LidarOdometry

                odometry = LidarOdometry
            if builder is None:
                from ..nav.mapping import MapBuilder

                builder = MapBuilder
            self._odometry = odometry(t_base_lidar)
            self._builder = builder()
        else:
            if navigator is None and load_map is None and localizer is None:
                navigator = _update_navigator if self.updating else _navigator
            if load_map is None:
                from ..nav.mapping import Map

                load_map = Map.load
            if localizer is None:
                from ..nav.localization import Localizer

                localizer = Localizer
            nav_map = load_map(source)
            self._localizer = localizer(nav_map, t_base_lidar)
            if self.updating:
                if odometry is None:
                    from ..nav.odometry import LidarOdometry

                    odometry = LidarOdometry
                if builder is None:
                    from ..nav.mapping import MapBuilder

                    builder = MapBuilder
                self._base_map = nav_map
                self._make_odometry = odometry
                self._make_builder = builder
            if navigator is not None:
                self.nav = navigator(nav_map, t_base_lidar, self._localizer)
            self._add(np.asarray(nav_map.cloud, np.float64))

    # -- voxels ----------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self._keys)

    def _add(self, points_map: np.ndarray) -> None:
        if self.full or not len(points_map):
            return
        idx = np.floor(points_map / self.voxel).astype(np.int64)
        idx = idx[np.all(np.abs(idx) < _BIAS - 1, axis=1)] + _BIAS
        keys = np.unique((idx[:, 0] << 42) | (idx[:, 1] << 21) | idx[:, 2])
        have = self._keys
        new = [k for k in keys.tolist() if k not in have]
        room = self.max_voxels - len(have)
        if len(new) > room:
            new = new[: max(room, 0)]
            self.full = True
        if not new:
            return
        have.update(new)
        self._pending.append(self._centers(np.array(new, np.int64)))

    def _centers(self, keys: np.ndarray) -> np.ndarray:
        idx = np.stack([(keys >> 42) & _MASK, (keys >> 21) & _MASK, keys & _MASK], 1)
        return ((idx - _BIAS + 0.5) * self.voxel).astype(np.float32)

    def take_new(self) -> np.ndarray:
        """Voxels added since the last call (map frame, ``(n, 3)``)."""
        if not self._pending:
            return np.zeros((0, 3), np.float32)
        out = np.concatenate(self._pending)
        self._pending = []
        return out

    def all_points(self) -> np.ndarray:
        """Every voxel in the map."""
        if not self._keys:
            return np.zeros((0, 3), np.float32)
        return self._centers(np.fromiter(self._keys, np.int64, len(self._keys)))

    # -- frames ----------------------------------------------------------

    def update(self, frame: LidarFrame, imu: list[ImuSample] | None = None) -> None:
        """Track the robot through one frame and grow the map."""
        self.frames += 1
        self.stamp = float(frame.stamp) + float(frame.duration) / 2.0
        if self._localizer is not None and self._odometry is None:
            pose = self._localize(frame, imu)
            if self.updating and self.state == "ok":
                # Found on the saved map: map on from here, in its frame.
                self._odometry = self._make_odometry(self._t_base_lidar)
                self._builder = self._make_builder(base=self._base_map)
                self._offset = None
                self._map_on(frame, imu, start=pose)
                pose = self._mapped_pose
        else:
            result = self._map_on(frame, imu)
            pose = self._mapped_pose
            if self.updating and self.nav is not None:
                self._follow(self._update_fix(result, pose))
        self._track(pose)

    def _map_on(
        self,
        frame: LidarFrame,
        imu: list[ImuSample] | None,
        start: np.ndarray | None = None,
    ) -> Any:
        """Odometry on one frame, added to the map being built. Returns the
        odometry's result."""
        result = self._odometry.update(frame, imu)
        pose = np.asarray(result.pose, float)
        self.odom_pose = pose
        if not self.updating and len(result.points):
            self._recent.append((pose, np.asarray(result.points, np.float32)))
        if self._start is not None:
            pose = self._start @ pose
        if self.updating:
            if self._offset is None:
                base = start if start is not None else np.eye(4)
                self._offset = np.asarray(base, float) @ np.linalg.inv(pose)
            pose = self._offset @ pose
        self.state = "updating" if self.updating else "mapping"
        self.match = float(result.inlier_ratio)
        self._builder.add(pose, np.asarray(result.points), source=self._driver())
        if self._should_insert(pose):
            self._last_insert = pose.copy()
            pts = np.asarray(result.points, np.float64)
            self._add(pts @ pose[:3, :3].T + pose[:3, 3])
        self._mapped_pose = pose
        return result

    def _driver(self) -> int:
        """Who drives the robot now: navigation (a tour, or a goal) or a
        person (see :data:`~almond_axol.nav.mapping.BY_HAND`)."""
        from ..nav.mapping import BY_HAND, BY_ROBOT

        nav = self.nav
        if self.updating and nav is not None and getattr(nav, "navigating", False):
            return BY_ROBOT
        return BY_HAND

    def driven_route(self) -> np.ndarray:
        """Where this update was driven by hand so far, ``(n, 2)`` map-frame
        x, y (empty for a live map or before the update found the robot)."""
        from ..nav.mapping import BY_HAND

        builder = self._builder
        if not self.updating or builder is None:
            return np.zeros((0, 2))
        traj = np.asarray(builder.trajectory, np.float64).reshape(-1, 3)
        src = np.asarray(getattr(builder, "trajectory_source", []), int)
        if len(src) != len(traj):
            return traj[:, :2]
        return traj[src == BY_HAND, :2]

    @staticmethod
    def _update_fix(result: Any, pose: np.ndarray) -> Any:
        """The update's pose on the saved map, as a fix for navigation.

        The update tracks the robot with odometry from where it was found,
        in the saved map's frame, so navigation plans on the saved map.
        """
        from ..nav.localization import OK, WEAK, Fix

        converged = bool(getattr(result, "converged", True))
        return Fix(
            float(getattr(result, "stamp", 0.0)),
            np.asarray(pose, float),
            OK if converged else WEAK,
            float(getattr(result, "inlier_ratio", 1.0)),
            result,
        )

    def _follow(self, fix: Any) -> None:
        """Hand one fix to navigation, then step the tour."""
        try:
            self.nav.follow(fix)
        except Exception as exc:  # noqa: BLE001 - keep mapping, stop driving
            logging.getLogger(__name__).exception("navigation step failed")
            if self.tour is not None:
                self.tour.stop(f"Navigation stopped: {exc}")
            self.nav.cancel(f"Navigation stopped: {exc}")
            return
        tour = self.tour
        if tour is None:
            return
        try:
            tour.step()
        except Exception as exc:  # noqa: BLE001 - keep mapping, stop the tour
            logging.getLogger(__name__).exception("map tour step failed")
            tour.stop(f"The tour stopped: {exc}")

    def _localize(self, frame: LidarFrame, imu: list[ImuSample] | None) -> np.ndarray:
        loc = self._localizer
        if self._guess is not None:
            # A search that found the robot gave it, so it settles a tie.
            loc.look(self._guess, told=True)
            self._guess = None
        # It gathers scans, searches and searches again by itself.
        fix = loc.update(frame, imu)
        self.state = fix.state
        # A search that fell short isn't a match to show.
        looking = self.state in LOOKING_STATES
        self.match = None if looking else float(fix.match_ratio)
        if self.nav is not None:
            self._follow(fix)
            self._redraw_if_changed()
        return fix.pose

    def _redraw_if_changed(self) -> None:
        """Draw the saved map again after navigation switched to a new
        version of it (kept up to date, or a change undone)."""
        version = getattr(self.nav, "map_version", 0)
        if not isinstance(version, int) or version == self._nav_version:
            return
        self._nav_version = version
        self._keys = set()
        self._pending = []
        self.full = False
        self._add(np.asarray(self.nav.map.cloud, np.float64))
        self._redrawn = True

    def take_redraw(self) -> bool:
        """Whether the map was drawn again since the last call: viewers need
        the whole map."""
        redrawn, self._redrawn = self._redrawn, False
        return redrawn

    def close(self) -> None:
        """The map is no longer used: end a tour and finish keeping the map
        up to date."""
        stop = getattr(self._localizer, "stop", None)
        if stop is not None:
            stop()
        if self.tour is not None:
            self.tour.stop("Tour stopped: the map changed.")
        finish = getattr(self.nav, "finish_map_upkeep", None)
        if finish is None:
            return
        try:
            finish(wait=False)
        except Exception:  # noqa: BLE001 - closing must not fail
            logging.getLogger(__name__).exception("finishing map upkeep failed")

    def match_scans(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """A live map's last scans (:data:`MATCH_SCANS` to
        :data:`MATCH_SCANS_MAX`), for finding the saved map the robot is on:
        ``(points, level, odom_pose)``, or None before it has them.

        ``points`` are the scans stacked in the base frame at the newest one,
        ``level`` that pose's orientation (its roll and pitch come from the
        IMU) and ``odom_pose`` the pose itself (``T_odom_base``), to carry a
        match found later forward to where the robot is by then.
        """
        if self.source is not None or len(self._recent) < MATCH_SCANS:
            return None
        from ..nav.geometry import inverse, transform_points
        from ..nav.mapping import voxel_downsample

        pose = self._recent[-1][0]
        to_base = inverse(pose)
        stacked = np.concatenate(
            [transform_points(to_base @ p, pts) for p, pts in self._recent]
        )
        points = voxel_downsample(stacked, 0.05).astype(np.float64)
        level = pose.copy()
        level[:3, 3] = 0.0
        return points, level, pose.copy()

    def _should_insert(self, pose: np.ndarray) -> bool:
        last = self._last_insert
        if last is None or self.frames <= _INSERT_FIRST:
            return True
        moved = float(np.linalg.norm(pose[:3, 3] - last[:3, 3]))
        turned = abs(math.remainder(_yaw(pose) - _yaw(last), 2 * math.pi))
        return moved >= _INSERT_DISTANCE or turned >= _INSERT_ANGLE

    def _track(self, pose: np.ndarray) -> None:
        self.pose = np.asarray(pose, float)
        self.shown_pose = self._steady.update(self.pose)
        if self.state in LOOKING_STATES:
            # Where the robot is isn't known: nothing to add to the trail.
            return
        here = tuple(float(v) for v in self.pose[:3, 3])
        if self.trail:
            step = math.dist(here[:2], self.trail[-1][:2])
            if step < _TRAIL_STEP:
                return
            # A jump (relocalized) isn't driving.
            if step < 2.0:
                self.distance += step
        self.trail.append(here)
        if len(self.trail) > _TRAIL_MAX:
            del self.trail[: len(self.trail) - _TRAIL_MAX]

    # -- saving ----------------------------------------------------------

    @property
    def can_save(self) -> bool:
        """A live map or an update that has seen something (a saved map is
        already saved)."""
        return self._builder is not None and bool(self._builder.keyframes)

    def save(self, name: str) -> Path:
        """Save the live map, or the updated saved map, as ``name``.

        A live map's origin is where it started; an update keeps the saved
        map's, and its waypoints come along when saved under a new name.
        Overwrites a map of that name; the caller checks first.
        """
        from ..nav.mapping import map_path
        from ..nav.waypoints import NavWaypoints
        from ..recording.ownership import restore_dataset_ownership

        directory = map_path(name)
        if not self.can_save:
            raise ValueError("The map is empty. Drive a little, then save it.")
        path = self._builder.build(name).save(directory)
        if self.updating and self.source and name != self.source:
            old = NavWaypoints.load(self.source)
            if old.items and not NavWaypoints.path_for(name).exists():
                old.map_name = name
                old.save()
        # The root service hands the files back to whoever owns the maps folder.
        restore_dataset_ownership(path)
        return path

    # -- messages --------------------------------------------------------

    def pose_message(self, epoch: int) -> dict[str, Any] | None:
        pose = self.shown_pose if self.shown_pose is not None else self.pose
        if pose is None:
            return None
        return {
            "type": "pose",
            "epoch": epoch,
            # Rows of T_map_base without the last (0, 0, 0, 1).
            "m": [round(float(v), 4) for v in pose[:3].ravel()],
            "state": self.state,
            "match": None if self.match is None else round(self.match, 3),
            # Host monotonic time of the scan the pose is for (s).
            "t": None if self.stamp is None else round(self.stamp, 4),
        }

    @property
    def pose_good(self) -> bool:
        """Whether :attr:`pose` is good enough to place other sensors' data on."""
        return self.pose is not None and self.state in POSE_GOOD_STATES

    @property
    def obstacle_version(self) -> int | None:
        """Ticks when the navigation's remembered obstacles change; None without one."""
        version = getattr(self.nav, "obstacle_version", None)
        return None if version is None else int(version)

    def obstacles_message(self, epoch: int) -> dict[str, Any]:
        """Obstacles navigation remembers that aren't on the map."""
        nav = self.nav
        get = getattr(nav, "obstacle_cells", None)
        cells = np.zeros((0, 2)) if get is None else np.asarray(get(), float)
        cells = cells.reshape(-1, 2)[:_OBSTACLES_MAX]
        layer = getattr(nav, "obstacles", None)
        size = float(getattr(layer, "res", 0.1))
        return {
            "type": "obstacles",
            "epoch": epoch,
            "size": round(size, 3),
            # Cell centres, x and y in centimetres, flat.
            "cells": np.round(cells * 100.0).astype(int).ravel().tolist(),
        }

    def trail_message(self, epoch: int) -> dict[str, Any]:
        step = max(1, len(self.trail) // 5000)
        return {
            "type": "trail",
            "epoch": epoch,
            "points": [[round(v, 3) for v in p] for p in self.trail[::step]],
        }

    def summary(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "updating": self.updating,
            "points": self.size,
            "distance": round(self.distance, 2),
            "full": self.full,
        }
