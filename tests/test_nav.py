"""Lidar mapping, localization, planning and driving, closed loop in simulation."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from almond_axol.lidar.config import pose_matrix
from almond_axol.nav.controller import DriveConfig, PathFollower
from almond_axol.nav.geometry import (
    Pose2D,
    planar_matrix,
    pose2d,
    transform_points,
    wrap_angle,
)
from almond_axol.nav.localization import (
    LOST,
    OK,
    Fix,
    Localizer,
    LocalizerConfig,
    blend_pose,
    load_last_pose,
    save_last_pose,
    wall_scores,
)
from almond_axol.nav.explore import ExploreConfig, LocalView, choose_move, clear_along
from almond_axol.nav.loops import close_loops
from almond_axol.nav.mapping import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    Map,
    MapBuilder,
    OccupancyGrid,
    list_maps,
    map_path,
    voxel_downsample,
)
from almond_axol.nav.obstacles import ObstacleLayer
from almond_axol.nav.odometry import LidarOdometry, crop_box
from almond_axol.nav import planner as nav_planner
from almond_axol.nav.planner import NoPath, Planner, PlannerConfig, path_length
from almond_axol.nav.safety import ObstacleMonitor, SafetyConfig, WallField
from almond_axol.nav.stale import StaleCells
from almond_axol.nav.session import (
    ARRIVED,
    BLOCKED,
    IDLE,
    LOCALIZING,
    NOT_LOCALIZED,
    NavConfig,
    NavSession,
)
from almond_axol.nav.sim import SimBase, SimLidar, Wall, office_route, office_world
from almond_axol.nav.waypoints import NavWaypoints

MOUNT = pose_matrix(0.2, 0.0, 0.9, 0.0, 0.0, 0.0)
START = Pose2D(1.5, 3.5, 0.0)  # where mapping starts in the office world
T0 = planar_matrix(START.x, START.y, START.yaw)


def world_to_map(p: Pose2D) -> Pose2D:
    return pose2d(np.linalg.inv(T0) @ p.matrix())


def map_to_world(p: Pose2D) -> Pose2D:
    return pose2d(T0 @ p.matrix())


_MAP: Map | None = None


def office_map() -> Map:
    """A map of the simulated office, built once for the module."""
    global _MAP
    if _MAP is None:
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=3)
        odo = LidarOdometry(MOUNT)
        builder = MapBuilder()
        for k, p in enumerate(office_route(step=0.08)):
            r = odo.update(lidar.scan(p, k * 0.1))
            builder.add(r.pose, r.points)
        _MAP = builder.build("")
    return _MAP


DOOR_GAP = 0.8  # the narrowed doorway, between y = 3.1 and 3.9


def narrow_world(gap: float = DOOR_GAP):  # noqa: ANN201
    """The office with its doorway narrowed to ``gap``, centred on y = 3.5."""
    w = office_world()
    w.walls.append(Wall(5, 2.8, 5, 3.5 - gap / 2, 3.0))
    w.walls.append(Wall(5, 3.5 + gap / 2, 5, 4.2, 3.0))
    return w


_NARROW: dict[float, Map] = {}


def narrow_map(gap: float = DOOR_GAP) -> Map:
    """A map of :func:`narrow_world`, built once per gap for the module."""
    if gap not in _NARROW:
        lidar = SimLidar(narrow_world(gap), MOUNT, points_per_frame=4000, seed=3)
        odo = LidarOdometry(MOUNT)
        builder = MapBuilder()
        for k, p in enumerate(office_route(step=0.08)):
            r = odo.update(lidar.scan(p, k * 0.1))
            builder.add(r.pose, r.points)
        _NARROW[gap] = builder.build("")
    return _NARROW[gap]


def footprint_hits(world, pose: Pose2D, safety: SafetyConfig) -> int:  # noqa: ANN001
    """How many points sampled 1 cm apart on the world's walls lie inside
    the base's footprint at ``pose``."""
    pts = []
    for w in world.walls:
        n = max(2, int(math.hypot(w.x2 - w.x1, w.y2 - w.y1) / 0.01) + 1)
        t = np.linspace(0.0, 1.0, n)
        pts.append(np.stack([w.x1 + t * (w.x2 - w.x1), w.y1 + t * (w.y2 - w.y1)], 1))
    xy = np.concatenate(pts) - (pose.x, pose.y)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    bx = c * xy[:, 0] + s * xy[:, 1]
    by = -s * xy[:, 0] + c * xy[:, 1]
    return int(
        ((np.abs(bx) < safety.half_length) & (np.abs(by) < safety.half_width)).sum()
    )


def _wall_grid(gaps: list[tuple[float, float]], height: float = 4.0) -> OccupancyGrid:
    """A 6 m wide free room with a wall across it at x = 3, open on ``gaps``
    (``(y_low, y_high)`` edges of the open stretch, on the 5 cm cells)."""
    res = 0.05
    rows = int(round(height / res))
    grid = OccupancyGrid(np.full((rows, 120), FREE, np.uint8), res, 0.0, 0.0)
    wall = np.ones(rows, bool)
    for lo, hi in gaps:
        wall[int(round(lo / res)) : int(round(hi / res))] = False
    grid.data[wall, 60] = OCCUPIED
    return grid


class _TempHome(unittest.TestCase):
    def setUp(self) -> None:
        self._old = os.environ.get("ALMOND_HOME")
        # Resolved: on macOS the temp folder is under a symlink (/var), which
        # the map files' safe writes refuse to follow.
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        os.environ["ALMOND_HOME"] = self.tmp

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("ALMOND_HOME", None)
        else:
            os.environ["ALMOND_HOME"] = self._old


class GeometryTest(unittest.TestCase):
    def test_pose_round_trip(self) -> None:
        p = Pose2D(1.0, -2.0, 2.5)
        q = pose2d(p.matrix())
        self.assertAlmostEqual(q.x, 1.0)
        self.assertAlmostEqual(q.y, -2.0)
        self.assertAlmostEqual(q.yaw, 2.5)
        self.assertAlmostEqual(abs(wrap_angle(3 * math.pi)), math.pi, places=9)
        self.assertAlmostEqual(wrap_angle(0.5 + 4 * math.pi), 0.5, places=9)

    def test_crop_box_and_downsample(self) -> None:
        pts = np.array([[0, 0, 1], [1, 0, 1], [0.05, 0.05, 1.0]], float)
        self.assertEqual(len(crop_box(pts, (-0.4, 0.4, -0.4, 0.4, 0, 2))), 1)
        self.assertEqual(len(voxel_downsample(pts, 0.5)), 2)


class OdometryTest(unittest.TestCase):
    def test_tracks_a_drive_with_a_turn(self) -> None:
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000, seed=1)
        poses = [Pose2D(1.5 + 0.05 * i, 3.5, 0.0) for i in range(60)]
        poses += [Pose2D(4.5, 3.5, i * math.pi / 40) for i in range(1, 21)]
        odo = LidarOdometry(MOUNT)
        for k, p in enumerate(poses):
            r = odo.update(lidar.scan(p, k * 0.1))
        est = pose2d(T0 @ r.pose)
        truth = poses[-1]
        self.assertLess(math.hypot(est.x - truth.x, est.y - truth.y), 0.05)
        self.assertLess(abs(wrap_angle(est.yaw - truth.yaw)), math.radians(1.0))
        self.assertGreater(r.inlier_ratio, 0.8)

    def test_a_restart_starts_a_new_epoch(self) -> None:
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=2)
        odo = LidarOdometry(MOUNT)
        first = odo.update(lidar.scan(START, 0.0))
        self.assertTrue(first.tracked)
        odo.restart()
        again = odo.update(lidar.scan(START, 0.1))
        self.assertEqual(again.epoch, first.epoch + 1)
        # A scan with too little in view isn't registered: its pose is a guess.
        frame = lidar.scan(START, 0.2)
        frame.xyz = frame.xyz[:50]
        blind = odo.update(frame)
        self.assertFalse(blind.tracked)


class MappingTest(_TempHome):
    def test_grid_shows_walls_doorway_and_table(self) -> None:
        m = office_map()
        g = m.grid

        def at(x: float, y: float) -> int:
            p = world_to_map(Pose2D(x, y, 0.0))
            return g.value_at(p.x, p.y)

        self.assertEqual(at(5.0, 1.5), OCCUPIED)  # inner wall
        self.assertEqual(at(5.0, 3.5), FREE)  # the doorway
        self.assertEqual(at(3.0, 3.5), FREE)  # the driven corridor
        self.assertEqual(at(1.4, 5.5), OCCUPIED)  # the 0.75 m table's edge
        self.assertEqual(at(-3.0, 3.5), UNKNOWN)  # outside the room
        self.assertLess(abs(np.percentile(m.cloud[:, 2], 1)), 0.05)  # floor at z = 0

    def test_save_load_and_list(self) -> None:
        m = office_map()
        m.name = "office"
        m.save()
        self.assertEqual(list_maps(), ["office"])
        back = Map.load("office")
        np.testing.assert_array_equal(back.grid.data, m.grid.data)
        self.assertEqual(back.cloud.shape, m.cloud.shape)
        self.assertTrue((map_path("office") / "map.png").exists())
        with self.assertRaises(ValueError):
            map_path("../etc")
        with self.assertRaises(FileNotFoundError):
            Map.load("missing")


def _revisit_error(poses: list[np.ndarray], truth: list[np.ndarray]) -> float:
    """Worst error between keyframes that see the same place on different
    passes: how far apart the same wall lands in the map (m)."""
    xy = np.array([t[:2, 3] for t in truth])
    travel = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    worst = 0.0
    for i in range(len(truth)):
        for j in range(i + 1, len(truth)):
            if travel[j] - travel[i] < 5.0 or np.hypot(*(xy[j] - xy[i])) > 2.0:
                continue
            got = np.linalg.inv(poses[i]) @ poses[j]
            want = np.linalg.inv(truth[i]) @ truth[j]
            worst = max(worst, float(np.hypot(*(got[:2, 3] - want[:2, 3]))))
    return worst


def _drive(
    world,
    map_poses: list[Pose2D],
    world_poses: list[Pose2D],
    builder: MapBuilder,
    seed: int,
) -> None:  # noqa: ANN001
    """Map ``world`` along ``world_poses``, starting from the known first pose on the map."""
    lidar = SimLidar(world, MOUNT, points_per_frame=4000, seed=seed)
    odo = LidarOdometry(MOUNT)
    offset = None
    for k, p in enumerate(world_poses):
        r = odo.update(lidar.scan(p, k * 0.1))
        if offset is None:
            offset = map_poses[0].matrix() @ np.linalg.inv(r.pose)
        builder.add(offset @ r.pose, r.points)


def _back_and_forth(a: Pose2D, b: Pose2D, step: float = 0.08) -> list[Pose2D]:
    n = int(math.hypot(b.x - a.x, b.y - a.y) / step)
    out = [
        Pose2D(a.x + (b.x - a.x) * i / n, a.y + (b.y - a.y) * i / n, a.yaw)
        for i in range(n)
    ]
    turn = [Pose2D(b.x, b.y, a.yaw + math.pi * i / 30) for i in range(31)]
    back = [
        Pose2D(b.x + (a.x - b.x) * i / n, b.y + (a.y - b.y) * i / n, a.yaw + math.pi)
        for i in range(n)
    ]
    return out + turn + back


class MapUpdateTest(_TempHome):
    BOX_A = (3.0, 4.6)  # there when the map was made, then moved away
    BOX_B = (2.6, 2.3)  # where it went

    def _cell(self, m: Map, world_xy: tuple[float, float]) -> int:
        p = world_to_map(Pose2D(world_xy[0], world_xy[1], 0.0))
        return m.grid.value_at(p.x, p.y)

    def _wall_at(self, m: Map, world_xy: tuple[float, float]) -> bool:
        x, y = world_xy
        return any(
            self._cell(m, (x + dx, y + dy)) == OCCUPIED
            for dx in (-0.05, 0.0, 0.05)
            for dy in (-0.05, 0.0, 0.05)
        )

    def _box_cells(self, m: Map, centre: tuple[float, float]) -> list[int]:
        # The box's faces (0.5 m square): where its points land.
        cx, cy = centre
        return [
            self._cell(m, (cx + dx, cy + dy))
            for dx, dy in ((-0.24, 0), (0.24, 0), (0, -0.24), (0, 0.24))
        ]

    def _first_map(self) -> Map:
        world = office_world()
        world.add_box(*self.BOX_A, 0.5, 0.5, 1.0)
        builder = MapBuilder()
        route = _back_and_forth(START, Pose2D(4.2, 3.5, 0.0))
        _drive(world, [world_to_map(p) for p in route], route, builder, seed=21)
        return builder.build("lab")

    def _update(self, base: Map, start_error: Pose2D = Pose2D(0, 0, 0)) -> Map:
        world = office_world()
        world.add_box(*self.BOX_B, 0.5, 0.5, 1.0)
        start = Pose2D(2.0, 3.5, 0.0)
        route = _back_and_forth(start, Pose2D(4.0, 3.5, 0.0))
        builder = MapBuilder(base=base)
        found = world_to_map(start)
        found = Pose2D(
            found.x + start_error.x,
            found.y + start_error.y,
            found.yaw + start_error.yaw,
        )
        _drive(world, [found], route, builder, seed=22)
        return builder.build("lab")

    def test_an_update_moves_furniture_and_keeps_the_frame(self) -> None:
        first = self._first_map()
        self.assertIn(OCCUPIED, self._box_cells(first, self.BOX_A))
        self.assertNotIn(OCCUPIED, self._box_cells(first, self.BOX_B))
        self.assertGreater(len(first.keyframes), 10)
        first.save()
        wps = NavWaypoints.load("lab")
        wps.set("bench", Pose2D(1.0, 0.5, 0.3))
        wps.save()

        base = Map.load("lab")
        self.assertEqual(len(base.keyframes), len(first.keyframes))
        updated = self._update(base)
        self.assertNotIn(OCCUPIED, self._box_cells(updated, self.BOX_A))
        self.assertIn(OCCUPIED, self._box_cells(updated, self.BOX_B))
        # Walls stay put: the map frame didn't move.
        for wall in ((0.0, 3.5), (2.0, 7.0), (5.0, 1.5)):
            self.assertTrue(self._wall_at(updated, wall), wall)
        # Places the update never saw keep what the old map had.
        self.assertEqual(self._cell(updated, (8.0, 5.0)), self._cell(first, (8.0, 5.0)))
        self.assertGreater(len(updated.keyframes), len(base.keyframes))
        updated.save()
        self.assertEqual(
            NavWaypoints.load("lab").get("bench").pose, Pose2D(1.0, 0.5, 0.3)
        )
        again = Map.load("lab")
        self.assertEqual(len(again.keyframes), len(updated.keyframes))

    def _box_centroid(self, m: Map) -> np.ndarray:
        b = world_to_map(Pose2D(*self.BOX_B, 0.0))
        z = m.cloud[:, 2]
        box = m.cloud[(z > 0.3) & (z < 0.9)]
        return box[np.hypot(box[:, 0] - b.x, box[:, 1] - b.y) < 0.6, :2].mean(axis=0)

    def test_the_update_lines_up_with_the_saved_map(self) -> None:
        # Found on the map 12 cm and 3 degrees off: loop closure pulls the
        # new drive onto the saved keyframes, so the box lands where an
        # update from the exact start puts it.
        base = self._first_map()
        exact = self._box_centroid(self._update(base))
        off = self._update(base, Pose2D(0.12, -0.08, math.radians(3.0)))
        self.assertIn(OCCUPIED, self._box_cells(off, self.BOX_B))
        self.assertLess(float(np.linalg.norm(self._box_centroid(off) - exact)), 0.04)

    def test_a_map_saved_without_keyframes_can_be_updated(self) -> None:
        first = self._first_map()
        first.keyframes = []
        first.save()
        base = Map.load("lab")
        self.assertEqual(base.keyframes, [])
        updated = self._update(base)
        self.assertNotIn(OCCUPIED, self._box_cells(updated, self.BOX_A))
        self.assertIn(OCCUPIED, self._box_cells(updated, self.BOX_B))
        self.assertTrue(self._wall_at(updated, (0.0, 3.5)))
        # The moved box's old points left the cloud the robot localizes on.
        a = world_to_map(Pose2D(*self.BOX_A, 0.0))
        near = np.hypot(updated.cloud[:, 0] - a.x, updated.cloud[:, 1] - a.y) < 0.2
        band = (updated.cloud[:, 2] > 0.3) & (updated.cloud[:, 2] < 0.9)
        self.assertEqual(int((near & band).sum()), 0)


class LoopClosureTest(unittest.TestCase):
    def test_closing_loops_undoes_odometry_drift(self) -> None:
        # The office drive with odometry that turns 15 degrees too far by
        # the end: the corridor seen on the way back lands beside the one
        # seen on the way out.
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=3)
        route = office_route(step=0.08)
        truth = [np.linalg.inv(T0) @ p.matrix() for p in route]
        bias = planar_matrix(0.0, 0.0, math.radians(15.0) / len(route))
        drifted = [truth[0]]
        for a, b in zip(truth, truth[1:], strict=False):
            drifted.append(drifted[-1] @ (np.linalg.inv(a) @ b) @ bias)
        builder = MapBuilder()
        kf_truth = []
        for k, (p, pose) in enumerate(zip(route, drifted, strict=True)):
            scan = lidar.scan(p, k * 0.1)
            pts = transform_points(MOUNT, scan.xyz.astype(np.float64))
            if builder.add(pose, pts):
                kf_truth.append(truth[k])
        before = _revisit_error([kf.pose for kf in builder.keyframes], kf_truth)
        result = close_loops(builder.keyframes)
        self.assertIsNotNone(result)
        poses, loops = result
        after = _revisit_error(poses, kf_truth)
        self.assertGreater(before, 0.4)
        self.assertLess(after, 0.1, f"{before=:.2f} {after=:.2f} {len(loops)} loops")
        # The saved map uses the corrected drive, and the builder keeps its
        # own keyframes so mapping can go on.
        kept = [kf.pose.copy() for kf in builder.keyframes]
        m = builder.build("")
        end = m.trajectory[-1]
        self.assertLess(np.hypot(*(end[:2] - truth[-1][:2, 3])), 0.3)
        for kf, pose in zip(builder.keyframes, kept, strict=True):
            np.testing.assert_array_equal(kf.pose, pose)

    def test_no_loop_in_a_one_way_drive(self) -> None:
        lidar = SimLidar(_corridor_world(), MOUNT, points_per_frame=3000, seed=2)
        builder = MapBuilder()
        for k in range(60):
            p = Pose2D(1.0 + 0.1 * k, 1.0, 0.0)
            pts = transform_points(MOUNT, lidar.scan(p, k * 0.1).xyz.astype(np.float64))
            builder.add(p.matrix(), pts)
        self.assertIsNone(close_loops(builder.keyframes))


class LocalizationTest(_TempHome):
    def test_finds_robot_from_a_wrong_guess_and_tracks_it(self) -> None:
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000, seed=7)
        loc = Localizer(m, MOUNT)
        truth = Pose2D(2.3, 2.6, 0.6)
        fix = loc.initialize(lidar.scan(truth, 0.0), guess=Pose2D(0.4, -0.4, 0.0))
        self.assertEqual(fix.state, OK)
        est = map_to_world(fix.pose2d)
        self.assertLess(math.hypot(est.x - truth.x, est.y - truth.y), 0.05)
        self.assertLess(abs(wrap_angle(est.yaw - truth.yaw)), math.radians(2))
        for k in range(1, 30):
            truth = Pose2D(truth.x + 0.05, truth.y, truth.yaw)
            fix = loc.update(lidar.scan(truth, k * 0.1))
        est = map_to_world(fix.pose2d)
        self.assertLess(math.hypot(est.x - truth.x, est.y - truth.y), 0.05)

    def test_gathers_a_view_all_around_while_turning(self) -> None:
        # Turning in place to be found: a scan kept per 9 degrees of turn, so
        # the stacked scans cover the whole turn, and no search meanwhile.
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=8)
        loc = Localizer(m, MOUNT)
        loc.gather(math.radians(9.0))
        yaw = 0.0
        for k in range(60):
            loc.update(lidar.scan(Pose2D(2.3, 2.6, yaw), k * 0.1))
            yaw += math.radians(3.0)  # 180 degrees in all
        self.assertFalse(loc.localized)
        self.assertEqual(loc.searches, 0)
        # About one scan per 9 degrees of the 180, not one per frame.
        self.assertGreaterEqual(loc.scans, 15)
        self.assertLessEqual(loc.scans, 22)
        # Done: it searches the gathered view at once, at the usual bar.
        loc.gather(None)
        fix = loc.update(lidar.scan(Pose2D(2.3, 2.6, yaw), 6.0))
        self.assertEqual(fix.state, OK)
        self.assertGreaterEqual(fix.match_ratio, 0.8)

    def test_a_restart_of_odometry_drops_the_stacked_scans(self) -> None:
        # Scans of two odometry runs don't line up, so they aren't searched
        # together; scans odometry didn't register aren't kept either.
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=9)
        loc = Localizer(office_map(), MOUNT)
        for k in range(5):
            loc.update(lidar.scan(Pose2D(2.3, 2.6, 0.0), k * 0.1))
        self.assertEqual(loc.scans, 5)
        loc.odometry.restart()
        with self.assertLogs("almond_axol.nav.localization", "INFO") as logs:
            loc.update(lidar.scan(Pose2D(2.3, 2.6, 0.0), 0.5))
        self.assertEqual(loc.scans, 1)
        self.assertIn("dropped 5 stacked scans", logs.output[0])
        frame = lidar.scan(Pose2D(2.3, 2.6, 0.0), 0.6)
        frame.xyz = frame.xyz[:50]
        loc.update(frame)
        self.assertEqual(loc.scans, 1)

    def test_a_match_found_while_gathering_counts_once_it_holds_elsewhere(
        self,
    ) -> None:
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=10)
        loc = Localizer(m, MOUNT, LocalizerConfig(background=False))
        loc.gather(math.radians(9.0), confirm=True)
        x, yaw, t = 2.3, 0.0, 0.0

        def scan() -> Fix:
            nonlocal t
            t += 0.1
            return loc.update(lidar.scan(Pose2D(x, 2.6, yaw), t))

        for _ in range(40):
            scan()
            yaw += math.radians(9.0)
        # Gathering: no search until asked.
        self.assertEqual(loc.searches, 0)
        loc.search_now()
        fix = scan()
        # A match at the bar, but from one spot only: not taken yet.
        self.assertFalse(fix.localized)
        self.assertGreaterEqual(loc.candidate, 0.8)
        # Asked again from the same spot, it still waits.
        loc.search_now()
        self.assertFalse(scan().localized)
        self.assertIsNotNone(loc.candidate)
        # From 40 cm away and turned a little, the same place holds: found.
        with self.assertLogs("almond_axol.nav.localization", "INFO") as logs:
            for _ in range(8):
                x += 0.05
                fix = scan()
            for _ in range(5):
                yaw += math.radians(10.0)
                fix = scan()
            loc.search_now()
            fix = scan()
        self.assertEqual(fix.state, OK)
        self.assertIn("from another spot", logs.output[-1])
        est = map_to_world(fix.pose2d)
        self.assertLess(math.hypot(est.x - x, est.y - 2.6), 0.05)
        self.assertLess(abs(wrap_angle(est.yaw - yaw)), math.radians(2))

    def test_searches_the_whole_map_when_the_guess_is_wrong(self) -> None:
        # In the other room, 6.5 m from the guess.
        m = office_map()
        truth = Pose2D(8.0, 2.2, 2.0)
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=5)
        loc = Localizer(m, MOUNT)
        # A still robot: stack about a second of scans.
        for k in range(loc.config.init_frames - 1):
            loc.observe(lidar.scan(truth, k * 0.1))
        self.assertEqual(loc.scans, loc.config.init_frames - 1)
        fix = loc.initialize(lidar.scan(truth, 1.0), guess=world_to_map(START))
        est = map_to_world(fix.pose2d)
        self.assertEqual(fix.state, OK, fix.match_ratio)
        self.assertLess(math.hypot(est.x - truth.x, est.y - truth.y), 0.05)
        self.assertLess(abs(wrap_angle(est.yaw - truth.yaw)), math.radians(2))

    def test_wall_scores_match_a_direct_sum(self) -> None:
        rng = np.random.default_rng(0)
        field = rng.random((9, 12)).astype(np.float32)
        pts = rng.uniform(-1.5, 1.5, (25, 2))
        for reach in (4, 20):  # a kernel smaller and larger than the grid
            got = wall_scores(field, pts, 1.1, 0.1, reach)
            c, s = math.cos(1.1), math.sin(1.1)
            ix = np.round((c * pts[:, 0] - s * pts[:, 1]) / 0.1).astype(int)
            iy = np.round((s * pts[:, 0] + c * pts[:, 1]) / 0.1).astype(int)
            keep = (np.abs(ix) <= reach) & (np.abs(iy) <= reach)
            h, w = field.shape
            want = np.zeros_like(field)
            for row in range(h):
                for col in range(w):
                    for a, b in zip(iy[keep], ix[keep], strict=True):
                        if 0 <= row + a < h and 0 <= col + b < w:
                            want[row, col] += field[row + a, col + b]
            np.testing.assert_allclose(got, want, atol=1e-4)

    def test_reports_lost_in_an_unknown_place(self) -> None:
        m = office_map()
        other = SimLidar(_corridor_world(), MOUNT, points_per_frame=6000)
        loc = Localizer(m, MOUNT)
        with self.assertLogs("almond_axol.nav.localization", "INFO") as logs:
            fix = loc.initialize(other.scan(Pose2D(2, 1, 0), 0.0))
        self.assertFalse(fix.localized)
        # The log says how close each search came, and what a match needs.
        misses = [line for line in logs.output if "not localized after" in line]
        self.assertEqual(len(misses), loc.searches)
        self.assertIn("and a match needs 80%", misses[-1])

    def _noisy_matches(self, rate: float | None, lost: bool = False):
        """A parked robot whose map matches scatter by +-2 cm, as on the Thor."""
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=3)
        config = (
            LocalizerConfig() if rate is None else LocalizerConfig(correction_rate=rate)
        )
        loc = Localizer(m, MOUNT, config)
        truth = Pose2D(2.3, 2.6, 0.6)
        loc.initialize(lidar.scan(truth, 0.0), guess=Pose2D(2.2, 2.5, 0.6))
        settled = loc.last.pose.copy()
        rng = np.random.default_rng(0)
        if lost:
            loc.state = LOST

        def match(source, guess, max_corr=None, iters=30):
            t = settled.copy()
            t[:2, 3] += rng.uniform(-0.02, 0.02, 2) + (0.3 if lost else 0.0)
            return t, 1.0, True

        loc.match = match
        loc.score = lambda *args, **kwargs: 0.9
        poses = [loc.update(lidar.scan(truth, k * 0.1)).pose for k in range(1, 40)]
        return settled, np.array(poses)

    def test_a_parked_robot_holds_still_on_noisy_map_matches(self) -> None:
        _, raw = self._noisy_matches(rate=1.0)
        _, smooth = self._noisy_matches(rate=None)

        def steps(p):
            return np.linalg.norm(np.diff(p[10:, :2, 3], axis=0), axis=1)

        # Taking each match whole moves the pose by centimetres per scan.
        self.assertGreater(np.median(steps(raw)), 0.01)
        self.assertLess(np.median(steps(smooth)), 0.004)
        self.assertLess(np.ptp(smooth[10:, :2, 3], axis=0).max(), 0.015)

    def test_the_first_match_after_being_lost_is_taken_whole(self) -> None:
        settled, poses = self._noisy_matches(rate=None, lost=True)
        jump = np.linalg.norm(poses[0][:2, 3] - settled[:2, 3])
        self.assertGreater(jump, 0.25)

    def test_blend_pose_moves_part_of_the_way(self) -> None:
        a = pose_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        b = pose_matrix(1.0, -2.0, 0.4, 0.0, 0.0, 0.8)
        np.testing.assert_allclose(blend_pose(a, b, 1.0), b)
        half = blend_pose(a, b, 0.5)
        np.testing.assert_allclose(half[:3, 3], [0.5, -1.0, 0.2], atol=1e-9)
        self.assertAlmostEqual(math.atan2(half[1, 0], half[0, 0]), 0.4, places=9)

    def test_last_pose_round_trip(self) -> None:
        map_path("office").mkdir(parents=True)
        save_last_pose("office", Pose2D(1, 2, 3))
        self.assertEqual(load_last_pose("office"), Pose2D(1, 2, 3))
        self.assertIsNone(load_last_pose("nope"))


def _corridor_world():
    from almond_axol.nav.sim import World

    w = World()
    w.walls += [Wall(0, 0, 30, 0, 3), Wall(0, 2, 30, 2, 3), Wall(0, 0, 0, 2, 3)]
    return w


class PlannerTest(unittest.TestCase):
    def test_plans_through_the_doorway(self) -> None:
        m = office_map()
        planner = Planner(m.grid)
        goal = world_to_map(Pose2D(8.0, 3.0, 0.0))
        path = planner.plan((0.0, 0.0), (goal.x, goal.y))
        self.assertEqual(path[0], (0.0, 0.0))
        self.assertAlmostEqual(path[-1][0], goal.x)
        # It must cross x=5 (world) inside the doorway, y in [2.8, 4.2].
        world = [map_to_world(Pose2D(x, y, 0)) for x, y in path]
        for a, b in zip(world, world[1:], strict=False):
            if (a.x - 5.0) * (b.x - 5.0) < 0:
                y = a.y + (b.y - a.y) * (5.0 - a.x) / (b.x - a.x)
                self.assertTrue(2.8 + 0.4 < y < 4.2 - 0.4, y)
        self.assertLess(path_length(path), 9.0)
        # Every waypoint keeps the robot clear of obstacles.
        for x, y in path[1:]:
            self.assertGreater(planner.clearance_at(x, y), planner.config.robot_radius)

    def test_rejects_goals_in_walls_and_blocked_routes(self) -> None:
        m = office_map()
        planner = Planner(m.grid)
        wall = world_to_map(Pose2D(5.0, 1.5, 0))
        with self.assertRaises(NoPath):
            planner.plan((0.0, 0.0), (wall.x, wall.y))
        # Block the doorway with live obstacles: the other room is unreachable.
        door = [world_to_map(Pose2D(5.0, 2.8 + 0.05 * i, 0)) for i in range(29)]
        planner.set_obstacles(np.array([[p.x, p.y] for p in door]))
        far = world_to_map(Pose2D(8.0, 3.0, 0))
        with self.assertRaises(NoPath):
            planner.plan((0.0, 0.0), (far.x, far.y))
        planner.set_obstacles(None)
        planner.plan((0.0, 0.0), (far.x, far.y))


class TightPlannerTest(unittest.TestCase):
    def _crossing(self, path: list[tuple[float, float]]) -> float:
        for a, b in zip(path, path[1:], strict=False):
            if (a[0] - 3.025) * (b[0] - 3.025) <= 0 and a[0] != b[0]:
                return a[1] + (b[1] - a[1]) * (3.025 - a[0]) / (b[0] - a[0])
        self.fail("the path doesn't cross the wall")

    def test_plans_through_a_gap_the_base_fits_lined_up(self) -> None:
        planner = Planner(_wall_grid([(1.6, 2.4)]))  # 0.8 m
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertAlmostEqual(self._crossing(path), 2.0, delta=0.06)
        # Too narrow to turn in: the follower is told to line up there.
        spans = planner.tight_spans(path)
        self.assertEqual(len(spans), 1)
        a, b = spans[0]
        self.assertLess(a, 2.0)
        self.assertGreater(b, 2.0)
        self.assertLess(b - a, 1.0)
        # Every point keeps the hard limit from the wall.
        for x, y in path:
            self.assertGreaterEqual(
                planner.clearance_at(x, y), planner.config.tight_radius - 1e-6
            )
        # Planning with the turning radius alone finds no way through.
        roomy_only = PlannerConfig(tight_radius=PlannerConfig().robot_radius + 0.01)
        with self.assertRaises(NoPath):
            Planner(_wall_grid([(1.6, 2.4)]), roomy_only).plan((1.0, 2.0), (5.0, 2.0))

    def test_a_robot_parked_against_something_turns_and_backs_off_but_no_closer(
        self,
    ) -> None:
        # Parked 0.2 m from a wall (Axol at a desk): inside the padding.
        planner = Planner(_wall_grid([(1.6, 2.4)]))
        here = (2.8, 3.0)
        self.assertFalse(planner.traversable[planner.cell(*here)])
        # A turn in place, and drives along the wall or away from it.
        self.assertTrue(planner.plan(here, here))
        self.assertTrue(planner.plan(here, (2.8, 3.2)))
        self.assertTrue(planner.plan(here, (2.6, 3.0)))
        # Toward the wall it refuses.
        with self.assertRaises(NoPath):
            planner.plan(here, (2.9, 3.0))

    def test_plans_through_a_gap_off_the_coarse_cells(self) -> None:
        # 0.70 m, edges on odd 5 cm cells: no 10 cm cell centre is 0.315 m
        # from both edges, but the 5 cm cells on the middle are.
        gap = [(1.65, 2.35)]
        planner = Planner(_wall_grid(gap))
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertAlmostEqual(self._crossing(path), 2.0, delta=0.05)
        for x, y in path:
            self.assertGreaterEqual(
                planner.clearance_at(x, y), planner.config.tight_radius - 1e-6
            )
        with self.assertRaises(NoPath):
            Planner(_wall_grid(gap), PlannerConfig(resolution=0.1)).plan(
                (1.0, 2.0), (5.0, 2.0)
            )

    def test_remembered_obstacles_take_the_layer_grid(self) -> None:
        planner = Planner(_wall_grid([(1.0, 3.0)]), PlannerConfig(layer_resolution=0.1))
        self.assertEqual(planner.layer_res, 0.1)
        mask = np.zeros(planner.layer_shape, bool)
        mask[20, 40] = True  # the 10 cm cell at (4.0..4.1, 2.0..2.1)
        planner.set_layer(mask)
        self.assertTrue(planner.near_layer(np.array([[4.05, 2.05]]), 0.0)[0])
        self.assertFalse(planner.near_layer(np.array([[4.05, 2.35]]), 0.1)[0])
        self.assertTrue(planner.near_layer(np.array([[4.05, 2.15]]), 0.1)[0])

    def test_rejects_a_gap_narrower_than_the_base(self) -> None:
        planner = Planner(_wall_grid([(1.75, 2.3)]))  # 0.55 m
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))

    def test_prefers_room_unless_the_way_round_is_much_longer(self) -> None:
        # A tight gap on the straight line, a roomy one 1 m to the side.
        planner = Planner(_wall_grid([(1.6, 2.4), (2.6, 3.8)]))
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertGreater(self._crossing(path), 2.6 + 0.3)
        self.assertEqual(planner.tight_spans(path), [])
        # The roomy gap 7 m away: the tight one is worth it.
        far = Planner(_wall_grid([(1.6, 2.4), (8.6, 9.8)], height=11.0))
        path = far.plan((1.0, 2.0), (5.0, 2.0))
        self.assertAlmostEqual(self._crossing(path), 2.0, delta=0.06)

    def test_live_and_remembered_obstacles_keep_the_roomy_radius(self) -> None:
        planner = Planner(_wall_grid([(1.0, 3.0)]))  # 2 m gap
        cfg = planner.config
        # Something unmapped, 0.6 m into the gap: the 1.4 m left is roomy,
        # but a live obstacle can't be passed on the tight radius.
        blob = np.array([[3.0, 1.0 + 0.05 * i] for i in range(12)])
        planner.set_obstacles(blob)
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        y = self._crossing(path)
        self.assertGreater(y - 1.6, cfg.robot_radius)
        planner.set_obstacles(None)
        mask = np.zeros(planner.shape, bool)
        r, c = planner.cell(blob[:, 0], blob[:, 1])
        mask[r, c] = True
        planner.set_layer(mask)
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertGreater(
            self._crossing(path) - 1.6, cfg.robot_radius + cfg.layer_clearance - 0.1
        )

    def test_squeezes_past_remembered_obstacles_only_when_it_must(self) -> None:
        planner = Planner(_wall_grid([(1.0, 3.0)]))  # 2 m gap
        cfg = planner.config

        def remember(top: float) -> None:
            # A remembered obstacle filling the gap from y = 1.0 to ``top``.
            ys = np.arange(1.0, top - 1e-9, 0.05)
            r, c = planner.cell(np.full(len(ys), 3.0), ys)
            mask = np.zeros(planner.shape, bool)
            mask[r, c] = True
            planner.set_layer(mask)

        # Room to spare: the usual distance.
        remember(1.55)
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertGreater(
            self._crossing(path) - 1.55, cfg.robot_radius + cfg.layer_clearance - 0.1
        )
        self.assertFalse(planner.path_blocked(path, (1.0, 2.0)))
        # 0.85 m left, then 0.7 m: it passes closer, lined up where it has no
        # room to turn, and the path counts as clear so the robot drives it.
        for top in (2.15, 2.3):
            remember(top)
            path = planner.plan((1.0, 2.0), (5.0, 2.0))
            self.assertGreater(
                self._crossing(path) - top, cfg.layer_tight_radius - 0.06
            )
            self.assertFalse(planner.path_blocked(path, (1.0, 2.0)))
        self.assertEqual(len(planner.tight_spans(path)), 1)
        # Too little even lined up: no path.
        remember(2.45)
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))
        planner.set_layer(None)
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        remember(2.45)
        self.assertTrue(planner.path_blocked(path, (1.0, 2.0)))

    def test_goes_the_roomy_way_round_a_remembered_obstacle(self) -> None:
        # A remembered obstacle narrows the straight gap to 0.8 m; a roomy
        # gap is 1 m to the side.
        planner = Planner(_wall_grid([(1.0, 2.6), (3.0, 4.6)], height=5.0))
        ys = np.arange(1.0, 1.8, 0.05)
        r, c = planner.cell(np.full(len(ys), 3.0), ys)
        mask = np.zeros(planner.shape, bool)
        mask[r, c] = True
        planner.set_layer(mask)
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertGreater(self._crossing(path), 3.0 + 0.3)


def _follow(
    follower: PathFollower,
    start: Pose2D,
    steps: int = 900,
    on_step=None,  # noqa: ANN001
):  # noqa: ANN202
    cfg = follower.config
    base = SimBase(start)
    cmd = None
    for _ in range(steps):
        cmd = follower.command(base.pose)
        if on_step is not None:
            on_step(base.pose, follower)
        if cmd.arrived:
            break
        base.set_command(*cfg.normalize(cmd.vx, cmd.vy, cmd.wz))
        for _ in range(4):
            base.step(0.025)
    return base.pose, cmd


def _off_square(yaw: float, direction: float = 0.0) -> float:
    """How far ``yaw`` is from lining the square base up with ``direction`` (rad)."""
    q = math.pi / 2
    e = wrap_angle(yaw - direction) % q
    return min(e, q - e)


class TightFollowerTest(unittest.TestCase):
    def test_lines_up_before_a_tight_stretch_and_holds_it(self) -> None:
        cfg = DriveConfig()
        follower = PathFollower([(0, 0), (4, 0)], None, cfg, tight=[(2.0, 2.6)])
        worst = [0.0]

        def watch(pose: Pose2D, f: PathFollower) -> None:
            if 2.0 <= f.progress <= 2.6:
                worst[0] = max(worst[0], _off_square(pose.yaw))

        pose, cmd = _follow(follower, Pose2D(0, 0, 0.5), on_step=watch)
        self.assertTrue(cmd.arrived)
        self.assertLess(worst[0], math.radians(cfg.align_tolerance + 1))
        # It turned to the nearest lined-up heading (0), not on to another.
        self.assertLess(
            abs(wrap_angle(pose.yaw)), math.radians(cfg.align_tolerance + 1)
        )

    def test_waits_short_of_the_stretch_until_lined_up(self) -> None:
        cfg = DriveConfig()
        # A stretch right ahead and a heading 40 degrees off.
        follower = PathFollower([(0, 0), (3, 0)], None, cfg, tight=[(0.3, 1.0)])
        crooked_inside = []

        def watch(pose: Pose2D, f: PathFollower) -> None:
            if pose.x > 0.3:
                crooked_inside.append(_off_square(pose.yaw))

        _, cmd = _follow(follower, Pose2D(0, 0, math.radians(40)), on_step=watch)
        self.assertTrue(cmd.arrived)
        self.assertLess(max(crooked_inside), math.radians(cfg.align_tolerance + 1))

    def test_turns_to_the_goal_heading_only_where_there_is_room(self) -> None:
        cfg = DriveConfig()
        follower = PathFollower([(0, 0), (4, 0)], 1.0, cfg, tight=[(1.5, 2.5)])
        inside, after = [], []

        def watch(pose: Pose2D, f: PathFollower) -> None:
            if 1.5 <= f.progress <= 2.5:
                inside.append(_off_square(pose.yaw))
            elif f.progress > 3.0:
                after.append(pose.yaw)

        pose, cmd = _follow(follower, Pose2D(0, 0, 0.0), on_step=watch)
        self.assertTrue(cmd.arrived)
        self.assertLess(max(inside), math.radians(cfg.align_tolerance + 1))
        # Before the stretch it had started toward the goal heading; past it,
        # it finished the turn.
        self.assertLess(
            abs(wrap_angle(pose.yaw - 1.0)), math.radians(cfg.yaw_tolerance + 1)
        )

    def test_a_tight_goal_ends_lined_up_nearest_the_goal_heading(self) -> None:
        cfg = DriveConfig()
        follower = PathFollower([(0, 0), (3, 0)], 1.2, cfg, tight=[(2.0, 3.0)])
        inside = []

        def watch(pose: Pose2D, f: PathFollower) -> None:
            if f.progress >= 2.0:
                inside.append(_off_square(pose.yaw))

        pose, cmd = _follow(follower, Pose2D(0, 0, 0.0), on_step=watch)
        self.assertTrue(cmd.arrived)
        self.assertLess(math.hypot(pose.x - 3.0, pose.y), cfg.goal_tolerance + 0.02)
        # 90 degrees is the lined-up heading nearest 1.2 rad.
        self.assertLess(
            abs(wrap_angle(pose.yaw - math.pi / 2)), math.radians(cfg.yaw_tolerance + 1)
        )
        self.assertLess(max(inside), math.radians(cfg.align_tolerance + 1))

    def test_keeps_its_heading_round_a_square_corner(self) -> None:
        # A tight corridor that turns 90 degrees: the square base slides
        # round it without turning.
        cfg = DriveConfig()
        follower = PathFollower([(0, 0), (2, 0), (2, 2)], None, cfg, tight=[(0.0, 4.0)])
        yaws = []
        pose, cmd = _follow(
            follower, Pose2D(0, 0, 0.0), on_step=lambda p, f: yaws.append(p.yaw)
        )
        self.assertTrue(cmd.arrived)
        self.assertLess(max(abs(wrap_angle(y)) for y in yaws), math.radians(3))

    def test_faces_the_way_it_drives_where_there_is_room(self) -> None:
        # The goal heading is 90 degrees off the path. It drives forward,
        # not sideways, and turns to the goal heading at the end.
        cfg = DriveConfig()
        cmd = PathFollower([(0, 0), (2, 0)], math.pi / 2).command(Pose2D(0, 0, 0))
        self.assertGreater(cmd.vx, 0.0)
        self.assertAlmostEqual(cmd.vy, 0.0)
        self.assertAlmostEqual(cmd.wz, 0.0)
        # Facing across the path, it turns on the spot before it drives.
        follower = PathFollower([(0, 0), (2, 0)], math.pi / 2)
        cmd = follower.command(Pose2D(0, 0, math.pi / 2))
        self.assertLess(cmd.wz, 0.0)
        self.assertAlmostEqual(math.hypot(cmd.vx, cmd.vy), 0.0)
        seen: list[tuple[float, float]] = []
        follower = PathFollower([(0, 0), (2, 0)], math.pi / 2)
        pose, cmd = _follow(
            follower,
            Pose2D(0, 0, 0.0),
            on_step=lambda p, f: seen.append((f.progress, p.yaw)),
        )
        self.assertTrue(cmd.arrived)
        self.assertLess(
            abs(wrap_angle(pose.yaw - math.pi / 2)), math.radians(cfg.yaw_tolerance + 1)
        )
        early = [abs(yaw) for s, yaw in seen if s < 2.0 - cfg.face_until - 0.1]
        self.assertLess(max(early), math.radians(cfg.yaw_tolerance + 1))


class FollowerTest(unittest.TestCase):
    def test_reaches_goal_with_slew_and_scale_error(self) -> None:
        cfg = DriveConfig()
        base = SimBase(Pose2D(0, 0, 0), scale_error=-0.1)
        follower = PathFollower([(0, 0), (2, 0), (2, 1.5)], math.pi / 2, cfg)
        for _ in range(600):
            cmd = follower.command(base.pose)
            if cmd.arrived:
                break
            base.set_command(*cfg.normalize(cmd.vx, cmd.vy, cmd.wz))
            for _ in range(4):
                base.step(0.025)
        self.assertTrue(cmd.arrived)
        self.assertLess(
            math.hypot(base.pose.x - 2, base.pose.y - 1.5), cfg.goal_tolerance + 0.02
        )
        self.assertLess(
            abs(wrap_angle(base.pose.yaw - math.pi / 2)),
            math.radians(cfg.yaw_tolerance + 1),
        )

    def _back_16_cm(self, cfg: DriveConfig) -> Pose2D:
        base = SimBase(Pose2D(0, 0, 0))
        follower = PathFollower([(0, 0), (-0.16, 0)], 0.0, cfg)
        for _ in range(600):
            cmd = follower.command(base.pose)
            if cmd.arrived:
                break
            base.set_command(*cfg.normalize(cmd.vx, cmd.vy, cmd.wz))
            for _ in range(4):
                base.step(0.025)
        self.assertTrue(cmd.arrived)
        return base.pose

    def test_a_short_move_ends_within_its_own_tolerance(self) -> None:
        """Backing a box out 16 cm: the drive's tolerance (for driving to
        places) arrives about 8 cm short; a tight one gets there."""
        loose = self._back_16_cm(DriveConfig())
        self.assertGreater(loose.x, -0.16 + 0.05)
        tight = self._back_16_cm(DriveConfig(goal_tolerance=0.025))
        self.assertLess(abs(tight.x + 0.16), 0.03)

    def test_commands_scale_to_the_base_that_drives(self) -> None:
        cfg = DriveConfig()
        self.assertAlmostEqual(cfg.normalize(0.35, 0.0, 0.0)[0], 0.5)
        cfg.base_max_linear, cfg.base_max_angular = 1.75, 4.0
        np.testing.assert_allclose(cfg.normalize(0.35, 0.0, 0.8), (0.2, 0.0, 0.2))

    def test_normalize_clamps(self) -> None:
        cfg = DriveConfig(base_max_linear=0.5, base_max_angular=1.0)
        self.assertEqual(cfg.normalize(1.0, -0.25, 3.0), (1.0, -0.5, 1.0))


class SafetyTest(unittest.TestCase):
    def test_stop_slow_and_ignore(self) -> None:
        mon = ObstacleMonitor()
        hl = mon.config.half_length
        clear = np.array([[3.0, 0.0, 0.5], [0.0, 0.0, 0.02], [0.5, 0.0, 2.5]] * 10)
        v = mon.check(clear)
        self.assertFalse(v.stop)
        self.assertFalse(v.slow)
        near = np.array([[hl + 0.15, 0.0, 0.5]] * 10)
        self.assertTrue(mon.check(near).stop)
        ahead = np.array([[hl + 0.6, 0.0, 0.5]] * 10)
        self.assertFalse(mon.check(ahead).stop)
        self.assertTrue(mon.check(ahead).slow)
        # Driving toward it at 0.3 m/s stretches the stop zone 0.45 m forward.
        self.assertTrue(mon.check(ahead, vx=0.3).stop)
        self.assertFalse(mon.check(ahead, vx=-0.3).stop)
        self.assertFalse(mon.check(np.array([[hl + 0.15, 0, 0.5]] * 3)).stop)  # noise

    def test_the_base_can_back_away_from_something_close(self) -> None:
        mon = ObstacleMonitor()
        hl, hw = mon.config.half_length, mon.config.half_width
        # A chair 10 cm in front of a base parked at a desk.
        chair = np.array([[hl + 0.10, 0.0, 0.5]] * 10)
        self.assertTrue(mon.check(chair, vx=0.2).stop)
        self.assertFalse(mon.check(chair, vx=-0.2).stop)
        # Sliding sideways past it still stops: it is beside the base.
        beside = np.array([[hl - 0.05, hw + 0.10, 0.5]] * 10)
        self.assertTrue(mon.check(beside, vx=0.2).stop)
        self.assertTrue(mon.check(beside, vy=0.2).stop)
        self.assertFalse(mon.check(beside, vy=-0.2).stop)

    def test_turning_in_place_stops_only_for_what_the_corners_sweep(self) -> None:
        mon = ObstacleMonitor()
        hl, hw = mon.config.half_length, mon.config.half_width
        corner = math.hypot(hl, hw)
        # 18 cm off the middle of the front: inside the stop margin, but
        # outside the circle the corners sweep.
        front = np.array([[hl + 0.18, 0.0, 0.5]] * 10)
        self.assertGreater(hl + 0.18, corner + mon.config.turn_margin)
        self.assertFalse(mon.check(front).stop)
        # Off a corner, it would be hit.
        near_corner = np.array([[hl + 0.02, hw + 0.02, 0.5]] * 10)
        self.assertTrue(mon.check(near_corner).stop)

    def test_mapped_walls_only_stop_at_contact(self) -> None:
        mon = ObstacleMonitor()
        hl, hw = mon.config.half_length, mon.config.half_width
        known = np.ones(10, bool)
        beside = np.array([[0.0, hw + 0.15, 0.5]] * 10)  # 15 cm from the side
        self.assertTrue(mon.check(beside, vx=0.3).stop)
        # Passing a wall the map has, or driving toward one the path turns
        # away from, is the planner's business.
        self.assertFalse(mon.check(beside, vx=0.3, known=known).stop)
        ahead = np.array([[hl + 0.4, 0.0, 0.5]] * 10)
        verdict = mon.check(ahead, vx=0.3, known=known)
        self.assertFalse(verdict.stop)
        self.assertFalse(verdict.slow)
        self.assertEqual(verdict.nearest, math.inf)
        touching = np.array([[hl + 0.02, 0.0, 0.5]] * 10)
        self.assertTrue(mon.check(touching, known=known).stop)

    def test_wall_field_marks_points_on_mapped_walls(self) -> None:
        grid = OccupancyGrid(np.full((40, 40), FREE, np.uint8), 0.05, 0.0, 0.0)
        grid.data[:, 20] = OCCUPIED  # a wall along x = 1.0..1.05
        field = WallField(grid)
        pts = np.array([[1.02, 1.0], [1.18, 1.0], [1.5, 1.0], [5.0, 5.0]])
        np.testing.assert_array_equal(
            field.near_wall(pts, 0.15), [True, True, False, False]
        )


def _layer_scan(
    box: tuple[float, float] | None,
    base: tuple[float, float] = (2.0, 5.0),
    *,
    low: bool = False,
    floor_seen: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """A scan from ``base``: mapped walls 6 m around, floor, and maybe a new
    box face (0.2-0.8 m tall, or 0.1-0.2 m with ``low``)."""
    ang = np.radians(np.arange(0.0, 360.0, 0.5))
    wall = np.stack(
        [base[0] + 6 * np.cos(ang), base[1] + 6 * np.sin(ang), np.full_like(ang, 0.5)],
        1,
    )
    r = np.arange(0.6, 5.8, 0.2)
    floor = np.stack(
        [
            (base[0] + np.outer(np.cos(ang), r)).ravel(),
            (base[1] + np.outer(np.sin(ang), r)).ravel(),
            np.zeros(len(ang) * len(r)),
        ],
        1,
    )
    if not floor_seen:
        floor = floor[:0]
    parts, unknown = (
        [wall, floor],
        [np.zeros(len(wall), bool), np.ones(len(floor), bool)],
    )
    if box is not None:
        heights = np.arange(0.1, 0.21, 0.05) if low else np.arange(0.2, 0.9, 0.1)
        yy, zz = np.meshgrid(np.arange(-0.1, 0.1, 0.02), heights)
        face = np.stack([np.full(yy.size, box[0]), box[1] + yy.ravel(), zz.ravel()], 1)
        parts.append(face)
        unknown.append(np.ones(len(face), bool))
    return np.concatenate(parts), np.concatenate(unknown)


class ObstacleLayerTest(unittest.TestCase):
    BAND = (0.08, 1.9)

    def _layer(self) -> ObstacleLayer:
        return ObstacleLayer((100, 100), (0.0, 0.0), 0.1)

    def _feed(self, layer, box, t0, seconds, rate=10.0):  # noqa: ANN001
        t = t0
        for _ in range(int(seconds * rate)):
            pts, unknown = _layer_scan(box)
            layer.update((2.0, 5.0), pts, unknown, self.BAND, t)
            t += 1 / rate
        return t

    def test_counts_only_after_a_second_of_scans(self) -> None:
        layer = self._layer()
        t = self._feed(layer, (4.0, 5.0), 0.0, 0.6)
        self.assertEqual(len(layer), 0)
        self._feed(layer, (4.0, 5.0), t, 0.6)
        cells = layer.cells()
        self.assertGreater(len(cells), 0)
        self.assertTrue(np.all(np.abs(cells[:, 0] - 4.05) < 0.1))
        # Mapped walls never count.
        self.assertTrue(np.all(cells[:, 0] < 7.0))

    def test_clears_once_seen_through(self) -> None:
        layer = self._layer()
        t = self._feed(layer, (4.0, 5.0), 0.0, 1.5)
        self.assertGreater(len(layer), 0)
        version = layer.version
        t = self._feed(layer, None, t, 0.2)  # two scans: not yet
        self.assertGreater(len(layer), 0)
        self._feed(layer, None, t, 0.2)
        self.assertEqual(len(layer), 0)
        self.assertGreater(layer.version, version)

    def test_someone_walking_past_doesnt_count(self) -> None:
        layer = self._layer()
        t = 0.0
        for k in range(40):
            # Across the robot's view at 1 m/s.
            pts, unknown = _layer_scan((4.0, 3.0 + 0.1 * k))
            layer.update((2.0, 5.0), pts, unknown, self.BAND, t)
            t += 0.1
        self.assertEqual(len(layer), 0)

    def test_forgets_what_nobody_looks_at(self) -> None:
        layer = self._layer()
        t = self._feed(layer, (4.0, 5.0), 0.0, 1.5)
        self.assertGreater(len(layer), 0)
        empty = np.zeros((0, 3))
        layer.update((2.0, 5.0), empty, np.zeros(0, bool), self.BAND, t + 60)
        self.assertGreater(len(layer), 0)
        layer.update((2.0, 5.0), empty, np.zeros(0, bool), self.BAND, t + 601)
        self.assertEqual(len(layer), 0)

    def test_ignores_points_on_the_robot_and_clears_where_it_stands(self) -> None:
        layer = self._layer()
        self._feed(layer, (2.3, 5.0), 0.0, 1.5)
        self.assertEqual(len(layer), 0)
        t = self._feed(layer, (4.0, 5.0), 0.0, 1.5)
        self.assertGreater(len(layer), 0)
        # The robot drove onto that spot: nothing can be there.
        pts, unknown = _layer_scan(None, base=(4.05, 5.05))
        layer.update((4.05, 5.05), pts, unknown, self.BAND, t)
        self.assertEqual(len(layer), 0)


class ObstacleLayerFromTheLidarTest(unittest.TestCase):
    """The layer given the base's heading and the lidar's position."""

    BAND = (0.08, 1.9)
    KW = {"yaw": 0.0, "footprint": (0.25, 0.265), "sensor": (2.0, 5.0, 0.5)}

    def _feed(self, layer, t, scans, **scan):  # noqa: ANN001, ANN003
        for _ in range(scans):
            pts, unknown = _layer_scan(
                scan.get("box"),
                low=scan.get("low", False),
                floor_seen=scan.get("floor_seen", True),
            )
            layer.update((2.0, 5.0), pts, unknown, self.BAND, t, **self.KW)
            t += 0.1
        return t

    def test_still_clears_a_tall_obstacle_once_seen_through(self) -> None:
        layer = ObstacleLayer((100, 100), (0.0, 0.0), 0.1)
        t = self._feed(layer, 0.0, 15, box=(4.0, 5.0))
        self.assertGreater(len(layer), 0)
        self._feed(layer, t, 3, box=None)
        self.assertEqual(len(layer), 0)

    def test_keeps_a_low_obstacle_it_can_no_longer_see(self) -> None:
        layer = ObstacleLayer((100, 100), (0.0, 0.0), 0.1)
        t = self._feed(layer, 0.0, 15, box=(4.0, 5.0), low=True)
        self.assertGreater(len(layer), 0)
        # Closer up it is below the beams: they pass over it to the walls,
        # and the floor around it is out of view.
        t = self._feed(layer, t, 10, box=None, floor_seen=False)
        self.assertGreater(len(layer), 0)
        # The floor just past it shows again: it is gone.
        self._feed(layer, t, 3, box=None)
        self.assertEqual(len(layer), 0)

    def test_someone_walking_past_doesnt_count(self) -> None:
        layer = ObstacleLayer((100, 100), (0.0, 0.0), 0.1)
        t = 0.0
        for k in range(40):
            pts, unknown = _layer_scan((4.0, 3.0 + 0.1 * k))
            layer.update((2.0, 5.0), pts, unknown, self.BAND, t, **self.KW)
            t += 0.1
        self.assertEqual(len(layer), 0)

    def test_counts_points_beside_the_base_and_clears_only_under_it(self) -> None:
        layer = ObstacleLayer((100, 100), (0.0, 0.0), 0.1)
        # A post 10 cm off the base's side: closer than the old 0.5 m
        # range, but not on the robot.
        post = np.array(
            [
                [2.0 + dx, 5.0 - 0.265 - 0.1, z]
                for dx in (-0.02, 0.0, 0.02)
                for z in (0.2, 0.4)
            ]
        )
        pts, unknown = _layer_scan(None)
        pts = np.concatenate([pts, post])
        unknown = np.concatenate([unknown, np.ones(len(post), bool)])
        t = 0.0
        for _ in range(15):
            layer.update((2.0, 5.0), pts, unknown, self.BAND, t, **self.KW)
            t += 0.1
        self.assertGreater(len(layer), 0)
        # The base moves over it: under the footprint nothing can be.
        kw = dict(self.KW, sensor=(2.0, 4.65, 0.5))
        layer.update(
            (2.0, 4.65), *_layer_scan(None, base=(2.0, 4.65)), self.BAND, t, **kw
        )
        self.assertEqual(len(layer), 0)


def _box_room() -> Planner:
    """A 6 x 4 m room with a mapped box at x 3.0..3.3, y 1.85..2.15."""
    data = np.full((80, 120), FREE, np.uint8)
    data[[0, -1], :] = OCCUPIED
    data[:, [0, -1]] = OCCUPIED
    data[37:43, 60:66] = OCCUPIED
    return Planner(OccupancyGrid(data, 0.05, 0.0, 0.0))


BOX = (slice(37, 43), slice(60, 66))


def _stale_scan(box: bool, top: float = 1.0) -> np.ndarray:
    """A scan from a lidar at (1.5, 2.0), 0.5 m up: the far wall at
    x = 5.95 up to ``top``, and the box's front face if ``box``."""
    yy, zz = np.meshgrid(np.arange(1.0, 3.0, 0.01), np.arange(0.2, top + 1e-9, 0.1))
    wall = np.stack([np.full(yy.size, 5.95), yy.ravel(), zz.ravel()], 1)
    if not box:
        return wall
    fy, fz = np.meshgrid(np.arange(1.86, 2.15, 0.02), np.arange(0.2, 0.81, 0.1))
    face = np.stack([np.full(fy.size, 3.01), fy.ravel(), fz.ravel()], 1)
    return np.concatenate([wall, face])


class StaleCellsTest(unittest.TestCase):
    """Mapped cells the live scans show are gone, for planning only."""

    BAND = (0.03, 1.9)
    KW = {"base": (1.3, 2.0, 0.0), "footprint": (0.25, 0.265)}
    SENSOR = (1.5, 2.0, 0.5)

    def _stale(self, planner: Planner) -> StaleCells:
        top = np.where(planner.occupied, 2.0, -math.inf)
        top[BOX] = 0.8
        return StaleCells(planner.occupied, top, planner.origin, planner.res, 0.1)

    def _feed(self, stale, t, scans, **scan):  # noqa: ANN001, ANN003
        for _ in range(scans):
            stale.update(_stale_scan(**scan), self.BAND, self.SENSOR, t, **self.KW)
            t += 0.2
        return t

    def test_clears_a_box_once_seen_through_and_blocks_it_once_back(self) -> None:
        planner = _box_room()
        stale = self._stale(planner)
        t = self._feed(stale, 0.0, 2, box=False)
        self.assertFalse(stale.cleared.any())
        t = self._feed(stale, t, 1, box=False)
        self.assertTrue(stale.cleared[BOX].all())
        # Only the box: the walls the rays reach stay.
        self.assertEqual(int(stale.cleared.sum()), 36)
        # It is back: its front face is hit, and the far side the lidar
        # can't see is blocked with it.
        self._feed(stale, t, 1, box=True)
        self.assertFalse(stale.cleared.any())

    def test_rays_beneath_a_desk_top_dont_clear_it(self) -> None:
        planner = _box_room()
        stale = self._stale(planner)
        # The rays pass under the box's top, as under a desk.
        self._feed(stale, 0.0, 10, box=False, top=0.4)
        self.assertFalse(stale.cleared.any())

    def test_cells_under_the_base_are_clear_and_cleared_cells_expire(self) -> None:
        planner = _box_room()
        stale = self._stale(planner)
        kw = {"base": (3.15, 2.0, 0.0), "footprint": (0.25, 0.265)}
        stale.update(np.zeros((0, 3)), self.BAND, (3.35, 2.0, 0.5), 0.0, **kw)
        self.assertTrue(stale.cleared[BOX].all())
        stale.update(np.zeros((0, 3)), self.BAND, (1.5, 2.0, 0.5), 60.0, **self.KW)
        self.assertTrue(stale.cleared[BOX].all())
        stale.update(np.zeros((0, 3)), self.BAND, (1.5, 2.0, 0.5), 121.0, **self.KW)
        self.assertFalse(stale.cleared.any())

    def test_the_planner_plans_through_cleared_cells_and_keeps_the_saved_map(
        self,
    ) -> None:
        planner = _box_room()
        # A wall across the room at x = 3.15 with the box as its only gap
        # (0.30 m each side of the box): the box blocks every way.
        planner.source.data[:37, 63] = OCCUPIED
        planner.source.data[43:, 63] = OCCUPIED
        planner = Planner(planner.source)
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))
        occupied = planner.occupied.copy()
        mask = np.zeros(planner.shape, bool)
        mask[BOX] = True
        mask[30:50, 63] = True
        planner.set_cleared(mask)
        path = planner.plan((1.0, 2.0), (5.0, 2.0))
        self.assertGreater(len(path), 1)
        # Only planning changes: the saved map's cells and walls stay.
        np.testing.assert_array_equal(planner.occupied, occupied)
        r, c = planner.cell(3.15, 2.0)
        self.assertEqual(planner.map_distance[r, c], 0.0)
        # Live and remembered obstacles still block there.
        planner.set_obstacles(np.array([[3.15, 2.0]]))
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))
        planner.set_obstacles(None)
        layer = np.zeros(planner.layer_shape, bool)
        layer[20, 31] = True
        planner.set_layer(layer)
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))
        planner.set_layer(None)
        planner.set_cleared(None)
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))

    def test_a_robot_within_a_cell_of_something_can_leave(self) -> None:
        planner = Planner(_wall_grid([(1.6, 2.4)]))
        # 2.5 cm from the wall's cell: the start's own cell has no room,
        # but the robot is there.
        here = (2.97, 3.0)
        self.assertLess(planner.clearance_at(*here), planner.res)
        path = planner.plan(here, (1.0, 3.0))
        self.assertEqual(path[-1], (1.0, 3.0))
        self.assertTrue(planner.plan(here, (2.8, 3.2)))
        with self.assertRaises(NoPath):
            planner.plan(here, (2.97, 0.5))


def _pocket(gap: float) -> OccupancyGrid:
    """A 6 x 4 m room with a ring of furniture around (3.0, 2.0): 1.2 m
    across, open on the west side ``gap`` wide, centred on y = 2.0."""
    data = np.full((80, 120), FREE, np.uint8)
    data[28:52, [48, 71]] = OCCUPIED
    data[[28, 51], 48:72] = OCCUPIED
    lo = int(round((2.0 - gap / 2) / 0.05))
    hi = int(round((2.0 + gap / 2) / 0.05))
    data[lo:hi, 48] = FREE
    return OccupancyGrid(data, 0.05, 0.0, 0.0)


class PocketPlannerTest(unittest.TestCase):
    """A robot parked in a pocket of mapped furniture leaves the way it came."""

    HERE = (3.0, 2.0)
    OUT = (1.0, 2.0)

    def test_leaves_a_pocket_it_fits_out_of_lined_up(self) -> None:
        # 0.60 m: the base (0.53 m) fits lined up, with less than the usual
        # 5 cm each side, so a robot driving by never goes in.
        planner = Planner(_pocket(0.60))
        r, c = planner.cell(2.425, 2.0)
        self.assertLess(planner.wall_distance[r, c], planner.config.tight_radius)
        path = planner.plan(self.HERE, self.OUT)
        self.assertEqual(path[-1], self.OUT)
        # It lines up for the way out.
        self.assertTrue(planner.tight_spans(path))
        # A short move inside the pocket, toward the opening.
        self.assertTrue(planner.plan(self.HERE, (2.7, 2.0)))
        # From farther than escape_reach the same opening stays shut.
        with self.assertRaises(NoPath):
            planner.plan((0.6, 2.0), self.HERE)
        # Without the escape it was trapped.
        with self.assertRaises(NoPath):
            Planner(_pocket(0.60), PlannerConfig(escape_reach=0.0)).plan(
                self.HERE, self.OUT
            )

    def test_an_opening_narrower_than_the_base_still_keeps_it_in(self) -> None:
        planner = Planner(_pocket(0.50))
        with self.assertRaises(NoPath):
            planner.plan(self.HERE, self.OUT)
        b = planner.blocker(self.HERE, self.OUT)
        self.assertEqual(b.kind, nav_planner.MAPPED)
        # The thing in the way is the furniture beside the opening.
        self.assertAlmostEqual(b.point[0], 2.425, delta=0.03)
        self.assertGreater(abs(b.point[1] - 2.0), 0.2)

    def test_live_and_remembered_obstacles_still_block_the_way_out(self) -> None:
        planner = Planner(_pocket(0.60))
        planner.set_obstacles(np.array([[2.0, 2.0]]))
        with self.assertRaises(NoPath):
            planner.plan(self.HERE, self.OUT)
        b = planner.blocker(self.HERE, self.OUT)
        self.assertEqual(b.kind, nav_planner.LIVE)
        self.assertAlmostEqual(b.point[0], 2.0, delta=0.05)
        planner.set_obstacles(None)
        layer = np.zeros(planner.layer_shape, bool)
        layer[20, 20] = True  # (2.0..2.1, 2.0..2.1)
        planner.set_layer(layer)
        with self.assertRaises(NoPath):
            planner.plan(self.HERE, self.OUT)
        b = planner.blocker(self.HERE, self.OUT)
        self.assertEqual(b.kind, nav_planner.REMEMBERED)
        planner.set_layer(None)
        self.assertIsNone(planner.blocker(self.HERE, self.OUT))

    def test_names_unknown_floor_in_the_way(self) -> None:
        grid = _wall_grid([(1.0, 3.0)])
        grid.data[:, 70:74] = UNKNOWN
        planner = Planner(grid)
        with self.assertRaises(NoPath):
            planner.plan((1.0, 2.0), (5.0, 2.0))
        b = planner.blocker((1.0, 2.0), (5.0, 2.0))
        self.assertEqual(b.kind, nav_planner.UNKNOWN)
        self.assertAlmostEqual(b.point[0], 3.5, delta=0.1)


def _stale_box_map() -> Map:
    """The office map with a box in the doorway the world no longer has."""
    m = truth_map()
    data = m.grid.data.copy()
    grid = OccupancyGrid(data, m.grid.resolution, m.grid.origin_x, m.grid.origin_y)
    r0, c0 = grid.to_cell(np.array([4.8]), np.array([3.2]))
    r1, c1 = grid.to_cell(np.array([5.2]), np.array([3.8]))
    data[int(r0[0]) : int(r1[0]) + 1, int(c0[0]) : int(c1[0]) + 1] = OCCUPIED
    xx, yy, zz = np.meshgrid(
        np.arange(4.8, 5.21, 0.1), np.arange(3.2, 3.81, 0.1), np.arange(0.1, 0.95, 0.1)
    )
    box = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], 1).astype(np.float32)
    return Map(
        "", np.concatenate([m.cloud, box]), grid, m.trajectory, m.config, m.created
    )


class StaleMapSessionTest(_TempHome):
    """A box the map has in the doorway that is gone: the session plans
    through once the lidar sees through it."""

    GOAL = Pose2D(7.0, 3.5, 0.0)

    def test_plans_through_a_mapped_box_that_is_gone(self) -> None:
        session, _ = _truth_session(nav_map=_stale_box_map())
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=15000, seed=41)
        base = SimBase(START)
        before = session.preview(self.GOAL, start=START)
        self.assertFalse(before.ok)
        # No scan yet: it can only name what the saved map has in the way.
        self.assertIn("No clear path to the goal. The saved map has", before.message)
        t = 0.0
        for _ in range(30):
            session.follow(_truth_fix(lidar, base.pose, t), now=t)
            t += 0.1
        after = session.preview(self.GOAL)
        self.assertTrue(after.ok, after.message)
        # Straight through the doorway: the inner wall has no other way.
        self.assertLess(path_length(after.path), 6.0)
        # The saved map keeps the box: only planning goes through it.
        r, c = session.planner.cell(5.0, 3.5)
        self.assertTrue(session.planner.occupied[r, c])
        self.assertFalse(session.spot_is_clear(5.0, 3.5))
        session.goto([self.GOAL])
        final = _truth_run(session, base, lidar, 400)
        self.assertEqual(final.state, ARRIVED, final.message)

    def test_a_box_still_there_keeps_blocking(self) -> None:
        session, _ = _truth_session(nav_map=_stale_box_map())
        world = office_world()
        world.add_box(5.0, 3.5, 0.4, 0.6, 0.9)
        lidar = SimLidar(world, MOUNT, points_per_frame=15000, seed=42)
        t = 0.0
        for _ in range(30):
            session.follow(_truth_fix(lidar, START, t), now=t)
            t += 0.1
        self.assertFalse(session.preview(self.GOAL).ok)

    def test_off_it_keeps_the_saved_map(self) -> None:
        session, _ = _truth_session(
            NavConfig(clear_stale=False), nav_map=_stale_box_map()
        )
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=15000, seed=43)
        t = 0.0
        for _ in range(30):
            session.follow(_truth_fix(lidar, START, t), now=t)
            t += 0.1
        self.assertFalse(session.preview(self.GOAL).ok)


class LookAroundTest(_TempHome):
    """The robot's own body hides the doorway behind it from the lidar. The
    map has a box in that doorway that is gone. Turning in place shows it."""

    HERE = Pose2D(4.15, 3.5, math.pi)  # facing away from the doorway
    GOAL = Pose2D(7.0, 3.5, 0.0)
    BLIND = (math.pi, math.radians(80.0))  # behind the base

    def _go(self, world, config: NavConfig | None = None, steps: int = 500):  # noqa: ANN001, ANN202
        session, _ = _truth_session(config, nav_map=_stale_box_map())
        lidar = SimLidar(
            world, MOUNT, points_per_frame=15000, seed=44, blind=self.BLIND
        )
        base = SimBase(self.HERE)
        t = 0.0
        for _ in range(10):
            session.follow(_truth_fix(lidar, base.pose, t), now=t)
            t += 0.1
        # The box stays: the lidar never sees through it from here.
        self.assertFalse(session.preview(self.GOAL).ok)
        session.goto([self.GOAL])
        messages = []

        def watch(k: int, s: NavSession) -> None:
            messages.append(s.status().message)

        final = _truth_run(session, base, lidar, steps, on_step=watch)
        return session, final, messages

    def test_turns_to_look_and_drives_through_the_doorway(self) -> None:
        session, final, messages = self._go(office_world())
        self.assertEqual(final.state, ARRIVED, final.message)
        looks = [m for m in messages if "Turning in place to look all around" in m]
        self.assertTrue(looks)
        self.assertTrue(looks[0].startswith("No way to the goal found yet."))
        # The saved map keeps the box: only planning went through it.
        r, c = session.planner.cell(5.0, 3.5)
        self.assertTrue(session.planner.occupied[r, c])

    def test_without_looking_it_says_what_blocks_the_way(self) -> None:
        _, final, messages = self._go(
            office_world(),
            NavConfig(look_around=False, approach=False, no_path_grace=0.0),
            steps=5,
        )
        self.assertEqual(final.state, "failed")
        # The box in the doorway, which the lidar can't see from here.
        self.assertRegex(
            final.message,
            r"The saved map has something at \((4\.8|4\.9|5\.0|5\.1|5\.2), "
            r"3\.[2-8]\) that the lidar doesn't see now\.",
        )
        self.assertFalse(any("Turning in place" in m for m in messages))

    def test_a_box_still_there_keeps_blocking_after_the_look(self) -> None:
        world = office_world()
        world.add_box(5.0, 3.5, 0.4, 0.6, 0.9)
        session, final, messages = self._go(world)
        self.assertEqual(final.state, "failed")
        self.assertIn("Can't reach the goal", final.message)
        # It looked once, then gave up: the box is real.
        starts = [m for m in messages if "Turning in place to look" in m]
        self.assertTrue(starts)
        self.assertTrue(session._looked)
        # Now it sees the box, so it doesn't call it gone.
        self.assertNotIn("doesn't see now", final.message)
        # It looked from where it stood and from closer, on its own side.
        pose = session.fix.pose2d
        self.assertLess(math.hypot(pose.x - self.HERE.x, pose.y - self.HERE.y), 1.2)
        self.assertLess(pose.x, 5.0 - session.config.safety.half_length)

    def test_doesnt_turn_where_the_corners_would_hit_something(self) -> None:
        # 0.3 m from the inner wall, facing along it: the corners reach it.
        session, _ = _truth_session(nav_map=_stale_box_map())
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=8000, seed=45)
        here = Pose2D(4.7, 2.0, math.pi / 2)
        fix = _truth_fix(lidar, here, 0.0)
        session.follow(fix, now=0.0)
        level = session._last_level
        points = fix.odometry.points.astype(np.float64)
        self.assertFalse(session._can_look(here, points, level))
        open_floor = Pose2D(2.5, 3.5, 0.0)
        fix = _truth_fix(lidar, open_floor, 0.1)
        session.follow(fix, now=0.1)
        points = fix.odometry.points.astype(np.float64)
        self.assertTrue(session._can_look(open_floor, points, session._last_level))


class BlockedLookAroundTest(_TempHome):
    """Stopped by something on the way, it turns to look once before it
    gives up."""

    def test_looks_once_then_gives_up_on_a_way_that_stays_blocked(self) -> None:
        world = office_world()
        # Nobody mapped it: a cart across the doorway.
        world.add_box(5.0, 3.5, 0.5, 1.4, 1.0)
        session, _ = _truth_session(NavConfig(give_up_after=8.0))
        lidar = SimLidar(world, MOUNT, points_per_frame=8000, seed=46)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.goto([Pose2D(7.0, 3.5, 0.0)])
        messages = []
        final = _truth_run(
            session,
            base,
            lidar,
            700,
            on_step=lambda k, s: messages.append(s.status().message),
        )
        self.assertEqual(final.state, "failed")
        looks = [m for m in messages if "Turning in place to look all around" in m]
        closer = [m for m in messages if "Going closer to look" in m]
        # It looks around, or drives closer to look (where it may have no
        # room to turn), before it gives up.
        self.assertTrue(looks or closer)
        self.assertTrue(
            closer
            or any(m.startswith("Still blocked.") for m in looks)
            or any(m.startswith("No way to the goal found yet.") for m in looks)
        )
        # The look happened once: one run of look messages.
        runs = sum(
            1
            for a, b in zip([""] + messages, messages, strict=False)
            if "Turning in place" in b and "Turning in place" not in a
        )
        self.assertLessEqual(runs, 1)
        self.assertEqual(footprint_hits(world, base.pose, SafetyConfig()), 0)


class ApproachBlockerTest(_TempHome):
    """No way to the goal, and the robot can't see why from where it is.

    The saved map has a box in the doorway that is gone, and a crate nobody
    mapped stands between the robot and the doorway, hiding it from the
    lidar. As on the Thor (the aisle to the printers, Dec 17), the robot
    must drive closer to look rather than give up or wait where it is.
    """

    GOAL = Pose2D(7.0, 3.5, 0.0)

    def _world(self):  # noqa: ANN202
        world = office_world()
        # Tall enough that the lidar, 0.9 m up, can't see over it.
        world.add_box(3.0, 3.5, 0.4, 1.2, 2.0)
        return world

    def test_drives_closer_to_look_then_through_the_doorway(self) -> None:
        world = self._world()
        session, _ = _truth_session(nav_map=_stale_box_map())
        lidar = SimLidar(world, MOUNT, points_per_frame=15000, seed=47)
        base = SimBase(START)
        session.goto([self.GOAL])
        messages: list[str] = []
        hits: list[int] = []

        def watch(k: int, s: NavSession) -> None:
            messages.append(s.status().message)
            hits.append(footprint_hits(world, base.pose, s.config.safety))

        final = _truth_run(session, base, lidar, 900, on_step=watch)
        self.assertEqual(final.state, ARRIVED, final.message)
        self.assertTrue(
            any("Going closer to look at what blocks it" in m for m in messages)
        )
        self.assertEqual(max(hits), 0)
        # The saved map keeps the box: only planning went through it.
        r, c = session.planner.cell(5.0, 3.5)
        self.assertTrue(session.planner.occupied[r, c])

    def test_a_box_still_there_fails_once_it_has_looked_from_closer(self) -> None:
        world = self._world()
        world.add_box(5.0, 3.5, 0.4, 0.6, 0.9)
        session, _ = _truth_session(nav_map=_stale_box_map())
        lidar = SimLidar(world, MOUNT, points_per_frame=15000, seed=48)
        base = SimBase(START)
        session.goto([self.GOAL])
        messages: list[str] = []
        final = _truth_run(
            session,
            base,
            lidar,
            900,
            on_step=lambda k, s: messages.append(s.status().message),
        )
        self.assertEqual(final.state, "failed")
        self.assertTrue(any("Going closer to look" in m for m in messages))
        # It went to look once, not back and forth.
        runs = sum(
            1
            for a, b in zip([""] + messages, messages, strict=False)
            if "Going closer to look" in b and "Going closer to look" not in a
        )
        self.assertEqual(runs, 1)
        # It looked from near the doorway, not from where it started.
        pose = session.fix.pose2d
        self.assertGreater(pose.x, 3.5)
        self.assertIn("Can't reach the goal", final.message)


class RealAisleTest(unittest.TestCase):
    """The Thor's aisle to the printers on Dec 17 (``nav_almond_aisle.npz``):
    the saved map then, the boxes it remembered and the way the operator
    drove by hand. Every way through was blocked on the map or by
    remembered boxes, though the operator drove through."""

    def _planner(self, layer: bool = True) -> tuple[Planner, dict]:
        data = np.load(Path(__file__).parent / "fixtures" / "nav_almond_aisle.npz")
        grid = OccupancyGrid(
            data["grid"],
            float(data["resolution"]),
            float(data["origin"][0]),
            float(data["origin"][1]),
        )
        # The robot remembered 10 cm cells then.
        planner = Planner(grid, PlannerConfig(layer_resolution=0.1))
        if layer:
            obs = data["obstacles"].astype(np.float64)
            mask = np.zeros(planner.layer_shape, bool)
            r = np.floor((obs[:, 1] - planner.origin[1]) / planner.layer_res).astype(
                int
            )
            c = np.floor((obs[:, 0] - planner.origin[0]) / planner.layer_res).astype(
                int
            )
            mask[r, c] = True
            planner.set_layer(mask)
        return planner, dict(data)

    def test_the_box_aisle_the_operator_drove_keeps_the_margins(self) -> None:
        planner, data = self._planner()
        trail = data["trail"].astype(np.float64)
        aisle = trail[20:64]  # x -1.5 to -6.0 along the boxes
        r, c = planner.cell(aisle[:, 0], aisle[:, 1])
        # The operator's way past the boxes: legal for the planner.
        self.assertTrue(planner.traversable[r, c].all())
        self.assertGreaterEqual(
            planner.wall_distance[r, c].min(), planner.config.tight_radius
        )
        self.assertGreaterEqual(
            planner.layer_distance[r, c].min(), planner.config.layer_tight_radius
        )

    def test_with_no_way_it_drives_through_the_aisle_to_look(self) -> None:
        planner, data = self._planner()
        trail = data["trail"].astype(np.float64)
        start = tuple(trail[20])
        goal = tuple(data["goal"][:2])
        with self.assertRaises(NoPath):
            planner.plan(start, goal)
        found = planner.approach(start, goal)
        self.assertIsNotNone(found)
        path, why = found
        # Through the box aisle (boxes to x -5.5) to the last spot with room
        # to turn before the junction where the ways north start (x -6.1).
        self.assertLess(path[-1][0], -5.8)
        self.assertGreater(path_length(path), 4.0)
        self.assertTrue(why)
        # Without the remembered boxes there is a way.
        free, _ = self._planner(layer=False)
        self.assertTrue(free.plan(start, goal))


class RealCartGapTest(unittest.TestCase):
    """The Thor between a cart and boxes on Dec 17 (``nav_almond_cart.npz``):
    the map then, the obstacles it remembered, where it stopped and the
    lidar points around it. The live gap is 0.76 m for a 0.53 m wide base;
    it gave up on the remembered cell at (-6.5, 7.8)."""

    def _planner(self, radius: float | None = None) -> tuple[Planner, dict]:
        data = dict(np.load(Path(__file__).parent / "fixtures" / "nav_almond_cart.npz"))
        grid = OccupancyGrid(
            data["grid"],
            float(data["resolution"]),
            float(data["origin"][0]),
            float(data["origin"][1]),
        )
        # The robot remembered 10 cm cells then.
        cfg = PlannerConfig(layer_resolution=0.1)
        if radius is not None:
            cfg = PlannerConfig(layer_resolution=0.1, layer_tight_radius=radius)
        planner = Planner(grid, cfg)
        cells = data["remembered"].astype(np.float64)
        mask = np.zeros(planner.layer_shape, bool)
        r = np.floor((cells[:, 1] - planner.origin[1]) / planner.layer_res).astype(int)
        c = np.floor((cells[:, 0] - planner.origin[0]) / planner.layer_res).astype(int)
        mask[r, c] = True
        planner.set_layer(mask)
        return planner, data

    def test_the_old_room_round_remembered_obstacles_blocked_it(self) -> None:
        planner, data = self._planner(radius=0.38)
        with self.assertRaises(NoPath):
            planner.plan(tuple(data["start"][:2]), tuple(data["goal"][:2]))

    def test_plans_between_the_cart_and_the_boxes(self) -> None:
        planner, data = self._planner()
        path = planner.plan(tuple(data["start"][:2]), tuple(data["goal"][:2]))
        self.assertLess(path_length(path), 6.0)
        # Along the path the base's sides keep clear of what the lidar saw.
        live = data["live"].astype(np.float64)
        live = live[(live[:, 2] > 0.05) & (live[:, 2] < 1.9), :2]
        pts = np.asarray(path)
        samples = np.concatenate(
            [np.linspace(a, b, 20) for a, b in zip(pts[:-1], pts[1:], strict=True)]
        )
        near = np.min(
            np.hypot(*(samples[:, None, :] - live[None, :, :]).transpose(2, 0, 1)),
            axis=1,
        )
        safety = SafetyConfig()
        self.assertGreater(near.min(), safety.half_width + 0.04)


class NarrowPassageTest(_TempHome):
    """Crawling through a passage a few centimetres wider than the base."""

    def test_the_side_margin_shrinks_with_speed_but_not_ahead(self) -> None:
        monitor = ObstacleMonitor(SafetyConfig())
        cfg = monitor.config
        # A post 10 cm beside the base's flank (the cart's gap left 12 cm).
        beside = np.array([[0.0, cfg.half_width + 0.10, 0.5]] * 20)
        self.assertFalse(monitor.check(beside, 0.08, 0.0).stop)
        self.assertTrue(monitor.check(beside, 0.3, 0.0).stop)
        # The same distance ahead of the motion still stops it.
        ahead = np.array([[cfg.half_length + 0.10, 0.0, 0.5]] * 20)
        self.assertTrue(monitor.check(ahead, 0.08, 0.0).stop)

    def test_remembered_obstacles_leave_a_gap_the_base_fits(self) -> None:
        data = np.full((80, 80), FREE, np.uint8)
        grid = OccupancyGrid(data, 0.05, 0.0, 0.0)
        planner = Planner(grid, PlannerConfig(layer_resolution=0.1))
        mask = np.zeros(planner.layer_shape, bool)
        # Two rows of remembered cells 0.70 m apart (edge to edge) across
        # the way: the base (0.53 m) fits with 8.5 cm a side.
        # A wall of them across x 1.8-2.2 with a gap from y 1.7 to 2.4.
        mask[:17, 18:22] = True
        mask[24:, 18:22] = True
        planner.set_layer(mask)
        path = planner.plan((0.5, 2.0), (3.5, 2.0))
        self.assertTrue(path)
        old = Planner(
            grid, PlannerConfig(layer_resolution=0.1, layer_tight_radius=0.38)
        )
        old.set_layer(mask)
        with self.assertRaises(NoPath):
            old.plan((0.5, 2.0), (3.5, 2.0))

    def test_slows_to_a_crawl_where_it_is_tight(self) -> None:
        session, _ = _truth_session()
        session._nearest = session.config.safety.remembered_margin
        tight = session._clearance_limit(Pose2D(2.5, 3.5, 0.0))
        self.assertAlmostEqual(tight, session.config.crawl_speed, places=3)
        session._nearest = math.inf
        self.assertAlmostEqual(
            session._clearance_limit(Pose2D(2.5, 3.5, 0.0)),
            session.config.drive.max_speed,
            places=3,
        )

    def test_a_brief_no_way_doesnt_end_the_drive(self) -> None:
        session, _ = _truth_session(NavConfig(look_around=False, approach=False))
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000, seed=50)
        session.goto([Pose2D(7.0, 3.5, 0.0)])
        session.follow(_truth_fix(lidar, START, 0.0), now=0.0)
        # Something blocks every way for a moment.
        session.planner.set_obstacles(
            np.array([[5.0, y] for y in np.arange(2.7, 4.3, 0.05)])
        )
        session._follower = None
        session.follow(_truth_fix(lidar, START, 0.1), now=0.1)
        self.assertNotEqual(session.status().state, "failed")
        self.assertIn("Checking again", session.status().message)
        session.planner.set_obstacles(None)
        session.follow(_truth_fix(lidar, START, 0.5), now=0.5)
        self.assertNotEqual(session.status().state, "failed")
        self.assertIsNotNone(session._follower)


class StuckTimeTest(_TempHome):
    """A stop zone that flickers clear while the base creeps doesn't restart
    the time it has been stuck."""

    def test_gives_up_on_time_however_often_the_stop_flickers(self) -> None:
        session, _ = _truth_session(
            NavConfig(give_up_after=5.0, look_around=False, remember_obstacles=False)
        )
        world = office_world()
        world.add_box(5.0, 3.5, 0.5, 1.4, 1.0)  # a cart across the doorway
        lidar = SimLidar(world, MOUNT, points_per_frame=8000, seed=49)
        # Stopped 0.15 m short of the cart; held there (no headway).
        here = Pose2D(4.35, 3.5, 0.0)
        session.goto([Pose2D(7.0, 3.5, 0.0)])
        t = 0.0
        states: list[str] = []
        for k in range(200):
            fix = _truth_fix(lidar, here, t)
            if k % 3 == 2:
                # Every third scan shows nothing near, as a noisy point at the
                # edge of the stop zone would.
                pts = fix.odometry.points
                fix.odometry.points = pts[np.hypot(pts[:, 0], pts[:, 1]) > 3.0]
            session.follow(fix, now=t)
            states.append(session.status().state)
            t += 0.1
            if session.status().state == "failed":
                break
        self.assertIn(BLOCKED, states)
        self.assertEqual(session.status().state, "failed")
        self.assertLess(t, 7.0)
        self.assertIn("Gave up on", session.status().message)


class _FindLocalizer:
    """The live map's localizer for NavSession.find: records what it is
    asked. With ``instant``, each search it is asked for ends at once."""

    def __init__(self, instant: bool = False) -> None:
        self.poses: list[Pose2D] = []
        self.looks = 0
        self.gathers: list[float | None] = []
        self.confirms: list[bool] = []
        self.searches = 1
        self.asked = 0
        self.finished = 0
        self.searching = False
        self.instant = instant

    def look(self, guess: Pose2D | None = None, *, told: bool = False) -> None:
        self.looks += 1

    def gather(self, spread: float | None, *, confirm: bool = False) -> None:
        self.gathers.append(spread)
        self.confirms.append(confirm)

    def search_now(self) -> None:
        self.asked += 1
        if self.instant:
            self.finished += 1

    def set_pose(self, pose: Pose2D) -> None:
        self.poses.append(pose)


class FindRobotTest(_TempHome):
    """Finding a lost robot on the map: search, turn in place, search."""

    def _session(self, config: NavConfig | None = None, instant: bool = False):  # noqa: ANN202
        loc = _FindLocalizer(instant)
        session = NavSession(truth_map(), MOUNT, localizer=loc, config=config)
        return session, loc

    def _lost(self, lidar: SimLidar, pose: Pose2D, t: float, match: float) -> Fix:
        fix = _truth_fix(lidar, pose, t, state=LOST)
        fix.match_ratio = match
        return fix

    def _run(self, session, base, lidar, seconds, found_at=None):  # noqa: ANN001, ANN202
        t, yaws, messages = 0.0, [base.pose.yaw], []
        while t < seconds:
            if found_at is not None and t >= found_at:
                fix = _truth_fix(lidar, base.pose, t)
            else:
                fix = self._lost(lidar, base.pose, t, 0.54)
            session.follow(fix, now=t)
            messages.append(session.status().message)
            base.set_command(*session._cmd)
            for _ in range(4):
                base.step(0.025)
            yaws.append(base.pose.yaw)
            t += 0.1
        turned = float(
            np.sum(np.abs(np.remainder(np.diff(yaws) + math.pi, 2 * math.pi) - math.pi))
        )
        return messages, turned

    def test_turns_once_all_around_then_is_found(self) -> None:
        session, loc = self._session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=51)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.find()
        self.assertTrue(session.finding)
        messages, turned = self._run(session, base, lidar, 30.0)
        # It searched again at once, then turned a full circle and no more,
        # keeping a scan every few degrees, then searched with them.
        self.assertEqual(loc.looks, 1)
        self.assertGreaterEqual(turned, 2 * math.pi - 0.2)
        self.assertLess(turned, 2 * math.pi + 0.6)
        self.assertEqual(loc.gathers, [math.radians(9.0)])
        self.assertEqual(loc.asked, 1)
        self.assertIn("Turning in place to look all around for the robot.", messages)
        self.assertTrue(session.finding)
        self.assertEqual(session._cmd, (0.0, 0.0, 0.0))
        # A match at the usual bar: found.
        session.follow(_truth_fix(lidar, base.pose, 30.0), now=30.0)
        self.assertFalse(session.finding)
        self.assertIsNone(loc.gathers[-1])
        self.assertEqual(session.drive_command(30.0), None)

    def test_says_how_close_it_came_when_it_isnt_found(self) -> None:
        # Without moves, it gives up after the search that follows the turn.
        session, _ = self._session(
            NavConfig(explore=ExploreConfig(moves=0)), instant=True
        )
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=52)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.find()
        messages, _ = self._run(session, base, lidar, 30.0)
        self.assertFalse(session.finding)
        self.assertTrue(
            messages[-1].startswith(
                "Couldn't find the robot on the map: the best match is 54%, and "
                "it needs 80%."
            ),
            messages[-1],
        )
        self.assertIsNone(session.drive_command(60.0))

    def test_doesnt_turn_with_something_beside_it_and_stops_when_cancelled(
        self,
    ) -> None:
        world = office_world()
        world.add_box(2.5, 3.95, 0.4, 0.2, 1.0)  # 0.35 m from the centre
        session, loc = self._session(NavConfig(explore=ExploreConfig(moves=0)))
        lidar = SimLidar(world, MOUNT, points_per_frame=3000, seed=53)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.find()
        _, turned = self._run(session, base, lidar, 10.0)
        self.assertLess(turned, 0.05)
        # It searched what it sees from here, without turning.
        self.assertEqual(loc.asked, 1)
        self.assertTrue(session.finding)
        session.cancel("Stopped: you took over the controls.")
        self.assertFalse(session.finding)
        self.assertIsNone(loc.gathers[-1])

    def test_says_how_close_the_search_came_while_it_looks(self) -> None:
        session, _ = self._session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=55)
        fix = _truth_fix(lidar, Pose2D(2.5, 3.5, 0.0), 0.0, state="initializing")
        fix.match_ratio = 0.57
        session.follow(fix, now=0.0)
        self.assertEqual(
            session.status().message,
            "Still looking for the robot on the map: the best match is 57%, and "
            "it needs 80%. Turn the robot so the lidar sees walls the map has, "
            "or press Find robot.",
        )

    def test_nothing_to_find_on_the_map(self) -> None:
        session, loc = self._session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=54)
        session.follow(_truth_fix(lidar, Pose2D(2.5, 3.5, 0.0), 0.0), now=0.0)
        session.find()
        self.assertFalse(session.finding)
        self.assertEqual(loc.looks, 0)


def clearance(world, pose: Pose2D, safety: SafetyConfig) -> float:  # noqa: ANN001
    """The least distance (m) from the base's footprint at ``pose`` to the
    world's walls and boxes, sampled 1 cm apart (0 inside it)."""
    pts = []
    for w in world.walls:
        n = max(2, int(math.hypot(w.x2 - w.x1, w.y2 - w.y1) / 0.01) + 1)
        t = np.linspace(0.0, 1.0, n)
        pts.append(np.stack([w.x1 + t * (w.x2 - w.x1), w.y1 + t * (w.y2 - w.y1)], 1))
    xy = np.concatenate(pts) - (pose.x, pose.y)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    bx = np.abs(c * xy[:, 0] + s * xy[:, 1]) - safety.half_length
    by = np.abs(-s * xy[:, 0] + c * xy[:, 1]) - safety.half_width
    return float(np.hypot(np.maximum(bx, 0.0), np.maximum(by, 0.0)).min())


ALCOVE_START = Pose2D(0.9, 3.5, 0.0)


def alcove_world(clutter: bool = True):  # noqa: ANN201
    """The office with a 1.6 m wide, 2.8 m deep alcove in its west wall.
    With ``clutter``, shelves the map doesn't have line both sides of it."""
    w = office_world()
    w.walls.append(Wall(0, 2.7, 2.8, 2.7, 3.0))
    w.walls.append(Wall(0, 4.3, 2.8, 4.3, 3.0))
    if clutter:
        w.add_box(0.95, 2.8, 1.3, 0.2, 1.8)
        w.add_box(0.95, 4.2, 1.3, 0.2, 1.8)
    return w


_ALCOVE: Map | None = None


def alcove_map() -> Map:
    """A map of the alcove office without its shelves, from the true poses
    (world frame = map frame), built once for the module."""
    global _ALCOVE
    if _ALCOVE is None:
        from almond_axol.nav.mapping import MapConfig

        route = [Pose2D(0.7 + i * 0.04, 3.5, 0.0) for i in range(60)]
        route += [Pose2D(3.1 - i * 0.04, 3.5, math.pi) for i in range(60)]
        route += [Pose2D(0.7 + i * 0.04, 3.5, 0.0) for i in range(60)]
        route += office_route(step=0.08)
        lidar = SimLidar(alcove_world(False), MOUNT, points_per_frame=4000, seed=3)
        builder = MapBuilder(MapConfig(loop_closure=False))
        for k, p in enumerate(route):
            builder.add(p.matrix(), _base_scan(lidar, p, k * 0.1))
        _ALCOVE = builder.build("")
    return _ALCOVE


def _find_run(
    session: NavSession, base: SimBase, lidar: SimLidar, seconds: float, on_step=None
):  # noqa: ANN001, ANN202
    """Run :meth:`NavSession.find` on scans until it ends: the messages,
    and every pose the base went through."""
    t, messages, poses = 0.0, [], [base.pose]
    session.find()
    while t < seconds and session.finding:
        session.step(lidar.scan(base.pose, t), now=t)
        messages.append(session.status().message)
        if on_step is not None:
            on_step(t, session)
        base.set_command(*session._cmd)
        for _ in range(4):
            base.step(0.025)
        poses.append(base.pose)
        t += 0.1
    return messages, poses


class FindByMovingTest(_TempHome):
    """A lost robot that a search and a turn don't find moves a little."""

    BLIND = (math.pi, math.radians(60.0))  # the robot's body hides its back

    def _session(self, config: NavConfig | None = None) -> NavSession:
        config = config or NavConfig()
        # Searches run in step, so the run doesn't depend on the machine.
        config.localizer = LocalizerConfig(background=False)
        return NavSession(alcove_map(), MOUNT, config=config)

    def test_moves_out_of_a_poor_view_and_finds_itself(self) -> None:
        # Deep in the alcove it sees little but the shelves the map doesn't
        # have, so no search reaches the bar there.
        world = alcove_world()
        session = self._session()
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=7, blind=self.BLIND)
        base = SimBase(ALCOVE_START)
        messages, poses = _find_run(session, base, lidar, 150.0)
        fix = session.fix
        self.assertTrue(fix is not None and fix.localized, messages[-1])
        est = fix.pose2d
        self.assertLess(math.hypot(est.x - base.pose.x, est.y - base.pose.y), 0.05)
        self.assertLess(abs(wrap_angle(est.yaw - base.pose.yaw)), math.radians(2))
        self.assertTrue(
            any(m.startswith("Still looking: moved 1 time,") for m in messages)
        )
        # The match was checked from another spot before it counted.
        self.assertTrue(any(m.startswith("Found a likely match") for m in messages))
        # Short moves, near where it started, never closer to anything than
        # the obstacle monitor's stop zone allows.
        reach = max(
            math.hypot(p.x - ALCOVE_START.x, p.y - ALCOVE_START.y) for p in poses
        )
        self.assertLess(reach, 1.6)
        self.assertGreater(reach, 0.3)
        safety = SafetyConfig()
        least = min(clearance(world, p, safety) for p in poses[::5])
        self.assertGreater(least, 0.15)

    def test_stops_for_something_that_steps_into_its_way(self) -> None:
        world = alcove_world()
        session = self._session()
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=8, blind=self.BLIND)
        base = SimBase(ALCOVE_START)
        put: list[Pose2D] = []
        began: list[Pose2D] = []

        def step_in(t: float, s: NavSession) -> None:
            f = s._find
            if put or f is None or f.phase != "move" or f.move is None:
                return
            began.append(base.pose)
            if math.hypot(base.pose.x - began[0].x, base.pose.y - began[0].y) < 0.2:
                return
            # Halfway through the move, someone steps in 0.6 m ahead of it.
            h = f.move.heading
            x, y = base.pose.x + 0.9 * math.cos(h), base.pose.y + 0.9 * math.sin(h)
            world.add_box(x, y, 0.3, 0.6, 1.7)
            put.append(base.pose)

        messages, poses = _find_run(session, base, lidar, 150.0, on_step=step_in)
        self.assertTrue(put)
        self.assertFalse(session.finding)
        # It stopped short of them, and nothing came closer than the stop zone.
        least = min(clearance(world, p, SafetyConfig()) for p in poses)
        self.assertGreater(least, 0.15)
        # The person blocks the only way out: it says so.
        self.assertIn("There's no clear floor to move to.", messages[-1])

    def test_says_how_far_it_got_when_moving_doesnt_find_it(self) -> None:
        loc = _FindLocalizer(instant=True)
        session = NavSession(
            truth_map(),
            MOUNT,
            localizer=loc,
            config=NavConfig(explore=ExploreConfig(moves=3)),
        )
        world = office_world()
        lidar = SimLidar(world, MOUNT, points_per_frame=3000, seed=56)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.find()
        messages, poses = FindRobotTest()._run(session, base, lidar, 70.0)
        self.assertFalse(session.finding)
        self.assertRegex(
            messages[-1],
            r"^Couldn't find the robot on the map: moved 3 times, 1\.[2-5] m in "
            r"all, best match 54%, needs 80%\. Drive the robot to a spot with "
            r"walls in view, or press Find robot\.$",
        )
        self.assertTrue(
            any(m.startswith("Still looking: moved 2 times,") for m in messages)
        )
        # After the turn, gathering went on across the moves, and a match
        # found while moving must hold from another spot.
        self.assertEqual(loc.gathers[:2], [math.radians(9.0)] * 2)
        self.assertEqual(loc.confirms[:2], [False, True])
        self.assertEqual(loc.asked, 4)
        self.assertIsNone(loc.gathers[-1])
        self.assertIsNone(session.drive_command(150.0))

    def test_says_so_when_it_has_no_room_to_move(self) -> None:
        world = office_world()
        # Boxed in: 0.5 m from the centre on every side, room to turn only.
        for dx, dy, sx, sy in ((0.55, 0, 0.1, 1.2), (-0.55, 0, 0.1, 1.2)):
            world.add_box(2.5 + dx, 3.5 + dy, sx, sy, 1.0)
        for dy in (0.55, -0.55):
            world.add_box(2.5, 3.5 + dy, 1.2, 0.1, 1.0)
        loc = _FindLocalizer(instant=True)
        session = NavSession(truth_map(), MOUNT, localizer=loc)
        lidar = SimLidar(world, MOUNT, points_per_frame=3000, seed=57)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.find()
        messages, _ = FindRobotTest()._run(session, base, lidar, 60.0)
        self.assertFalse(session.finding)
        self.assertEqual(
            messages[-1],
            "Couldn't find the robot on the map: moved 0 times, 0.0 m in all, best "
            "match 54%, needs 80%. There's no clear floor to move to. Drive the "
            "robot to a spot with walls in view, or press Find robot.",
        )
        self.assertLess(math.hypot(base.pose.x - 2.5, base.pose.y - 3.5), 0.03)

    def test_the_controls_stop_it_at_once(self) -> None:
        loc = _FindLocalizer(instant=True)
        session = NavSession(truth_map(), MOUNT, localizer=loc)
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=58)
        base = SimBase(Pose2D(2.5, 3.5, 0.0))
        session.find()
        t = 0.0
        while t < 60.0:
            fix = _truth_fix(lidar, base.pose, t, state=LOST)
            fix.match_ratio = 0.54
            session.follow(fix, now=t)
            base.set_command(*session._cmd)
            for _ in range(4):
                base.step(0.025)
            t += 0.1
            f = session._find
            if f is not None and f.phase == "move" and any(session._cmd):
                break
        self.assertTrue(any(session._cmd), "it never moved")
        self.assertIsNotNone(session.drive_command(t))
        # What the drive session does when the operator touches a control.
        session.cancel("Stopped: you took over the controls.")
        self.assertFalse(session.finding)
        self.assertEqual(session._cmd, (0.0, 0.0, 0.0))
        self.assertIsNone(session.drive_command(t))
        self.assertIsNone(loc.gathers[-1])
        self.assertEqual(
            session.status().message, "Stopped: you took over the controls."
        )


class ChooseMoveTest(unittest.TestCase):
    """Picking a move from what the lidar showed lately."""

    def _view(self, world, pose: Pose2D) -> LocalView:  # noqa: ANN001
        lidar = SimLidar(world, MOUNT, points_per_frame=8000, seed=60)
        view = LocalView()
        for k in range(36):
            p = Pose2D(pose.x, pose.y, pose.yaw + k * math.radians(10.0))
            pts = _base_scan(lidar, p, k * 0.1).astype(np.float64)
            view.add(p.matrix(), pts, 0)
        return view

    def test_prefers_the_open_way_and_keeps_clear(self) -> None:
        world = office_world()
        # A cart 0.8 m east: the way to the doorway is blocked.
        world.add_box(3.3, 3.5, 0.3, 1.2, 1.0)
        here = Pose2D(2.5, 3.5, 0.0)
        view = self._view(world, here)
        move = choose_move(
            view,
            here,
            start=(here.x, here.y),
            visited=[(here.x, here.y)],
            can_turn=True,
        )
        self.assertIsNotNone(move)
        self.assertGreaterEqual(move.distance, 0.3)
        self.assertLessEqual(move.distance, 0.5)
        # Not into the cart.
        safety = SafetyConfig()
        clear, _ = clear_along(view, here, move.heading, 0.0, safety, 0.15)
        self.assertGreaterEqual(clear, move.distance)
        east = abs(wrap_angle(move.heading))
        self.assertGreater(east, math.radians(40))
        end = Pose2D(
            here.x + move.distance * math.cos(move.heading),
            here.y + move.distance * math.sin(move.heading),
            move.heading,
        )
        self.assertGreater(clearance(world, end, safety), 0.3)

    def test_stays_within_reach_and_goes_somewhere_new(self) -> None:
        world = office_world()
        start = Pose2D(2.5, 3.5, 0.0)
        here = Pose2D(3.7, 3.5, 0.0)
        view = self._view(world, here)
        visited = [(start.x, start.y), (3.2, 3.5), (here.x, here.y)]
        move = choose_move(
            view, here, start=(start.x, start.y), visited=visited, can_turn=True
        )
        self.assertIsNotNone(move)
        ex = here.x + move.distance * math.cos(move.heading)
        ey = here.y + move.distance * math.sin(move.heading)
        self.assertLessEqual(math.hypot(ex - start.x, ey - start.y), 1.5 + 1e-6)
        # Not back to a spot it searched from.
        for vx, vy in visited:
            self.assertGreater(math.hypot(ex - vx, ey - vy), 0.3)

    def test_without_room_to_turn_only_about_ahead(self) -> None:
        world = office_world()
        here = Pose2D(2.5, 3.5, 0.0)
        view = self._view(world, here)
        move = choose_move(
            view, here, start=(here.x, here.y), visited=[], can_turn=False
        )
        self.assertIsNotNone(move)
        self.assertFalse(move.face)
        self.assertLessEqual(abs(wrap_angle(move.heading)), math.radians(45) + 1e-6)

    def test_nothing_seen_is_no_way(self) -> None:
        # Floor it never saw (no returns that way) is not open floor.
        move = choose_move(
            LocalView(), Pose2D(0, 0, 0), start=(0, 0), visited=[], can_turn=True
        )
        self.assertIsNone(move)


class WaypointsTest(_TempHome):
    def test_set_save_load_remove(self) -> None:
        map_path("office").mkdir(parents=True)
        wps = NavWaypoints.load("office")
        wps.set("bench", Pose2D(4.2, -1.5, 1.57))
        wps.set("dock", Pose2D(0, 0, 0))
        wps.set("bench", Pose2D(4.0, -1.0, 0.0))
        wps.save()
        back = NavWaypoints.load("office")
        self.assertEqual(back.names(), ["bench", "dock"])
        self.assertEqual(back.get("bench").pose, Pose2D(4.0, -1.0, 0.0))
        back.remove("dock")
        with self.assertRaises(KeyError):
            back.remove("dock")
        with self.assertRaises(ValueError):
            back.set(" bad", Pose2D(0, 0, 0))
        with self.assertRaises(ValueError):
            back.set("nan", Pose2D(float("nan"), 0, 0))


class _Drive:
    def __init__(self, base: SimBase) -> None:
        self.base = base

    def set_command(self, vx: float, vy: float, wz: float, lift: int = 0) -> None:
        self.base.set_command(vx, vy, wz)


def _run(
    session: NavSession, base: SimBase, lidar: SimLidar, steps: int, *, on_step=None
):  # noqa: ANN001
    t = 0.0
    for k in range(steps):
        session.step(lidar.scan(base.pose, t), now=t)
        if on_step is not None:
            on_step(k, session)
        base.set_command(*session._cmd)
        for _ in range(4):
            base.step(0.025)
        t += 0.1
        if session.status().state in (ARRIVED, "failed"):
            break
    return session.status()


class SessionTest(_TempHome):
    def test_drives_to_a_waypoint_through_the_doorway(self) -> None:
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000, seed=11)
        base = SimBase(Pose2D(2.3, 2.6, 0.6), scale_error=0.08)
        session = NavSession(m, MOUNT, initial_pose=Pose2D(0.5, -0.5, 0.0))
        goal = world_to_map(Pose2D(8.0, 3.0, math.pi / 2))

        def kick(k: int, s: NavSession) -> None:
            # The first second gathers scans to find the robot.
            if k == s.localizer.config.init_frames - 1:
                self.assertEqual(s.status().state, IDLE)
                s.goto([goal])
            elif k < s.localizer.config.init_frames - 1:
                self.assertEqual(s.status().state, LOCALIZING)

        st = _run(session, base, lidar, 500, on_step=kick)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertLess(math.hypot(base.pose.x - 8.0, base.pose.y - 3.0), 0.12)
        # The panel draws the path and its goal only while driving.
        self.assertEqual(st.path, [])
        self.assertIsNone(st.goal)

    def test_stops_for_an_unmapped_obstacle(self) -> None:
        m = office_map()
        world = office_world()
        # A box nobody mapped, right on the corridor.
        world.add_box(3.6, 3.5, 0.5, 0.5, 1.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=5)
        base = SimBase(START)
        # The obstacle monitor on its own: the remembered obstacles would
        # route around the box before it gets close, and so would a replan.
        session = NavSession(
            m, MOUNT, config=NavConfig(remember_obstacles=False, replan_after=60.0)
        )
        goal = world_to_map(Pose2D(4.5, 3.5, 0.0))
        states = []

        def watch(k: int, s: NavSession) -> None:
            if k == 0:
                s.goto([goal])
            states.append(s.status().state)

        _run(session, base, lidar, 60, on_step=watch)
        self.assertIn(BLOCKED, states)
        # It stopped short of the box (box face at x=3.35).
        self.assertLess(base.pose.x, 3.35 - session.config.safety.half_length)

    def test_drives_around_an_obstacle_it_stopped_for(self) -> None:
        m = office_map()
        world = office_world()
        world.add_box(3.6, 3.5, 0.5, 0.5, 1.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=5)
        base = SimBase(START)
        # Without remembering the box from afar, the robot first notices it
        # in its stop zone.
        session = NavSession(m, MOUNT, config=NavConfig(remember_obstacles=False))
        goal = world_to_map(Pose2D(4.5, 3.5, 0.0))
        states: list[str] = []
        hits: list[int] = []

        def watch(k: int, s: NavSession) -> None:
            if k == 0:
                s.goto([goal])
            states.append(s.status().state)
            hits.append(footprint_hits(world, base.pose, s.config.safety))

        st = _run(session, base, lidar, 400, on_step=watch)
        self.assertIn(BLOCKED, states)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertEqual(max(hits), 0)

    def test_drives_out_between_obstacles_it_starts_beside(self) -> None:
        m = office_map()
        world = office_world()
        # Two crates nobody mapped, 0.9 m apart, with the robot between
        # them: too narrow for the room remembered obstacles usually get,
        # wide enough to drive through lined up.
        world.add_box(2.75, 4.2, 2.5, 0.5, 1.0)
        world.add_box(2.75, 2.8, 2.5, 0.5, 1.0)
        start = Pose2D(2.3, 3.5, 0.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=6)
        base = SimBase(start)
        session = NavSession(m, MOUNT, initial_pose=world_to_map(start))
        goal = world_to_map(Pose2D(6.5, 3.5, 0.0))
        hits: list[int] = []

        def watch(k: int, s: NavSession) -> None:
            if k == 0:
                s.goto([goal])
            hits.append(footprint_hits(world, base.pose, s.config.safety))

        st = _run(session, base, lidar, 700, on_step=watch)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertEqual(max(hits), 0)

    def test_keeps_clear_of_a_low_obstacle_once_too_close_to_see_it(self) -> None:
        m = office_map()
        world = office_world()
        # A panel 0.4 m tall: the lidar, 0.9 m up with beams down to -7
        # degrees, sees it from about 4 m away and farther, then looks over it.
        world.add_box(7.0, 3.5, 0.06, 0.6, 0.4)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=8)
        base = SimBase(START)
        session = NavSession(m, MOUNT)
        goal = world_to_map(Pose2D(8.5, 3.5, 0.0))
        hits: list[int] = []

        def watch(k: int, s: NavSession) -> None:
            if k == 0:
                s.goto([goal])
            hits.append(footprint_hits(world, base.pose, s.config.safety))

        st = _run(session, base, lidar, 700, on_step=watch)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertEqual(max(hits), 0)

    def _drive_parcel_jelly(
        self,
        world,  # noqa: ANN001
        goal: Pose2D,
        *,
        tilt_error: float = 0.0,
        fix_z: float = 0.0,
        steps: int = 400,
        seed: int = 12,
    ) -> tuple[NavSession, list[int], list[str]]:
        """Drive to ``goal`` (world frame) with Jelly v2's lidar, from
        fixes at the base's true pose (no localizer).

        ``tilt_error`` (rad) tilts the real lidar further down than the
        mount the session is given, so the floor reads lower with distance.
        ``fix_z`` (m) is the fix's height error.
        """
        # Jelly v2's lidar: 16 cm up, tilted 9.3 degrees down ahead.
        mount = pose_matrix(0.215, 0.0, 0.159, 0.0, math.radians(9.3), 0.0)
        real = pose_matrix(0.215, 0.0, 0.159, 0.0, math.radians(9.3) + tilt_error, 0.0)
        lidar = SimLidar(world, real, points_per_frame=6000, seed=seed)
        base = SimBase(START)
        session = NavSession(office_map(), mount)
        odo_box = session.config.odometry.self_box
        session.goto([world_to_map(goal)])
        hits: list[int] = []
        states: list[str] = []
        t = 0.0
        for _ in range(steps):
            frame = lidar.scan(base.pose, t)
            pts = frame.xyz.astype(np.float64) @ mount[:3, :3].T + mount[:3, 3]
            odometry = type("Odo", (), {"points": crop_box(pts, odo_box)})()
            pose = np.linalg.inv(T0) @ base.pose.matrix()
            pose[2, 3] = fix_z
            session.follow(Fix(t, pose, OK, 0.9, odometry), now=t)
            hits.append(footprint_hits(world, base.pose, session.config.safety))
            states.append(session.status().state)
            base.set_command(*session._cmd)
            for _ in range(4):
                base.step(0.025)
            t += 0.1
            if states[-1] in (ARRIVED, "failed"):
                break
        return session, hits, states

    def test_goes_round_a_low_obstacle_when_the_fix_is_off_in_height(self) -> None:
        world = office_world()
        # Something 13 cm tall just right of the straight line to the goal:
        # driving straight would pass 10 cm from it, inside the stop zone.
        world.add_box(2.7, 3.035, 0.3, 0.2, 0.13)
        # Localization puts the base 8.5 cm below the map's floor, so in the
        # map frame the obstacle's top is only 4.5 cm up.
        session, hits, _ = self._drive_parcel_jelly(
            world, Pose2D(4.0, 3.5, 0.0), fix_z=-0.085
        )
        st = session.status()
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertEqual(max(hits), 0)

    def test_misses_low_things_on_the_floor_with_the_lidar_tilted_off(self) -> None:
        # The lidar points 1.5 degrees lower than its mount says, so the
        # floor reads 5 cm low 2 m out. The base clears the floor by 2 cm.
        for height in (0.05, 0.10):
            for name, y in (("on the path", 3.5), ("beside it", 3.035)):
                with self.subTest(height=height, where=name):
                    world = office_world()
                    world.add_box(2.8, y, 0.3, 0.2, height)
                    session, hits, _ = self._drive_parcel_jelly(
                        world, Pose2D(4.0, 3.5, 0.0), tilt_error=math.radians(1.5)
                    )
                    st = session.status()
                    self.assertEqual(st.state, ARRIVED, st.message)
                    self.assertEqual(max(hits), 0)

    def test_bare_floor_never_stops_it_with_the_lidar_tilted_off(self) -> None:
        session, _, states = self._drive_parcel_jelly(
            office_world(), Pose2D(4.0, 3.5, 0.0), tilt_error=math.radians(1.5)
        )
        self.assertEqual(states[-1], ARRIVED, session.status().message)
        self.assertNotIn(BLOCKED, states)
        self.assertEqual(session.obstacles.confirmed.sum(), 0)

    def test_keeps_its_distance_when_a_remembered_obstacle_blocks_the_only_way(
        self,
    ) -> None:
        m = office_map()
        world = office_world()
        # A crate filling the doorway: the only way to the other room.
        world.add_box(4.8, 3.5, 0.4, 1.4, 1.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=4)
        base = SimBase(START)
        session = NavSession(m, MOUNT)
        goal = world_to_map(Pose2D(8.0, 3.5, 0.0))
        closest = [math.inf]

        def watch(k: int, s: NavSession) -> None:
            if k == 0:
                s.goto([goal])
            closest[0] = min(closest[0], clearance(world, base.pose, s.config.safety))

        st = _run(session, base, lidar, 250, on_step=watch)
        # It drives up to look and waits by the crate, as for anything else
        # in its way, instead of giving up because the remembered crate
        # blocks the plan. (Or it is turning on the spot to look, once.)
        self.assertIn(st.state, (BLOCKED, "driving"), st.message)
        self.assertNotIn("Can't reach", st.message)
        # It never comes closer than the remembered margin to anything.
        self.assertGreaterEqual(
            closest[0], session.config.safety.remembered_margin - 0.01
        )

    def test_routes_around_a_new_obstacle_and_forgets_it_once_gone(self) -> None:
        m = office_map()
        world = office_world()
        # A box nobody mapped, on the straight line to the doorway.
        world.add_box(3.4, 3.5, 0.6, 0.6, 1.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=9)
        base = SimBase(START)
        session = NavSession(m, MOUNT)
        goal = world_to_map(Pose2D(7.0, 3.5, 0.0))
        states: list[str] = []
        closest = [math.inf]

        def watch(k: int, s: NavSession) -> None:
            if k == s.localizer.config.init_frames - 1:
                s.goto([goal])
            states.append(s.status().state)
            # From the base's centre to the box.
            dx = max(abs(base.pose.x - 3.4) - 0.3, 0.0)
            dy = max(abs(base.pose.y - 3.5) - 0.3, 0.0)
            closest[0] = min(closest[0], math.hypot(dx, dy))

        st = _run(session, base, lidar, 600, on_step=watch)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertNotIn(BLOCKED, states)
        # It kept the extra room remembered obstacles get (0.6 m from the
        # centre, less a cell's slop).
        self.assertGreater(closest[0], 0.5)
        cells = session.obstacle_cells()
        self.assertGreater(len(cells), 0)
        box = world_to_map(Pose2D(3.4, 3.5, 0.0))
        self.assertLess(np.min(np.hypot(cells[:, 0] - box.x, cells[:, 1] - box.y)), 0.5)

        # Take the box away. The robot sees through the doorway that it's gone.
        del world.walls[-4:]
        t = 100.0
        for _ in range(20):
            session.step(lidar.scan(base.pose, t), now=t)
            t += 0.1
        self.assertEqual(len(session.obstacle_cells()), 0)

    def _squeeze_past_the_shelf(self, config: NavConfig | None = None) -> list[str]:
        # The shelf and the room's wall leave a 1 m gap, so both walls pass
        # within the obstacle monitor's 20 cm stop margin of the base's sides.
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000, seed=7)
        start = Pose2D(1.8, 0.55, 0.0)
        base = SimBase(start)
        session = NavSession(m, MOUNT, config=config, initial_pose=world_to_map(start))
        goal = world_to_map(Pose2D(4.2, 0.55, 0.0))
        states: list[str] = []

        def watch(k: int, s: NavSession) -> None:
            if k == s.localizer.config.init_frames - 1:
                s.goto([goal])
            states.append(s.status().state)

        st = _run(session, base, lidar, 300, on_step=watch)
        states.append(st.state)
        return states

    def test_passes_close_to_mapped_walls_without_stopping(self) -> None:
        states = self._squeeze_past_the_shelf()
        self.assertEqual(states[-1], ARRIVED)
        self.assertNotIn(BLOCKED, states)

    def test_treating_mapped_walls_as_obstacles_blocks_the_gap(self) -> None:
        # The case above, if every point counted as a new obstacle.
        cfg = NavConfig(remember_obstacles=False)
        cfg.safety.known_tolerance = -1.0
        self.assertIn(BLOCKED, self._squeeze_past_the_shelf(cfg))

    def test_drives_through_a_doorway_it_cannot_turn_in(self) -> None:
        # The doorway is 0.8 m: the base fits lined up, but can't turn in it.
        m = narrow_map()
        world = narrow_world()
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=13)
        base = SimBase(START, scale_error=0.05)
        session = NavSession(m, MOUNT, initial_pose=world_to_map(START))
        safety = session.config.safety
        # A goal heading 34 degrees off the way through: it must not hold it
        # in the doorway.
        goal = world_to_map(Pose2D(7.0, 3.5, 0.6))
        states: list[str] = []
        hits: list[int] = []
        in_door: list[float] = []

        def watch(k: int, s: NavSession) -> None:
            if k == s.localizer.config.init_frames - 1:
                s.goto([goal])
            states.append(s.status().state)
            hits.append(footprint_hits(world, base.pose, safety))
            if abs(base.pose.x - 5.0) < safety.half_length + 0.05:
                in_door.append(_off_square(base.pose.yaw))

        st = _run(session, base, lidar, 700, on_step=watch)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertNotIn(BLOCKED, states)
        self.assertEqual(max(hits), 0)
        self.assertTrue(in_door)
        self.assertLess(max(in_door), math.radians(5))
        self.assertLess(math.hypot(base.pose.x - 7.0, base.pose.y - 3.5), 0.12)
        self.assertLess(abs(wrap_angle(base.pose.yaw - 0.6)), math.radians(6))

    def test_follows_fixes_from_an_outside_localizer(self) -> None:
        # The control panel's live map localizes on its own and hands each
        # fix to follow(), then sends drive_command() to Jelly.
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000, seed=11)
        base = SimBase(START)
        localizer = Localizer(m, MOUNT)
        session = NavSession(m, MOUNT, localizer=localizer)
        self.assertIs(session.localizer, localizer)
        goal = world_to_map(Pose2D(4.5, 3.5, 0.0))
        t = 0.0
        for k in range(300):
            scan = lidar.scan(base.pose, t)
            fix = localizer.initialize(scan) if k == 0 else localizer.update(scan)
            session.follow(fix, now=t)
            if k == 0:
                self.assertEqual(session.status().state, IDLE)
                self.assertIsNone(session.drive_command(t))
                session.goto([goal])
            command = session.drive_command(t)
            if k > 0 and session.navigating:
                self.assertIsNotNone(command)
                # A stalled fix comes back as a stop, not the old command.
                self.assertEqual(session.drive_command(t + 1.0), (0.0, 0.0, 0.0))
            base.set_command(*(command or (0.0, 0.0, 0.0)))
            for _ in range(4):
                base.step(0.025)
            t += 0.1
            if session.status().state == ARRIVED:
                break
        self.assertEqual(session.status().state, ARRIVED, session.status().message)
        session.set_base_speed(1.75, 4.0)
        np.testing.assert_allclose(
            session.config.drive.normalize(0.35, 0.0, 0.8), (0.2, 0.0, 0.2)
        )
        with self.assertRaises(ValueError):
            session.set_base_speed(0.0, 4.0)
        self.assertLess(math.hypot(base.pose.x - 4.5, base.pose.y - 3.5), 0.12)
        self.assertIsNone(session.drive_command(t))

    def test_runs_a_route_on_its_own_thread_and_stops(self) -> None:
        # nav.run and nav.goto: start() reads the lidar on a thread. A route
        # must not break that loop, and stop() must end it.
        m = office_map()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=11)
        halt = threading.Event()
        count = [0]

        class Stream:
            def frames(self):  # noqa: ANN202
                t = 0.0
                while not halt.is_set() and count[0] < 2000:
                    yield lidar.scan(START, t)
                    t += 0.1
                    count[0] += 1
                    time.sleep(0.002)

            def imu_between(self, t0: float, t1: float) -> list:
                return []

        session = NavSession(m, MOUNT, initial_pose=Pose2D(0.0, 0.0, 0.0))
        session.start(Stream())
        try:
            deadline = time.monotonic() + 30.0
            while session.status().state == LOCALIZING:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)
            session.goto([world_to_map(Pose2D(4.0, 3.5, 0.0))])
            seen = count[0]
            while count[0] < seen + 20:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)
            self.assertNotEqual(
                session.status().state, "failed", session.status().message
            )
        finally:
            session.stop()
            halt.set()
        self.assertEqual(session.status().state, "stopped")

    def test_stop_when_lost_drops_the_goal(self) -> None:
        m = office_map()
        session = NavSession(m, MOUNT, config=NavConfig(stop_when_lost=True))
        odometry = type("Odo", (), {"points": np.zeros((0, 3), np.float32)})()

        def fix(state: str) -> Fix:
            return Fix(0.0, planar_matrix(0.0, 0.0, 0.0), state, 0.9, odometry)

        session.follow(fix(OK), now=0.0)
        self.assertEqual(session.status().state, IDLE)
        session.goto([Pose2D(2.0, 0.0, 0.0)])
        self.assertTrue(session.navigating)
        session.follow(fix(LOST), now=0.1)
        self.assertEqual(session.status().state, NOT_LOCALIZED)
        self.assertFalse(session.navigating)
        self.assertIsNone(session.drive_command(0.1))
        # Found again: it waits for a new goal instead of driving off.
        session.follow(fix(OK), now=0.2)
        self.assertEqual(session.status().state, IDLE)

    def test_waypoint_from_current_pose(self) -> None:
        m = office_map()
        m.name = "office"
        m.save()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=6000)
        session = NavSession(Map.load("office"), MOUNT)
        with self.assertRaises(RuntimeError):
            session.add_waypoint("too-early")
        for k in range(session.localizer.config.init_frames + 1):
            session.step(lidar.scan(START, k * 0.1), now=k * 0.1)
        pose = session.add_waypoint("dock")
        self.assertLess(math.hypot(pose.x, pose.y), 0.05)
        self.assertEqual(NavWaypoints.load("office").names(), ["dock"])
        self.assertNotEqual(session.status().localization, LOST)


# -- the control panel's navigation additions ---------------------------------
#
# These run on fixes from the true pose, with a map built from true poses, so
# they need no scan matching (small_gicp).

_TRUTH: Map | None = None


def _base_scan(lidar: SimLidar, pose: Pose2D, t: float) -> np.ndarray:
    from almond_axol.nav.odometry import OdometryConfig

    frame = lidar.scan(pose, t)
    pts = transform_points(MOUNT, frame.xyz.astype(np.float64))
    return crop_box(pts, OdometryConfig().self_box).astype(np.float32)


def truth_map() -> Map:
    """The office, mapped from the true poses (world frame = map frame)."""
    global _TRUTH
    if _TRUTH is None:
        from almond_axol.nav.mapping import MapConfig

        lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=3)
        builder = MapBuilder(MapConfig(loop_closure=False))
        for k, p in enumerate(office_route(step=0.08)):
            builder.add(p.matrix(), _base_scan(lidar, p, k * 0.1))
        _TRUTH = builder.build("")
    return _TRUTH


class _PoseLocalizer:
    """Stands in for the live map's localizer: records the poses it is told."""

    def __init__(self) -> None:
        self.poses: list[Pose2D] = []

    def set_pose(self, pose: Pose2D) -> None:
        self.poses.append(pose)


def _truth_fix(lidar: SimLidar, pose: Pose2D, t: float, state: str = OK) -> Fix:
    odometry = type("Odo", (), {"points": _base_scan(lidar, pose, t)})()
    return Fix(t, pose.matrix(), state, 0.9, odometry)


def _truth_session(config: NavConfig | None = None, nav_map: Map | None = None):  # noqa: ANN202
    localizer = _PoseLocalizer()
    session = NavSession(
        nav_map or truth_map(), MOUNT, config=config, localizer=localizer
    )
    return session, localizer


def _truth_run(
    session: NavSession,
    base: SimBase,
    lidar: SimLidar,
    steps: int,
    *,
    on_step=None,  # noqa: ANN001
    until=(ARRIVED, "failed"),  # noqa: ANN001
):  # noqa: ANN202
    t = 0.0
    for k in range(steps):
        session.follow(_truth_fix(lidar, base.pose, t), now=t)
        if on_step is not None and on_step(k, session) is False:
            break
        base.set_command(*session._cmd)
        for _ in range(4):
            base.step(0.025)
        t += 0.1
        if session.status().state in until:
            break
    return session.status()


class NavPanelSessionTest(_TempHome):
    def test_preview_plans_without_moving(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=21)
        start = Pose2D(2.0, 3.5, 0.0)
        # Not on the map yet: no preview, and it says what to do.
        early = session.preview(Pose2D(3.0, 3.5, 0.0))
        self.assertFalse(early.ok)
        self.assertIn("isn't on the map yet", early.message)

        session.follow(_truth_fix(lidar, start, 0.0), now=0.0)
        self.assertEqual(session.status().state, IDLE)
        result = session.preview(Pose2D(7.0, 3.5, 0.0))
        self.assertTrue(result.ok, result.message)
        self.assertGreater(result.length, 4.5)
        self.assertAlmostEqual(result.length, path_length(result.path), places=6)
        self.assertGreater(result.eta, result.length / 0.3)
        self.assertEqual(result.path[0], (start.x, start.y))
        # Nothing drives: no goal, no path, no command.
        st = session.status()
        self.assertEqual(st.state, IDLE)
        self.assertEqual(st.path, [])
        self.assertFalse(session.navigating)
        self.assertIsNone(session.drive_command(0.0))

        # A later leg of a route, from another place.
        leg = session.preview(Pose2D(8.0, 3.0, 0.0), start=Pose2D(7.0, 3.5, 0.0))
        self.assertTrue(leg.ok)
        self.assertEqual(leg.path[0], (7.0, 3.5))
        # On a wall: it says why it can't.
        bad = session.preview(Pose2D(5.0, 1.5, 0.0))
        self.assertFalse(bad.ok)
        self.assertIn("Can't reach the goal", bad.message)
        with self.assertRaises(KeyError):
            session.preview("nowhere")

    def test_route_goes_stop_by_stop_and_starts_over(self) -> None:
        session, _ = _truth_session()
        session.waypoints.set("a", Pose2D(3.2, 3.5, 0.0))
        session.waypoints.set("b", Pose2D(2.0, 3.5, math.pi))
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=22)
        base = SimBase(Pose2D(2.0, 3.5, 0.0))
        stops: list[int] = []
        etas: list[float] = []

        def watch(k: int, s: NavSession) -> bool:
            if k == 0:
                s.goto(["a", "b"], loop=True)
                st = s.status()
                self.assertEqual([r.waypoint for r in st.route], ["a", "b"])
                self.assertEqual((st.stop, st.loop), (0, True))
                self.assertEqual(st.queue, ["b", "a"])
            st = s.status()
            if st.state == "driving" and st.eta is not None:
                etas.append(st.eta)
            if not stops or stops[-1] != st.stop:
                stops.append(st.stop)
            # Back at the first stop after the last: it loops.
            return stops != [0, 1, 0]

        st = _truth_run(session, base, lidar, 600, on_step=watch)
        self.assertEqual(stops, [0, 1, 0], st.message)
        self.assertEqual(st.goal, "a")
        self.assertTrue(etas and max(etas) > 1.0)
        session.cancel()
        st = session.status()
        self.assertEqual((st.route, st.stop, st.loop, st.eta), ([], 0, False, None))

        # Without loop it arrives at the last stop and the route ends.
        session.goto([Pose2D(2.6, 3.5, 0.0)])
        st = session.status()
        self.assertEqual([r.waypoint for r in st.route], [None])
        st = _truth_run(session, base, lidar, 300)
        self.assertEqual(st.state, ARRIVED, st.message)
        self.assertEqual(st.route, [])

    def test_blocked_says_where_and_how_long_and_retries(self) -> None:
        world = office_world()
        world.add_box(3.6, 3.5, 0.5, 0.5, 1.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=6000, seed=5)
        base = SimBase(Pose2D(1.5, 3.5, 0.0))
        # Without the turn to look all around (LookAroundTest has it).
        session, _ = _truth_session(
            NavConfig(
                remember_obstacles=False,
                replan_after=60.0,
                give_up_after=3.0,
                look_around=False,
            )
        )
        seen: list = []

        def watch(k: int, s: NavSession) -> bool:
            if k == 0:
                s.goto([Pose2D(4.5, 3.5, 0.0)])
            st = s.status()
            if st.state == BLOCKED:
                seen.append(st)
            return len(seen) < 12

        _truth_run(session, base, lidar, 200, on_step=watch)
        self.assertGreaterEqual(len(seen), 12)
        first, last = seen[0], seen[-1]
        # Where: the box's near face (x = 3.35), on the corridor.
        bx, by = last.blocked_at
        self.assertAlmostEqual(bx, 3.35, delta=0.15)
        self.assertAlmostEqual(by, 3.5, delta=0.3)
        self.assertLess(first.waited, last.waited)
        self.assertGreater(last.waited, 1.0)
        self.assertIsNone(last.eta)

        # Retry plans again and starts the wait over.
        self.assertTrue(session.retry())
        st = session.status()
        self.assertEqual(st.state, "driving")
        self.assertIsNone(st.blocked_at)
        self.assertIsNone(st.waited)

        # It gives up after give_up_after, and retry picks the goal up again.
        st = _truth_run(session, base, lidar, 200, until=("failed",))
        self.assertEqual(st.state, "failed", st.message)
        self.assertIsNone(st.goal)
        self.assertTrue(session.retry())
        self.assertEqual(session.status().goal, "the goal")
        session.cancel()
        self.assertFalse(session.retry())

    def test_clears_remembered_obstacles(self) -> None:
        session, _ = _truth_session()
        layer = session.obstacles
        r, c, _ = layer._cells(np.array([[3.0, 3.5]]))
        layer.confirmed[r, c] = True
        session.planner.set_layer(layer.confirmed)
        self.assertEqual(len(session.obstacle_cells()), 1)
        self.assertFalse(session.planner.is_clear(3.0, 3.5))
        before = session.obstacle_version
        session.clear_obstacles()
        self.assertEqual(len(session.obstacle_cells()), 0)
        self.assertGreater(session.obstacle_version, before)
        self.assertTrue(session.planner.is_clear(3.0, 3.5))

    def test_waypoints_at_a_pose_renamed_moved_and_deleted(self) -> None:
        nav_map = truth_map()
        saved = Map("office", nav_map.cloud, nav_map.grid, config=nav_map.config)
        saved.save()
        session, _ = _truth_session(nav_map=Map.load("office"))
        pose = session.add_waypoint("bench", Pose2D(7.0, 3.5, 1.0))
        self.assertEqual(pose, Pose2D(7.0, 3.5, 1.0))
        # Not on clear floor: on the inner wall, or off the map.
        for x, y in ((5.0, 1.5), (40.0, 40.0)):
            with self.assertRaisesRegex(ValueError, "clear spot"):
                session.add_waypoint("table", Pose2D(x, y, 0.0))
        session.add_waypoint("dock", Pose2D(2.0, 3.5, 0.0))

        session.update_waypoint("bench", new_name="workbench")
        session.update_waypoint("workbench", pose=Pose2D(7.5, 3.0, -1.0))
        back = NavWaypoints.load("office")
        self.assertEqual(back.names(), ["workbench", "dock"])
        self.assertEqual(back.get("workbench").pose, Pose2D(7.5, 3.0, -1.0))
        with self.assertRaisesRegex(ValueError, "already a waypoint named dock"):
            session.update_waypoint("workbench", new_name="dock")
        with self.assertRaises(ValueError):
            session.update_waypoint("workbench", pose=Pose2D(5.0, 1.5, 0.0))
        with self.assertRaises(KeyError):
            session.update_waypoint("bench", new_name="x")
        session.delete_waypoint("dock")
        self.assertEqual(NavWaypoints.load("office").names(), ["workbench"])

    def test_set_pose_reaches_an_outside_localizer(self) -> None:
        session, localizer = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=2000, seed=23)
        here = Pose2D(2.0, 3.5, 0.0)
        session.follow(_truth_fix(lidar, here, 0.0, LOST), now=0.0)
        self.assertEqual(session.status().state, NOT_LOCALIZED)
        session.set_pose(Pose2D(2.0, 3.5, 0.1))
        self.assertEqual(localizer.poses, [])
        # The next fix (on the live map's thread) hands it to the localizer.
        session.follow(_truth_fix(lidar, here, 0.1, "weak"), now=0.1)
        self.assertEqual(localizer.poses, [Pose2D(2.0, 3.5, 0.1)])
        self.assertIn("Position set", session.status().message)
        session.follow(_truth_fix(lidar, here, 0.2), now=0.2)
        self.assertEqual(session.status().state, IDLE)
        self.assertEqual(len(localizer.poses), 1)


if __name__ == "__main__":
    unittest.main()
