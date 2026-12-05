"""Lidar mapping, localization, planning and driving, closed loop in simulation."""

from __future__ import annotations

import math
import os
import tempfile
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
    load_last_pose,
    save_last_pose,
    wall_scores,
)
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
from almond_axol.nav.planner import NoPath, Planner, path_length
from almond_axol.nav.safety import ObstacleMonitor, WallField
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

    def test_searches_the_whole_map_when_the_guess_is_wrong(self) -> None:
        # In the other room, 6.5 m from the guess: the search near the
        # guess can't find it, the whole-map search must.
        m = office_map()
        truth = Pose2D(8.0, 2.2, 2.0)
        guess = world_to_map(START)
        for global_search in (False, True):
            lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=5)
            loc = Localizer(m, MOUNT, LocalizerConfig(global_search=global_search))
            # A still robot: stack about a second of scans.
            for k in range(loc.config.init_frames - 1):
                loc.observe(lidar.scan(truth, k * 0.1))
            self.assertEqual(loc.scans, loc.config.init_frames - 1)
            fix = loc.initialize(lidar.scan(truth, 1.0), guess=guess)
            est = map_to_world(fix.pose2d)
            error = math.hypot(est.x - truth.x, est.y - truth.y)
            if not global_search:
                self.assertTrue(fix.state != OK or error > 0.5)
                continue
            self.assertEqual(fix.state, OK, fix.match_ratio)
            self.assertLess(error, 0.05)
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
        fix = loc.initialize(other.scan(Pose2D(2, 1, 0), 0.0))
        self.assertNotEqual(fix.state, OK)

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
        clear = np.array([[3.0, 0.0, 0.5], [0.0, 0.0, 0.02], [0.5, 0.0, 2.5]] * 10)
        v = mon.check(clear)
        self.assertFalse(v.stop)
        self.assertFalse(v.slow)
        near = np.array([[0.45, 0.0, 0.5]] * 10)
        self.assertTrue(mon.check(near).stop)
        ahead = np.array([[0.9, 0.0, 0.5]] * 10)
        self.assertFalse(mon.check(ahead).stop)
        self.assertTrue(mon.check(ahead).slow)
        # Driving toward it at 0.3 m/s stretches the stop zone 0.45 m forward.
        self.assertTrue(mon.check(ahead, vx=0.3).stop)
        self.assertFalse(mon.check(ahead, vx=-0.3).stop)
        self.assertFalse(mon.check(np.array([[0.45, 0, 0.5]] * 3)).stop)  # noise

    def test_mapped_walls_only_stop_at_contact(self) -> None:
        mon = ObstacleMonitor()
        known = np.ones(10, bool)
        beside = np.array([[0.0, 0.5, 0.5]] * 10)  # 20 cm from the side
        self.assertTrue(mon.check(beside, vx=0.3).stop)
        # Passing a wall the map has, or driving toward one the path turns
        # away from, is the planner's business.
        self.assertFalse(mon.check(beside, vx=0.3, known=known).stop)
        ahead = np.array([[0.7, 0.0, 0.5]] * 10)
        verdict = mon.check(ahead, vx=0.3, known=known)
        self.assertFalse(verdict.stop)
        self.assertFalse(verdict.slow)
        self.assertEqual(verdict.nearest, math.inf)
        touching = np.array([[0.32, 0.0, 0.5]] * 10)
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
    box: tuple[float, float] | None, base: tuple[float, float] = (2.0, 5.0)
) -> tuple[np.ndarray, np.ndarray]:
    """A scan from ``base``: mapped walls 6 m around, floor, and maybe a new box face."""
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
    parts, unknown = (
        [wall, floor],
        [np.zeros(len(wall), bool), np.ones(len(floor), bool)],
    )
    if box is not None:
        yy, zz = np.meshgrid(np.arange(-0.1, 0.1, 0.02), np.arange(0.2, 0.9, 0.1))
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
        # route around the box before it gets close.
        session = NavSession(m, MOUNT, config=NavConfig(remember_obstacles=False))
        goal = world_to_map(Pose2D(4.5, 3.5, 0.0))
        states = []

        def watch(k: int, s: NavSession) -> None:
            if k == 0:
                s.goto([goal])
            states.append(s.status().state)

        _run(session, base, lidar, 60, on_step=watch)
        self.assertIn(BLOCKED, states)
        # It stopped short of the box (box face at x=3.35; base half-length 0.3).
        self.assertLess(base.pose.x, 3.35 - 0.3)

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
            closest[0] = min(closest[0], 4.6 - base.pose.x)

        st = _run(session, base, lidar, 250, on_step=watch)
        # It waits in front of the crate, as for anything else in its way,
        # instead of giving up because the remembered crate blocks the plan.
        self.assertEqual(st.state, BLOCKED, st.message)
        # The crate's face is at x=4.6. The full stop zone (base half-length
        # 0.3 plus the 0.2 m margin) applies, not the remembered margin.
        self.assertGreater(closest[0], 0.3 + 0.1)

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
        # The shelf and the room's wall leave a 1 m gap, and the base is
        # 0.6 m wide, so both walls pass within 20 cm of its sides.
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


if __name__ == "__main__":
    unittest.main()
