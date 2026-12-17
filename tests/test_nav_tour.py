"""Touring a saved map to update it: the viewpoints, and driving them in the sim."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from almond_axol.nav.geometry import Pose2D
from almond_axol.nav.mapping import (
    BY_HAND,
    BY_ROBOT,
    FREE,
    OCCUPIED,
    Map,
    MapBuilder,
    MapConfig,
    OccupancyGrid,
)
from almond_axol.nav.planner import Planner
from almond_axol.nav.sim import SimBase, SimLidar, office_world
from almond_axol.nav.tour import (
    DONE,
    DRIVING,
    PLANNING,
    RETURNING,
    SKIPPED,
    STOPPED,
    VISITED,
    MapTour,
    OffRoute,
    TightSpot,
    TourConfig,
    TourPlan,
    _reachable,
    plan_tour,
    route_corridor,
)
from almond_axol.serve.nav_api import _MapAutopilot
from tests.test_nav import (
    MOUNT,
    _base_scan,
    _TempHome,
    _truth_fix,
    _truth_session,
    truth_map,
)

# Where the robot starts in the office (world frame = map frame here).
START = Pose2D(1.5, 3.5, 0.0)


def _in_place(work):  # noqa: ANN001, ANN202
    work()


def _walls_to_see(planner: Planner, start: tuple[float, float]) -> np.ndarray:
    """Mapped wall cells bordering the floor the robot can reach, as
    map-frame points: what a tour must see (worked out without the tour)."""
    traversable = planner.traversable
    labels, _ = ndimage.label(traversable, structure=np.ones((3, 3), bool))
    r, c = planner.cell(*start)
    reach = labels == labels[r, c]
    near = ndimage.distance_transform_edt(~reach) * planner.res
    area = planner.known_free & (near <= planner.config.robot_radius)
    grown = ndimage.binary_dilation(area, np.ones((3, 3), bool))
    rr, cc = np.nonzero(planner.occupied & grown)
    x, y = planner.world(rr, cc)
    return np.stack([x, y], 1)


def _line_of_sight(
    planner: Planner, a: tuple[float, float], b: np.ndarray, reach: float
) -> bool:
    """Whether ``b`` (a wall cell) is in reach of ``a`` with no other mapped
    wall in between, sampled every centimetre."""
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    if d > reach:
        return False
    n = max(2, int(d / 0.01))
    t = np.linspace(0.0, 1.0, n)[:-1]
    xs = a[0] + t * (b[0] - a[0])
    ys = a[1] + t * (b[1] - a[1])
    # Up to the cell next to the target: that one is the wall itself.
    keep = np.hypot(xs - b[0], ys - b[1]) > 1.5 * planner.res
    r, c = planner.cell(xs[keep], ys[keep])
    return not planner.occupied[r, c].any()


def _run_tour(
    session, tour: MapTour, lidar: SimLidar, base: SimBase, steps: int, *, on_step=None
):  # noqa: ANN001, ANN202
    """Follow true fixes and step the tour, like the live map does."""
    t = 0.0
    trail = []
    for k in range(steps):
        session.follow(_truth_fix(lidar, base.pose, t), now=t)
        tour.step()
        if on_step is not None and on_step(k) is False:
            break
        trail.append((base.pose.x, base.pose.y))
        base.set_command(*session._cmd)
        for _ in range(4):
            base.step(0.025)
        t += 0.1
        if not tour.active:
            break
    return np.array(trail)


class TourPlanTest(_TempHome):
    def test_viewpoints_see_the_floor_and_walls_of_the_whole_map(self) -> None:
        planner = Planner(truth_map().grid)
        cfg = TourConfig()
        plan = plan_tour(planner, (START.x, START.y), cfg)
        self.assertGreaterEqual(len(plan.viewpoints), 2)
        self.assertGreaterEqual(plan.coverage, cfg.coverage)
        # Every viewpoint is clear floor with room to turn.
        for x, y in plan.viewpoints:
            self.assertTrue(planner.is_clear(x, y), (x, y))
            self.assertTrue(planner.is_roomy(np.array([[x, y]]))[0], (x, y))
        # Both rooms get a visit: the inner wall is at x = 5.
        self.assertTrue(any(x < 5.0 for x, _ in plan.viewpoints))
        self.assertTrue(any(x > 5.5 for x, _ in plan.viewpoints))
        # Checked another way: nearly every wall the robot can reach is in
        # sight of the start or a viewpoint.
        walls = _walls_to_see(planner, (START.x, START.y))
        spots = [(START.x, START.y), *plan.viewpoints]
        seen = [
            any(_line_of_sight(planner, p, w, cfg.sight_range) for p in spots)
            for w in walls
        ]
        self.assertGreater(len(walls), 500)
        self.assertGreater(np.mean(seen), 0.9)
        # Ordered to keep the drive short: no worse than the reverse order.
        self.assertGreater(plan.length, 0.0)
        first = plan.viewpoints[0]
        last = plan.viewpoints[-1]
        self.assertLess(
            math.hypot(first[0] - START.x, first[1] - START.y),
            math.hypot(last[0] - START.x, last[1] - START.y),
        )

    def test_a_shorter_sight_needs_more_viewpoints(self) -> None:
        planner = Planner(truth_map().grid)
        far = plan_tour(planner, (START.x, START.y), TourConfig(sight_range=6.0))
        near = plan_tour(planner, (START.x, START.y), TourConfig(sight_range=2.5))
        self.assertGreater(len(near.viewpoints), len(far.viewpoints))

    def test_a_robot_off_the_floor_still_gets_a_tour(self) -> None:
        planner = Planner(truth_map().grid)
        # Closer to the wall than a path may come: it starts from the
        # nearest floor.
        plan = plan_tour(planner, (0.2, 3.5))
        self.assertGreaterEqual(len(plan.viewpoints), 2)


def _desk_room() -> Planner:
    """A 6 x 4 m room with a desk along the bottom wall, 0.6 m out from it.
    The gap behind the desk is too narrow for a path."""
    res = 0.05
    data = np.full((80, 120), FREE, np.uint8)
    data[[0, -1], :] = OCCUPIED
    data[:, [0, -1]] = OCCUPIED
    # The desk's front edge, 0.6 m to 1.0 m up, from x = 1 m to x = 5 m.
    data[12:20, 20:100] = OCCUPIED
    return Planner(OccupancyGrid(data, res, 0.0, 0.0))


class TourReachTest(_TempHome):
    def test_a_robot_parked_at_a_desk_tours_the_room(self) -> None:
        planner = _desk_room()
        # Parked in front of the desk, closer to it than a path may come.
        start = (3.0, 1.25)
        self.assertFalse(planner.is_clear(*start))
        # A few traversable cells right beside it that no path joins to the
        # room: on a real map, a sliver where the grid has a gap. They are
        # nearer than the room's floor, so the nearest one isn't the way out.
        r, c = (int(v) for v in planner.cell(*start))
        planner.traversable[r - 1 : r + 1, c - 1 : c + 2] = True
        reach = _reachable(planner, start)
        area = reach.sum() * planner.res**2
        self.assertGreater(area, 8.0)
        plan = plan_tour(planner, start)
        self.assertGreaterEqual(len(plan.viewpoints), 1)
        self.assertTrue(all(y > 1.0 for _, y in plan.viewpoints))

    def test_a_robot_within_a_cell_of_the_desk_reaches_every_viewpoint(
        self,
    ) -> None:
        planner = _desk_room()
        # 2.5 cm from the desk's mapped edge, as Axol stands at a desk: the
        # tour picks viewpoints, and a path leads to each of them.
        start = (3.0, 1.02)
        self.assertLess(planner.clearance_at(*start), planner.res)
        plan = plan_tour(planner, start)
        self.assertGreaterEqual(len(plan.viewpoints), 2)
        for goal in plan.viewpoints:
            self.assertGreater(len(planner.plan(start, goal)), 1)

    def test_the_tour_plans_through_a_mapped_object_that_is_gone(self) -> None:
        planner = _desk_room()
        # Something mapped boxes the robot in against the desk.
        source = planner.source
        source.data[20:34, 52] = OCCUPIED
        source.data[20:34, 68] = OCCUPIED
        source.data[33, 52:69] = OCCUPIED
        planner = Planner(source)
        start = (3.0, 1.25)
        with self.assertRaises(TightSpot):
            plan_tour(planner, start)
        # The lidar sees it is gone: the tour reaches the room.
        mask = np.zeros(planner.shape, bool)
        mask[20:34, 52:69] = True
        planner.set_cleared(mask)
        plan = plan_tour(planner, start)
        self.assertGreaterEqual(len(plan.viewpoints), 2)
        for goal in plan.viewpoints:
            self.assertGreater(len(planner.plan(start, goal)), 1)

    def test_a_robot_wedged_in_a_pocket_says_so(self) -> None:
        planner = _desk_room()
        # Behind the desk, more than the escape distance from open floor.
        start = (3.0, 0.3)
        with self.assertRaises(TightSpot):
            plan_tour(planner, start)

    def test_a_tight_spot_stops_the_tour_with_what_to_do(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=36)
        session.follow(_truth_fix(lidar, START, 0.0), now=0.0)

        def wedged(planner, start, config, route=None):  # noqa: ANN001, ANN202
            raise TightSpot("Drive it out to open floor.")

        tour = MapTour(session, plan=wedged, run=_in_place)
        tour.start()
        self.assertTrue(tour.step())
        self.assertEqual(tour.state, STOPPED)
        self.assertEqual(tour.message, "Drive it out to open floor.")
        self.assertFalse(session.navigating)


class TourDriveTest(_TempHome):
    def test_drives_through_every_viewpoint_and_finishes(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=31)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        tour.start()
        self.assertEqual(tour.state, PLANNING)
        self.assertTrue(tour.step())
        self.assertEqual(tour.state, DRIVING)
        total = len(tour.viewpoints)
        self.assertGreaterEqual(total, 2)
        st = tour.status()
        self.assertEqual((st["total"], st["done"], st["next"]), (total, 0, 0))
        self.assertIn("viewpoint 1", session.status().message)

        trail = _run_tour(session, tour, lidar, base, 3000)
        st = tour.status()
        self.assertEqual(tour.state, DONE, tour.message)
        self.assertEqual(st["done"], total)
        self.assertEqual(st["skipped"], 0)
        self.assertIsNone(st["next"])
        self.assertEqual(
            tour.message,
            f"Done. Visited {total} of {total} viewpoints. Back at the start.",
        )
        self.assertFalse(session.navigating)
        # It drove back to where it started.
        home = math.hypot(base.pose.x - START.x, base.pose.y - START.y)
        self.assertLess(home, tour.config.home_radius + 0.1)
        self.assertFalse(st["canReturn"])
        self.assertTrue(st["onRoute"])
        # Each viewpoint was driven near, or seen on the way to another one.
        cfg = tour.config
        for i, (x, y) in enumerate(tour.viewpoints):
            gap = np.min(np.hypot(trail[:, 0] - x, trail[:, 1] - y))
            seen = tour._sight.seen_share(i)  # noqa: SLF001
            self.assertTrue(
                gap <= cfg.arrive_radius + 0.15 or seen >= cfg.seen_share, (x, y)
            )
        # The tour looked: what the plan meant to see, the lidar saw.
        self.assertGreater(tour._sight.share, 0.9)  # noqa: SLF001

    def test_a_viewpoint_counts_once_the_robot_is_near_it(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=37)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        far = (START.x + 2.0, START.y)

        def plan(planner, start, config, route=None):  # noqa: ANN001, ANN202
            return TourPlan([far], 1.0, 100, 2.0)

        tour = MapTour(
            session, TourConfig(arrive_radius=0.75), plan=plan, run=_in_place
        )
        tour.start()
        seen = []

        def note(k):  # noqa: ANN001, ANN202
            if tour.state == RETURNING and not seen:
                seen.append((base.pose.x, base.pose.y))

        trail = _run_tour(session, tour, lidar, base, 900, on_step=note)
        self.assertEqual(tour.state, DONE, tour.message)
        self.assertEqual(tour.marks, [VISITED])
        # It turned back once within reach of it, without driving onto it.
        end = math.hypot(seen[0][0] - far[0], seen[0][1] - far[1])
        self.assertLess(end, 0.9)
        self.assertGreater(end, 0.4)
        self.assertGreater(len(trail), 5)
        self.assertFalse(session.navigating)

    def test_skips_viewpoints_it_cant_reach_or_stays_blocked_on(self) -> None:
        world = office_world()
        boxed = (3.5, 2.0)
        # Something nobody mapped, right on a viewpoint.
        world.add_box(*boxed, 0.5, 0.5, 1.0)
        lidar = SimLidar(world, MOUNT, points_per_frame=3000, seed=32)
        session, _ = _truth_session()
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        wall = (5.0, 1.5)  # inside the inner wall
        points = [(2.5, 3.5), wall, boxed, (4.0, 4.5)]

        def plan(planner, start, config, route=None):  # noqa: ANN001, ANN202
            return TourPlan(points, 1.0, 100, 10.0)

        # Without a route, so it may go anywhere on the map.
        tour = MapTour(
            session,
            TourConfig(blocked_skip=4.0, arrive_radius=0.15),
            plan=plan,
            run=_in_place,
            route=np.zeros((0, 2)),
        )
        tour.start()
        trail = _run_tour(session, tour, lidar, base, 3000)
        self.assertEqual(tour.state, DONE, tour.message)
        self.assertEqual(tour.marks, [VISITED, SKIPPED, SKIPPED, VISITED])
        st = tour.status()
        self.assertEqual((st["done"], st["skipped"]), (2, 2))
        self.assertEqual(
            st["notes"][0], "Skipped viewpoint 2: the robot can't reach it."
        )
        self.assertTrue(st["notes"][1].startswith("Skipped viewpoint 3: "))
        self.assertEqual(
            tour.message, "Done. Visited 2 of 4 viewpoints. Back at the start."
        )
        self.assertLess(np.min(np.hypot(trail[:, 0] - 4.0, trail[:, 1] - 4.5)), 0.2)
        self.assertFalse(tour.status()["onRoute"])

    def test_stop_halts_the_drive(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=33)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        tour.start()
        _run_tour(session, tour, lidar, base, 30)
        self.assertTrue(session.navigating)
        self.assertTrue(tour.stop("Tour stopped."))
        self.assertEqual((tour.state, tour.message), (STOPPED, "Tour stopped."))
        self.assertFalse(session.navigating)
        self.assertEqual(session._cmd, (0.0, 0.0, 0.0))
        self.assertIsNone(tour.status()["next"])
        # Stopping again does nothing, and later fixes don't start it again.
        self.assertFalse(tour.stop("Again."))
        session.follow(_truth_fix(lidar, base.pose, 3.1), now=3.1)
        self.assertFalse(tour.step())
        self.assertFalse(session.navigating)

    def test_a_stop_from_elsewhere_ends_the_tour(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=34)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        tour.start()
        _run_tour(session, tour, lidar, base, 20)
        session.cancel("Stopped.")
        session.follow(_truth_fix(lidar, base.pose, 2.1), now=2.1)
        self.assertTrue(tour.step())
        self.assertEqual((tour.state, tour.message), (STOPPED, "Stopped."))

    def test_manual_drive_takes_over_even_while_planning(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=35)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)

        # Driving: the operator's controls stop the tour and the drive.
        tour = MapTour(session, run=_in_place)
        pilot = _MapAutopilot(session)
        pilot.tour = tour
        tour.start()
        _run_tour(session, tour, lidar, base, 20)
        self.assertTrue(session.navigating)
        pilot.take_over("Stopped: you took over the controls.")
        self.assertEqual(tour.state, STOPPED)
        self.assertEqual(tour.message, "Stopped: you took over the controls.")
        self.assertFalse(session.navigating)

        # Still planning: the plan that comes in later doesn't drive.
        held = []
        tour = MapTour(session, run=held.append)
        pilot.tour = tour
        tour.start()
        pilot.take_over("Stopped: you took over the controls.")
        held[0]()
        session.follow(_truth_fix(lidar, base.pose, 5.0), now=5.0)
        self.assertFalse(tour.step())
        self.assertEqual(tour.state, STOPPED)
        self.assertFalse(session.navigating)

    def test_a_tour_needs_the_robot_on_the_map(self) -> None:
        session, _ = _truth_session()
        tour = MapTour(session, run=_in_place)
        with self.assertRaises(RuntimeError):
            tour.start()

    def test_a_planning_failure_ends_the_tour(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=36)
        session.follow(_truth_fix(lidar, START, 0.0), now=0.0)

        def broken(planner, start, config, route=None):  # noqa: ANN001, ANN202
            raise ValueError("no floor")

        tour = MapTour(session, plan=broken, run=_in_place)
        tour.start()
        self.assertTrue(tour.step())
        self.assertEqual(tour.state, STOPPED)
        self.assertEqual(tour.message, "Couldn't plan the tour: no floor")

        # Nothing left to see: done at once.
        tour = MapTour(
            session,
            plan=lambda planner, start, config, route=None: TourPlan([], 1.0, 10, 0.0),
            run=_in_place,
        )
        tour.start()
        tour.step()
        self.assertEqual(tour.state, DONE)
        self.assertFalse(session.navigating)


def _near_route(route: np.ndarray, x: float, y: float) -> float:
    return float(np.min(np.hypot(route[:, 0] - x, route[:, 1] - y)))


class MapRouteTest(_TempHome):
    def test_the_route_is_saved_with_the_map_and_who_drove_it(self) -> None:
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=50)
        builder = MapBuilder(MapConfig(loop_closure=False))
        poses = [Pose2D(1.5 + 0.1 * k, 3.5, 0.0) for k in range(20)]
        for k, p in enumerate(poses):
            builder.add(p.matrix(), _base_scan(lidar, p, k * 0.1))
        builder.build("hall").save()
        saved = Map.load("hall")
        self.assertEqual(len(saved.trajectory), 20)
        self.assertTrue((saved.sources() == BY_HAND).all())
        np.testing.assert_allclose(
            saved.route(), [(p.x, p.y) for p in poses], atol=1e-5
        )

        # An update: driven by hand, then by the robot (a tour). Both are kept,
        # and the route is the part driven by hand.
        update = MapBuilder(MapConfig(loop_closure=False), base=saved)
        more = [Pose2D(3.5, 3.5 - 0.1 * k, -math.pi / 2) for k in range(10)]
        for k, p in enumerate(more):
            source = BY_HAND if k < 5 else BY_ROBOT
            update.add(p.matrix(), _base_scan(lidar, p, 3.0 + k * 0.1), source)
        update.build("hall").save()
        after = Map.load("hall")
        self.assertEqual(len(after.trajectory), 30)
        self.assertEqual(after.sources().tolist(), [BY_HAND] * 25 + [BY_ROBOT] * 5)
        self.assertEqual(len(after.route()), 25)

    def test_a_map_saved_without_who_drove_it_counts_it_all_as_route(
        self,
    ) -> None:
        nav_map = truth_map()
        nav_map.trajectory_source = None
        old = Map(
            "old",
            nav_map.cloud,
            nav_map.grid,
            nav_map.trajectory,
            nav_map.config,
            nav_map.created,
        )
        old.save()
        # As an older version wrote it: no trajectory_source in map.npz.
        path = old.save() / "map.npz"
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files if k != "trajectory_source"}
        np.savez_compressed(path, **arrays)
        loaded = Map.load("old")
        self.assertIsNone(loaded.trajectory_source)
        self.assertEqual(len(loaded.route()), len(nav_map.trajectory))


class TourRouteTest(_TempHome):
    def test_viewpoints_are_on_the_route_and_paths_keep_to_it(self) -> None:
        nav_map = truth_map()
        route = nav_map.route()
        planner = Planner(nav_map.grid)
        start = (START.x, START.y)
        cfg = TourConfig()
        corridor = route_corridor(planner, route, start, cfg)
        planner.set_allowed(corridor)
        plan = plan_tour(planner, start, cfg, route=route)
        self.assertGreaterEqual(len(plan.viewpoints), 2)
        self.assertGreater(plan.coverage, cfg.coverage - 0.05)
        for x, y in plan.viewpoints:
            self.assertLess(_near_route(route, x, y), 0.1, (x, y))
        # A path to each keeps to the corridor.
        for goal in plan.viewpoints:
            path = np.asarray(planner.plan(start, goal))
            for x, y in path:
                self.assertLess(_near_route(route, x, y), cfg.route_width + 0.08)
        # The whole-map tour goes to the top of the rooms, off the route.
        free = plan_tour(Planner(nav_map.grid), start, cfg)
        self.assertTrue(any(_near_route(route, x, y) > 1.0 for x, y in free.viewpoints))

    def test_a_route_through_part_of_the_map_keeps_the_tour_there(self) -> None:
        nav_map = truth_map()
        # Only the first room was driven by hand.
        route = nav_map.route()
        route = route[route[:, 0] < 4.0]
        planner = Planner(nav_map.grid)
        planner.set_allowed(route_corridor(planner, route, (START.x, START.y)))
        plan = plan_tour(planner, (START.x, START.y), route=route)
        self.assertGreaterEqual(len(plan.viewpoints), 1)
        self.assertTrue(all(x < 4.4 for x, _ in plan.viewpoints))
        # The second room can't be planned to.
        from almond_axol.nav.planner import NoPath

        with self.assertRaises(NoPath):
            planner.plan((START.x, START.y), (7.0, 3.5))
        planner.set_allowed(None)
        self.assertGreater(len(planner.plan((START.x, START.y), (7.0, 3.5))), 1)

    def test_a_robot_far_from_the_route_says_so(self) -> None:
        nav_map = truth_map()
        planner = Planner(nav_map.grid)
        with self.assertRaises(OffRoute) as caught:
            route_corridor(planner, nav_map.route(), (3.0, 6.0))
        self.assertIn("Drive it back onto that route", str(caught.exception))

    def test_a_tour_off_the_route_stops_before_it_drives(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=51)
        far = Pose2D(3.0, 6.0, 0.0)
        session.follow(_truth_fix(lidar, far, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        with self.assertRaises(OffRoute):
            tour.start()
        self.assertIsNone(session.planner.allowed)
        self.assertFalse(session.navigating)

    def test_the_drive_keeps_to_the_route_and_comes_back(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=52)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        route = tour.route
        self.assertTrue(tour.on_route)
        tour.start()
        self.assertIsNotNone(session.planner.allowed)
        states = []

        def note(k):  # noqa: ANN001, ANN202
            states.append(tour.state)

        trail = _run_tour(session, tour, lidar, base, 4000, on_step=note)
        self.assertEqual(tour.state, DONE, tour.message)
        self.assertIn(RETURNING, states)
        self.assertTrue(tour.message.endswith("Back at the start."))
        gaps = [_near_route(route, x, y) for x, y in trail]
        self.assertLess(max(gaps), tour.config.route_width + 0.15)
        # Never near the top of either room.
        self.assertLess(max(trail[:, 1]), 4.2)
        self.assertIsNone(session.planner.allowed)

    def test_a_drive_back_that_fails_says_where_the_robot_is(self) -> None:
        session, _ = _truth_session()
        world = office_world()
        lidar = SimLidar(world, MOUNT, points_per_frame=3000, seed=53)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        there = (START.x + 2.5, START.y)

        def plan(planner, start, config, route=None):  # noqa: ANN001, ANN202
            return TourPlan([there], 1.0, 100, 2.5)

        tour = MapTour(
            session,
            TourConfig(arrive_radius=0.2, home_tries=1, blocked_skip=2.0),
            plan=plan,
            run=_in_place,
        )
        tour.start()
        walled = []

        def wall_home(k):  # noqa: ANN001, ANN202
            # Once on the way back, something nobody mapped walls the start off.
            if tour.state == RETURNING and not walled:
                world.add_box(START.x + 1.0, 3.5, 0.3, 7.0, 1.0)
                walled.append(k)

        _run_tour(session, tour, lidar, base, 3000, on_step=wall_home)
        self.assertTrue(walled)
        self.assertEqual(tour.state, STOPPED, tour.message)
        self.assertTrue(
            tour.message.startswith("Couldn't drive back to the start: "),
            tour.message,
        )
        self.assertRegex(tour.message, r"It stopped \d+\.\d m from it\. ")
        self.assertTrue(tour.message.endswith("or drive it back by hand."))
        self.assertFalse(session.navigating)
        self.assertTrue(tour.status()["canReturn"])
        self.assertIsNone(session.planner.allowed)

    def test_return_to_start_after_a_stop(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=54)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        self.assertFalse(tour.go_back())
        tour.start()
        _run_tour(session, tour, lidar, base, 60)
        self.assertTrue(tour.stop("Tour stopped."))
        self.assertTrue(tour.status()["canReturn"])
        self.assertIsNone(session.planner.allowed)
        self.assertTrue(tour.go_back())
        self.assertEqual(tour.state, RETURNING)
        self.assertIsNotNone(session.planner.allowed)
        _run_tour(session, tour, lidar, base, 1500)
        self.assertEqual(tour.state, DONE, tour.message)
        self.assertEqual(tour.message, "Back at the start.")
        self.assertLess(math.hypot(base.pose.x - START.x, base.pose.y - START.y), 0.4)
        self.assertFalse(tour.status()["canReturn"])
        self.assertFalse(tour.go_back())

    def test_the_corridor_follows_a_planner_the_session_swaps_in(self) -> None:
        session, _ = _truth_session()
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=55)
        base = SimBase(START)
        session.follow(_truth_fix(lidar, base.pose, 0.0), now=0.0)
        tour = MapTour(session, run=_in_place)
        tour.start()
        tour.step()
        old = session.planner
        session.planner = Planner(session.map.grid, session.config.planner)
        tour.step()
        self.assertIsNone(old.allowed)
        self.assertIsNotNone(session.planner.allowed)
        tour.stop()
        self.assertIsNone(session.planner.allowed)

    def test_a_short_drive_by_hand_before_the_tour_isnt_a_route(self) -> None:
        session, _ = _truth_session()
        tour = MapTour(session, run=_in_place, route=np.zeros((0, 2)))
        tour.add_route(np.array([[1.5, 3.5], [1.52, 3.5], [1.53, 3.51]]))
        self.assertFalse(tour.on_route)
        tour.add_route(np.array([[1.5 + 0.1 * k, 3.5] for k in range(10)]))
        self.assertTrue(tour.on_route)
