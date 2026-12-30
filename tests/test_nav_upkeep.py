"""Keeping a saved map up to date while navigating (nav/upkeep.py), in simulation.

The sim office changes between visits: a box moves, a box appears for one
visit only, scans come with a weak fix. Over repeated visits the map must
take the lasting changes and nothing else, and localization must stay
accurate against the sim's ground truth.
"""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from almond_axol.lidar.config import pose_matrix
from almond_axol.nav.geometry import Pose2D, planar_matrix, pose2d
from almond_axol.nav.localization import OK, WEAK, Fix, Localizer
from almond_axol.nav.mapping import (
    map_path,
    OCCUPIED,
    Map,
    MapBuilder,
    MapChanges,
)
from almond_axol.nav.odometry import LidarOdometry
from almond_axol.nav.session import IDLE, NavSession
from almond_axol.nav.sim import SimLidar, office_route, office_world
from almond_axol.nav.upkeep import (
    MapUpkeep,
    UpkeepConfig,
    backup_map,
    last_change,
    map_history,
    map_versions,
    restore_map,
    upkeep_enabled,
)
from almond_axol.nav.waypoints import NavWaypoints

MOUNT = pose_matrix(0.2, 0.0, 0.9, 0.0, 0.0, 0.0)
START = Pose2D(1.5, 3.5, 0.0)
T0 = planar_matrix(START.x, START.y, START.yaw)
BOX_A = (3.0, 4.6)  # on the saved map, then moved away
BOX_B = (2.6, 2.3)  # where it went
BOX_C = (3.6, 2.4)  # there for one visit only
VISIT_GAP = 360.0  # seconds between visits (the upkeep's clock)


def world_to_map(p: Pose2D) -> Pose2D:
    return pose2d(np.linalg.inv(T0) @ p.matrix())


def world(*boxes: tuple[float, float]):  # noqa: ANN201
    w = office_world()
    for b in boxes:
        w.add_box(*b, 0.5, 0.5, 1.0)
    return w


_BASE: Map | None = None


def base_map() -> Map:
    """A map of the office with box A, built once for the module."""
    global _BASE
    if _BASE is None:
        lidar = SimLidar(world(BOX_A), MOUNT, points_per_frame=4000, seed=3)
        odo = LidarOdometry(MOUNT)
        builder = MapBuilder()
        for k, p in enumerate(office_route(step=0.08)):
            r = odo.update(lidar.scan(p, k * 0.1))
            builder.add(r.pose, r.points)
        _BASE = builder.build("lab")
    return Map(
        _BASE.name,
        _BASE.cloud.copy(),
        type(_BASE.grid)(
            _BASE.grid.data.copy(),
            _BASE.grid.resolution,
            _BASE.grid.origin_x,
            _BASE.grid.origin_y,
        ),
        _BASE.trajectory.copy(),
        _BASE.config,
        _BASE.created,
        list(_BASE.keyframes),
    )


def route(step: float = 0.04) -> list[Pose2D]:
    """Down the first room's corridor and back (a visit)."""
    a, b = START, Pose2D(4.2, 3.5, 0.0)
    n = int(math.hypot(b.x - a.x, b.y - a.y) / step)
    out = [Pose2D(a.x + (b.x - a.x) * i / n, a.y, 0.0) for i in range(n)]
    out += [Pose2D(b.x, b.y, math.pi * i / 30) for i in range(31)]
    out += [Pose2D(b.x + (a.x - b.x) * i / n, a.y, math.pi) for i in range(n)]
    out += [Pose2D(a.x, a.y, math.pi + math.pi * i / 30) for i in range(31)]
    return out


def box_cells(m: Map, centre: tuple[float, float]) -> list[int]:
    """The grid at the middle of each face of a 0.5 m box."""
    cx, cy = centre
    out = []
    for dx, dy in ((-0.24, 0), (0.24, 0), (0, -0.24), (0, 0.24)):
        p = world_to_map(Pose2D(cx + dx, cy + dy, 0.0))
        out.append(m.grid.value_at(p.x, p.y))
    return out


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


def drive(
    up: MapUpkeep | None,
    nav_map: Map,
    w,  # noqa: ANN001 - World
    clock: Clock,
    seed: int,
    *,
    spoil=None,  # noqa: ANN001 - Callable[[Fix], Fix]
) -> dict[str, float]:
    """One visit: localize along :func:`route` and offer each fix.

    Returns the pose error against the sim's ground truth (m) and the mean
    match ratio.
    """
    lidar = SimLidar(w, MOUNT, points_per_frame=4000, seed=seed)
    loc = Localizer(nav_map, MOUNT)
    start = clock.t
    errors, matches = [], []
    for k, p in enumerate(route()):
        scan = lidar.scan(p, k * 0.1)
        fix = (
            loc.initialize(scan, guess=Pose2D(0.0, 0.0, 0.0))
            if k == 0
            else loc.update(scan)
        )
        clock.t = start + k * 0.1
        truth = world_to_map(p)
        errors.append(math.hypot(fix.pose[0, 3] - truth.x, fix.pose[1, 3] - truth.y))
        matches.append(fix.match_ratio)
        if up is not None:
            up.offer(spoil(fix) if spoil is not None else fix)
    clock.t += VISIT_GAP
    return {
        "error_mean": float(np.mean(errors)),
        "error_max": float(np.max(errors)),
        "match": float(np.mean(matches)),
    }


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


class MovedBoxTest(_TempHome):
    def test_the_map_takes_a_moved_box_over_visits_and_stays_accurate(self) -> None:
        m = base_map()
        m.save()
        wps = NavWaypoints.load("lab")
        wps.set("bench", Pose2D(1.0, 0.5, 0.3))
        wps.save()
        saved = Map.load("lab")
        self.assertIn(OCCUPIED, box_cells(saved, BOX_A))
        self.assertNotIn(OCCUPIED, box_cells(saved, BOX_B))
        clock = Clock()
        up = MapUpkeep(saved, MOUNT, clock=clock)
        now = world(BOX_B)  # box A moved to B

        before = drive(up, saved, now, clock, seed=10)
        self.assertGreater(up.counts.get("used", 0), 15, up.counts)
        drive(up, saved, now, clock, seed=11)
        # Two visits aren't enough.
        self.assertIsNone(up.build())
        self.assertEqual(up.pending(), (0, 0))
        drive(up, saved, now, clock, seed=12)
        up.finish()
        added, removed = up.pending()
        self.assertGreater(added, 0)
        self.assertGreater(removed, 0)

        result = up.build()
        self.assertIsNotNone(result)
        backup = up.commit(result)
        print(
            f"\nmoved box: {result.added} cells added, {result.removed} removed; "
            f"scan match {result.match_before:.3f} -> {result.match_after:.3f}"
        )
        updated = Map.load("lab")
        self.assertNotIn(OCCUPIED, box_cells(updated, BOX_A))
        self.assertIn(OCCUPIED, box_cells(updated, BOX_B))
        # Nothing else changed: only cells near the two boxes.
        changed = np.argwhere(updated.grid.data != saved.grid.data)
        xy = np.stack(updated.grid.to_world(changed[:, 0], changed[:, 1]), axis=1)
        near = np.zeros(len(xy), bool)
        for box in (BOX_A, BOX_B):
            c = world_to_map(Pose2D(*box, 0.0))
            near |= np.hypot(xy[:, 0] - c.x, xy[:, 1] - c.y) < 0.5
        self.assertTrue(near.all(), xy[~near])
        # The same frame, grid and waypoints.
        self.assertEqual(updated.grid.shape, saved.grid.shape)
        self.assertEqual(
            (updated.grid.origin_x, updated.grid.origin_y),
            (saved.grid.origin_x, saved.grid.origin_y),
        )
        self.assertEqual(
            NavWaypoints.load("lab").get("bench").pose, Pose2D(1.0, 0.5, 0.3)
        )
        # The old version is kept and listed.
        self.assertEqual(map_versions("lab"), [backup])
        last = last_change("lab")
        self.assertEqual(
            (last["added"], last["removed"]), (result.added, result.removed)
        )
        self.assertTrue(last["canUndo"])

        # Localization against ground truth, on the old map and the new one.
        after = drive(None, updated, now, Clock(), seed=13)
        print(
            f"pose error on the old map: mean {before['error_mean'] * 1000:.1f} mm, "
            f"max {before['error_max'] * 1000:.1f} mm, match {before['match']:.3f}; "
            f"on the updated map: mean {after['error_mean'] * 1000:.1f} mm, "
            f"max {after['error_max'] * 1000:.1f} mm, match {after['match']:.3f}"
        )
        self.assertLess(after["error_max"], 0.03)
        self.assertLess(after["error_mean"], before["error_mean"] + 0.005)
        self.assertGreaterEqual(after["match"], before["match"] - 0.005)

        # Undo puts the old map back.
        restore_map("lab", backup)
        back = Map.load("lab")
        np.testing.assert_array_equal(back.grid.data, saved.grid.data)
        self.assertEqual(map_history("lab")[-1]["kind"], "restore")
        self.assertFalse(last_change("lab")["canUndo"])


class UnconfirmedRetryTest(_TempHome):
    def test_a_parked_robot_does_not_rebuild_an_update_the_scans_did_not_confirm(
        self,
    ) -> None:
        m = base_map()
        m.save()
        saved = Map.load("lab")
        clock = Clock()
        up = MapUpkeep(saved, MOUNT, clock=clock)
        now = world(BOX_B)
        for seed in (10, 11, 12):
            drive(up, saved, now, clock, seed=seed)
        up.finish()
        self.assertTrue(up.ready())
        # The scans didn't confirm it: the same confirmed cells with no
        # travel since are not tried again.
        add, rem = up.layer.confirmed()
        up._unconfirmed = up._attempt_key(add, rem)
        self.assertFalse(up.ready())
        # Driving on (10 cm counted) makes it worth another try.
        up.travel += 0.1
        self.assertTrue(up.ready())


class NoChangeTest(_TempHome):
    def test_a_box_seen_on_one_visit_changes_nothing(self) -> None:
        m = base_map()
        clock = Clock()
        up = MapUpkeep(m, MOUNT, clock=clock, store=False)
        drive(up, m, world(BOX_A, BOX_C), clock, seed=20)
        drive(up, m, world(BOX_A), clock, seed=21)
        drive(up, m, world(BOX_A), clock, seed=22)
        drive(up, m, world(BOX_A), clock, seed=23)
        up.finish()
        self.assertEqual(up.pending(), (0, 0))
        self.assertIsNone(up.build())
        print(f"\none-visit box: pending {up.pending()}, counts {up.counts}")

    def test_a_box_that_comes_and_goes_starts_the_count_over(self) -> None:
        m = base_map()
        clock = Clock()
        up = MapUpkeep(m, MOUNT, clock=clock, store=False)
        drive(up, m, world(BOX_A, BOX_C), clock, seed=30)
        drive(up, m, world(BOX_A, BOX_C), clock, seed=31)
        drive(up, m, world(BOX_A), clock, seed=32)
        drive(up, m, world(BOX_A, BOX_C), clock, seed=33)
        up.finish()
        self.assertEqual(up.pending(), (0, 0))
        self.assertIsNone(up.build())

    def test_scans_with_a_weak_fix_are_never_used(self) -> None:
        m = base_map()
        clock = Clock()
        up = MapUpkeep(m, MOUNT, clock=clock, store=False)

        def off(fix: Fix) -> Fix:
            # Placed 30 cm off with a weak match: the localizer can't vouch
            # for this pose.
            pose = planar_matrix(0.3, 0.0, 0.0) @ fix.pose
            return Fix(fix.stamp, pose, WEAK, 0.5, fix.odometry, 0.3, 0.02)

        def unsure(fix: Fix) -> Fix:
            # Called ok, but its own match disagrees with the pose.
            return Fix(fix.stamp, fix.pose, OK, fix.match_ratio, fix.odometry, 0.12, 0)

        for spoil in (off, unsure, off):
            drive(up, m, world(BOX_B), clock, seed=40, spoil=spoil)
        up.finish()
        self.assertEqual(up.counts.get("used", 0), 0, up.counts)
        self.assertEqual(int(up.layer.add_visits.sum() + up.layer.rem_visits.sum()), 0)
        self.assertEqual(len(up.scans), 0)
        self.assertIsNone(up.build())
        print(f"\nweak fixes: counts {up.counts}")

    def test_a_parked_robot_makes_one_visit(self) -> None:
        # Parked facing box B for half an hour, with the view blocked now and
        # then: the robot didn't come back, so it is one visit.
        m = base_map()
        clock = Clock()
        cfg = UpkeepConfig(every=0.0, settle_frames=1)
        up = MapUpkeep(m, MOUNT, cfg, clock=clock, store=False)
        lidar = SimLidar(world(BOX_B), MOUNT, points_per_frame=6000, seed=50)
        loc = Localizer(m, MOUNT)
        spot = Pose2D(1.6, 3.4, -0.6)
        for k in range(120):
            scan = lidar.scan(spot, k * 0.1)
            # The office looks alike turned around, so it says which way.
            fix = (
                loc.initialize(scan, guess=world_to_map(spot))
                if k == 0
                else loc.update(scan)
            )
            # Seen in bursts of a minute, two minutes apart.
            clock.t = 1_000_000.0 + (k // 20) * 180.0 + (k % 20) * 3.0
            up.offer(fix)
        up.finish()
        self.assertGreater(up.counts.get("used", 0), 100)
        self.assertLessEqual(int(up.layer.add_visits.max()), 1)
        self.assertEqual(up.pending(), (0, 0))


class LimitedUpdateTest(unittest.TestCase):
    def test_only_the_cells_allowed_change(self) -> None:
        m = base_map()
        lidar = SimLidar(world(BOX_B), MOUNT, points_per_frame=6000, seed=60)
        loc = Localizer(m, MOUNT)
        nothing = np.zeros(m.grid.shape, bool)
        open_ = MapBuilder(base=m)
        shut = MapBuilder(base=m, limit=MapChanges(nothing, nothing))
        for k, p in enumerate(route()):
            scan = lidar.scan(p, k * 0.1)
            fix = loc.initialize(scan) if k == 0 else loc.update(scan)
            open_.add(fix.pose, fix.odometry.points)
            shut.add(fix.pose, fix.odometry.points)
        # The open update moves the box; the limited one changes nothing.
        self.assertIn(OCCUPIED, box_cells(open_.build("lab"), BOX_B))
        same = shut.build("lab")
        np.testing.assert_array_equal(same.grid.data, m.grid.data)
        self.assertEqual(len(same.cloud), len(m.cloud))


class VersionsTest(_TempHome):
    def test_keeps_a_bounded_number_of_versions_and_restores_one(self) -> None:
        m = base_map()
        m.save()
        ids = []
        for k in range(4):
            ids.append(backup_map("lab", keep=2))
            m.grid.data[0, k] = OCCUPIED
            m.save()
        self.assertEqual(map_versions("lab"), ids[-2:][::-1])
        restore_map("lab", ids[-1], keep=2)
        back = Map.load("lab")
        self.assertEqual(int(back.grid.data[0, 2]), OCCUPIED)
        self.assertNotEqual(int(back.grid.data[0, 3]), OCCUPIED)
        self.assertLessEqual(len(map_versions("lab")), 2)
        with self.assertRaises(FileNotFoundError):
            restore_map("lab", "19700101-000000")

    def test_new_versions_sort_newest_even_within_one_second(self) -> None:
        m = base_map()
        m.save()
        stamp = "20261211-140503"
        with patch("almond_axol.nav.upkeep.datetime") as dt:
            dt.now.return_value.strftime.return_value = stamp
            ids = [backup_map("lab", keep=3) for _ in range(12)]
        self.assertEqual(len(set(ids)), 12)
        self.assertEqual(map_versions("lab"), ids[-3:][::-1])
        self.assertEqual(ids[-1], f"{stamp}-12")
        # A clock that stepped back still makes a newer version.
        with patch("almond_axol.nav.upkeep.datetime") as dt:
            dt.now.return_value.strftime.return_value = "20200101-000000"
            back = backup_map("lab", keep=3)
        self.assertEqual(map_versions("lab")[0], back)

    def test_the_setting_is_off_unless_turned_on(self) -> None:
        def store(values: dict) -> SimpleNamespace:
            return SimpleNamespace(snapshot=lambda: {"values": values})

        self.assertFalse(upkeep_enabled(store({})))
        self.assertTrue(upkeep_enabled(store({"nav.map_upkeep": True})))
        self.assertFalse(upkeep_enabled(store({"nav.map_upkeep": False})))


class SessionUpkeepTest(_TempHome):
    def test_applies_when_parked_and_switches_maps_without_a_jump(self) -> None:
        m = base_map()
        m.save()
        saved = Map.load("lab")
        clock = Clock()
        up = MapUpkeep(saved, MOUNT, clock=clock)
        session = NavSession(saved, MOUNT, initial_pose=Pose2D(0, 0, 0), upkeep=up)
        lidar = SimLidar(world(BOX_B), MOUNT, points_per_frame=6000, seed=70)
        t = 0.0
        for _visit in range(3):
            start = clock.t
            for k, p in enumerate(route()):
                clock.t = start + k * 0.1
                session.step(lidar.scan(p, t), now=t)
                t += 0.1
            clock.t += VISIT_GAP
        self.assertEqual(session.map_version, 0)
        # Parked: the visits end, and once it has been still a while, the
        # confirmed changes are applied on a thread.
        poses = []
        for _ in range(400):
            clock.t += 0.5
            session.step(lidar.scan(START, t), now=t)
            poses.append(session.fix.pose.copy())
            t += 0.1
            session.wait_for_upkeep()
            if session.map_version:
                break
        self.assertEqual(session.map_version, 1, session.map_upkeep_status())
        self.assertIs(session.localizer.map, session.map)
        self.assertNotIn(OCCUPIED, box_cells(session.map, BOX_A))
        self.assertIn(OCCUPIED, box_cells(session.map, BOX_B))
        self.assertIn(OCCUPIED, box_cells(Map.load("lab"), BOX_B))
        # The pose carries on: no jump when the map switched.
        for _ in range(10):
            session.step(lidar.scan(START, t), now=t)
            poses.append(session.fix.pose.copy())
            t += 0.1
        steps = [np.hypot(*(b[:2, 3] - a[:2, 3])) for a, b in zip(poses, poses[1:])]
        self.assertLess(max(steps[-15:]), 0.01)
        self.assertEqual(session.status().state, IDLE)
        status = session.status().map_upkeep
        self.assertTrue(status["last"]["canUndo"])
        print(f"\nsession: {status}")

        # Undo: the old map comes back the same way.
        session.undo_map_change()
        session.wait_for_upkeep()
        session.step(lidar.scan(START, t), now=t)
        self.assertEqual(session.map_version, 2)
        np.testing.assert_array_equal(session.map.grid.data, saved.grid.data)
        with self.assertRaises(RuntimeError):
            session.undo_map_change()

        # Another session (Find robot starts one) saved the map after this one
        # had loaded it: this one goes on from that version.
        newer = Map.load("lab")
        newer.created += 5.0
        newer.save(map_path("lab"))
        ours = SimpleNamespace(map=session.map, added=1, removed=0)
        session.upkeep.build = lambda: ours
        session._run_upkeep(session._apply_map_changes)  # noqa: SLF001
        session.wait_for_upkeep()
        session.step(lidar.scan(START, t), now=t)
        self.assertEqual(session.map_version, 3)
        self.assertAlmostEqual(session.map.created, newer.created, places=3)
        self.assertIs(session.upkeep.map, session.map)
        self.assertIsNone(session.map_upkeep_status()["error"])


if __name__ == "__main__":
    unittest.main()
