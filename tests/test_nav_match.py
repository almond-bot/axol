"""Finding the robot on a saved map: one bar for a match, no pose taken from a
room turned around, and looking again until the robot is found.

The room looks the same turned by 180 degrees but for some furniture, as many
offices do. Maps are built from true poses, so the map frame is the world.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from almond_axol.lidar.config import pose_matrix
from almond_axol.lidar.stream import LidarFrame
from almond_axol.nav.geometry import Pose2D, planar_matrix, transform_points
from almond_axol.nav.localization import (
    INITIALIZING,
    LOST,
    MATCH_MARGIN,
    MATCH_RATIO,
    OK,
    WEAK,
    Fix,
    Localizer,
    LocalizerConfig,
    Match,
    find_map,
    load_last_pose,
)
from almond_axol.nav.mapping import Map, MapBuilder, MapConfig
from almond_axol.nav.odometry import LidarOdometry, OdometryConfig
from almond_axol.nav.session import (
    IDLE,
    LOCALIZING,
    NOT_LOCALIZED,
    STOPPED,
    NavConfig,
    NavSession,
)
from almond_axol.nav.sim import SimLidar, Wall, World

MOUNT = pose_matrix(0.0, 0.0, 0.9, 0.0, 0.0, 0.0)
# Where the robot stands in most tests, and the same spot turned around.
HERE = Pose2D(2.0, -0.4, -1.46)
TURNED = Pose2D(-2.0, 0.4, -1.46 + math.pi)


def room(clue: bool = True) -> World:
    """A 12 m x 6 m office, the same turned by 180 degrees but for ``clue``:
    a row of cabinets, a partition and a bench at the ends."""
    w = World()
    corners = [(-6, -3), (6, -3), (6, 3), (-6, 3)]
    for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1], strict=True):
        w.walls.append(Wall(x1, y1, x2, y2, 2.5))
    for s in (1, -1):
        w.walls.append(Wall(s * 1.0, s * 3.0, s * 1.0, s * 1.7, 2.5))
        w.add_box(s * 3.5, s * 1.8, 1.6, 0.8, 0.75)
        w.add_box(s * 4.8, -s * 2.0, 0.8, 1.2, 1.2)
    if clue:
        w.add_box(5.6, 0.6, 0.6, 2.4, 1.9)
        w.add_box(-3.2, -2.6, 2.0, 0.6, 1.5)
        w.walls.append(Wall(-4.4, -3.0, -4.4, -1.0, 2.5))
        w.add_box(0.2, 2.3, 1.2, 0.8, 1.9)
    return w


@cache
def room_map(clue: bool = True) -> Map:
    lidar = SimLidar(room(clue), MOUNT, points_per_frame=4000, seed=1)
    builder = MapBuilder(MapConfig(loop_closure=False))
    for k, x in enumerate(np.arange(-4.5, 4.6, 0.3)):
        pose = Pose2D(float(x), 0.0, 0.0)
        pts = transform_points(MOUNT, lidar.scan(pose, k * 0.1).xyz.astype(float))
        builder.add(pose.matrix(), pts)
    return builder.build("")


def with_people(world: World, at: Pose2D, bearings: list[float], away: float) -> World:
    """People standing ``away`` from ``at``, at these bearings (deg)."""
    for b in bearings:
        a = math.radians(b)
        x, y = at.x + away * math.cos(a), at.y + away * math.sin(a)
        world.add_box(x, y, 0.5, 0.5, 1.8)
    return world


def localizer(clue: bool = True, **config: object) -> Localizer:
    config = {"background": False, "threads": 2, **config}
    return Localizer(room_map(clue), MOUNT, LocalizerConfig(**config))


def close(pose: Pose2D, truth: Pose2D) -> bool:
    turn = abs(math.remainder(pose.yaw - truth.yaw, 2 * math.pi))
    return pose.distance_to(truth) < 0.1 and turn < math.radians(3)


def run(loc: Localizer, world: World, at: Pose2D, t0: float, frames: int) -> list[Fix]:
    """``frames`` scans of ``world`` from ``at``, ten a second from ``t0``."""
    lidar = SimLidar(world, MOUNT, points_per_frame=3000, seed=int(t0 * 10) + 2)
    return [loc.update(lidar.scan(at, t0 + k * 0.1)) for k in range(frames)]


def test_one_bar_decides_what_a_match_is() -> None:
    pose = np.eye(4)
    assert MATCH_RATIO == 0.80
    assert Match(pose, 0.80, 0.5).accepted
    assert not Match(pose, 0.79, 0.0).accepted
    # As good somewhere else: it can't tell which.
    assert not Match(pose, 0.82, 0.82 - MATCH_MARGIN / 2).accepted
    assert not Match(pose, 0.95, 0.94).accepted
    assert not Match(pose, 1.0, 0.995).accepted
    # A match that explains everything leads one that doesn't by less.
    assert Match(pose, 1.0, 0.97).accepted
    # The operator's word settles that, and nothing else.
    assert Match(pose, 0.95, 0.94, confirmed=True).accepted
    assert not Match(pose, 0.79, 0.0, confirmed=True).accepted
    # Seeing only what is right by the robot, which may be people.
    assert not Match(pose, 0.90, 0.0, near_only=True).accepted
    assert Match(pose, 0.96, 0.0, near_only=True).accepted


@pytest.mark.parametrize("guess", [HERE, TURNED, Pose2D(0.0, 0.0, 0.0)])
def test_people_by_the_robot_dont_turn_it_around(guess: Pose2D) -> None:
    world = with_people(room(), HERE, [20, 75, 140, 250, 310], 0.9)
    loc = localizer()
    loc.look(guess)
    fix = run(loc, world, HERE, 0.0, 10)[-1]
    assert fix.state == OK and fix.localized
    assert fix.match_ratio >= 0.9
    assert close(fix.pose2d, HERE)


def test_a_ring_of_people_is_not_a_room() -> None:
    """Seeing nothing but what is right by it takes a near-perfect match."""
    blocked = with_people(room(), HERE, list(range(0, 360, 20)), 1.0)
    lidar = SimLidar(blocked, MOUNT, points_per_frame=8000, seed=3)
    pts = transform_points(MOUNT, lidar.scan(HERE, 0.0).xyz.astype(float))
    match = localizer().search(pts, np.eye(4), HERE)
    assert match.near_only and not match.accepted
    open_view = SimLidar(room(), MOUNT, points_per_frame=8000, seed=3)
    pts = transform_points(MOUNT, open_view.scan(HERE, 0.0).xyz.astype(float))
    match = localizer().search(pts, np.eye(4), HERE)
    assert not match.near_only and match.accepted


def test_finds_the_right_way_round_all_over_the_room() -> None:
    loc = localizer()
    rng = np.random.default_rng(4)
    for k in range(6):
        at = Pose2D(
            float(rng.uniform(-4, 4)), float(rng.uniform(-0.8, 0.8)), 1.1 * k - 3.0
        )
        loc = localizer()
        loc.look(Pose2D(-at.x, -at.y, at.yaw + math.pi))
        fix = run(loc, room(), at, 0.0, 10)[-1]
        assert fix.localized and close(fix.pose2d, at), at


def test_two_places_alike_are_not_a_match_until_the_operator_says_which() -> None:
    world = room(clue=False)
    loc = localizer(clue=False)
    loc.look(HERE)
    fixes = run(loc, world, HERE, 0.0, 30)
    assert not any(f.localized for f in fixes)
    assert fixes[-1].state == INITIALIZING
    loc.set_pose(Pose2D(HERE.x + 0.3, HERE.y - 0.2, HERE.yaw + 0.2))
    fix = run(loc, world, HERE, 3.0, 1)[-1]
    assert fix.localized and close(fix.pose2d, HERE)


def test_keeps_looking_until_the_view_clears() -> None:
    """A ring of carts hides the room: no match, however long. Once they are
    gone the robot finds itself, with no button pressed."""
    blocked = with_people(room(), HERE, list(range(0, 360, 20)), 1.0)
    loc = localizer()
    searched: list[float] = []
    real = loc._start_search

    def spy(odo, *, wait: bool) -> None:  # noqa: ANN001
        searched.append(odo.stamp)
        real(odo, wait=wait)

    loc._start_search = spy
    # A search costs a second or so: skip through the wait, frame times do it.
    lidar = SimLidar(blocked, MOUNT, points_per_frame=3000, seed=2)
    for k in range(75):
        fix = loc.update(lidar.scan(HERE, k * 1.0))
        assert not fix.localized and fix.state == INITIALIZING
    waits = np.diff(searched)
    assert len(searched) >= 6
    assert waits[0] < 3.0 and waits.max() <= loc.config.search_wait_max + 1.0
    assert all(b >= a for a, b in zip(waits, waits[1:], strict=False))
    fixes = run(loc, room(), HERE, 75.0, 250)
    found = next(f for f in fixes if f.localized)
    assert found.match_ratio >= MATCH_RATIO and close(found.pose2d, HERE)
    count = len(searched)
    run(loc, room(), HERE, 100.0, 30)
    assert len(searched) == count  # found: it stops looking


def test_the_first_search_is_the_only_one_that_holds_up_the_frames() -> None:
    blocked = with_people(room(), HERE, list(range(0, 360, 20)), 1.0)
    loc = localizer(background=True)
    lidar = SimLidar(blocked, MOUNT, points_per_frame=3000, seed=2)
    for k in range(40):
        loc.update(lidar.scan(HERE, k * 1.0))
    assert loc._searching is not None
    loc.stop()
    loc._searching.result(30.0)
    # An answer nobody waits for any more is dropped.
    assert not loc.update(lidar.scan(HERE, 40.0)).localized


def test_a_tracked_pose_turned_around_is_put_right() -> None:
    loc = localizer()
    run(loc, room(), HERE, 0.0, 10)
    assert loc.state == OK
    # Tracking from the wrong end of the room.
    loc._place(TURNED)
    fixes = run(loc, room(), HERE, 1.0, 80)
    assert fixes[10].localized and fixes[10].match_ratio < MATCH_RATIO
    moved = [f for f in fixes if f.moved]
    assert len(moved) == 1
    # Not on one poor scan: after some seconds under the bar.
    assert moved[0].stamp >= 1.0 + loc.config.check_after - 0.2
    assert close(moved[0].pose2d, HERE) and close(fixes[-1].pose2d, HERE)


def test_people_walking_by_dont_lose_a_found_robot() -> None:
    loc = localizer()
    run(loc, room(), HERE, 0.0, 10)
    busy = with_people(room(), HERE, [20, 75, 140, 250, 310], 1.9)
    fixes = run(loc, busy, HERE, 1.0, 80)
    assert min(f.match_ratio for f in fixes) < MATCH_RATIO
    assert all(f.state in (OK, WEAK) and not f.moved for f in fixes)
    assert close(fixes[-1].pose2d, HERE)


def test_a_lost_robot_is_found_again_by_the_same_bar() -> None:
    loc = localizer()
    run(loc, room(), HERE, 0.0, 10)
    # Shut in, then a clear view again from where it was.
    boxed = World(walls=[], ceiling=3.0)
    boxed.add_box(HERE.x, HERE.y, 3.4, 3.4, 2.4)
    fixes = run(loc, boxed, HERE, 1.0, 15)
    assert fixes[-1].state == LOST and not fixes[-1].localized
    fixes = run(loc, room(), HERE, 3.0, 60)
    found = next(f for f in fixes if f.localized)
    assert found.match_ratio >= MATCH_RATIO and close(found.pose2d, HERE)


def test_find_map_takes_the_same_bar() -> None:
    lidar = SimLidar(room(), MOUNT, points_per_frame=12000, seed=3)
    pts = transform_points(MOUNT, lidar.scan(HERE, 0.0).xyz.astype(float))
    near = np.hypot(pts[:, 0], pts[:, 1]) < 0.3
    pts, level = pts[~near], np.eye(4)
    scores: dict[str, float] = {}
    maps = {"clear": room_map(), "alike": room_map(clue=False)}
    match = find_map(pts, level, MOUNT, ["clear"], load=maps.get, scores=scores)
    assert match is not None and match.match >= MATCH_RATIO
    assert scores == {"clear": match.match}
    # A fifth of the scan on things that aren't on the map: under the bar.
    rng = np.random.default_rng(0)
    clutter = np.c_[rng.uniform(1.6, 2.6, (6000, 2)), rng.uniform(0.4, 1.9, 6000)]
    crowded = np.concatenate([pts, clutter])
    assert find_map(crowded, level, MOUNT, ["clear"], load=maps.get) is None


def test_navigation_uses_no_pose_from_a_poor_match(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    nav_map = Map(**{**vars(room_map()), "name": "room"})
    loc = localizer()
    session = NavSession(
        nav_map, MOUNT, localizer=loc, config=NavConfig(stop_when_lost=True)
    )
    blocked = with_people(room(), HERE, list(range(0, 360, 20)), 1.0)
    lidar = SimLidar(blocked, MOUNT, points_per_frame=3000, seed=2)
    for k in range(9):
        session.step(lidar.scan(HERE, k * 0.1), now=k * 0.1)
    assert session.status().state == LOCALIZING
    for k in range(9, 40):
        session.step(lidar.scan(HERE, k * 0.1), now=k * 0.1)
    st = session.status()
    assert st.state == NOT_LOCALIZED and st.pose is None
    assert "Still looking" in st.message
    with pytest.raises(RuntimeError):
        session.add_waypoint("here")
    assert not session.preview(Pose2D(0.0, 0.0, 0.0)).ok
    session.goto([Pose2D(0.0, 0.0, 0.0)])
    session.step(lidar.scan(HERE, 4.0), now=4.0)
    assert not session.navigating and session.drive_command(4.0) is None
    assert load_last_pose("room") is None
    # The way clears: ready by itself.
    clear = SimLidar(room(), MOUNT, points_per_frame=3000, seed=5)
    for k in range(300):
        session.step(clear.scan(HERE, 5.0 + k * 0.1), now=5.0 + k * 0.1)
        if session.status().state == IDLE:
            break
    st = session.status()
    assert st.state == IDLE and close(st.pose, HERE)


def test_a_drive_stops_when_the_robot_was_somewhere_else() -> None:
    odometry = type("Odo", (), {"points": np.zeros((0, 3), np.float32)})()
    session = NavSession(room_map(), MOUNT, localizer=localizer())
    pose = planar_matrix(0.0, 0.0, 0.0)
    session.follow(Fix(0.0, pose, OK, 0.9, odometry), now=0.0)
    session.goto([Pose2D(2.0, 0.0, 0.0)])
    session.follow(Fix(0.1, TURNED.matrix(), OK, 0.9, odometry, moved=True), now=0.1)
    st = session.status()
    assert st.state == STOPPED and not session.navigating
    assert "another place on the map" in st.message


def _slice(frame: LidarFrame, middle: float, half: float = 25.0) -> LidarFrame:
    """The part of ``frame`` toward ``middle`` (deg): what is left of a scan
    when the computer was too busy to read most of its packets."""
    turn = np.degrees(np.arctan2(frame.xyz[:, 1], frame.xyz[:, 0]))
    keep = np.abs((turn - middle + 180) % 360 - 180) < half
    return replace(
        frame,
        xyz=frame.xyz[keep],
        reflectivity=frame.reflectivity[keep],
        tag=frame.tag[keep],
        times=frame.times[keep],
    )


def test_slices_of_scans_do_not_make_a_robot_standing_still_drive_off() -> None:
    lidar = SimLidar(room(), MOUNT, points_per_frame=8000, seed=1)
    odometry = LidarOdometry(MOUNT)
    # With every scan believed, this seed ends 6 m away.
    rng = np.random.default_rng(1)
    t = 0.0
    for _ in range(30):
        t += 0.1
        odometry.update(lidar.scan(HERE, t))
    for _ in range(40):
        t += 0.5
        part = _slice(lidar.scan(HERE, t), rng.uniform(-180, 180))
        assert not odometry.update(part).converged
        assert np.linalg.norm(odometry.pose[:2, 3]) < 0.02
    assert odometry.update(lidar.scan(HERE, t + 0.1)).converged
    assert np.linalg.norm(odometry.pose[:2, 3]) < 0.02


def test_a_scan_further_away_than_the_robot_can_go_is_not_believed() -> None:
    lidar = SimLidar(room(), MOUNT, points_per_frame=6000, seed=1)
    odometry = LidarOdometry(MOUNT, OdometryConfig(lost_frames=3))
    for k in range(10):
        odometry.update(lidar.scan(HERE, k * 0.1))
    here = odometry.pose.copy()
    here[0, 3] += 2.0  # as after a wrong registration
    odometry.pose = here
    # The scans still fit the local map where the robot is, 2 m back.
    for k in range(10, 13):
        assert not odometry.update(lidar.scan(HERE, k * 0.1)).converged
    # So it starts over from where it thinks it is, and tracks again.
    for k in range(13, 16):
        assert odometry.update(lidar.scan(HERE, k * 0.1)).converged
    assert np.linalg.norm(odometry.pose[:2, 3] - here[:2, 3]) < 0.05


def test_the_search_recovers_from_odometry_that_ran_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recorded on a robot: the match fell from 93% to 14% with the robot
    standing still, and no search found it until the operator pressed Find
    robot, which starts the odometry over."""
    loc = localizer()
    assert run(loc, room(), HERE, 0.0, 15)[-1].localized
    update, restart = loc.odometry.update, loc.odometry.restart
    off = {"by": 0.12}

    def runaway(*args: object, **kw: object) -> object:
        result = update(*args, **kw)
        # Sideways and round: the stacked scans are a smear.
        result.pose = result.pose @ planar_matrix(0.0, off["by"], off["by"] / 4)
        off["by"] += 0.12 if off["by"] else 0.0
        return result

    def fresh() -> None:
        off["by"] = 0.0
        restart()

    monkeypatch.setattr(loc.odometry, "update", runaway)
    monkeypatch.setattr(loc.odometry, "restart", fresh)
    fixes = run(loc, room(), HERE, 1.5, 120)
    assert any(f.state == LOST for f in fixes)
    assert fixes[-1].localized and close(fixes[-1].pose2d, HERE)
