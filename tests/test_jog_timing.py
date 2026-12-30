"""Timing of planned moves: jerk-limited, from rest to rest, round corners.

:mod:`almond_axol.kinematics.timing` on made-up ways, then the planner and
the page's controller on the sim robot: every planned trajectory keeps its
limits and end conditions, and the controller plays one smoothly whatever
its ticks do.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from almond_axol.kinematics.timing import (
    BLEND_RAD,
    MotionLimits,
    limits_for,
    measure,
    resample,
    retime,
)

RATE = 120.0
SPEED = 0.6
MIN_DURATION = 1.0
LIMITS = limits_for(SPEED, MIN_DURATION)
# Measured from 32-bit samples at 120 Hz, a limit reads this much over at
# most, and the rounding of the samples alone reads as this much
# acceleration (rad/s^2) and jerk (rad/s^3).
OVER = 1.02
NOISE_ACCELERATION = 0.005
NOISE_JERK = 0.5


def _straight(distance: float) -> np.ndarray:
    goal = np.zeros(14)
    goal[0], goal[3], goal[5] = distance, -distance / 2.0, distance / 3.0
    return np.array([np.zeros(14), goal])


def _corners() -> np.ndarray:
    """A way with two right-angle corners: 1 rad along each of three legs."""
    a = np.zeros(14)
    a[0] = 1.0
    b = a.copy()
    b[1] = 1.0
    c = b.copy()
    c[0], c[3] = 0.0, 0.7
    return np.array([np.zeros(14), a, b, c])


def _within(trajectory: np.ndarray, way: np.ndarray, limits: MotionLimits) -> None:
    m = measure(trajectory, RATE, way[0])
    assert m["velocity"] <= limits.velocity * OVER
    assert m["acceleration"] <= limits.acceleration * OVER + NOISE_ACCELERATION
    assert m["jerk"] <= limits.jerk * OVER + NOISE_JERK


def _starts_and_ends_at_rest(trajectory: np.ndarray, way: np.ndarray) -> None:
    """No velocity and no acceleration at either end: the first and last
    steps are a small share of the fastest one, and so are their changes."""
    q = np.vstack([way[:1], np.asarray(trajectory, np.float64)])
    step = np.abs(np.diff(q, axis=0)).max(axis=1)
    change = np.abs(np.diff(q, 2, axis=0)).max(axis=1)
    np.testing.assert_allclose(trajectory[-1], way[-1], atol=1e-6)
    assert step[0] <= 0.01 * step.max()
    assert step[-1] <= 0.01 * step.max()
    assert change[0] <= 0.1 * change.max()
    assert change[-1] <= 0.1 * change.max()


def test_the_limits_are_never_above_what_smoothstep_timing_allowed() -> None:
    for speed, shortest in ((0.6, 1.0), (0.2 * math.pi, 1.5), (0.3, 2.0)):
        limits = limits_for(speed, shortest)
        # A smoothstep's peak velocity, and its hardest start.
        assert limits.velocity == pytest.approx(1.5 * speed)
        assert limits.acceleration <= 6.0 * speed / shortest
        assert limits.speed == speed and limits.min_duration == shortest
        assert math.isfinite(limits.jerk) and limits.jerk > 0


@pytest.mark.parametrize("distance", [0.004, 0.05, 0.3, 0.6, 1.2, 1.9])
def test_a_straight_move_keeps_its_limits_from_rest_to_rest(distance: float) -> None:
    way = _straight(distance)
    trajectory = retime(way, rate=RATE, limits=LIMITS)
    _within(trajectory, way, LIMITS)
    _starts_and_ends_at_rest(trajectory, way)
    # On the straight line, always forward.
    along = np.asarray(trajectory, np.float64)[:, 0] / distance
    np.testing.assert_allclose(
        np.asarray(trajectory, np.float64), np.outer(along, way[1]), atol=2e-6
    )
    assert np.all(np.diff(along) >= -1e-6)


@pytest.mark.parametrize("distance", [0.004, 0.3, 0.6, 1.9])
def test_a_move_is_never_shorter_than_smoothstep_timing_made_it(
    distance: float,
) -> None:
    way = _straight(distance)
    duration = len(retime(way, rate=RATE, limits=LIMITS)) / RATE
    assert duration >= max(distance / SPEED, MIN_DURATION) - 1.0 / RATE
    # And a long move is not much longer: the limits set it, not a margin.
    if distance >= 1.9:
        assert duration <= 1.15 * distance / SPEED


def test_a_longer_move_takes_longer() -> None:
    durations = [
        len(retime(_straight(d), rate=RATE, limits=LIMITS)) for d in (0.3, 0.9, 1.8)
    ]
    assert durations == sorted(durations) and durations[0] < durations[-1]


def test_a_corner_is_rounded_and_passed_without_stopping() -> None:
    way = _corners()
    trajectory, place = retime(way, rate=RATE, limits=LIMITS, with_place=True)
    _within(trajectory, way, LIMITS)
    _starts_and_ends_at_rest(trajectory, way)
    speed = np.abs(np.diff(trajectory.astype(np.float64), axis=0)).max(axis=1) * RATE
    # Places run from the start to the last point, in order.
    assert place[0] < 0.05 and place[-1] == pytest.approx(len(way) - 1)
    assert np.all(np.diff(place) >= -1e-9)
    for corner in (1.0, 2.0):
        near = np.abs(place[1:] - corner) < 0.1
        assert near.any()
        # Slower round the corner, but moving.
        assert speed[near].min() > 0.05
        assert speed[near].min() < 0.8 * speed.max()
    # The rounded way stays within the blend of the way as given.
    q = trajectory.astype(np.float64)
    legs = [np.linspace(a, b, 400) for a, b in zip(way[:-1], way[1:], strict=True)]
    dense = np.vstack(legs)
    off = np.array([np.linalg.norm(dense - row, axis=1).min() for row in q[::5]])
    assert off.max() < BLEND_RAD / 4.0
    assert off.max() > 1e-3  # it does cut the corners


def test_without_a_blend_the_way_is_followed_as_given() -> None:
    way = _corners()
    trajectory = retime(way, rate=RATE, limits=LIMITS, blend=0.0)
    _within(trajectory, way, LIMITS)
    _starts_and_ends_at_rest(trajectory, way)
    q = trajectory.astype(np.float64)
    dense = np.vstack(
        [np.linspace(a, b, 2000) for a, b in zip(way[:-1], way[1:], strict=True)]
    )
    off = np.array([np.linalg.norm(dense - row, axis=1).min() for row in q[::5]])
    assert off.max() < 2e-3


def test_how_the_way_is_sampled_does_not_change_the_timing() -> None:
    """The same straight line given as two points, as smoothstep samples
    and as a staircase of repeated points times the same."""
    way = _straight(0.8)
    t = np.linspace(0.0, 1.0, 97)[1:]
    smooth = np.vstack([way[:1], np.outer(t * t * (3 - 2 * t), way[1])])
    stairs = np.repeat(smooth, 3, axis=0)
    plain = retime(way, rate=RATE, limits=LIMITS)
    for other in (smooth, stairs):
        timed = retime(other, rate=RATE, limits=LIMITS)
        assert abs(len(timed) - len(plain)) <= 2
        _within(timed, way, LIMITS)
        _starts_and_ends_at_rest(timed, way)


def test_a_way_that_goes_nowhere_holds_for_the_shortest_move() -> None:
    q = np.full(14, 0.3)
    trajectory = retime(np.array([q, q, q]), rate=RATE, limits=LIMITS)
    assert len(trajectory) == round(MIN_DURATION * RATE)
    np.testing.assert_allclose(trajectory, np.tile(q, (len(trajectory), 1)), atol=1e-6)


def test_a_slowed_move_keeps_the_way_and_scales_the_limits() -> None:
    way = _straight(0.9)
    trajectory = retime(way, rate=RATE, limits=LIMITS)
    slow = resample(np.vstack([way[:1], trajectory]), 0.3)[1:]
    np.testing.assert_allclose(slow[-1], way[-1], atol=1e-6)
    assert len(slow) == pytest.approx(len(trajectory) / 0.3, abs=2)
    _within(slow, way, LIMITS.slower(1.0 / 0.3))
    _starts_and_ends_at_rest(slow, way)
    fast, slowed = measure(trajectory, RATE, way[0]), measure(slow, RATE, way[0])
    assert slowed["velocity"] == pytest.approx(0.3 * fast["velocity"], rel=0.03)


def test_teleops_return_to_rest_is_retimed_along_the_same_way() -> None:
    """The headset's return to rest, the startup move and the park are a
    smoothstep through the solver's waypoints. They keep that way, from
    rest to rest with the acceleration and jerk bounded, and are no faster."""
    from almond_axol.teleop.trajectory import retimed

    speed, shortest, rate = 0.2 * math.pi, 1.5, 120.0
    start = np.zeros(14)
    goal = np.zeros(14)
    goal[[0, 3, 5]] = (0.9, -1.4, 0.6)
    steps = round(max(1.4 / speed, shortest) * rate)
    t = (np.arange(steps) + 1) / steps
    # A way that bows out to the side, as the solver's projection makes it.
    bow = np.zeros(14)
    bow[1] = 0.2
    smoothstep = [
        (start + (goal - start) * a + bow * math.sin(math.pi * a)).astype(np.float32)
        for a in t * t * (3 - 2 * t)
    ]
    out = np.asarray(
        retimed(start, smoothstep, speed=speed, rate=rate, min_duration=shortest)
    )
    limits = limits_for(speed, shortest)
    way = np.vstack([start[None], np.asarray(smoothstep, np.float64)])
    _within(out, way, limits)
    _starts_and_ends_at_rest(out, way)
    before = measure(np.asarray(smoothstep), rate, start)
    after = measure(out, rate, start)
    assert after["duration"] >= before["duration"] - 1.0 / rate
    assert after["velocity"] <= before["velocity"] * OVER
    assert after["jerk"] < 0.25 * before["jerk"]
    # On the same way: every sample within a millimetre of joint travel.
    dense = np.vstack(
        [np.linspace(a, b, 8) for a, b in zip(way[:-1], way[1:], strict=True)]
    )
    off = [np.abs(dense - row).max(axis=1).min() for row in out[::7].astype(np.float64)]
    assert max(off) < 1e-3
    assert retimed(start, [], speed=speed, rate=rate, min_duration=shortest) == []


# -- the planner and the controller on the sim robot ----------------------------------


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(ArmKinematics("mobile", gripper="parallel", jelly="v2"))


def _rest() -> np.ndarray:
    from almond_axol.jog.backends import rest_q

    return rest_q().astype(np.float64)


def _reach(planner: Any) -> np.ndarray:
    """The left gripper out over a table in front of the robot."""
    rest = _rest()
    tip = planner.kinematics.tip(rest, "left")
    target = (np.array([0.45, 0.2, 0.25], np.float32), tip[1].astype(np.float32))
    return planner.solve(rest.astype(np.float32), "left", target, 0.9).q


def _table() -> Any:
    from almond_axol.kinematics.arm_ik import Obstacles

    xs, ys = np.meshgrid(np.arange(0.25, 0.75, 0.02), np.arange(-0.5, 0.5, 0.02))
    points = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.12)])
    return Obstacles(points)


class _Robot:
    """A robot with arms and a lift, for a controller without a loop."""

    mode = "sim"
    has_arms = True
    has_base = False

    def lift_state(self) -> dict[str, Any]:
        return {"raised": 0.9}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None


def _planned_within(
    trajectory: list[np.ndarray], start: np.ndarray, limits: Any
) -> None:
    q = np.asarray(trajectory, np.float64)
    way = np.vstack([np.asarray(start, np.float64)[None], q[-1:]])
    _within(q, way, limits)
    _starts_and_ends_at_rest(q, way)


def test_a_planned_joint_move_keeps_its_limits(planner: Any) -> None:
    rest, out = _rest(), _reach(planner)
    planner.kinematics.set_lift(0.9)
    trajectory = planner.joint_trajectory(
        rest, out, speed=SPEED, rate=RATE, min_duration=MIN_DURATION
    )
    _planned_within(trajectory, rest, LIMITS)
    np.testing.assert_allclose(trajectory[-1], out, atol=1e-5)
    distance = float(np.max(np.abs(out - rest)))
    assert len(trajectory) / RATE >= max(distance / SPEED, MIN_DURATION) - 1 / RATE


def test_a_route_over_a_table_keeps_its_limits_and_does_not_stop(
    planner: Any,
) -> None:
    """Back to rest from over a table: the straight way dips into it, so the
    route goes up over it. It is one move, with no stop at its corners."""
    rest, out = _rest(), _reach(planner)
    speed, shortest = 0.2 * math.pi, 1.5
    trajectory, avoided = planner.route_to(
        out,
        rest,
        speed=speed,
        rate=RATE,
        min_duration=shortest,
        lift_raised=0.9,
        obstacles=_table(),
    )
    assert avoided
    np.testing.assert_allclose(trajectory[-1], rest, atol=1e-4)
    _planned_within(trajectory, out, limits_for(speed, shortest))
    q = np.vstack([out[None], np.asarray(trajectory, np.float64)])
    pace = np.abs(np.diff(q, axis=0)).max(axis=1) * RATE
    moving = np.flatnonzero(pace > 0.02 * pace.max())
    inside = pace[moving[0] : moving[-1] + 1]
    assert inside.min() > 0.02 * pace.max()


def test_the_controller_plays_a_move_smoothly_whatever_its_ticks_do(
    planner: Any,
) -> None:
    """Ticks that come early, late or twice as long apart: the command
    follows the trajectory by time, so its velocity has no steps."""
    from almond_axol.jog.controller import JogController

    controller = JogController(_Robot(), lambda: planner, rate=RATE)
    controller._build_planner()  # noqa: SLF001
    rest, out = _rest(), _reach(planner)
    controller.seed_arms(np.append(rest[:7], 0.0), np.append(rest[7:], 0.0))
    move = controller.go_to_joints(out)
    assert move["id"] is not None
    rng = np.random.default_rng(3)
    # The hold before the move, one tick back; each call then gives the
    # command for the time the move has run, and takes the tick's length.
    sent, times, now = [rest.copy()], [-1.0 / RATE], 0.0
    while controller.executing:
        dt = (1.0 / RATE) * float(rng.choice([0.6, 0.9, 1.0, 1.1, 1.4, 2.0]))
        left, right = controller.step_arms(None, dt)
        sent.append(np.concatenate([left[:7], right[:7]]).astype(np.float64))
        times.append(now)
        now += dt
    q, t = np.asarray(sent), np.asarray(times)
    np.testing.assert_allclose(q[-1], out, atol=1e-5)
    velocity = np.diff(q, axis=0) / np.diff(t)[:, None]
    limits = limits_for(0.2 * math.pi, 1.5)
    assert np.abs(velocity).max() <= limits.velocity * 1.05
    # No sample is skipped or sent twice: from one tick to the next the
    # velocity changes by what the acceleration limit allows over that time.
    change = np.abs(np.diff(velocity, axis=0)).max(axis=1)
    span = (t[2:] - t[:-2]) / 2.0
    assert np.all(change <= 2.0 * limits.acceleration * span + 0.02)
