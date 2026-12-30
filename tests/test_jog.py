"""Jogging: lift and base models, IK planning, the session and the API."""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from almond_axol.jog.backends import HardwareBackend, SimBackend, rest_q
from almond_axol.jog.controller import HoldCommand
from almond_axol.jog.session import (
    _IDLE,
    HOLD_TIMEOUT_S,
    IDLE_HOLD_TIMEOUT_S,
    NAV_LINK_GRACE_S,
    JogError,
    JogSession,
    active_session,
)

from almond_axol.jog.sim import (
    LIFT_FULL_TRAVEL_S,
    LIFT_RAMP_S,
    BaseSim,
    LiftSim,
    body_velocity,
)
from almond_axol.jog.stops import StopFlag
from almond_axol.robot.head import HeadConfig, SimHead
from almond_axol.robot.jelly import JellyConfig
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401

DT = 0.02  # Jelly's 50 Hz command period


def _run_lift(lift: LiftSim, direction: int, seconds: float) -> list[float]:
    speeds = []
    for _ in range(round(seconds / DT)):
        lift.step(direction, DT)
        speeds.append(lift.velocity)
    return speeds


class LiftSimTest(unittest.TestCase):
    def test_held_jog_ramps_to_full_speed_then_holds_it(self) -> None:
        lift = LiftSim(raised=0.0)
        speeds = _run_lift(lift, 1, 2.0)
        full = 1.0 / LIFT_FULL_TRAVEL_S
        ramp_ticks = next(i for i, v in enumerate(speeds) if v >= full - 1e-9)
        self.assertAlmostEqual(ramp_ticks * DT, LIFT_RAMP_S, delta=2 * DT)
        self.assertAlmostEqual(speeds[-1], full, places=9)
        # Monotonic ramp, no overshoot.
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(speeds, speeds[1:])))
        self.assertLessEqual(max(speeds), full + 1e-12)

    def test_release_decelerates_at_the_same_rate(self) -> None:
        lift = LiftSim(raised=0.2)
        _run_lift(lift, 1, 2.0)
        at_release = lift.raised
        speeds = _run_lift(lift, 0, 1.0)
        stop_tick = next(i for i, v in enumerate(speeds) if v == 0.0)
        self.assertAlmostEqual(stop_tick * DT, LIFT_RAMP_S, delta=2 * DT)
        # Stopping distance of a linear ramp: v²/2a.
        full = 1.0 / LIFT_FULL_TRAVEL_S
        expected = full * full / (2 * lift.accel)
        self.assertAlmostEqual(lift.raised - at_release, expected, delta=full * DT)
        self.assertFalse(lift.moving)

    def test_lowering_mirrors_raising(self) -> None:
        lift = LiftSim(raised=1.0)
        _run_lift(lift, -1, 1.0)
        self.assertLess(lift.velocity, 0.0)
        self.assertLess(lift.raised, 1.0)

    def test_full_travel_takes_the_firmware_time_and_stops_at_the_end(self) -> None:
        lift = LiftSim(raised=0.0)
        elapsed = 0.0
        while lift.raised < 1.0 and elapsed < 30.0:
            lift.step(1, DT)
            elapsed += DT
        self.assertEqual(lift.raised, 1.0)
        self.assertEqual(lift.velocity, 0.0)
        self.assertAlmostEqual(elapsed, LIFT_FULL_TRAVEL_S + LIFT_RAMP_S, delta=0.2)
        # Holding up at the top does nothing.
        _run_lift(lift, 1, 1.0)
        self.assertEqual(lift.raised, 1.0)

    def test_slower_jog_speed_setting_slows_the_lift(self) -> None:
        lift = LiftSim(raised=0.0, jog_speed=325)
        _run_lift(lift, 1, 3.0)
        self.assertAlmostEqual(lift.velocity, 0.5 / LIFT_FULL_TRAVEL_S, places=9)


class BaseSimTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = JellyConfig()

    def test_command_slews_at_the_configured_rate(self) -> None:
        base = BaseSim(self.cfg)
        for _ in range(50):  # 1 s
            base.step((1.0, 0.0, 0.0), DT)
        self.assertAlmostEqual(base.command[0], self.cfg.slew * 1.0, places=6)
        self.assertGreater(base.x, 0.0)
        self.assertAlmostEqual(base.y, 0.0, places=9)

    def test_release_ramps_down_but_a_dead_source_stops_at_once(self) -> None:
        base = BaseSim(self.cfg)
        for _ in range(100):
            base.step((1.0, 0.0, 0.0), DT)
        held = base.command[0]
        base.step((0.0, 0.0, 0.0), DT)
        self.assertAlmostEqual(base.command[0], held - self.cfg.slew * DT, places=6)
        base.step(None, DT)
        self.assertEqual(base.command, (0.0, 0.0, 0.0))
        self.assertFalse(base.moving)

    def test_near_axis_translation_snaps_onto_the_axis(self) -> None:
        base = BaseSim(self.cfg)
        heading = math.radians(10.0)
        for _ in range(100):
            base.step((math.cos(heading), math.sin(heading), 0.0), DT)
        self.assertAlmostEqual(base.command[1], 0.0, places=9)
        self.assertAlmostEqual(base.y, 0.0, places=9)

    def test_full_command_speeds_follow_the_wheels(self) -> None:
        cfg = self.cfg
        vx, vy, wz = body_velocity(1.0, 0.0, 0.0, cfg)
        rim = cfg.max_speed * 0.06335
        self.assertAlmostEqual(vx, rim * math.sqrt(2.0), places=6)
        self.assertEqual((vy, wz), (0.0, 0.0))
        # A combined command is scaled down so no wheel exceeds max_speed.
        cx, _, cw = body_velocity(1.0, 0.0, 1.0, cfg)
        self.assertAlmostEqual(cx, vx / 2.0, places=6)
        self.assertAlmostEqual(cw, body_velocity(0.0, 0.0, 1.0, cfg)[2] / 2.0, places=6)

    def test_turning_rotates_the_heading_counter_clockwise(self) -> None:
        base = BaseSim(self.cfg)
        for _ in range(100):
            base.step((0.0, 0.0, 1.0), DT)
        self.assertGreater(base.yaw, 0.0)
        self.assertAlmostEqual(base.x, 0.0, places=9)

    def test_driving_forward_after_a_turn_follows_the_heading(self) -> None:
        base = BaseSim(self.cfg, yaw=math.pi / 2)
        for _ in range(100):
            base.step((1.0, 0.0, 0.0), DT)
        self.assertAlmostEqual(base.x, 0.0, places=6)
        self.assertGreater(base.y, 0.0)


# -- IK planning on the real kinematics ------------------------------------


def _kinematics(model: str = "mobile") -> Any:
    from almond_axol.kinematics.arm_ik import ArmKinematics
    from almond_axol.kinematics.config import (
        KinematicsConfig,
        apply_mantis_kinematics_profile,
    )

    config = KinematicsConfig(robot_model=model, gripper="parallel")
    apply_mantis_kinematics_profile(config)
    return ArmKinematics(
        model,
        gripper="parallel",
        collision_margin=config.self_collision_margin,
    )


@pytest.fixture(scope="module")
def kinematics() -> Any:
    return _kinematics()


@pytest.fixture(scope="module")
def planner(kinematics: Any) -> Any:
    from almond_axol.jog.planner import JogPlanner

    return JogPlanner(kinematics)


def _best_time(fn: Any, repeat: int = 7) -> float:
    """Fastest of a few runs (s): robust to a busy CI machine."""
    fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def test_ik_reaches_a_reachable_target_within_two_mm(planner: Any) -> None:
    q = rest_q()
    left, right = planner.tips(q)
    target = (left[0] + np.array([0.1, 0.05, 0.12], np.float32), left[1])
    solution = planner.solve(q, "left", target)
    assert solution.reached
    assert solution.position_error < 2e-3
    reached = planner.tips(solution.q)[0]
    assert np.linalg.norm(reached[0] - target[0]) < 2e-3
    # The other arm does not move.
    np.testing.assert_array_equal(solution.q[7:], q[7:])
    np.testing.assert_allclose(planner.tips(solution.q)[1][0], right[0], atol=1e-6)


def test_ik_reaches_a_rotated_target(planner: Any) -> None:
    q = rest_q()
    _, right = planner.tips(q)
    rotation = (
        Rotation.from_euler("y", 40, degrees=True).as_matrix() @ right[1]
    ).astype(np.float32)
    target = (right[0] + np.array([0.12, -0.03, 0.1], np.float32), rotation)
    solution = planner.solve(q, "right", target)
    assert solution.reached
    assert solution.orientation_error < math.radians(2.0)
    np.testing.assert_array_equal(solution.q[:7], q[:7])


def test_ik_returns_the_closest_pose_for_an_unreachable_target(planner: Any) -> None:
    q = rest_q()
    left, _ = planner.tips(q)
    target = (left[0] + np.array([0.9, 0.4, 0.0], np.float32), left[1])
    start_error = float(np.linalg.norm(left[0] - target[0]))
    solution = planner.solve(q, "left", target)
    assert not solution.reached
    # Much closer than where it started, and pointed at the target.
    assert solution.position_error < start_error - 0.3
    moved = planner.tips(solution.q)[0][0] - left[0]
    direction = (target[0] - left[0]) / start_error
    assert float(moved @ direction) > 0.3


def test_plan_starts_at_the_current_pose_and_ends_on_the_solution(planner: Any) -> None:
    q = rest_q()
    left, _ = planner.tips(q)
    target = (left[0] + np.array([0.05, 0.0, 0.1], np.float32), left[1])
    plan = planner.plan(q, "left", target, speed=0.6, rate=125.0, min_duration=1.0)
    assert plan.duration >= 1.0
    np.testing.assert_allclose(plan.trajectory[0], q, atol=0.03)
    np.testing.assert_array_equal(plan.trajectory[-1], plan.solution.q)
    # Small steps the realtime core accepts, and the other arm is pinned.
    steps = np.abs(np.diff(np.stack(plan.trajectory), axis=0))
    assert float(steps.max()) < 0.05
    assert all(np.array_equal(p[7:], q[7:]) for p in plan.trajectory)
    np.testing.assert_allclose(plan.path[-1], plan.solution.tip[0], atol=1e-5)
    np.testing.assert_allclose(plan.path[0], left[0], atol=5e-3)


def test_a_two_arm_plan_moves_both_arms_together(planner: Any) -> None:
    kin = planner.kinematics
    q = rest_q()
    left, right = planner.tips(q)
    targets = {
        "left": (left[0] + np.array([0.05, 0.0, 0.08], np.float32), left[1]),
        "right": (right[0] + np.array([0.05, 0.0, 0.08], np.float32), right[1]),
    }
    plan = planner.plan_arms(q, targets, speed=0.6, rate=125.0, min_duration=1.0)
    assert plan.arm == "both" and set(plan.moves) == {"left", "right"}
    np.testing.assert_allclose(plan.trajectory[0], q, atol=0.03)
    end = plan.trajectory[-1]
    tips = planner.tips(end)
    for side, arm in enumerate(("left", "right")):
        move = plan.moves[arm]
        assert move.solution.reached
        np.testing.assert_array_equal(move.solution.q, end)
        # Each arm's own joints moved, along one trajectory.
        own = planner.indices(arm)
        assert float(np.max(np.abs(end[own] - q[own]))) > 0.01
        np.testing.assert_allclose(tips[side][0], targets[arm][0], atol=0.01)
        np.testing.assert_allclose(move.path[-1], tips[side][0], atol=1e-5)
    for waypoint in plan.trajectory:
        assert kin.clearances(waypoint).min() > -1e-3


def test_planned_path_keeps_the_arms_clear(planner: Any) -> None:
    kin = planner.kinematics
    q = rest_q()
    left, _ = planner.tips(q)
    # Toward the torso: the solution and every waypoint keep the floors.
    target = (np.array([0.05, 0.0, -0.1], np.float32), left[1])
    plan = planner.plan(q, "left", target, speed=0.6, rate=125.0, min_duration=1.0)
    assert not plan.solution.reached
    for waypoint in plan.trajectory:
        assert kin.clearances(waypoint).min() > -1e-3
    steps = np.abs(np.diff(np.stack([q, *plan.trajectory]), axis=0))
    assert float(steps.max()) < 0.05


# -- the NumPy kinematics against the Pyroki model ---------------------------


@pytest.mark.parametrize("model", ["mobile", "classic"])
def test_numpy_fk_and_capsules_match_pyroki(model: str) -> None:
    import jax.numpy as jnp

    from almond_axol.constants import GRIPPER_TIP_OFFSET, Joint, urdf_body_name
    from almond_axol.kinematics.model import (
        finger_slide,
        shared_robot,
        shared_robot_collision,
    )
    from almond_axol.kinematics.solver import body_collision_distance

    kin = _kinematics(model)
    robot = shared_robot(model, gripper="parallel")
    coll = shared_robot_collision(model, gripper="parallel")
    actuated = list(robot.joints.actuated_names)
    names = kin.joint_names
    order = np.array([names.index(n) for n in actuated])
    links = list(robot.links.names)
    offset = np.asarray(GRIPPER_TIP_OFFSET)
    body = kin.body_pairs
    axis, finger, closed, stroke = finger_slide(model, gripper="parallel")
    rng = np.random.default_rng(0)
    for n in range(20):
        q = rng.uniform(kin.lower, kin.upper)
        poses = np.asarray(robot.forward_kinematics(jnp.asarray(q[order])))
        for side in ("left", "right"):
            pose = poses[
                links.index(urdf_body_name(Joint.GRIPPER, is_left=side == "left"))
            ]
            w, x, y, z = pose[:4]
            rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
            tip = kin.tip(q, side)
            np.testing.assert_allclose(tip[0], pose[4:] + rotation @ offset, atol=1e-5)
            np.testing.assert_allclose(tip[1], rotation, atol=1e-5)
        # The fingers at a random opening per gripper, as the teleop solver
        # places them (.solver.shift_links).
        grip = rng.uniform(0.0, 1.0, 2) if n % 2 else np.zeros(2)
        kin.set_gripper(*grip)
        joint = np.where(finger >= 0, closed + grip[np.maximum(finger, 0)] * stroke, 0)
        shift = np.concatenate([np.zeros_like(axis), axis * joint[:, None]], axis=1)
        expected = np.asarray(
            body_collision_distance(
                robot, coll, jnp.asarray(q[order]), jnp.asarray(shift)
            )
        )
        # The arm/body pairs come first, in the Pyroki model's order.
        assert np.flatnonzero(body).tolist() == list(range(len(expected)))
        np.testing.assert_allclose(
            kin.clearances(q)[body] + kin.floors[body], expected, atol=1e-4
        )
    kin.set_gripper(1.0, 1.0)


def test_capsule_box_normal_is_the_distance_gradient() -> None:
    from almond_axol.kinematics.arm_ik import _capsule_box

    rng = np.random.default_rng(1)
    k = 200
    a = rng.uniform(-0.3, 0.3, (k, 3))
    b = a + rng.uniform(-0.2, 0.2, (k, 3))
    centre = rng.uniform(-0.05, 0.05, (k, 3))
    rotation = Rotation.random(k, random_state=2).as_matrix()
    half = rng.uniform(0.02, 0.1, (k, 3))
    d, point, normal = _capsule_box(a, b, centre, rotation, half)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.0, atol=1e-9)
    # The minimum is exact: never above a dense scan of the axis, and at
    # most a scan step's worth below it.
    ts = np.linspace(0.0, 1.0, 2001)
    points = a[:, None] + (b - a)[:, None] * ts[None, :, None] - centre[:, None]
    local = np.einsum("kji,ktj->kti", rotation, points)
    q = np.abs(local) - half[:, None]
    scan = np.sqrt((np.maximum(q, 0.0) ** 2).sum(-1)) + np.minimum(q.max(-1), 0.0)
    assert float((d - scan.min(1)).max()) < 1e-12
    assert float((scan.min(1) - d).max()) < 1e-4
    # Clear of the box, moving the capsule along the normal opens the gap by
    # as much. (An axis through the box has its deepest point on a kink
    # between faces, with no gradient: the normal is then a face's.)
    clear = d > 1e-4
    assert clear.sum() > k // 2
    eps = 1e-5
    moved = _capsule_box(a + normal * eps, b + normal * eps, centre, rotation, half)[0]
    np.testing.assert_allclose((moved - d)[clear] / eps, 1.0, atol=1e-3)
    # The point is on the axis.
    t = ((point - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1)
    np.testing.assert_allclose(point, a + (b - a) * t[:, None], atol=1e-9)


def test_floors_keep_the_teleop_solver_upper_arm_guard(kinematics: Any) -> None:
    from almond_axol.kinematics.model import upper_arm_guard_floor

    home = kinematics.clearances(np.zeros(14)) + kinematics.floors
    floors = kinematics.floors
    # Every pair is clear at the straight-down home pose and at rest.
    assert kinematics.clearances(np.zeros(14)).min() >= 0.0
    assert kinematics.clearances(rest_q()).min() > 0.0
    guarded = [
        k for k in range(len(floors)) if floors[k] == upper_arm_guard_floor(home[k])
    ]
    assert guarded, "the upper arms keep their hard guard against the body"
    assert float(floors.max()) <= 0.005 + 1e-9


def test_lowering_the_lift_brings_the_body_closer(kinematics: Any) -> None:
    q = rest_q()
    raised = kinematics.clearances(q)
    try:
        kinematics.set_lift(0.0)
        lowered = kinematics.clearances(q)
    finally:
        kinematics.set_lift(1.0)
    assert float(np.min(lowered - raised)) < -0.01
    np.testing.assert_allclose(kinematics.clearances(q), raised)


# -- speed: the reason this module exists ----------------------------------


def test_ik_is_fast_enough_for_a_live_preview(planner: Any) -> None:
    q = rest_q()
    left, _ = planner.tips(q)
    reachable = (left[0] + np.array([0.1, 0.05, 0.12], np.float32), left[1])
    unreachable = (left[0] + np.array([0.9, 0.4, 0.0], np.float32), left[1])
    # Generous bounds for a loaded CI machine: a desktop CPU takes about a
    # millisecond, a Jetson a few.
    assert _best_time(lambda: planner.solve(q, "left", reachable)) < 0.02
    assert _best_time(lambda: planner.solve(q, "left", unreachable)) < 0.05
    # Dragging: each frame starts from the last solution.
    seed = planner.solve(q, "left", reachable).q
    nudged = (reachable[0] + np.array([0.002, 0.0, 0.001], np.float32), reachable[1])
    assert _best_time(lambda: planner.solve(q, "left", nudged, seed=seed)) < 0.005


def test_jog_tick_and_plan_are_fast(planner: Any) -> None:
    kin = planner.kinematics
    q = rest_q()
    left, _ = planner.tips(q)
    nudge = (left[0] + np.array([0.0, 0.0, 0.0005]), left[1])
    assert _best_time(lambda: kin.servo_step(q, "left", nudge, 0.008)) < 0.002
    target = (left[0] + np.array([0.1, 0.05, 0.12], np.float32), left[1])
    assert (
        _best_time(
            lambda: planner.plan(
                q, "left", target, speed=0.6, rate=125.0, min_duration=1.0
            ),
            repeat=3,
        )
        < 0.25
    )


# -- Cartesian jogging -----------------------------------------------------

RATE = 125.0
TICK = 1.0 / RATE


def _arm_jog(kinematics: Any, side: str = "left", **limits: Any) -> Any:
    from almond_axol.jog.servo import ArmJog, JogLimits

    return ArmJog(kinematics, side, JogLimits(**limits))


def _run_jog(
    jog: Any, q: np.ndarray, command: Any, seconds: float, **kw: Any
) -> tuple[np.ndarray, list[np.ndarray]]:
    history = []
    for _ in range(round(seconds * RATE)):
        nxt = jog.step(q, None if command is None else np.asarray(command), TICK, **kw)
        if nxt is not None:
            q = nxt
        history.append(q.copy())
    return q, history


def test_holding_up_moves_the_tip_up_at_the_jog_speed(kinematics: Any) -> None:
    jog = _arm_jog(kinematics)
    q = rest_q()
    start = kinematics.tip(q, "left")
    up = [0, 0, 1, 0, 0, 0]
    q, history = _run_jog(jog, q, up, 1.0)
    tip = kinematics.tip(q, "left")
    speed, ramp = jog.limits.linear_speed, jog.limits.ramp_s
    # Ramp up, then full speed: distance = v (t - ramp / 2).
    assert abs((tip[0][2] - start[0][2]) - speed * (1.0 - ramp / 2)) < 0.003
    assert np.linalg.norm(tip[0][:2] - start[0][:2]) < 1e-3
    assert (
        np.degrees(np.arccos(np.clip((np.trace(tip[1].T @ start[1]) - 1) / 2, -1, 1)))
        < 0.2
    )
    # The other arm never moves, and no joint outruns the joint speed.
    assert all(np.array_equal(h[7:], rest_q()[7:]) for h in history)
    steps = np.abs(np.diff(np.stack(history), axis=0))
    assert float(steps.max()) <= jog.limits.joint_speed * TICK + 1e-6
    # Release: ramps down over the ramp time, then holds still.
    q, history = _run_jog(jog, q, [0] * 6, jog.limits.ramp_s + 0.1)
    moved = [kinematics.tip(h, "left")[0][2] for h in history]
    assert moved[1] - moved[0] > 0  # still coasting just after release
    assert not jog.moving
    assert moved[-1] == moved[-2]
    coast = moved[-1] - tip[0][2]
    assert 0 < coast < speed * ramp  # about v * ramp / 2


def test_a_dead_source_stops_the_arm_in_the_same_tick(kinematics: Any) -> None:
    jog = _arm_jog(kinematics)
    q, _ = _run_jog(jog, rest_q(), [1, 0, 0, 0, 0, 0], 0.6)
    assert jog.moving
    assert jog.step(q, None, TICK) is None
    assert not jog.moving
    # Picking up again starts from zero speed, at the arm's actual pose.
    nxt = jog.step(q, np.array([1.0, 0, 0, 0, 0, 0]), TICK)
    first = np.linalg.norm(
        kinematics.tip(nxt, "left")[0] - kinematics.tip(q, "left")[0]
    )
    assert first < jog.limits.linear_speed * TICK * 0.1


def test_rotation_jog_turns_about_the_tip(kinematics: Any) -> None:
    jog = _arm_jog(kinematics, "right")
    q = rest_q()
    start = kinematics.tip(q, "right")
    for frame in ("torso", "gripper"):
        q2, _ = _run_jog(jog, q, [0, 0, 0, 0, 0, 1], 1.0, frame=frame)
        jog.stop()
        tip = kinematics.tip(q2, "right")
        assert np.linalg.norm(tip[0] - start[0]) < 2e-3, frame
        turned = Rotation.from_matrix(tip[1] @ start[1].T).as_rotvec()
        axis = np.array([0, 0, 1.0]) if frame == "torso" else start[1][:, 2]
        expected = jog.limits.angular_speed * (1.0 - jog.limits.ramp_s / 2)
        assert abs(float(turned @ axis) - expected) < 0.03, frame


def test_jog_in_the_gripper_frame_follows_the_gripper(kinematics: Any) -> None:
    jog = _arm_jog(kinematics)
    q = rest_q()
    start = kinematics.tip(q, "left")
    q, _ = _run_jog(jog, q, [0, 0, -1, 0, 0, 0], 0.8, frame="gripper")
    moved = kinematics.tip(q, "left")[0] - start[0]
    direction = moved / np.linalg.norm(moved)
    assert float(direction @ -start[1][:, 2]) > 0.99


def test_jog_stops_at_a_limit_without_a_backlog(kinematics: Any) -> None:
    jog = _arm_jog(kinematics)
    q = rest_q()
    # Far out of reach: the arm runs out of joint range or extension.
    q, history = _run_jog(jog, q, [1, 0, 0, 0, 0, 0], 12.0)
    assert jog.limited
    stuck = kinematics.tip(q, "left")[0]
    assert np.all(q >= kinematics.lower - 1e-6) and np.all(q <= kinematics.upper + 1e-6)
    # Reversing moves back at once: there is no queued motion to unwind.
    q, _ = _run_jog(jog, q, [-1, 0, 0, 0, 0, 0], 0.2)
    assert kinematics.tip(q, "left")[0][0] < stuck[0] - 1e-3


def test_jog_toward_the_body_stops_short_of_it(kinematics: Any) -> None:
    jog = _arm_jog(kinematics)
    q = rest_q()
    # In toward the torso and down past it.
    for command in ([0, -1, 0, 0, 0, 0], [-1, 0, -1, 0, 0, 0], [0, -1, -1, 0, 0, 0]):
        q, history = _run_jog(jog, q, command, 6.0)
        for h in history[::10]:
            assert kinematics.clearances(h).min() > -1e-3
    jog.stop()


# -- the session with the real planner -------------------------------------


class JogSessionArmTest(unittest.TestCase):
    """Preview and gripper jogging through the session's control loop."""

    @classmethod
    def setUpClass(cls) -> None:
        from almond_axol.jog.planner import JogPlanner

        cls.planner = JogPlanner(_kinematics())

    def setUp(self) -> None:
        self.backend = SimBackend("mobile")
        self.session = JogSession(self.backend, lambda: self.planner, rate=RATE)
        self.thread, self.stop = _start(self.session)
        self.assertTrue(_wait(lambda: self.session.state()["ready"]))

    def tearDown(self) -> None:
        self.stop.set()
        self.thread.join(5)

    def _tip(self) -> np.ndarray:
        return self.planner.tips(self.session.current_q())[0][0]

    def _hold_arm(self, twist: list[float], seconds: float, **kw: Any) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.session.hold(0, 0, 0, 0, arms={"left": twist}, **kw)
            time.sleep(0.05)

    def test_holding_a_jog_moves_the_gripper_and_release_stops_it(self) -> None:
        start = self._tip()
        self._hold_arm([0, 0, 1, 0, 0, 0], 1.0)
        held = self._tip()
        self.assertGreater(held[2] - start[2], 0.02)
        self.assertTrue(self.session.state()["armJog"]["left"]["moving"])
        self.session.release()
        self.assertTrue(
            _wait(lambda: not self.session.state()["armJog"]["left"]["moving"], 1.0)
        )
        settled = self._tip()
        time.sleep(0.2)
        np.testing.assert_array_equal(self._tip(), settled)
        right = self.session.state()["arms"]["right"]
        np.testing.assert_allclose(right, rest_q()[7:], atol=1e-6)

    def test_a_vanished_page_stops_a_jog_at_once(self) -> None:
        self._hold_arm([1, 0, 0, 0, 0, 0], 0.6)
        self.session.disconnect()
        time.sleep(2 * TICK)
        stopped = self._tip()
        time.sleep(0.2)
        np.testing.assert_array_equal(self._tip(), stopped)
        self.assertFalse(self.session.state()["armJog"]["left"]["moving"])

    def test_preview_then_plan_lands_on_the_previewed_pose(self) -> None:
        left = self.planner.tips(self.session.current_q())[0]
        quat = list(Rotation.from_matrix(left[1]).as_quat())
        for k in range(1, 6):
            goal = [float(v) for v in left[0] + np.array([0.02 * k, 0.0, 0.02 * k])]
            preview = self.session.preview("left", goal, quat)
            self.assertTrue(preview["reachable"])
        plan = self.session.plan("left", goal, quat)
        np.testing.assert_allclose(plan["joints"], preview["joints"], atol=1e-4)
        # Nothing moved.
        np.testing.assert_allclose(self.session.state()["arms"]["left"], rest_q()[:7])

    def test_plans_and_previews_keep_clear_of_the_scene(self) -> None:
        from almond_axol.kinematics.arm_ik import Obstacles

        left = self.planner.tips(self.session.current_q())[0]
        quat = list(Rotation.from_matrix(left[1]).as_quat())
        # A wall 10 cm in front of the left gripper (clear of the points
        # taken for its own ghost), and a target behind it.
        ys = np.arange(left[0][1] - 0.3, left[0][1] + 0.3, 0.02)
        zs = np.arange(left[0][2] - 0.3, left[0][2] + 0.3, 0.02)
        gy, gz = np.meshgrid(ys, zs)
        wall = Obstacles(
            np.column_stack(
                [np.full(gy.size, left[0][0] + 0.10), gy.ravel(), gz.ravel()]
            )
        )
        goal = [float(v) for v in left[0] + np.array([0.2, 0.0, 0.1])]
        # The free preview first: the next one starts from its pose, which
        # is inside the wall.
        free = self.session.preview("left", goal, quat)
        self.assertTrue(free["reachable"])
        self.assertFalse(free["avoided"] or free["blocked"])
        held = self.session.preview("left", goal, quat, obstacles=wall)
        self.assertTrue(held["avoided"])
        self.assertTrue(held["blocked"])
        self.assertFalse(held["reachable"])
        plan = self.session.plan("left", goal, quat, obstacles=wall)
        self.assertTrue(plan["avoided"])
        self.assertTrue(plan["arms"]["left"]["blocked"])
        self.assertFalse(plan["reachable"])
        plain = self.session.plan("left", goal, quat)
        self.assertFalse(plain["avoided"])
        self.assertFalse(plain["arms"]["left"]["blocked"])
        self.assertTrue(plain["reachable"])

    def test_a_plan_running_owns_the_arm(self) -> None:
        left = self.planner.tips(self.session.current_q())[0]
        quat = list(Rotation.from_matrix(left[1]).as_quat())
        goal = [float(v) for v in left[0] + np.array([0.05, 0.0, 0.05])]
        plan = self.session.plan("left", goal, quat)
        self.session.execute(plan["id"])
        self._hold_arm([0, 1, 0, 0, 0, 0], 0.3)
        self.assertFalse(self.session.state()["armJog"]["left"]["moving"])
        self.session.release()
        self.assertTrue(
            _wait(
                lambda: (self.session.state()["lastExecution"] or {}).get("status")
                == "done",
                5.0,
            )
        )
        np.testing.assert_allclose(
            self.session.state()["arms"]["left"], plan["joints"], atol=1e-6
        )

    def _move_left_away(self) -> None:
        left = self.planner.tips(self.session.current_q())[0]
        quat = list(Rotation.from_matrix(left[1]).as_quat())
        goal = [float(v) for v in left[0] + np.array([0.08, 0.0, 0.1])]
        plan = self.session.plan("left", goal, quat)
        self.session.execute(plan["id"])
        self.assertTrue(
            _wait(
                lambda: (self.session.state()["lastExecution"] or {}).get("id")
                == plan["id"],
                5.0,
            )
        )

    def test_go_to_rest_returns_the_arm_that_is_away_clear_of_the_body(self) -> None:
        self.assertEqual(self.session.go_to_rest(), {"id": None, "duration": 0.0})
        self._move_left_away()
        away = self.session.current_q()
        self.assertGreater(float(np.max(np.abs(away - rest_q()))), 0.05)
        move = self.session.go_to_rest()
        self.assertIsNotNone(move["id"])
        self.assertTrue(move["reached"])
        self.assertFalse(move["avoided"])
        # Only the left arm is away, so only it moves.
        self.assertEqual(self.session.state()["execution"]["arm"], "left")
        with self.assertRaises(JogError):
            self.session.go_to_rest()
        kin = self.planner.kinematics
        lowest = float("inf")
        while self.session.state()["execution"] is not None:
            q = self.session.current_q()
            lowest = min(lowest, float(kin.clearances(q).min()))
            np.testing.assert_array_equal(q[7:], away[7:])
            time.sleep(TICK)
        last = self.session.state()["lastExecution"]
        self.assertEqual(
            (last["id"], last["arm"], last["status"]), (move["id"], "left", "done")
        )
        np.testing.assert_allclose(self.session.current_q(), rest_q(), atol=1e-5)
        self.assertGreater(lowest, -1e-3)

    def test_stop_move_halts_go_to_rest(self) -> None:
        self._move_left_away()
        self.session.go_to_rest()
        time.sleep(0.2)
        self.assertTrue(self.session.cancel())
        self.assertTrue(
            _wait(
                lambda: (self.session.state()["lastExecution"] or {}).get("status")
                == "stopped",
                1.0,
            )
        )
        halted = self.session.current_q()
        time.sleep(0.2)
        np.testing.assert_array_equal(self.session.current_q(), halted)
        self.assertGreater(float(np.max(np.abs(halted - rest_q()))), 0.01)

    def test_stop_pressed_while_a_route_is_planned_keeps_the_arms_still(self) -> None:
        self._move_left_away()
        away = self.session.current_q()
        controller = self.session.controller
        find = controller._find_route
        planning, go_on = threading.Event(), threading.Event()

        def slow(*args: Any, **kwargs: Any) -> Any:
            planning.set()
            go_on.wait(5.0)
            return find(*args, **kwargs)

        said: list[str] = []

        def rest() -> None:
            try:
                self.session.go_to_rest()
            except JogError as exc:
                said.append(str(exc))

        with patch.object(controller, "_find_route", slow):
            thread = threading.Thread(target=rest)
            thread.start()
            self.assertTrue(planning.wait(5.0))
            self.session.cancel()
            go_on.set()
            thread.join(10.0)
        self.assertEqual(said, ["Stopped."])
        self.assertIsNone(self.session.state()["execution"])
        np.testing.assert_array_equal(self.session.current_q(), away)
        # Asked again, it goes.
        self.assertIsNotNone(self.session.go_to_rest()["id"])

    def test_a_stopped_task_starts_no_move_and_a_new_one_does(self) -> None:
        self._move_left_away()
        flag = StopFlag()
        with flag.bind():
            flag.set()
            flag.clear()  # a new task began; this work is still the old one's
            self.assertTrue(flag.is_set())
            with self.assertRaisesRegex(JogError, "Stopped"):
                self.session.go_to_rest()
            with self.assertRaisesRegex(JogError, "Stopped"):
                self.session.set_grip("left", 1.0)
        self.assertFalse(flag.is_set())
        with flag.bind():
            self.assertIsNotNone(self.session.go_to_rest()["id"])

    def test_bad_arm_jog_commands_are_refused_and_release(self) -> None:
        self.session.hold(0, 0, 0, 0, arms={"left": [0, 0, 1, 0, 0, 0]})
        self.assertTrue(self.session.state()["hold"]["arms"]["left"][2] == 1)
        for bad in (
            {"arms": {"left": [0, 0, 1]}},
            {"arms": {"middle": [0] * 6}},
            {"arms": {"left": [0, 0, float("nan"), 0, 0, 0]}},
            {"arms": {"left": [0, 0, True, 0, 0, 0]}},
            {"frame": "world"},
            {"speed": float("inf")},
        ):
            with self.assertRaises(JogError, msg=str(bad)):
                self.session.hold(0, 0, 0, 0, **bad)
            self.assertEqual(self.session.state()["hold"]["arms"]["left"], [0.0] * 6)
        self.session.hold(0, 0, 0, 0, arms={"right": [5, -5, 0, 0, 0, 0]})
        self.assertEqual(self.session.state()["hold"]["arms"]["right"][:2], [1.0, -1.0])
        self.session.release()


# -- the session -----------------------------------------------------------


class _FakePlanner:
    """Planner stand-in: solves exactly, with a straight joint-space path."""

    def __init__(self) -> None:
        from almond_axol.jog.planner import IkSolution, JogPlan

        self._solution = IkSolution
        self._plan = JogPlan
        self.calls = 0

    def indices(self, arm: str) -> list[int]:
        return list(range(7)) if arm == "left" else list(range(7, 14))

    def tips(self, q: np.ndarray, *, blocking: bool = True) -> Any:
        pose = (np.zeros(3, np.float32), np.eye(3, dtype=np.float32))
        return pose, pose

    def joint_trajectory(self, q_from: np.ndarray, q_to: np.ndarray, **kw: Any) -> list:
        steps = 50
        return [q_from + (q_to - q_from) * (i + 1) / steps for i in range(steps)]

    def plan_arms(self, q_now: np.ndarray, targets: dict, **kw: Any) -> Any:
        self.calls += 1
        from almond_axol.jog.planner import ArmMove

        q_to = q_now.copy()
        for arm in targets:
            q_to[self.indices(arm)[0]] += 0.2
        steps = 100  # half a second at the tests' 200 Hz loop
        trajectory = [q_now + (q_to - q_now) * (i + 1) / steps for i in range(steps)]
        moves = {
            arm: ArmMove(target, self._solution(q_to, target, 0.0, 0.0), [])
            for arm, target in targets.items()
        }
        return self._plan(moves, q_now.copy(), trajectory, kw["rate"])


def _start(session: JogSession) -> tuple[threading.Thread, threading.Event]:
    stop = threading.Event()
    thread = threading.Thread(
        target=lambda: asyncio.run(session.run(stop)), daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 5
    while active_session() is not session and time.monotonic() < deadline:
        time.sleep(0.01)
    while session.state()["arms"] is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return thread, stop


def _wait(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


QUAT = [0.0, 0.0, 0.0, 1.0]


class JogSessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = SimBackend("mobile")
        self.planner = _FakePlanner()
        self.session = JogSession(self.backend, lambda: self.planner, rate=200.0)
        self.thread, self.stop = _start(self.session)

    def tearDown(self) -> None:
        self.stop.set()
        self.thread.join(5)
        self.assertIsNone(active_session())

    def test_state_reports_arms_lift_and_base(self) -> None:
        state = self.session.state()
        self.assertEqual(state["mode"], "sim")
        self.assertEqual(len(state["arms"]["left"]), 7)
        self.assertEqual(state["lift"]["raised"], 1.0)
        self.assertEqual(state["base"]["x"], 0.0)
        self.assertFalse(state["hold"]["active"])

    def test_plan_then_execute_moves_the_arm_to_the_solution(self) -> None:
        plan = self.session.plan("left", [0.3, 0.2, 0.1], QUAT)
        before = self.session.state()["arms"]["left"][0]
        self.assertAlmostEqual(plan["joints"][0], before + 0.2, places=5)
        # Planning alone moves nothing.
        time.sleep(0.05)
        self.assertEqual(self.session.state()["arms"]["left"][0], before)
        self.session.execute(plan["id"])
        self.assertTrue(
            _wait(lambda: self.session.state()["lastExecution"] is not None)
        )
        state = self.session.state()
        self.assertEqual(state["lastExecution"]["status"], "done")
        self.assertAlmostEqual(state["arms"]["left"][0], before + 0.2, places=5)

    def _grip(self) -> tuple[float, float]:
        command = self.session.controller.arm_command()
        assert command is not None
        return float(command[0][7]), float(command[1][7])

    def test_a_plan_opens_the_gripper_as_it_moves(self) -> None:
        start = self._grip()
        plan = self.session.controller.plan_arms(
            {"left": ([0.3, 0.2, 0.1], QUAT)}, {"left": 0.6}
        )
        # Planning alone moves nothing.
        time.sleep(0.05)
        self.assertEqual(self._grip(), start)
        self.session.execute(plan["id"])
        self.assertTrue(_wait(lambda: abs(self._grip()[0] - 0.6) < 1e-6))
        self.assertEqual(self._grip()[1], start[1])

    def test_the_page_sets_a_gripper_opening_at_a_limited_rate(self) -> None:
        start = self._grip()[1]
        reply = self.session.set_grip("right", 1.5)
        self.assertEqual(reply["opening"], 1.0)
        time.sleep(0.1)
        partway = self._grip()[1]
        # At most GRIP_RATE of the stroke per second, so not there yet.
        self.assertLess(partway, 1.0)
        self.assertGreater(partway, start)
        self.assertTrue(_wait(lambda: self._grip()[1] == 1.0))
        with self.assertRaisesRegex(JogError, "number from 0"):
            self.session.set_grip("left", float("nan"))
        with self.assertRaisesRegex(JogError, "left or right"):
            self.session.set_grip("up", 0.5)

    def test_stop_holds_the_gripper_where_it_is(self) -> None:
        self.session.set_grip("left", 1.0)
        time.sleep(0.1)
        self.session.cancel()
        self.session.controller.freeze()
        held = self._grip()[0]
        time.sleep(0.1)
        self.assertEqual(self._grip()[0], held)

    def test_a_plan_runs_once(self) -> None:
        plan = self.session.plan("left", [0.3, 0.2, 0.1], QUAT)
        self.session.execute(plan["id"])
        with self.assertRaises(JogError):
            self.session.execute(plan["id"])

    def test_only_the_latest_plan_can_run(self) -> None:
        first = self.session.plan("left", [0.3, 0.2, 0.1], QUAT)
        self.session.plan("right", [0.3, -0.2, 0.1], QUAT)
        with self.assertRaisesRegex(JogError, "out of date"):
            self.session.execute(first["id"])

    def test_execute_refuses_a_plan_the_arm_has_moved_away_from(self) -> None:
        stale = self.session.plan("left", [0.3, 0.2, 0.1], QUAT)
        with self.session.controller._lock:
            self.session.controller._command[0] += 0.1
        with self.assertRaisesRegex(JogError, "moved after this plan"):
            self.session.execute(stale["id"])

    def test_cancel_stops_the_arm_where_it_is(self) -> None:
        plan = self.session.plan("left", [0.3, 0.2, 0.1], QUAT)
        before = self.session.state()["arms"]["left"][0]
        self.session.execute(plan["id"])
        # A move starts gently: wait until it has gone somewhere.
        self.assertTrue(
            _wait(lambda: self.session.state()["arms"]["left"][0] > before + 1e-4)
        )
        self.assertTrue(self.session.cancel())
        self.assertTrue(
            _wait(lambda: self.session.state()["lastExecution"] is not None)
        )
        state = self.session.state()
        self.assertEqual(state["lastExecution"]["status"], "stopped")
        stopped_at = state["arms"]["left"][0]
        self.assertGreater(stopped_at, before)
        self.assertLess(stopped_at, before + 0.2)
        time.sleep(0.05)
        self.assertEqual(self.session.state()["arms"]["left"][0], stopped_at)
        self.assertFalse(self.session.cancel())

    def test_bad_plan_requests_are_refused(self) -> None:
        with self.assertRaises(JogError):
            self.session.plan("left", [0.3, 0.2], QUAT)
        with self.assertRaises(JogError):
            self.session.plan("left", [0.3, float("nan"), 0.1], QUAT)
        with self.assertRaises(JogError):
            self.session.plan("left", [0.3, 0.2, 0.1], [0.0, 0.0, 0.0, 0.0])
        with self.assertRaises(JogError):
            self.session.plan("middle", [0.3, 0.2, 0.1], QUAT)  # type: ignore[arg-type]

    def _hold_for(self, seconds: float, vx: float = 0.0, lift: int = 0) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.session.hold(vx, 0.0, 0.0, lift)
            time.sleep(0.05)

    def test_stopping_returns_moved_arms_to_rest(self) -> None:
        plan = self.session.plan("left", [0.3, 0.2, 0.1], QUAT)
        self.session.execute(plan["id"])
        self.assertTrue(
            _wait(lambda: self.session.state()["lastExecution"] is not None)
        )
        self.stop.set()
        self.thread.join(5)
        left, right = asyncio.run(self.backend.arm_positions())
        np.testing.assert_allclose(
            np.concatenate([left[:7], right[:7]]), rest_q(), atol=1e-6
        )

    def test_lift_moves_only_while_held(self) -> None:
        self._hold_for(1.0, lift=-1)
        held = self.session.state()["lift"]
        self.assertLess(held["raised"], 1.0)
        self.assertLess(held["velocity"], 0.0)
        self.session.release()
        self.assertTrue(_wait(lambda: not self.session.state()["lift"]["moving"], 2.0))
        settled = self.session.state()["lift"]["raised"]
        time.sleep(0.2)
        self.assertEqual(self.session.state()["lift"]["raised"], settled)

    def test_base_drives_while_held_and_stops_when_the_page_goes_quiet(self) -> None:
        self._hold_for(1.0, vx=1.0)
        state = self.session.state()
        self.assertTrue(state["hold"]["active"])
        self.assertGreater(state["base"]["x"], 0.0)
        self.assertGreater(state["base"]["command"][0], 0.0)
        # No more hold messages: after the timeout the base stops at once.
        time.sleep(HOLD_TIMEOUT_S + 0.1)
        state = self.session.state()
        self.assertFalse(state["hold"]["active"])
        self.assertEqual(state["base"]["command"], [0.0, 0.0, 0.0])

    def test_disconnect_stops_everything_immediately(self) -> None:
        self._hold_for(0.5, vx=1.0, lift=1)
        self.session.disconnect()
        time.sleep(0.05)
        self.assertEqual(self.session.state()["base"]["command"], [0.0, 0.0, 0.0])

    def test_an_idle_page_does_not_cancel_the_page_that_is_driving(self) -> None:
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            self.session.hold(0.0, 0.0, 0.0, 0, source="observer")
            self.session.hold(0.0, 0.0, 0.0, -1, source="operator")
            time.sleep(0.03)
        state = self.session.state()
        self.assertEqual(state["hold"]["lift"], -1)
        self.assertLess(state["lift"]["velocity"], -0.9 * self.backend.lift.max_speed)

    def test_the_latest_page_to_press_a_control_wins(self) -> None:
        self.session.hold(1.0, 0.0, 0.0, 0, source="a")
        time.sleep(0.01)
        self.session.hold(0.0, 1.0, 0.0, 0, source="b")
        self.session.hold(1.0, 0.0, 0.0, 0, source="a")  # still holding
        self.assertEqual(self.session.state()["hold"]["drive"], [0.0, 1.0, 0.0])

    def test_driving_page_vanishing_stops_at_once_despite_an_idle_page(self) -> None:
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            self.session.hold(0.0, 0.0, 0.0, 0, source="observer")
            self.session.hold(1.0, 0.0, 0.0, 0, source="operator")
            time.sleep(0.03)
        self.assertGreater(self.session.state()["base"]["command"][0], 0.1)
        self.session.disconnect("operator")
        self.session.hold(0.0, 0.0, 0.0, 0, source="observer")
        time.sleep(0.05)
        self.assertEqual(self.session.state()["base"]["command"], [0.0, 0.0, 0.0])

    def test_drive_commands_are_linear_and_invalid_holds_are_refused(self) -> None:
        session = JogSession(self.backend, lambda: self.planner)
        # A 20 % speed limit must reach the wheels as 20 %, not vanish into
        # a stick deadzone.
        session.hold(0.2, -0.1, 0.05, 0)
        self.assertEqual(session.state()["hold"]["drive"], [0.2, -0.1, 0.05])
        session.hold(3.0, -3.0, 0.0, 0)
        self.assertEqual(session.state()["hold"]["drive"], [1.0, -1.0, 0.0])
        with self.assertRaises(JogError):
            session.hold(float("nan"), 0.0, 0.0, 0)
        with self.assertRaises(JogError):
            session.hold(0.0, 0.0, 0.0, 2)
        with self.assertRaises(JogError):
            session.hold(True, 0.0, 0.0, 0)  # type: ignore[arg-type]


def test_classic_sim_has_no_lift_or_base() -> None:
    backend = SimBackend("classic")
    assert backend.lift_state() is None
    assert backend.base_state() is None
    backend.drive((1.0, 0.0, 0.0, 1), DT)  # ignored, no error


# -- hardware backend with fake devices ------------------------------------


class _FakeArm:
    def __init__(self, positions: np.ndarray) -> None:
        self.positions = positions


class _FakeAxol:
    def __init__(self) -> None:
        left, right = rest_q()[:7], rest_q()[7:]
        self.left = _FakeArm(np.append(left, 0.3).astype(np.float32))
        self.right = _FakeArm(np.append(right, 0.0).astype(np.float32))
        self.sent: list[tuple[Any, Any]] = []
        self.entered = self.exited = False

    async def __aenter__(self) -> _FakeAxol:
        self.entered = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.exited = True

    async def motion_control(self, left: Any = None, right: Any = None) -> None:
        self.sent.append((left, right))


class _FakeStatus:
    velocity = -325
    moving = True


class _FakeJelly:
    def __init__(self) -> None:
        self.config = JellyConfig()
        self.has_wheels = True
        self.has_lift = True
        self.body_cmd = (0.0, 0.0, 0.0)
        self.commands: list[tuple[float, float, float, int]] = []
        self.lift_raised = 0.5
        self.lift_status = _FakeStatus()
        self.wheel_fault = False
        self.enabled = self.disabled = False

    async def enable(self) -> None:
        self.enabled = True

    async def disable(self) -> None:
        self.disabled = True

    def set_command(self, vx: float, vy: float, wz: float, lift: int = 0) -> None:
        self.commands.append((vx, vy, wz, lift))
        self.body_cmd = (vx, vy, wz)


class _FakeAutopilot:
    """Navigation that drives a fixed command until someone takes over."""

    def __init__(self, command: tuple[float, float, float]) -> None:
        self.command = command
        self.navigating = True
        self.messages: list[str] = []

    def base_command(self, now: float) -> tuple[float, float, float] | None:
        return self.command if self.navigating else None

    def take_over(self, message: str) -> None:
        if self.navigating:
            self.messages.append(message)
        self.navigating = False


class JogAutopilotTest(unittest.TestCase):
    def test_base_speed_is_jellys_full_command(self) -> None:
        # 20 rad/s wheels of 63 mm radius at 45 degrees: about 1.8 m/s.
        jelly = _FakeJelly()
        session = JogSession(HardwareBackend(_FakeAxol(), jelly), _FakePlanner)
        linear, angular = session.base_speed()
        self.assertAlmostEqual(linear, 1.79, places=2)
        self.assertAlmostEqual(angular, 4.15, places=2)
        self.assertEqual(SimBackend("mobile").base_speed(), (linear, angular))
        self.assertIsNone(SimBackend("classic").base_speed())
        self.assertIsNone(HardwareBackend(_FakeAxol(), None).base_speed())

    def test_a_short_page_gap_pauses_navigation_without_dropping_it(self) -> None:
        # A garbage collection or a busy server can starve the page's hold
        # messages for a few hundred ms: stop the wheels, keep the goal.
        session = JogSession(HardwareBackend(_FakeAxol(), _FakeJelly()), _FakePlanner)
        pilot = _FakeAutopilot((0.2, 0.0, 0.0))
        session.controller._autopilot = pilot
        self.assertEqual(
            session.controller.base_command(_IDLE, 0.0), ((0.2, 0.0, 0.0, 0), True)
        )
        self.assertEqual(session.controller.base_command(None, 0.1), (None, False))
        self.assertEqual(
            session.controller.base_command(None, 0.1 + NAV_LINK_GRACE_S / 2),
            (None, False),
        )
        self.assertTrue(pilot.navigating)
        # The page is back: the drive resumes and the gap starts over.
        self.assertEqual(session.controller.base_command(_IDLE, 0.7)[1], True)
        self.assertEqual(session.controller.base_command(None, 1.0), (None, False))
        self.assertTrue(pilot.navigating)
        # Gone for longer than the grace: navigation gives up its goal.
        session.controller.base_command(None, 1.0 + NAV_LINK_GRACE_S + 0.01)
        self.assertFalse(pilot.navigating)
        self.assertEqual(pilot.messages, ["Stopped: the page lost its link to Jog."])

    def test_a_resting_control_doesnt_take_over_but_a_real_one_does(self) -> None:
        # A connected controller whose stick drifts just past the page's
        # deadzone sends a tiny command: the agent's drive goes on.
        session = JogSession(HardwareBackend(_FakeAxol(), _FakeJelly()), _FakePlanner)
        controller = session.controller
        pilot = _FakeAutopilot((0.2, 0.0, 0.0))
        controller._autopilot = pilot
        drift = HoldCommand(0.02, -0.01, 0.03, 0, (0.0, 0.04, 0.0, 0.0, 0.0, 0.0))
        self.assertTrue(drift.engaged)
        self.assertFalse(drift.intends)
        self.assertEqual(
            controller.base_command(drift, 0.0), ((0.2, 0.0, 0.0, 0), True)
        )
        # A gripper jog at zero speed moves nothing.
        still_jog = HoldCommand(left=(1.0, 0, 0, 0, 0, 0), speed=0.0)
        self.assertEqual(controller.base_command(still_jog, 0.1)[1], True)
        self.assertTrue(pilot.navigating)
        # A stick pushed a quarter of the way at half speed takes over at once.
        push = HoldCommand(0.5 * (0.25 - 0.15) / 0.85, 0.0, 0.0, 0)
        self.assertEqual(controller.base_command(push, 0.2), (push.base, False))
        self.assertFalse(pilot.navigating)
        self.assertEqual(pilot.messages, ["Stopped: you took over the controls."])
        # So do a lift button, a turn and a gripper jog.
        for hold in (
            HoldCommand(lift=1),
            HoldCommand(wz=-0.06),
            HoldCommand(right=(0, 0, 0.2, 0, 0, 0), speed=0.5),
        ):
            pilot = _FakeAutopilot((0.2, 0.0, 0.0))
            controller._autopilot = pilot
            self.assertTrue(hold.intends)
            self.assertFalse(controller.base_command(hold, 0.3)[1])
            self.assertFalse(pilot.navigating)

    def test_sim_jog_refuses_navigation(self) -> None:
        session = JogSession(SimBackend("mobile"), _FakePlanner, rate=200.0)
        self.assertIn("Sim", session.navigation_blocker())
        with self.assertRaises(JogError):
            session.set_autopilot(_FakeAutopilot((0.1, 0.0, 0.0)))

    def test_navigation_drives_only_while_the_page_holds_nothing(self) -> None:
        jelly = _FakeJelly()
        session = JogSession(
            HardwareBackend(_FakeAxol(), jelly, snap_deg=15.0),
            _FakePlanner,
            rate=200.0,
        )
        thread, stop = _start(session)
        try:
            self.assertIsNone(session.navigation_blocker())
            # 9.5 degrees off the x axis: the drive controls' snap would
            # straighten it, navigation's command must arrive as sent.
            pilot = _FakeAutopilot((0.3, 0.05, 0.1))
            session.set_autopilot(pilot)
            # No page connected: a dead source stops navigation (once the
            # grace for a flaky link is over; shortened here).
            with patch("almond_axol.jog.controller.NAV_LINK_GRACE_S", 0.2):
                self.assertTrue(_wait(lambda: not pilot.navigating))
            self.assertEqual(
                pilot.messages, ["Stopped: the page lost its link to Jog."]
            )
            self.assertEqual(jelly.commands, [])

            pilot = _FakeAutopilot((0.3, 0.05, 0.1))
            session.hold(0.0, 0.0, 0.0, 0)
            session.set_autopilot(pilot)

            def idle_page_sees(command: tuple[float, ...]) -> bool:
                session.hold(0.0, 0.0, 0.0, 0)
                return bool(jelly.commands) and jelly.commands[-1] == command

            self.assertTrue(_wait(lambda: idle_page_sees((0.3, 0.05, 0.1, 0))))
            # Touching a control takes over, and the drive controls snap.
            session.hold(0.3, 0.05, 0.0, 0)
            self.assertTrue(_wait(lambda: not pilot.navigating))
            self.assertEqual(pilot.messages, ["Stopped: you took over the controls."])
            self.assertTrue(_wait(lambda: jelly.commands[-1][1] == 0.0))
            vx, vy, wz, lift = jelly.commands[-1]
            self.assertAlmostEqual(vx, math.hypot(0.3, 0.05))

            # Stopping Jog stops a drive in progress.
            pilot = _FakeAutopilot((0.2, 0.0, 0.0))
            session.release()
            session.set_autopilot(pilot)
        finally:
            stop.set()
            thread.join(5)
        self.assertIn("Stopped: Teleop stopped.", pilot.messages)

    def test_only_an_idle_source_outside_navigation_outlives_the_deadman(
        self,
    ) -> None:
        def controller() -> Any:
            session = JogSession(
                HardwareBackend(_FakeAxol(), _FakeJelly()), _FakePlanner, rate=200.0
            )
            session._backend._jelly_open = True
            return session.controller

        # An idle page that sends once a second stays a source.
        idle = controller()
        idle.hold(0.0, 0.0, 0.0, 0)
        now = time.monotonic()
        self.assertIsNotNone(idle.effective_hold(now + 1.2))
        self.assertIsNone(idle.effective_hold(now + IDLE_HOLD_TIMEOUT_S + 0.1))
        # A held control keeps the short deadman.
        held = controller()
        held.hold(0.5, 0.0, 0.0, 0)
        self.assertIsNone(held.effective_hold(time.monotonic() + HOLD_TIMEOUT_S + 0.1))
        # So does an idle page while navigation drives the base.
        watching = controller()
        watching.set_autopilot(_FakeAutopilot((0.2, 0.0, 0.0)))
        watching.hold(0.0, 0.0, 0.0, 0)
        self.assertIsNone(
            watching.effective_hold(time.monotonic() + HOLD_TIMEOUT_S + 0.1)
        )

    def test_a_new_goal_replaces_the_old_driver(self) -> None:
        session = JogSession(
            HardwareBackend(_FakeAxol(), _FakeJelly()), _FakePlanner, rate=200.0
        )
        session._backend._jelly_open = True
        first, second = _FakeAutopilot((0.1, 0, 0)), _FakeAutopilot((0.2, 0, 0))
        session.set_autopilot(first)
        session.set_autopilot(second)
        self.assertEqual(first.messages, ["Stopped: another goal took over."])
        session.clear_autopilot(first)  # not the one steering: no change
        self.assertIs(session.controller._autopilot, second)
        session.clear_autopilot(second)
        self.assertIsNone(session.controller._autopilot)


class HeadJogTest(unittest.TestCase):
    """The motorized head in a jog session, on a simulated head."""

    def _session(self, backend: object) -> JogSession:
        session = JogSession(backend, _FakePlanner, rate=200.0)
        thread, stop = _start(session)
        self.addCleanup(thread.join, 10)
        self.addCleanup(stop.set)
        self.assertTrue(_wait(lambda: session.state()["head"] is not None))
        return session

    def _head(self) -> SimHead:
        return SimHead(HeadConfig(simulate=True))

    def test_the_head_turns_while_held_and_stops_on_release(self) -> None:
        session = self._session(SimBackend("classic", head=self._head()))

        def turned() -> bool:
            session.hold(0, 0, 0, 0, head=[1.0, -1.0])
            head = session.state()["head"]
            return head["pan"] > 0.1 and head["tilt"] < -0.1

        self.assertTrue(_wait(turned))
        session.hold(0, 0, 0, 0)
        time.sleep(0.4)
        rest = session.state()["head"]
        time.sleep(0.2)
        session.hold(0, 0, 0, 0)
        self.assertAlmostEqual(session.state()["head"]["pan"], rest["pan"], places=3)
        self.assertGreater(rest["pan"], 0.1)

        session.center_head()
        self.assertTrue(_wait(lambda: abs(session.state()["head"]["pan"]) < 0.01))

    def test_a_head_is_enough_to_jog(self) -> None:
        backend = HardwareBackend(None, None, self._head())
        session = self._session(backend)
        self.assertFalse(session.state()["hasArms"])

    def test_bad_head_commands_are_refused(self) -> None:
        session = JogSession(SimBackend("classic"), _FakePlanner)
        for head in ([1.0], "up", [float("nan"), 0.0]):
            with self.subTest(head), self.assertRaises(JogError):
                session.hold(0, 0, 0, 0, head=head)
        with self.assertRaisesRegex(JogError, "not connected"):
            session.center_head()


class HardwareBackendTest(unittest.TestCase):
    def test_session_holds_the_measured_pose_and_feeds_jelly(self) -> None:
        axol, jelly = _FakeAxol(), _FakeJelly()
        session = JogSession(HardwareBackend(axol, jelly), _FakePlanner, rate=200.0)
        thread, stop = _start(session)
        try:
            self.assertTrue(axol.entered and jelly.enabled)
            self.assertTrue(_wait(lambda: len(axol.sent) > 10))
            left, right = axol.sent[-1]
            # Streams the measured pose, gripper included.
            np.testing.assert_allclose(left, axol.left.positions)
            np.testing.assert_allclose(right, axol.right.positions)
            # No page connected: Jelly is never commanded, so its own
            # timeout keeps the wheels and lift stopped.
            self.assertEqual(jelly.commands, [])
            session.hold(0.5, 0.0, 0.0, 1)
            self.assertTrue(_wait(lambda: len(jelly.commands) > 0))
            self.assertEqual(jelly.commands[-1], (0.5, 0.0, 0.0, 1))
            state = session.state()
            self.assertEqual(state["mode"], "hardware")
            self.assertEqual(state["lift"]["raised"], 0.5)
            self.assertLess(state["lift"]["velocity"], 0.0)
            self.assertTrue(state["base"]["estimated"])
            time.sleep(HOLD_TIMEOUT_S + 0.1)
            count = len(jelly.commands)
            time.sleep(0.1)
            self.assertEqual(len(jelly.commands), count)
        finally:
            stop.set()
            thread.join(5)
        self.assertTrue(axol.exited and jelly.disabled)

    def test_a_page_in_a_background_tab_keeps_jelly_fed(self) -> None:
        # A browser runs a hidden tab's timers about once a second, so a
        # page left open behind another tab sends its idle hold at 1 Hz.
        # Jelly must see one steady command source, not one that goes
        # silent and comes back every second.
        axol, jelly = _FakeAxol(), _FakeJelly()
        session = JogSession(HardwareBackend(axol, jelly), _FakePlanner, rate=200.0)
        thread, stop = _start(session)
        try:
            session.hold(0.0, 0.0, 0.0, 0)
            self.assertTrue(_wait(lambda: len(jelly.commands) > 0))
            gaps: list[float] = []
            last_count, last_change = len(jelly.commands), time.monotonic()
            next_hold = time.monotonic() + 1.0
            end = time.monotonic() + 2.6
            while time.monotonic() < end:
                now = time.monotonic()
                if now >= next_hold:
                    session.hold(0.0, 0.0, 0.0, 0)
                    next_hold = now + 1.0
                count = len(jelly.commands)
                if count != last_count:
                    gaps.append(now - last_change)
                    last_count, last_change = count, now
                time.sleep(0.01)
            gaps.append(time.monotonic() - last_change)
            # Jelly counts its source silent after 200 ms.
            self.assertLess(max(gaps), 0.15)
            self.assertEqual(jelly.commands[-1], (0.0, 0.0, 0.0, 0))
        finally:
            stop.set()
            thread.join(5)

    def test_stop_drives_the_arms_to_rest_before_disabling(self) -> None:
        axol = _FakeAxol()
        # Start away from rest, as an arm left somewhere by a jog would be.
        axol.left.positions = axol.left.positions + np.array(
            [0.3] * 7 + [0.0], np.float32
        )
        session = JogSession(HardwareBackend(axol, None), _FakePlanner, rate=200.0)
        thread, stop = _start(session)
        self.assertTrue(_wait(lambda: session.state()["ready"]))
        stop.set()
        thread.join(5)
        self.assertTrue(axol.exited)
        left, right = axol.sent[-1]
        np.testing.assert_allclose(
            np.concatenate([left[:7], right[:7]]), rest_q(), atol=1e-6
        )
        self.assertAlmostEqual(float(left[7]), 0.3, places=6)  # grip kept

    def test_absent_arm_is_never_commanded(self) -> None:
        axol = _FakeAxol()
        axol.right = None  # type: ignore[assignment]
        session = JogSession(HardwareBackend(axol, None), _FakePlanner, rate=200.0)
        thread, stop = _start(session)
        try:
            self.assertTrue(_wait(lambda: len(axol.sent) > 3))
            self.assertIsNone(axol.sent[-1][1])
            self.assertIsNone(session.state()["lift"])
        finally:
            stop.set()
            thread.join(5)


# -- the jog operation and API ---------------------------------------------


def test_jog_is_a_hidden_alias_of_teleop() -> None:
    from almond_axol.cli.config import TeleopCmdConfig, parse
    from almond_axol.cli.jog import teleop_args
    from almond_axol.serve.commands import COMMANDS, build_argv, command_specs

    cmd = COMMANDS["jog"]
    assert cmd.alias_of == "teleop" and cmd.hidden
    assert cmd.is_operation and cmd.sim_capable and cmd.sim_flag == "sim"
    assert cmd.camera_mode == "teleop" and cmd.streams_video
    assert COMMANDS["teleop"].label == "Teleop"
    spec = {s["id"]: s for s in command_specs()}["jog"]
    assert spec["aliasOf"] == "teleop" and spec["hidden"] is True
    # Saved Jog args become Teleop's: the speeds move under page.
    args = teleop_args(
        {"sim": True, "kinematics.robot_model": "mobile", "arm_speed": 0.4, "kd": 1}
    )
    assert args == {
        "sim": True,
        "kinematics.robot_model": "mobile",
        "page.arm_speed": 0.4,
    }
    cfg = parse(TeleopCmdConfig, build_argv("jog", args))
    assert cfg.sim is True
    assert cfg.kinematics.robot_model == "mobile"
    assert cfg.page.arm_speed == 0.4


def test_axol_jog_runs_teleop_with_the_page_flags(caplog) -> None:
    from almond_axol.cli import jog

    with (
        patch("almond_axol.cli.teleop.main") as teleop_main,
        caplog.at_level("WARNING", logger="almond_axol.cli.jog"),
    ):
        jog.main(["--sim", "true", "--arm_speed", "0.4", "--rate_hz", "100"])
    teleop_main.assert_called_once_with(["--sim", "true", "--page.arm_speed", "0.4"])
    assert jog.JOG_RUNS_TELEOP in caplog.text
    assert "Teleop doesn't use --rate_hz." in caplog.text


def test_starting_jog_starts_teleop() -> None:
    from almond_axol.serve.runner import OperationRunner

    runner = OperationRunner()
    with patch.object(runner, "_build_config", side_effect=ValueError("stop")) as build:
        session = runner.start("jog", {"sim": True, "arm_speed": 0.4})
    assert session.command_id == "teleop"
    op_id, args = build.call_args.args
    assert op_id == "teleop"
    assert args["page.arm_speed"] == 0.4 and "arm_speed" not in args


def test_jog_reports_its_startup_and_becomes_ready() -> None:
    from almond_axol import progress

    tracker = progress.begin()
    try:
        session = JogSession(SimBackend("mobile"), _FakePlanner, rate=200.0)
        thread, stop = _start(session)
        try:
            assert _wait(tracker.to_dict, 1.0)
            assert _wait(lambda: tracker.is_ready, 5.0)
            report = tracker.to_dict()
            assert report["steps"] == ["arms", "ik"]
            assert report["current"] == 1
        finally:
            stop.set()
            thread.join(5)
    finally:
        progress.end(tracker)


class _FakeVRServer:
    instances: list[_FakeVRServer] = []

    def __init__(self, config: Any) -> None:
        self.expected = False
        self.manager: Any = "unset"
        self.open = False
        _FakeVRServer.instances.append(self)

    def set_video_expected(self, expected: bool) -> None:
        self.expected = expected

    def set_video_manager(self, manager: Any) -> None:
        self.manager = manager

    async def __aenter__(self) -> _FakeVRServer:
        self.open = True
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.open = False


class _FakeRelay:
    def __init__(self) -> None:
        self.closed = False

    def shutdown(self) -> None:
        self.closed = True


class _OneTickSession:
    def __init__(self, servers: list[_FakeVRServer]) -> None:
        self.servers = servers
        self.ran_open = False

    async def run(self, stop_event: Any) -> None:
        await asyncio.sleep(0.05)
        self.ran_open = all(s.open for s in self.servers)


def _camera_cfg(**kw: Any) -> Any:
    from almond_axol.cli.config import TeleopCmdConfig

    return TeleopCmdConfig(cameras={"overhead": 123}, **kw)


def test_streaming_cameras_closes_them_after_the_session() -> None:
    from almond_axol.cli import camera_stream

    _FakeVRServer.instances = []
    relay = _FakeRelay()
    session = _OneTickSession(_FakeVRServer.instances)
    with (
        patch("almond_axol.vr.VRServer", _FakeVRServer),
        patch("almond_axol.cli.teleop._stereo_serials_for", return_value=set()),
        patch("almond_axol.cli.teleop._start_video_relay", return_value=relay),
    ):
        asyncio.run(camera_stream.run_with_cameras(_camera_cfg(), session, None))
    (server,) = _FakeVRServer.instances
    assert server.expected and server.manager is relay
    assert session.ran_open and not server.open
    assert relay.closed


def test_a_camera_failure_never_stops_the_session() -> None:
    from almond_axol.cli import camera_stream

    _FakeVRServer.instances = []
    session = _OneTickSession(_FakeVRServer.instances)
    with (
        patch("almond_axol.vr.VRServer", _FakeVRServer),
        patch("almond_axol.cli.teleop._stereo_serials_for", return_value=set()),
        patch(
            "almond_axol.cli.teleop._start_video_relay",
            side_effect=RuntimeError("no ZED"),
        ),
    ):
        asyncio.run(camera_stream.run_with_cameras(_camera_cfg(), session, None))
    (server,) = _FakeVRServer.instances
    # Parked viewers hear there is no video, and the session still ran.
    assert server.manager is None and session.ran_open


def test_a_sim_session_streams_no_cameras() -> None:
    from almond_axol.cli import camera_stream
    from almond_axol.cli.config import TeleopCmdConfig

    _FakeVRServer.instances = []
    session = _OneTickSession([])
    run = camera_stream.run_with_cameras
    with patch("almond_axol.vr.VRServer", _FakeVRServer):
        asyncio.run(run(_camera_cfg(sim=True), session, None))
        asyncio.run(run(TeleopCmdConfig(), session, None))
    assert _FakeVRServer.instances == []


class _StubSession:
    def __init__(self) -> None:
        self.holds: list[tuple[Any, ...]] = []
        self.previews: list[list[float]] = []
        self.disconnected = 0

    def state(self) -> dict[str, Any]:
        return {"mode": "sim", "ready": True}

    def plan_arms(
        self,
        targets: dict[str, Any],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Any = None,
    ) -> dict[str, Any]:
        self.planned = targets
        self.grips = grips
        self.obstacles = obstacles
        if "right" in targets:
            raise JogError("The arms are still starting.")
        return {"id": 7, "arm": next(iter(targets))}

    def execute(self, plan_id: int) -> dict[str, Any]:
        if plan_id != 7:
            raise JogError("That plan is out of date. Plan the move again.")
        return {"id": 7, "duration": 1.0}

    def cancel(self) -> bool:
        return True

    def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
        if arm == "right":
            raise JogError("The arms are still starting.")
        return {"arm": arm, "opening": min(max(opening, 0.0), 1.0)}

    def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
        self.rest_obstacles = obstacles
        return {"id": 9, "duration": 2.0}

    def hold(
        self, vx: float, vy: float, wz: float, lift: int, source: str = "", **kw: Any
    ) -> None:
        assert source.startswith("ws-")
        self.holds.append((vx, vy, wz, lift))
        if kw.get("arms"):
            self.holds.append(("arms", kw["arms"], kw["frame"], kw["speed"]))

    def preview(
        self,
        arm: str,
        position: list[float],
        quaternion: list[float],
        *,
        obstacles: Any = None,
    ) -> dict[str, Any]:
        if arm != "left":
            raise JogError("Choose the left or right arm.")
        time.sleep(0.05)
        self.previews.append(position)
        self.preview_obstacles = obstacles
        return {"arm": arm, "joints": [0.0] * 7, "reachable": True}

    def release(self, source: str = "") -> None:
        self.holds.append(("release",))

    def disconnect(self, source: str = "") -> None:
        self.disconnected += 1


def _app(tmp_path: Path) -> Any:
    from almond_axol.serve import app as app_module

    static = tmp_path / "dist"
    static.mkdir()
    (static / "index.html").write_text("<html>app</html>")
    return app_module.create_app(static_dir=static)


def test_jog_api_without_a_session(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    with TestClient(_app(tmp_path)) as client:
        assert client.get("/api/jog/state").json() == {"running": False}
        body = {"arm": "left", "position": [0, 0, 0], "quaternion": QUAT}
        assert client.post("/api/jog/plan", json=body).status_code == 409
        assert client.post("/api/jog/execute", json={"id": 1}).status_code == 409
        assert client.post("/api/jog/cancel").status_code == 409
        assert client.post("/api/jog/rest").status_code == 409


def test_jog_api_plans_around_the_scene_unless_asked_not_to(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.serve.scene_link import SceneHub

    stub = _StubSession()
    scene = object()
    with (
        patch("almond_axol.jog.session.active_session", return_value=stub),
        TestClient(_app(tmp_path)) as client,
    ):
        body = {"arm": "left", "position": [0.1, 0.2, 0.3], "quaternion": QUAT}
        with patch.object(SceneHub, "obstacles", return_value=scene):
            assert client.post("/api/jog/plan", json=body).status_code == 200
            assert stub.obstacles is scene
            off = {**body, "avoidScene": False}
            assert client.post("/api/jog/plan", json=off).status_code == 200
            assert stub.obstacles is None
            with client.websocket_connect("/api/jog/ws") as ws:
                for seq, avoid in ((1, True), (2, False)):
                    ws.send_json(
                        {
                            "type": "preview",
                            "seq": seq,
                            "arm": "left",
                            "position": [0.1, 0.2, 0.3],
                            "quaternion": QUAT,
                            "avoidScene": avoid,
                        }
                    )
                    message = ws.receive_json()
                    while message["type"] != "preview":
                        message = ws.receive_json()
                    assert stub.preview_obstacles is (scene if avoid else None)
            # Go to rest goes around the scene too, unless the switch is off.
            assert client.post("/api/jog/rest").status_code == 200
            assert stub.rest_obstacles is scene
            rest_off = client.post("/api/jog/rest", json={"avoidScene": False})
            assert rest_off.status_code == 200
            assert stub.rest_obstacles is None
        # A scene that fails to read plans as without one.
        with patch.object(SceneHub, "obstacles", side_effect=RuntimeError("boom")):
            assert client.post("/api/jog/plan", json=body).status_code == 200
            assert stub.obstacles is None


def test_jog_api_routes_to_the_session(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    stub = _StubSession()
    with (
        patch("almond_axol.jog.session.active_session", return_value=stub),
        TestClient(_app(tmp_path)) as client,
    ):
        assert client.get("/api/jog/state").json() == {
            "running": True,
            "mode": "sim",
            "ready": True,
        }
        body = {"arm": "left", "position": [0.1, 0.2, 0.3], "quaternion": QUAT}
        assert client.post("/api/jog/plan", json=body).json()["id"] == 7
        refused = client.post("/api/jog/plan", json={**body, "arm": "right"})
        assert refused.status_code == 409
        assert refused.json()["error"] == "The arms are still starting."
        assert (
            client.post("/api/jog/plan", json={**body, "arm": "up"}).status_code == 422
        )
        pose = {"position": [0.1, 0.2, 0.3], "quaternion": QUAT}
        both = client.post("/api/jog/plan", json={"targets": {"left": pose}})
        assert both.json()["id"] == 7
        assert stub.planned == {"left": ([0.1, 0.2, 0.3], QUAT)}
        assert stub.grips is None
        client.post(
            "/api/jog/plan", json={"targets": {"left": pose}, "grips": {"left": 0.4}}
        )
        assert stub.grips == {"left": 0.4}
        assert client.post("/api/jog/plan", json={"arm": "left"}).status_code == 422
        grip = client.post("/api/jog/grip", json={"arm": "left", "opening": 0.7})
        assert grip.json() == {"arm": "left", "opening": 0.7}
        busy = client.post("/api/jog/grip", json={"arm": "right", "opening": 0.7})
        assert busy.status_code == 409
        assert (
            client.post("/api/jog/grip", json={"arm": "up", "opening": 1}).status_code
            == 422
        )
        assert client.post("/api/jog/execute", json={"id": 7}).json()["duration"] == 1.0
        assert client.post("/api/jog/execute", json={"id": 3}).status_code == 409
        assert client.post("/api/jog/cancel").json() == {"stopped": True}
        assert client.post("/api/jog/rest").json() == {"id": 9, "duration": 2.0}
        with client.websocket_connect("/api/jog/ws") as ws:
            assert ws.receive_json()["type"] == "state"
            ws.send_json({"type": "hold", "drive": [0.5, 0, 0], "lift": 1})
            ws.send_json({"type": "hold", "drive": [0.5, 0], "lift": 1})
            message = ws.receive_json()
            while message["type"] != "error":
                message = ws.receive_json()
            ws.send_json({"type": "release"})
            ws.receive_json()
            ws.send_json(
                {
                    "type": "hold",
                    "drive": [0, 0, 0],
                    "lift": 0,
                    "arms": {"left": [0, 0, 1, 0, 0, 0]},
                    "armFrame": "gripper",
                    "armSpeed": 0.5,
                }
            )
            # Previews: the newest wins, older and repeated seqs are dropped.
            for seq in (1, 2, 3, 3, 2):
                ws.send_json(
                    {
                        "type": "preview",
                        "seq": seq,
                        "arm": "left",
                        "position": [seq, 0, 0],
                        "quaternion": QUAT,
                    }
                )
            ws.send_json({"type": "preview", "seq": 4, "arm": "right"})
            replies = []
            while len(replies) < 2 or replies[-1]["seq"] != 4:
                message = ws.receive_json()
                if message["type"] == "preview":
                    replies.append(message)
            assert replies[-1]["error"] == "Choose the left or right arm."
            assert [r["seq"] for r in replies] == sorted({r["seq"] for r in replies})
            assert all(r["seq"] in (1, 2, 3, 4) for r in replies)
        assert _wait(lambda: stub.disconnected >= 1)
        assert (0.5, 0, 0, 1) in stub.holds
        assert ("release",) in stub.holds
        assert ("arms", {"left": [0, 0, 1, 0, 0, 0]}, "gripper", 0.5) in stub.holds
        # Previews ran in order, and the overtaken ones were skipped.
        assert stub.previews[0] == [1, 0, 0]
        assert stub.previews == sorted(stub.previews)
        assert len(stub.previews) < 3 or stub.previews[-1] == [3, 0, 0]


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_jog_operation_end_to_end_in_sim(tmp_path: Path) -> None:
    """Start ``jog`` (Teleop) through serve: plan, execute, lift and drive."""
    import functools

    from fastapi.testclient import TestClient

    from almond_axol import robot as robot_module
    from almond_axol.utils import affinity

    # Free ports for the headset server and the sim viewer: the fixed ones
    # (8000, 8002) are reclaimed from whatever holds them, which must never
    # be another test worker or a session running on this machine.
    sim = functools.partial(robot_module.Sim, port=_free_port())
    with (
        patch.object(robot_module, "Sim", sim),
        # Teleop refuses to start on a host that offers real-time scheduling
        # and denies it, which is every host without an rtprio grant (a CI
        # runner). This run is a sim that checks the page's flow, not the
        # scheduling, so it takes the operator's way to run without the grant.
        patch.dict(os.environ, {affinity.ALLOW_CFS_CONTROL_ENV: "1"}),
        TestClient(_app(tmp_path)) as client,
    ):
        started = client.post(
            "/api/op/start",
            json={
                "op": "jog",
                "args": {
                    "sim": True,
                    "kinematics.robot_model": "mobile",
                    "vr_server.port": _free_port(),
                },
            },
        )
        assert started.status_code == 200, started.text
        status = client.get("/api/op/status").json()
        assert status["session"]["command"] == "teleop"

        def ready() -> bool:
            # A session that ended before it was ready fails here with its
            # error, rather than as a wait that ran out.
            session = client.get("/api/op/status").json()["session"]
            ended = session["status"] not in ("starting", "running")
            assert not ended, f"{session['status']}: {session['error']}"
            return bool(client.get("/api/jog/state").json().get("ready"))

        try:
            assert _wait(ready, 240)
            assert _wait(lambda: client.get("/api/jog/state").json().get("tips"), 60)
            state = client.get("/api/jog/state").json()
            assert state["mode"] == "sim" and state["lift"]["raised"] == 1.0
            assert state["headset"]["connected"] is False
            tip = state["tips"]["left"]
            goal = [p + d for p, d in zip(tip["position"], (0.08, -0.04, 0.1))]
            body = {"arm": "left", "position": goal, "quaternion": tip["quaternion"]}
            # The arms play their startup move to rest first.
            replies: list[Any] = []

            def planned() -> bool:
                reply = client.post("/api/jog/plan", json=body)
                replies.append(reply.json())
                return reply.status_code == 200

            assert _wait(planned, 60), replies[-1]
            plan = replies[-1]
            assert client.get("/api/jog/state").json()["owner"] == "none"
            assert plan["reachable"], plan
            assert plan["positionError"] < 2e-3
            assert len(plan["path"]) > 2
            assert (
                client.post("/api/jog/execute", json={"id": plan["id"]}).status_code
                == 200
            )
            assert _wait(
                lambda: (
                    client.get("/api/jog/state").json().get("lastExecution") or {}
                ).get("status")
                == "done",
                30,
            )
            time.sleep(0.3)
            reached = client.get("/api/jog/state").json()["tips"]["left"]["position"]
            assert np.linalg.norm(np.subtract(reached, goal)) < 2e-3
            with client.websocket_connect("/api/jog/ws") as ws:
                for _ in range(20):
                    ws.send_json({"type": "hold", "drive": [0.6, 0.0, 0.0], "lift": -1})
                    time.sleep(0.05)
                state = client.get("/api/jog/state").json()
                assert state["lift"]["velocity"] < 0
                assert state["base"]["x"] > 0
            assert _wait(
                lambda: client.get("/api/jog/state").json()["base"]["command"]
                == [0, 0, 0],
                2,
            )
            # A live preview, then a held gripper jog, over the socket.
            right = client.get("/api/jog/state").json()["tips"]["right"]
            goal = [p + d for p, d in zip(right["position"], (0.05, 0.0, 0.05))]
            with client.websocket_connect("/api/jog/ws") as ws:
                ws.send_json(
                    {
                        "type": "preview",
                        "seq": 1,
                        "arm": "right",
                        "position": goal,
                        "quaternion": right["quaternion"],
                    }
                )
                message = ws.receive_json()
                while message["type"] != "preview":
                    message = ws.receive_json()
                assert message["reachable"] and len(message["joints"]) == 7
                for _ in range(20):
                    ws.send_json(
                        {
                            "type": "hold",
                            "drive": [0, 0, 0],
                            "lift": 0,
                            "arms": {"right": [0, 0, 1, 0, 0, 0]},
                        }
                    )
                    time.sleep(0.05)
                state = client.get("/api/jog/state").json()
                assert state["armJog"]["right"]["moving"]
                raised = state["tips"]["right"]["position"][2]
                assert raised - right["position"][2] > 0.02
            assert _wait(
                lambda: not client.get("/api/jog/state").json()["armJog"]["right"][
                    "moving"
                ],
                2,
            )
        finally:
            client.post("/api/op/stop")
        assert _wait(
            lambda: client.get("/api/jog/state").json() == {"running": False}, 20
        )


def test_the_page_planner_uses_the_picked_gripper() -> None:
    # The control panel sends a sim run's gripper as axol.gripper; it picks
    # the mobile Axol's URDF for the Teleop page's planner too.
    from almond_axol.cli.config import TeleopCmdConfig
    from almond_axol.cli.teleop import _page_planner

    cfg = TeleopCmdConfig(sim=True)
    cfg.kinematics.robot_model = "mobile"
    cfg.axol.gripper = "parcel"
    with (
        patch("almond_axol.kinematics.arm_ik.ArmKinematics") as kinematics,
        patch("almond_axol.jog.planner.JogPlanner"),
    ):
        _page_planner(cfg)()
    assert kinematics.call_args.args == ("mobile",)
    assert kinematics.call_args.kwargs["gripper"] == "parcel"


def test_jelly_only_startup_connects_to_jelly() -> None:
    from almond_axol import progress

    tracker = progress.begin()
    try:
        session = JogSession(
            HardwareBackend(None, _FakeJelly()), _FakePlanner, rate=200.0
        )
        thread, stop = _start(session)
        try:
            assert _wait(lambda: tracker.is_ready, 5.0)
            assert tracker.to_dict()["steps"] == ["jelly", "ik"]
            assert session.state()["hasArms"] is False
        finally:
            stop.set()
            thread.join(5)
    finally:
        progress.end(tracker)


def test_jog_follows_the_axol_arms_setting(tmp_path: Path) -> None:
    from almond_axol.serve.commands import COMMANDS
    from almond_axol.serve.settings import SettingsStore

    assert COMMANDS["jog"].arms_flag == "arms"
    store = SettingsStore(tmp_path / "settings.json")
    store.update(values={"robot.arms": False})
    assert store.merged_args("jog", {})["arms"] is False
    # Gravity compensation and waypoints have no arms switch.
    assert "arms" not in store.merged_args("gravity-comp", {})
    assert "arms" not in store.merged_args("waypoints", {})
