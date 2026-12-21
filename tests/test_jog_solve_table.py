"""The planner's IK reaches a pose that a solve from the arm's rest pose
stalls short of, by starting again from the kinematics' seed table."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

# Both arms hanging at rest, as read on a robot (left 7, then right 7).
REST = np.array(
    [-0.229, -0.002, 0.0, 0.468, 0.001, 0.003, -0.237]
    + [0.223, 0.001, 0.0, -0.456, -0.004, -0.001, 0.231]
)
# Fingertips side by side in front of the robot, pointing down, each hand
# turned in: from rest, IK slides the left hand into a local minimum 57 mm
# short of it.
LEFT = (np.array([0.37, 0.10, 0.46]), R.from_euler("z", 90, degrees=True).as_matrix())


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


def test_a_solve_from_rest_that_stalls_starts_again_from_the_table(
    planner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    solved = planner.solve(REST, "left", LEFT, 1.0, grip=(1.0, 1.0), restart=True)
    assert solved.reached, (solved.position_error, solved.orientation_error)
    assert solved.position_error < 1e-3
    # Only the left arm moved, and it stays inside its joint limits.
    np.testing.assert_allclose(solved.q[7:], REST[7:])
    kin = planner.kinematics
    assert np.all(solved.q >= kin.lower - 1e-9) and np.all(solved.q <= kin.upper + 1e-9)
    # It keeps clear of the body and the other arm.
    assert float(np.min(kin.clearances(solved.q))) >= -1e-6

    # Without the table the same solve stops short: the case it is for.
    monkeypatch.setattr(planner, "_solve_from_table", lambda *a, **k: None)
    stalled = planner.solve(REST, "left", LEFT, 1.0, grip=(1.0, 1.0), restart=True)
    assert not stalled.reached
    assert stalled.position_error > 0.02


def test_without_restart_a_solve_stays_on_the_arm_s_branch(planner: Any) -> None:
    """The agent's one-arm moves choose among postures themselves: a plain
    solve still ends where IK from the arm's pose stops."""
    plain = planner.solve(REST, "left", LEFT, 1.0, grip=(1.0, 1.0))
    assert not plain.reached and plain.position_error > 0.02


def test_a_two_arm_plan_from_rest_reaches_both_poses(planner: Any) -> None:
    right = (
        np.array([0.37, -0.20, 0.46]),
        R.from_euler("z", -90, degrees=True).as_matrix(),
    )
    left = (np.array([0.37, 0.20, 0.46]), LEFT[1])
    plan = planner.plan_arms(
        REST, {"left": left, "right": right},
        speed=0.5, rate=60.0, min_duration=1.0, lift_raised=1.0,
        grip=(1.0, 1.0), restart=True,
    )  # fmt: skip
    assert plan.problem is None
    for arm, move in plan.moves.items():
        assert move.solution.reached, (arm, move.solution.position_error)
    kin = planner.kinematics
    gaps = [float(np.min(kin.clearances(q))) for q in plan.trajectory[::5]]
    assert min(gaps) >= -1e-6


def test_a_solve_that_reaches_from_where_the_arm_is_keeps_that_solution(
    planner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(
        planner, "_solve_from_table", lambda *a, **k: calls.append(a) or None
    )
    tip = planner.tips(REST)[0]
    near = (np.asarray(tip[0], np.float64) + (0.03, 0.0, 0.03), np.asarray(tip[1]))
    solved = planner.solve(REST, "left", near, 1.0, grip=(1.0, 1.0), restart=True)
    assert solved.reached
    assert not calls  # the table is only for a solve that stalls
    # Close to where the arm is: no jump to another branch.
    assert float(np.max(np.abs(solved.q - REST))) < 0.5


def test_a_pose_out_of_reach_still_returns_the_closest(planner: Any) -> None:
    far = (np.array([1.5, 0.1, 0.46]), LEFT[1])
    solved = planner.solve(REST, "left", far, 1.0, grip=(1.0, 1.0), restart=True)
    assert not solved.reached
    assert np.isfinite(solved.position_error)
    assert solved.position_error < 1.5
