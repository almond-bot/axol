"""Recorded cases from a robot agent's run at a desk (Axol on Jelly v2).

``tests/data/planner_desk_run.npz`` holds the planning scene (its points
near the robot, mm) and the arms as they were:

- ``pick``: the left arm asked from rest for a part right of the middle of
  an open desk. It was refused after 71 s: "The way there passes under the
  edge of a table". IK from rest had jammed the hand under the desk.
- ``rest`` and ``high``: the right arm over the desk, going to rest. It
  stopped short six times: a few scene points where that arm hangs at rest,
  its own trace, left when it moved away.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.jog import controller as controller_module
from almond_axol.jog.backends import rest_q
from almond_axol.jog.controller import JogController
from almond_axol.jog.planner import JogPlanner, Way
from almond_axol.jog.ways import Budget, strays
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles

DATA = np.load(Path(__file__).parent / "data" / "planner_desk_run.npz")
RATE = 120.0
MARGIN_M = 0.04
TARGET_M = (0.03, 0.06)


class _Robot:
    mode = "hardware"
    has_arms = True

    def __init__(self, lift: float | None, has_base: bool = False) -> None:
        self.lift = lift
        self.has_base = has_base

    def lift_state(self) -> dict[str, Any] | None:
        return None if self.lift is None else {"raised": self.lift}

    def base_state(self) -> dict[str, float]:
        return {"x": 0.0, "y": 0.0, "yaw": 0.0}

    def base_speed(self) -> tuple[float, float]:
        return (0.5, 1.0)


@pytest.fixture(scope="module")
def planner() -> JogPlanner:
    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


def _scene(case: str, **kw: Any) -> Obstacles:
    kw.setdefault("margin", MARGIN_M)
    return Obstacles(DATA[f"{case}_mm"].astype(np.float64) / 1000.0, **kw)


def _controller(
    planner: Any, case: str, q: np.ndarray, grip: float = 0.6, **kw: Any
) -> JogController:
    robot = _Robot(float(DATA[f"{case}_lift"]), **kw)
    controller = JogController(robot, lambda: planner, rate=RATE)
    controller._build_planner()  # noqa: SLF001
    q = np.asarray(q, np.float32)
    controller.seed_arms(np.append(q[:7], grip), np.append(q[7:], grip))
    return controller


def _transit() -> Obstacles:
    return _scene("pick", target_m=TARGET_M)


def _pick() -> dict[str, tuple[list[float], list[float]]]:
    return {"left": (DATA["pick_position"].tolist(), DATA["pick_quaternion"].tolist())}


# -- the refused pick ----------------------------------------------------------------


def test_the_refused_pick_is_planned_clear_of_the_desk(
    planner: JogPlanner,
) -> None:
    controller = _controller(planner, "pick", DATA["pick_q"])
    plan = controller.plan_reaching(_pick(), {"left": 0.4}, obstacles=_transit())
    assert plan["problem"] is None and plan["reachable"] and not plan["blocked"]
    assert plan["positionError"] < 0.005
    trajectory = controller._last_plan.trajectory  # noqa: SLF001
    lift = float(DATA["pick_lift"])
    assert (
        planner.path_problem(trajectory, ["left"], _transit(), lift_raised=lift) is None
    )
    # The gripper folds up along the body and goes over: it never swings
    # far out to the side.
    tips = np.array([planner.kinematics.tip(q, "left")[0] for q in trajectory[::10]])
    assert tips[:, 1].max() < 0.65
    # The right arm holds still.
    np.testing.assert_array_equal(
        np.asarray(trajectory)[:, 7:], np.tile(DATA["pick_q"][7:], (len(trajectory), 1))
    )


def test_ik_from_rest_alone_ends_short_of_it(planner: JogPlanner) -> None:
    """Why it was refused: from where the arm hangs, IK stops at a wrist
    limit. In another posture the arm gets there."""
    position, quaternion = _pick()["left"]
    pose = controller_module._pose_from_request(position, quaternion)  # noqa: SLF001
    lift = float(DATA["pick_lift"])
    assert not planner.solve(DATA["pick_q"], "left", pose, lift).reached
    plan, way = planner.plan_ways(
        DATA["pick_q"], "left", [Way(pose)],
        speed=0.6, rate=RATE, min_duration=1.0, lift_raised=lift,
    )  # fmt: skip
    assert way is not None and plan.moves["left"].solution.reached


@pytest.mark.real_budgets
def test_a_target_past_reach_is_refused_at_once_and_says_why(
    planner: JogPlanner,
) -> None:
    controller = _controller(planner, "pick", DATA["pick_q"], has_base=False)
    controller._sim_navigation = True  # noqa: SLF001
    _, quaternion = _pick()["left"]
    far = [0.75, -0.35, 0.45]
    started = time.monotonic()
    plan = controller.plan_reaching(
        {"left": (far, quaternion)}, {"left": 0.4}, obstacles=_transit()
    )
    further = controller.plan_reach(
        "left", far, quaternion, obstacles=_transit(), T_torso_scene=np.eye(4)
    )
    took = time.monotonic() - started
    assert further is None and took < 6.0, took  # under 2 s; a busy machine is slower
    assert not plan["reachable"] and not plan["blocked"]
    assert "The left arm can't reach that from here. It gets within" in plan["problem"]
    with pytest.raises(controller_module.JogError, match="can't reach"):
        controller.execute(plan["id"])
    assert not controller.executing


def test_a_refusal_names_the_arm_that_reaches_it(
    planner: JogPlanner,
) -> None:
    """On the right side of the robot, close in: the right arm's side."""
    controller = _controller(planner, "pick", DATA["pick_q"])
    _, quaternion = _pick()["left"]
    plan = controller.plan_reaching(
        {"left": ([0.3, -0.36, 0.5], quaternion)}, {"left": 0.4}, obstacles=_transit()
    )
    assert plan["problem"] is not None and plan["otherArm"] == "right"
    assert plan["problem"].endswith("The right arm can reach it.")


def test_a_target_inside_something_says_where_it_is(
    planner: JogPlanner,
) -> None:
    controller = _controller(planner, "pick", DATA["pick_q"])
    _, quaternion = _pick()["left"]
    plan = controller.plan_reaching(
        {"left": ([0.45, 0.1, 0.30], quaternion)}, obstacles=_transit()
    )
    assert plan["blocked"] and "too close to something the cameras see at (" in (
        plan["problem"] or ""
    )


def test_choosing_a_pose_and_moving_there_plans_once(
    planner: JogPlanner, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller = _controller(planner, "pick", DATA["pick_q"])
    position, quaternion = (
        DATA["far_position"].tolist(),
        DATA["far_quaternion"].tolist(),
    )
    lower = [position[0], position[1], position[2] - 0.05]
    assert controller.reaches_clear(
        "left", [(position, quaternion), (lower, quaternion)], obstacles=_transit()
    )

    def again(*_a: Any, **_k: Any) -> None:
        raise AssertionError("planned twice")

    with monkeypatch.context() as patch:
        patch.setattr(JogPlanner, "plan_ways", again)
        plan = controller.plan_reaching(
            {"left": (position, quaternion)}, {"left": 0.4}, obstacles=_transit()
        )
    assert plan["problem"] is None and plan["reachable"]
    # Something new in the way: it is planned again.
    assert controller.reaches_clear(
        "left", [(position, quaternion)], obstacles=_transit()
    )
    trajectory = controller.planned_trajectory(controller._ahead[4].id)  # noqa: SLF001
    assert trajectory is None  # not a plan to run until it is asked for
    path = controller._ahead[4].trajectory  # noqa: SLF001
    along = np.asarray(path[len(path) * 2 // 3], np.float64)
    middle = planner.kinematics.tip(along, "left")[0]
    block = middle + np.stack(np.meshgrid(*[[-0.02, 0.0, 0.02]] * 3), -1).reshape(-1, 3)
    scene = _transit()
    scene = Obstacles(
        np.vstack([scene.points, block]), margin=MARGIN_M, target_m=TARGET_M
    )
    with monkeypatch.context() as patch:
        patch.setattr(JogPlanner, "plan_ways", again)
        with pytest.raises(AssertionError, match="planned twice"):
            controller.plan_reaching(
                {"left": (position, quaternion)}, {"left": 0.4}, obstacles=scene
            )


# -- going to rest -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "where"),
    [("rest", "q"), ("rest", "from"), ("high", "q"), ("high", "from")],
)
def test_the_right_arm_gets_to_rest_from_over_the_desk(
    planner: JogPlanner, case: str, where: str
) -> None:
    q = DATA[f"{case}_{where}"]
    parked = np.concatenate([q[:7], rest_q()[7:]])
    controller = _controller(planner, case, q)
    scene = _scene(case)
    move = controller.go_to_rest(obstacles=scene, parked=parked)
    assert move["reached"] and "problem" not in move
    assert 0 < len(move["ignored"]) <= 6
    running = controller.running_move()
    assert running is not None and running[1] == "right"
    trajectory = np.asarray(running[2], np.float64)
    np.testing.assert_allclose(trajectory[-1, 7:], rest_q()[7:], atol=1e-4)
    # It keeps its margin from everything else in the scene, or the gap it
    # starts with; beside the robot itself at rest, 2 cm.
    kin = planner.kinematics
    trace = np.asarray(move["ignored"])
    real = scene.without_near(trace, 1e-3)
    real = kin.scene_obstacles(
        real, trajectory[0], [kin.tip(trajectory[-1], "right")[0]]
    )
    start = min(0.04, float(kin.capsule_clearances(trajectory[0], "right", real).min()))
    gaps = [
        float(kin.capsule_clearances(row, "right", real).min())
        for row in trajectory[::6]
    ]
    assert min(gaps) >= min(0.02, start) - 0.004


def test_something_real_at_rest_is_not_taken_for_the_arms_trace(
    planner: JogPlanner,
) -> None:
    """A box where the right arm hangs at rest. The arm goes up and back,
    off the desk, hangs above it, and says what is in the way and where."""
    q = DATA["rest_q"]
    scene = _scene("rest")
    kin = planner.kinematics
    kin.set_lift(float(DATA["rest_lift"]))
    tip = kin.tip(rest_q().astype(np.float64), "right")[0]
    grid = np.arange(-0.06, 0.061, 0.02)
    box = np.stack(np.meshgrid(grid, grid, grid), -1).reshape(-1, 3)
    box = tip + np.array([0.0, 0.0, 0.06]) + box
    blocked = Obstacles(np.vstack([scene.points, box]), margin=MARGIN_M)
    controller = _controller(planner, "rest", q)
    controller._robot.lift = None  # noqa: SLF001 - no lift to try
    move = controller.go_to_rest(
        obstacles=blocked, parked=np.concatenate([q[:7], rest_q()[7:]])
    )
    assert move["reached"] is False
    assert "something the cameras see at (" in move["problem"]
    assert move["inTheWay"]["arm"] == "right"
    assert np.linalg.norm(np.asarray(move["inTheWay"]["point"]) - tip) < 0.25
    running = controller.running_move()
    assert running is not None
    end = kin.tip(np.asarray(running[2][-1], np.float64), "right")[0]
    start = kin.tip(q.astype(np.float64), "right")[0]
    # Never further out over the desk than it was.
    assert end[0] < start[0] + 0.02
    real = blocked
    if "ignored" in move:
        real = blocked.without_near(np.asarray(move["ignored"]), 1e-3)
    held = kin.scene_obstacles(real, q.astype(np.float64))
    last = np.asarray(running[2][-1], np.float64)
    assert float(kin.capsule_clearances(last, "right", held).min()) >= 0.02 - 0.004


def test_only_a_few_points_floating_alone_are_strays() -> None:
    table = np.stack(np.meshgrid(np.arange(0, 0.2, 0.02), np.arange(0, 0.2, 0.02)), -1)
    table = np.column_stack([table.reshape(-1, 2), np.zeros(100)])
    speck = np.array([[0.5, 0.5, 0.5], [0.52, 0.5, 0.5], [0.52, 0.52, 0.5]])
    beside = np.array([[0.1, 0.1, 0.04]])  # on its own, but near the table
    thing = np.array([[1.0, 1.0, 0.02 * k] for k in range(8)])
    points = np.vstack([table, speck, beside, thing])
    found = strays(Obstacles(points), np.ones(len(points), dtype=bool))
    assert np.flatnonzero(found).tolist() == [100, 101, 102]


# -- the searches' time -----------------------------------------------------------------


def test_a_budget_ends_a_search_where_it_is(planner: JogPlanner) -> None:
    now = [0.0]

    def clock() -> float:
        now[0] += 0.05  # every look at the clock costs something
        return now[0]

    position, quaternion = _pick()["left"]
    pose = controller_module._pose_from_request(position, quaternion)  # noqa: SLF001
    plan, way = planner.plan_ways(
        DATA["pick_q"], "left", [Way(pose)],
        speed=0.6, rate=RATE, min_duration=1.0,
        lift_raised=float(DATA["pick_lift"]), obstacles=_transit(),
        budget=Budget(0.2, clock=clock),
    )  # fmt: skip
    assert way is None and plan.problem
    assert len(plan.trajectory) == 1


@pytest.mark.real_budgets
def test_the_same_request_again_shares_the_time(planner: JogPlanner) -> None:
    controller = _controller(planner, "pick", DATA["pick_q"])
    q, at = controller.current_q(), np.array([0.4, 0.0, 0.5])
    budget, before = controller._budget_for("left", q, at, 1.3)  # noqa: SLF001
    assert before == 0.0 and budget.left > 1.0
    controller._refused = ("left", q, at, time.monotonic(), 1.2)  # noqa: SLF001
    budget, before = controller._budget_for("left", q, at + 0.01, 1.3)  # noqa: SLF001
    assert before == 1.2 and budget.left <= controller_module.LEAST_BUDGET_S
    budget, _ = controller._budget_for("right", q, at, 1.3)  # noqa: SLF001
    assert budget.left > 1.0
    budget, _ = controller._budget_for("left", q, at + 0.2, 1.3)  # noqa: SLF001
    assert budget.left > 1.0
    # Choosing between poses leaves the move its share.
    pose = DATA["far_position"].tolist(), DATA["far_quaternion"].tolist()
    controller._refused = (  # noqa: SLF001
        "left", q, np.asarray(pose[0]), time.monotonic(), 1.3,
    )  # fmt: skip
    started = time.monotonic()
    assert not controller.reaches_clear("left", [pose], obstacles=_transit())
    assert time.monotonic() - started < 2.0  # no search at all
    # A lift and base move is looked for in what is left of the request.
    pose = (at, np.eye(3))
    assert controller._budget_left("left", q, pose).left <= 1.2  # noqa: SLF001
    controller._refused = ("left", q, at, time.monotonic(), 2.6)  # noqa: SLF001
    left = controller._budget_left("left", q, pose).left  # noqa: SLF001
    assert left <= controller_module.LEAST_BUDGET_S


def test_a_move_space_answers_the_same_with_the_quicker_look(
    planner: JogPlanner,
) -> None:
    """The same answers with and without the quicker look, and what it lets
    through has nothing in the way."""
    kin = planner.kinematics
    lift = float(DATA["pick_lift"])
    kin.set_lift(lift)
    kin.set_gripper(0.6, 0.6)
    q0 = DATA["pick_q"].astype(np.float64)
    position, quaternion = _pick()["left"]
    pose = controller_module._pose_from_request(position, quaternion)  # noqa: SLF001
    scene = planner.obstacles_for(_transit(), q0, [pose], lift, grip=(0.6, 0.6))
    space = planner._space(q0, ["left"], _transit(), scene, {"left": pose})  # noqa: SLF001
    rng = np.random.default_rng(2)
    q = np.tile(q0, (400, 1))
    q[:, :7] += rng.normal(size=(400, 7)) * 0.5
    q = np.clip(q, kin.lower, kin.upper)
    ok = space.clear(q)
    assert 20 < ok.sum() < 380
    space.hurry()
    assert np.array_equal(space.clear(q), ok)
    assert all(space.fault(row) is None for row in q[ok][:25])
