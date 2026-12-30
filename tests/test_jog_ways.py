"""Reaching a point another way before refusing it.

Three refusals from a robot agent's run on a desk, on the sim robot:

- a point on top of the desk, refused as "under the edge of a table": the
  lined-up pose was millimetres inside the clearance margin, and sliding to
  the nearest clear pose from below ended under the desk's edge;
- points on the desk in front of the robot, refused as out of reach by a few
  centimetres: the gripper turned half a turn, or leaning toward the
  shoulder, reaches them.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.jog import planner as planner_module
from almond_axol.jog.backends import rest_q
from almond_axol.jog.controller import REACH_LEANS_DEG, JogController
from almond_axol.jog.planner import PATH_UNDER, JogPlanner
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles

RATE = 120.0
TRANSIT_MARGIN_M = 0.04
TRANSIT_TARGET_M = (0.03, 0.06)


class _Robot:
    mode = "sim"
    has_arms = True
    has_base = False

    def __init__(self, lift: float) -> None:
        self.lift = lift

    def lift_state(self) -> dict[str, Any]:
        return {"raised": self.lift}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None


@pytest.fixture(scope="module")
def planner() -> Any:
    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


def _controller(planner: Any, q: np.ndarray, lift: float) -> JogController:
    controller = JogController(_Robot(lift), lambda: planner, rate=RATE)
    controller._build_planner()  # noqa: SLF001
    q = np.asarray(q, np.float32)
    controller.seed_arms(np.append(q[:7], 1.0), np.append(q[7:], 1.0))
    return controller


def _fingers(quaternion: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """The way the fingers point and their closing line, for a tip pose."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_quat(quaternion).as_matrix()
    return -R[:, 2], R[:, 0]


# -- a point on top of a desk ------------------------------------------------------------

LIFT = 0.986
DESK_Z = 0.286
DESK_EDGE_X = 0.28
POINT = (0.466, 0.224)


def _desk(top: float) -> Obstacles:
    """A desk in front of the robot, its near edge 28 cm out, as the scene
    holds it for a move that touches nothing: 2 cm cells, their centres at
    ``top``, and the edge's cells down its front."""
    xs, ys = np.meshgrid(np.arange(DESK_EDGE_X, 0.9, 0.02), np.arange(-0.6, 0.6, 0.02))
    surface = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, top)])
    ys, zs = np.meshgrid(np.arange(-0.6, 0.6, 0.02), np.arange(top - 0.06, top, 0.02))
    front = np.column_stack([np.full(ys.size, DESK_EDGE_X), ys.ravel(), zs.ravel()])
    return Obstacles(
        np.vstack([surface, front]),
        margin=TRANSIT_MARGIN_M,
        target_m=TRANSIT_TARGET_M,
    )


def _lined_up(planner: Any) -> tuple[np.ndarray, np.ndarray]:
    """The gripper lined up 10 cm above the point on the desk, fingers
    down, turned as the left gripper hangs at rest."""
    from scipy.spatial.transform import Rotation

    from almond_axol.agent.grasp import orient_along, quat_axes

    planner.kinematics.set_lift(LIFT)
    tip = planner.kinematics.tip(rest_q().astype(np.float64), "left")
    quaternion = orient_along(
        np.array([0.0, 0.0, 1.0]), Rotation.from_matrix(tip[1]).as_quat().tolist()
    )
    rotation = np.stack(quat_axes(quaternion), 1).astype(np.float32)
    return np.array([*POINT, DESK_Z + 0.10], np.float32), rotation


def _just_inside_the_margin(planner: Any) -> Obstacles:
    """The desk as high as leaves the lined-up hand 2 to 4 mm inside the
    margin (on the robot: the rim of a box beside the point, 3.8 cm from a
    finger where the margin is 4 cm)."""
    kin = planner.kinematics
    target = _lined_up(planner)
    free = planner.solve(rest_q(), "left", target, LIFT, grip=(1.0, 1.0))
    assert free.reached
    q = np.asarray(free.q, np.float64)
    for top in np.arange(DESK_Z, DESK_Z + 0.08, 0.001):
        desk = _desk(float(top))
        scene = kin.scene_obstacles(desk, rest_q().astype(np.float64), [target[0]])
        gap = float(kin.capsule_clearances(q, "left", scene).min())
        if TRANSIT_MARGIN_M - 0.004 <= gap <= TRANSIT_MARGIN_M - 0.002:
            return desk
    raise AssertionError("no desk height puts the hand just inside the margin")


def test_a_pose_just_inside_the_margin_is_solved_from_above(planner: Any) -> None:
    desk = _just_inside_the_margin(planner)
    target = _lined_up(planner)
    q = rest_q()
    scene = planner.obstacles_for(desk, q, [target], LIFT, grip=(1.0, 1.0))
    clear, free = planner.solve_clear(
        q, "left", target, LIFT, grip=(1.0, 1.0), obstacles=scene
    )
    assert free.reached and clear is not free
    # Held off by the margin: a few millimetres above the pose, and reached.
    assert clear.reached
    assert planner_module.REACH_POS_TOLERANCE_M < clear.position_error <= 0.005
    assert clear.tip[0][2] > target[0][2]
    kin = planner.kinematics
    gap = float(
        kin.capsule_clearances(np.asarray(clear.q, np.float64), "left", scene).min()
    )
    assert gap >= TRANSIT_MARGIN_M - 1e-3
    assert not planner.blocked(clear, free)


def test_a_point_on_a_desk_is_not_refused_as_under_its_edge(
    planner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From rest (the gripper below the desk's top, in front of its edge)
    to the lined-up pose over the desk. The plan goes up and over the edge
    and keeps the whole margin. Without the solve from above, the goal was
    a pose jammed under the edge, and the plan was refused for it."""
    desk = _just_inside_the_margin(planner)
    target = _lined_up(planner)
    kw = dict(
        speed=0.6, rate=RATE, min_duration=1.0, lift_raised=LIFT, grip=(1.0, 1.0),
        obstacles=desk,
    )  # fmt: skip
    plan = planner.plan_arms(rest_q(), {"left": target}, **kw)
    move = plan.moves["left"]
    assert plan.problem is None and move.solution.reached and not move.blocked
    assert move.solution.position_error <= 0.005
    kin = planner.kinematics
    scene = kin.scene_obstacles(desk, rest_q().astype(np.float64), [target[0]])
    gaps = [
        float(kin.capsule_clearances(np.asarray(q, np.float64), "left", scene).min())
        for q in plan.trajectory[::8]
    ]
    assert min(gaps) >= TRANSIT_MARGIN_M - planner_module._PATH_SLACK_M  # noqa: SLF001
    # As it was: no solve from above.
    with monkeypatch.context() as patch:
        patch.setattr(JogPlanner, "_from_above", lambda *_a, **_k: None)
        before = planner.plan_arms(rest_q(), {"left": target}, **kw)
    assert before.problem == PATH_UNDER


# -- points in front of the robot --------------------------------------------------------

# A line-up from rest, 47 cm above and 47 cm out: as asked the wrist runs
# into its limits 3.7 cm short.
FAR_LIFT = 0.863
FAR_POSITION = [0.4654, 0.0567, 0.4683]
FAR_QUATERNION = [0.0, 0.0, 0.93574, 0.35268]
# Going in on a part from a lined-up pose, straight down 11 cm at arm's
# length: 2.3 cm short with the fingers straight down.
IN_LIFT = 0.992
IN_Q = [0.8514, 0.083, -0.7257, 0.6263, 0.6451, 0.7146, -1.3288,
        0.1571, 0.0, 0.0, -0.3142, 0.0, 0.0, 0.1571]  # fmt: skip
IN_POSITION = [0.5522, 0.0648, 0.273]
IN_QUATERNION = [0.0, 0.0, 0.78924, 0.61408]


def test_the_gripper_turned_half_a_turn_reaches_a_point(planner: Any) -> None:
    controller = _controller(planner, rest_q(), FAR_LIFT)
    target = {"left": (FAR_POSITION, FAR_QUATERNION)}
    asked = controller.plan_arms(target)
    assert not asked["reachable"] and asked["positionError"] > 0.03
    assert "relaxed" not in asked
    plan = controller.plan_reaching(target)
    assert plan["reachable"] and not plan["blocked"] and plan["problem"] is None
    assert plan["positionError"] < 0.002
    assert plan["relaxed"]["turned"] is True
    # The same grasp: the fingers point the same way and close on the same
    # line, the other way round.
    way, line = _fingers(FAR_QUATERNION)
    got_way, got_line = _fingers(plan["reached"]["quaternion"])
    lean = math.degrees(math.acos(float(np.clip(way @ got_way, -1.0, 1.0))))
    assert lean <= plan["relaxed"]["lean_deg"] + 2.5
    assert float(line @ got_line) < -0.95
    np.testing.assert_allclose(plan["reached"]["position"], FAR_POSITION, atol=0.002)


def test_a_gripper_that_turned_stays_turned_for_the_next_move(planner: Any) -> None:
    """After a line-up that turned the gripper, the next pose (given the
    first way round again, 5 cm down) is planned the way the gripper is:
    the wrist doesn't swing half a turn next to the object."""
    controller = _controller(planner, rest_q(), FAR_LIFT)
    plan = controller.plan_reaching({"left": (FAR_POSITION, FAR_QUATERNION)})
    assert plan["relaxed"]["turned"]
    controller.execute(plan["id"])
    while controller.executing:
        controller.step_arms(None, 1.0 / RATE)
    before = controller.current_q()
    lower = [FAR_POSITION[0], FAR_POSITION[1], FAR_POSITION[2] - 0.05]
    following = controller.plan_reaching({"left": (lower, FAR_QUATERNION)})
    assert following["reachable"] and following["relaxed"]["turned"] is True
    travel = np.abs(np.asarray(following["joints"]) - before[:7])
    assert float(travel.max()) < 1.0
    # Not for a caller that asks for the pose as given (the page).
    assert "relaxed" not in controller.plan_arms({"left": (lower, FAR_QUATERNION)})


def test_leaning_the_fingers_toward_the_shoulder_reaches_a_point(
    planner: Any,
) -> None:
    controller = _controller(planner, np.asarray(IN_Q), IN_LIFT)
    target = {"left": (IN_POSITION, IN_QUATERNION)}
    asked = controller.plan_arms(target)
    assert not asked["reachable"] and asked["positionError"] > 0.015
    plan = controller.plan_reaching(target)
    assert plan["reachable"] and plan["problem"] is None
    relaxed = plan["relaxed"]
    # 10 cm from the target: the gripper leans, and does not turn round.
    assert relaxed["turned"] is False and relaxed["lean_deg"] in REACH_LEANS_DEG
    np.testing.assert_allclose(plan["reached"]["position"], IN_POSITION, atol=0.002)
    way, line = _fingers(IN_QUATERNION)
    got_way, got_line = _fingers(plan["reached"]["quaternion"])
    # About the closing line (the fingertips stay level), by that much, the
    # wrist coming back toward the shoulder (the fingers pointing out).
    assert float(line @ got_line) > 0.999
    lean = math.degrees(math.acos(float(np.clip(way @ got_way, -1.0, 1.0))))
    assert lean == pytest.approx(relaxed["lean_deg"], abs=2.5)
    assert got_way[0] > way[0] + 0.1


def test_a_pose_in_reach_is_planned_as_asked(planner: Any) -> None:
    controller = _controller(planner, rest_q(), FAR_LIFT)
    tip = planner.kinematics.tip(rest_q().astype(np.float64), "left")
    from scipy.spatial.transform import Rotation

    quaternion = Rotation.from_matrix(tip[1]).as_quat().tolist()
    target = {"left": ([0.3, 0.25, 0.2], quaternion)}
    plan = controller.plan_reaching(target)
    assert plan["reachable"] and "relaxed" not in plan
    asked = controller.plan_arms(target)
    np.testing.assert_allclose(plan["joints"], asked["joints"], atol=1e-5)


# -- no swinging round for a small move ------------------------------------------------

# The left arm's moves of a pick and place at a desk on a robot: where the arm
# was and where its gripper was sent. Five of them had swung the arm round
# into another posture: 434 to 1040 degrees of joint travel for 2 to 8 cm.
SMALL = np.load(Path(__file__).parent / "data" / "planner_small_moves.npz")


@pytest.mark.parametrize("row", range(len(SMALL["at"])), ids=SMALL["at"].tolist())
def test_a_small_move_turns_the_joints_a_little_or_is_refused(
    planner: Any, row: int
) -> None:
    q = SMALL["q"][row]
    controller = _controller(planner, q, float(SMALL["lift"][row]))
    position = SMALL["position"][row]
    plan = controller.plan_reaching(
        {"left": (position.tolist(), SMALL["quaternion"][row].tolist())}
    )
    if plan["problem"] is not None:
        return
    path = np.asarray(controller.planned_trajectory(plan["id"]), np.float64)
    away = float(np.linalg.norm(position - planner.kinematics.tip(q, "left")[0]))
    tips = np.array([planner.kinematics.tip(p, "left")[0] for p in path[::6]])
    if away < 0.15:
        assert np.abs(path[:, :7] - q[:7]).max() < math.radians(70)
        went = np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()
        assert went < 2 * away + 0.1


def test_an_arm_in_the_wrong_posture_says_what_to_do(planner: Any) -> None:
    row = SMALL["at"].tolist().index("050443")
    controller = _controller(planner, SMALL["q"][row], float(SMALL["lift"][row]))
    target = (SMALL["position"][row].tolist(), SMALL["quaternion"][row].tolist())
    plan = controller.plan_reaching({"left": target})
    assert "Go to rest, then line up again." in plan["problem"]


@pytest.mark.parametrize("yaw", [0, 45, 90, 180, 225, 270, 315])
@pytest.mark.parametrize("at", [(0.428, 0.092), (0.404, 0.084), (0.424, 0.009)])
def test_lining_up_leaves_room_to_go_down_and_back_up(
    planner: Any, at: tuple[float, float], yaw: int
) -> None:
    """The gripper's way round given, as a pick asks: the arm gets there in a
    posture that goes on down to the desk and up again."""
    from scipy.spatial.transform import Rotation

    q = SMALL["q"][0]
    quaternion = Rotation.from_euler("z", yaw, degrees=True).as_quat().tolist()
    for k, z in enumerate((0.424, 0.35, 0.32, 0.42)):
        controller = _controller(planner, q, float(SMALL["lift"][0]))
        plan = controller.plan_reaching({"left": ([*at, z], quaternion)}, turn=False)
        assert plan["problem"] is None, (k, plan["problem"])
        path = np.asarray(controller.planned_trajectory(plan["id"]), np.float64)
        if k:
            assert np.abs(path[-1] - path[0]).max() < math.radians(60)
        q = path[-1]
