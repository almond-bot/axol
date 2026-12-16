"""The robot agent on a captured desk: Axol on Jelly v2 parked against it.

``tests/data/thor_desk_scene.npz`` is the head camera's view of the desk
where a line-up drove the left arm toward the desk edge (built by
``tests/tools/thor_desk_scene.py``): the fused scene's cells and a coarse
copy of the depth. The glasses lie about 30 cm onto the desk, left of
centre. The agent picked them at these points on the overhead image.

The arm plans run on the sim robot through the agent's own code path
(:class:`~almond_axol.agent.robot.RobotTools` on a
:class:`~almond_axol.jog.session.JogSession`).
"""

from __future__ import annotations

import math
import pickle
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from almond_axol.agent import grasp as g
from almond_axol.agent import robot as agent_robot
from almond_axol.agent.robot import (
    NO_SUPPORT_IN_SCENE,
    PICK_TILTS_DEG,
    TRANSIT_MARGIN_M,
    TRANSIT_TARGET_M,
    AgentError,
    RobotTools,
)
from almond_axol.scene import clouds as live_clouds

DATA = Path(__file__).parent / "data" / "thor_desk_scene.npz"
# The agent's finger points on the 1280 x 800 overhead image.
POINTS = (588.0, 345.0, 596.0, 393.0)
LIFT = 0.898


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics
    from almond_axol.kinematics.config import KinematicsConfig

    config = KinematicsConfig(
        robot_model="mobile",
        gripper="parallel",
        jelly_design="v2",
        wrist_camera="zed_x_nano",
    )
    return JogPlanner(
        ArmKinematics(
            "mobile",
            gripper="parallel",
            jelly="v2",
            wrist_camera="zed_x_nano",
            collision=config.self_collision,
            collision_margin=config.self_collision_margin,
        )
    )


@pytest.fixture
def session(planner: Any) -> Any:
    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.session import JogSession
    from tests.test_jog import _start, _wait

    backend = SimBackend("mobile")
    backend.lift.raised = LIFT
    session = JogSession(backend, lambda: planner, rate=60.0)
    thread, stop = _start(session)
    try:
        assert _wait(lambda: session.state()["ready"], 30.0)
        yield session
    finally:
        stop.set()
        thread.join(5)


class DeskHub:
    """The scene hub's part the agent uses, over the captured desk.

    ``scene``: whether the planning scene holds the desk (False: the scene
    started over and has no cells yet). ``problem``: what
    :meth:`planning_problem` says (the head camera stopped, say).
    """

    epoch = 1

    def __init__(
        self,
        session: Any,
        *,
        scene: bool = True,
        problem: str | None = None,
        keep: Any = None,
    ) -> None:
        from almond_axol.constants import urdf_path
        from almond_axol.scene.urdf_chain import UrdfChain, lift_travel

        data = np.load(DATA)
        self.voxel = float(data["voxel"])
        self.cells = (data["cells"].astype(np.float64) + 0.5) * self.voxel
        self.keys = set(map(tuple, data["cells"].astype(np.int64).tolist()))
        self.session = session
        self.scene = scene
        self.problem = problem
        self.keep = keep
        path = urdf_path(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
        self.chain = UrdfChain.load(path)
        self.travel = lift_travel(path)
        w, h = (int(v) for v in data["image_size"])
        # The agent sees the image at 1280 wide; only its size matters here.
        ok, jpeg = cv2.imencode(".jpg", np.full((800, 1280, 3), 128, np.uint8))
        assert ok
        self.cloud = live_clouds.encode_cloud(
            1,
            1,
            0.0,
            "overhead",
            tuple(float(v) for v in data["K"]),
            data["T_scene_cam"],
            data["depth_mm"].astype(np.float32) / 1000.0,
            jpeg.tobytes(),
            (w, h),
        )

    def latest_cloud(self, slot: str) -> bytes | None:
        return self.cloud if slot == "overhead" else None

    def cloud_slots(self) -> list[str]:
        return ["overhead"]

    def planning_problem(self) -> str | None:
        return self.problem

    def torso_from_scene(self) -> np.ndarray:
        x, y, yaw = self.session.controller.base_pose()
        raised = self.session.controller.lift_raised()
        T_world_base = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        T_world_base[:2, :2] = [[c, -s], [s, c]]
        T_world_base[:2, 3] = (x, y)
        T_base_torso = self.chain.relative(
            "root", "floor", {"lift": (1.0 - raised) * self.travel}
        )
        return np.linalg.inv(T_world_base @ T_base_torso)

    def desk(self) -> np.ndarray:
        """The cells in the torso frame now."""
        T = self.torso_from_scene()
        return self.cells @ T[:3, :3].T + T[:3, 3]

    def obstacles(self) -> Any:
        from almond_axol.kinematics.arm_ik import Obstacles

        if not self.scene:
            return None
        points = self.desk()
        points = points[(points * points).sum(1) <= 1.5**2]
        if self.keep is not None:
            points = points[self.keep(points)]
        return Obstacles(points, radius=self.voxel / 2.0)

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        d = np.asarray(direction, np.float64)
        d = d / np.linalg.norm(d)
        s = np.arange(0.0, 3.0, self.voxel / 8.0)
        samples = np.asarray(origin, np.float64) + s[:, None] * d
        cells = np.floor(samples / self.voxel).astype(np.int64)
        hit = next(
            (i for i, c in enumerate(map(tuple, cells.tolist())) if c in self.keys),
            None,
        )
        T = self.torso_from_scene()
        return {
            "type": "pick",
            "hit": None
            if hit is None
            else {"point": samples[hit].tolist(), "normal": [0.0, 0.0, 1.0]},
            "T_torso_scene": T[:3, :4].reshape(-1).tolist(),
        }


def _desk_edge(points: np.ndarray) -> tuple[float, float]:
    """The desk's front edge (torso x) and top (torso z) in its cells."""
    top = points[
        (points[:, 0] > 0.1)
        & (points[:, 0] < 0.8)
        & (np.abs(points[:, 1]) < 0.4)
        & (points[:, 2] > 0.2)
        & (points[:, 2] < 0.45)
    ]
    z = float(np.median(top[:, 2]))
    flat = top[np.abs(top[:, 2] - z) < 0.03]
    return float(np.percentile(flat[:, 0], 2)), z


def _transit(hub: DeskHub) -> Any:
    return hub.obstacles().with_margin(TRANSIT_MARGIN_M, TRANSIT_TARGET_M)


def _no_motion(session: Any, q0: np.ndarray) -> bool:
    return float(np.max(np.abs(session.current_q() - q0))) < 1e-6


def test_the_desk_is_where_the_robot_stood_against_it(session: Any) -> None:
    hub = DeskHub(session)
    edge, top = _desk_edge(hub.desk())
    # Parked with Jelly's front 6 cm from the desk edge; the lift at 89.8%.
    assert 0.17 < edge < 0.24, edge
    assert 0.29 < top < 0.36, top


def test_the_line_up_reaches_the_glasses_round_the_desk_and_centred_on_them(
    session: Any, planner: Any
) -> None:
    hub = DeskHub(session)
    tools = RobotTools(lambda: session, hub, grip_s=0.2)
    tools.look("overhead")
    chosen = tools._finger_grasp("overhead", *POINTS)  # noqa: SLF001
    assert chosen.side == "left"

    # The fingers close on the middle of the glasses: the grasp sits under
    # the midpoint of the two finger points (their rays met at the top's
    # height), centred between the fingers, whatever the lean.
    look = tools.last_look("overhead")
    T = hub.torso_from_scene()
    top = np.asarray(chosen.grasp.point)
    ends = []
    for x, y in (POINTS[:2], POINTS[2:]):
        o, d = tools.ray(look, x, y)
        o, d = T[:3, :3] @ o + T[:3, 3], T[:3, :3] @ d
        ends.append(o + d * (top[2] - o[2]) / d[2])
    middle = (ends[0] + ends[1]) / 2.0
    grasp = np.asarray(chosen.grasp.grasp[0])
    assert np.linalg.norm(grasp[:2] - middle[:2]) < 0.003, (grasp, middle)
    assert chosen.width == pytest.approx(np.linalg.norm(ends[1] - ends[0]), abs=1e-3)

    # Straight down, the line-up's path from rest is blocked by the desk,
    # so the pick leans back toward the shoulder, and only by a step whose
    # line-up plans clear of the scene.
    z = g.quat_axes(chosen.grasp.grasp[1])[2]
    tilt = math.degrees(math.acos(float(z[2])))
    assert any(abs(tilt - t) < 0.5 for t in PICK_TILTS_DEG[1:]), tilt
    assert tools._in_reach(session, chosen)  # noqa: SLF001
    tools_straight = RobotTools(lambda: session, hub)
    tools_straight._in_reach = lambda *_a: True  # type: ignore[method-assign]
    tools_straight.look("overhead")
    straight = tools_straight._finger_grasp("overhead", *POINTS)  # noqa: SLF001
    assert not tools._in_reach(session, straight)  # noqa: SLF001
    assert np.allclose(straight.grasp.grasp[0], chosen.grasp.grasp[0])

    # The line-up runs, and the move is kept for replay with its trajectory.
    _jpeg, out = tools.line_up("overhead", *POINTS)
    assert out["arm"] == "left"
    kept = sorted(agent_robot.MOVES_DIR.glob("*-left.pkl"))
    assert len(kept) == 1
    with kept[0].open("rb") as f:
        move = pickle.load(f)
    assert move["outcome"] == "done"
    assert move["obstacles"] is not None and move["q"] is not None
    trajectory = np.asarray(move["trajectory"])
    assert len(trajectory) > 1 and move["rate"] == pytest.approx(60.0)

    # The whole trajectory keeps clear of the desk by the transit margin,
    # takes a short route, and never puts an arm part below the desk top
    # past its edge.
    assert (
        planner.path_problem(
            list(trajectory), ["left"], _transit(hub), lift_raised=LIFT
        )
        is None
    )
    assert planner.wanders(list(trajectory), ["left"]) is None
    assert len(trajectory) / 60.0 < 10.0
    edge, desk_top = _desk_edge(hub.desk())
    kin = planner.kinematics
    kin.set_lift(LIFT)
    for q in trajectory[::3]:
        a, b, r, _hand = kin.capsules(np.asarray(q, np.float64)[:7], "left")
        for t in (0.0, 0.5, 1.0):
            p = a + (b - a) * t
            assert not np.any((p[:, 0] + r > edge) & (p[:, 2] - r < desk_top)), q
    (tip, _), _ = planner.tips(session.current_q())
    assert np.linalg.norm(tip - np.asarray(chosen.grasp.approach[0])) < 0.01

    # Go to rest from there plans round the desk too.
    controller = session.controller
    move = controller.go_to_rest(obstacles=_transit(hub))
    running = controller.running_move()
    assert running is not None and running[0] == move["id"]
    assert (
        planner.path_problem(
            list(running[2]), ["left", "right"], hub.obstacles(), lift_raised=LIFT
        )
        is None
    )


def test_a_line_up_on_a_scene_without_the_desk_is_refused(
    session: Any, planner: Any
) -> None:
    """The incident: the scene started over when the lidar found the robot
    on the map, and the head camera's relay crashed four seconds later, so
    the line-up planned with no desk and drove the arm under its edge."""
    from almond_axol.serve.scene_link import HEAD_CAMERA_DOWN

    q0 = session.current_q().copy()
    # The head camera stopped: no arm move.
    hub = DeskHub(session, problem=HEAD_CAMERA_DOWN)
    tools = RobotTools(lambda: session, hub, grip_s=0.2)
    tools.look("overhead")
    with pytest.raises(AgentError, match="overhead camera stopped"):
        tools.line_up("overhead", *POINTS)
    assert _no_motion(session, q0)
    # The scene is live but holds none of the desk yet: the overhead depth
    # shows the desk under the glasses, the scene doesn't.
    hub = DeskHub(session, scene=False)
    tools = RobotTools(lambda: session, hub, grip_s=0.2)
    tools.look("overhead")
    with pytest.raises(AgentError) as refused:
        tools.line_up("overhead", *POINTS)
    assert str(refused.value) == NO_SUPPORT_IN_SCENE
    assert _no_motion(session, q0)
    assert not list(agent_robot.MOVES_DIR.glob("*.pkl"))

    # The move the robot ran: straight down, planned with no scene. Its tip
    # goes forward under the desk top, through the edge.
    chosen = tools._finger_grasp("overhead", *POINTS)  # noqa: SLF001
    z = g.quat_axes(chosen.grasp.grasp[1])[2]
    assert z[2] > 0.999
    target = g.quat_axes(chosen.grasp.approach[1])
    pose = (
        np.asarray(chosen.grasp.approach[0], np.float32),
        np.stack(target, 1).astype(np.float32),
    )
    plan = planner.plan(
        q0, "left", pose, speed=0.6, rate=60.0, min_duration=1.0, lift_raised=LIFT
    )
    trajectory = plan.trajectory
    edge, desk_top = _desk_edge(DeskHub(session).desk())
    tips = np.array([planner.tips(q)[0][0] for q in trajectory])
    assert np.any((tips[:, 0] > edge) & (tips[:, 2] < desk_top - 0.05))
    # Checked against the desk, that trajectory is refused.
    from almond_axol.jog.planner import PATH_TOO_CLOSE, PATH_UNDER

    desk = DeskHub(session)
    assert planner.path_problem(
        trajectory, ["left"], desk.obstacles(), lift_raised=LIFT
    ) in (PATH_TOO_CLOSE, PATH_UNDER)


def test_a_scene_missing_the_desk_edge_still_keeps_the_arm_off_it(
    session: Any, planner: Any
) -> None:
    """A scene that has the desk top but not yet its front: the plan may not
    take the arm under the top it does see."""
    from almond_axol.jog.planner import PATH_UNDER

    full = DeskHub(session)
    edge, top = _desk_edge(full.desk())
    hub = DeskHub(session, keep=lambda p: ~((p[:, 0] < edge + 0.12) & (p[:, 2] > 0.2)))
    tools = RobotTools(lambda: session, hub, grip_s=0.2)
    tools.look("overhead")
    chosen = tools._finger_grasp("overhead", *POINTS)  # noqa: SLF001
    target = g.quat_axes(chosen.grasp.approach[1])
    pose = (
        np.asarray(chosen.grasp.approach[0], np.float32),
        np.stack(target, 1).astype(np.float32),
    )
    q0 = session.current_q().copy()
    plan = planner.plan(
        q0, "left", pose, speed=0.6, rate=60.0, min_duration=1.0,
        lift_raised=LIFT, obstacles=_transit(hub),
    )  # fmt: skip
    if plan.problem is None:
        # Whatever it planned keeps clear of the whole desk.
        assert (
            planner.path_problem(
                plan.trajectory, ["left"], full.obstacles(), lift_raised=LIFT
            )
            is None
        )
    else:
        assert plan.problem == PATH_UNDER
        assert plan.moves["left"].blocked


def test_the_reach_planner_says_out_of_reach_rather_than_wander(
    session: Any, planner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Straight down to the glasses, the reach search found only a route
    that lowered the lift to 70% and swung the arm up to 0.75 m and out to
    the side for 17 s. It is refused now."""
    from almond_axol.jog import planner as planner_module
    from almond_axol.jog.controller import base_box

    hub = DeskHub(session)
    tools = RobotTools(lambda: session, hub, grip_s=0.2)
    tools.look("overhead")
    tools._in_reach = lambda *_a: True  # type: ignore[method-assign]
    chosen = tools._finger_grasp("overhead", *POINTS)  # noqa: SLF001
    target = g.quat_axes(chosen.grasp.approach[1])
    pose = (
        np.asarray(chosen.grasp.approach[0], np.float64),
        np.stack(target, 1).astype(np.float64),
    )
    kin = planner.kinematics
    q0 = session.current_q().copy()

    def reach() -> Any:
        return planner.reach(
            q0, "left", pose, speed=0.6, rate=60.0, min_duration=1.0,
            lift_raised=LIFT, lift_travel=float(kin.lift_travel), base=True,
            grip=(1.0, 0.0), obstacles=_transit(hub), base_box=base_box(kin, LIFT),
        )  # fmt: skip

    with monkeypatch.context() as patch:
        patch.setattr(planner_module, "_WANDER_RATIO", math.inf)
        wandering = reach()
    assert wandering is not None and wandering.lift_raised is not None
    assert wandering.lift_raised < LIFT and wandering.plan.duration > 12.0
    assert planner.wanders(wandering.plan.trajectory, ["left"]) is not None
    found = reach()
    if found is not None:
        assert planner.wanders(found.plan.trajectory, ["left"]) is None
        # The wandering one takes over 12 s. A direct one is about 10 s, with
        # its starts and stops eased (kinematics/timing.py).
        assert found.plan.duration < 12.0

    # The agent's move there says it can't reach and nothing moves, or it
    # takes the gripper there another way (turned, or leaning toward the
    # shoulder), never by the long way round.
    session.controller._sim_navigation = True  # noqa: SLF001
    q0 = session.current_q().copy()
    if found is None:
        try:
            tools.line_up("overhead", *POINTS)
        except AgentError:
            assert _no_motion(session, q0)
        else:
            plan = session.controller._last_plan  # noqa: SLF001
            assert planner.wanders(plan.trajectory, ["left"]) is None
            assert plan.duration < 12.0


def test_a_plan_whose_path_is_refused_never_runs(session: Any) -> None:
    from almond_axol.jog.session import JogError

    controller = session.controller
    (tip, R), _ = controller.planner.tips(session.current_q())
    quat = g.axes_quat(R[:, 0], R[:, 1], R[:, 2])
    plan = controller.plan_arms(
        {"left": ([float(v) for v in tip + (0.05, 0, 0.05)], quat)}
    )
    assert plan["problem"] is None
    controller._plans[plan["id"]].problem = "The way there is blocked."  # noqa: SLF001
    with pytest.raises(JogError, match="blocked"):
        controller.execute(plan["id"])


def test_the_agent_keeps_its_newest_moves(tmp_path: Path) -> None:
    from almond_axol.agent.robot import MOVES_KEPT, _keep

    for i in range(MOVES_KEPT + 5):
        assert _keep(tmp_path, MOVES_KEPT, "left", {"i": i}) is not None
        threading.Event().wait(0.002)
    kept = sorted(tmp_path.glob("*.pkl"))
    assert len(kept) == MOVES_KEPT
    with kept[-1].open("rb") as f:
        assert pickle.load(f)["i"] == MOVES_KEPT + 4
