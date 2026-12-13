"""Reaching further: the lift and base search, the drive, the job, the pose."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from almond_axol.jog import reach as rc
from almond_axol.jog.backends import HardwareBackend, rest_q
from almond_axol.jog.planner import JogPlanner, base_box
from almond_axol.jog.session import JogSession
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles
from almond_axol.serve import reach_link
from tests.test_jog import _IDLE, _FakeAxol, _FakeJelly, _FakePlanner

DOWN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
FULL = (1.8, 4.0)  # base speed (m/s) and turn rate (rad/s) at a full command


@pytest.fixture(scope="module")
def planner() -> JogPlanner:
    return JogPlanner(ArmKinematics("mobile", gripper="parallel", jelly="v2"))


def _reach(planner: JogPlanner, target: tuple[float, float, float], **kw: Any):
    kin = planner.kinematics
    return planner.reach(
        rest_q().astype(np.float64),
        "left",
        (np.asarray(target, np.float32), DOWN.astype(np.float32)),
        speed=0.6,
        rate=125.0,
        min_duration=1.0,
        lift_raised=kw.pop("lift_raised", 0.5),
        lift_travel=kin.lift_travel,
        base=kw.pop("base", True),
        **kw,
    )


# -- the search --------------------------------------------------------------------


def test_a_target_past_the_arms_reach_gets_a_base_move(planner: JogPlanner) -> None:
    target = (0.9, 0.2, 0.5)
    q = rest_q().astype(np.float64)
    pose = (np.asarray(target, np.float32), DOWN.astype(np.float32))
    assert not planner.solve(q, "left", pose, 0.5).reached
    got = _reach(planner, target)
    assert got is not None
    assert got.base[0] > 0.0
    move = got.plan.moves["left"]
    assert move.solution.reached and not move.blocked
    # The plan is for the moved robot: the target, less the move.
    assert np.allclose(move.target[0], np.asarray(target) - got.shift, atol=1e-5)
    # Without the base, the lift alone can't get there.
    assert _reach(planner, target, base=False) is None


def test_the_base_keeps_clear_of_what_is_low_in_front_of_it(
    planner: JogPlanner,
) -> None:
    target = (0.9, 0.2, 0.5)
    box = base_box(planner.kinematics, 0.5)
    assert box is not None
    # The floor is under the torso, the base around the column.
    assert -0.4 < box.floor < 0.0 and box.half[0] > 0.2
    free = _reach(planner, target, base_box=box)
    assert free is not None and free.base[0] >= 0.2
    # A box on the floor in front of the base, and the floor itself, which
    # the base drives over.
    floor = [
        [x, y, box.floor]
        for x in np.arange(-0.5, 1.2, 0.04)
        for y in np.arange(-0.6, 0.6, 0.04)
    ]

    def box_at(gap: float) -> Obstacles:
        edge = box.centre[0] + box.half[0] + gap
        low = [
            [x, y, z]
            for x in np.arange(edge, edge + 0.2, 0.02)
            for y in np.arange(-0.6, 0.6, 0.02)
            for z in np.arange(box.floor + 0.06, box.floor + 0.3, 0.02)
        ]
        return Obstacles(np.array(low + floor))

    # 0.15 m out, it is in the way of every move that reaches.
    assert _reach(planner, target, obstacles=box_at(0.15), base_box=box) is None
    # 0.6 m out, the base gets as far as it needs.
    got = _reach(planner, target, obstacles=box_at(0.6), base_box=box)
    assert got is not None and got.base == free.base
    # The floor alone doesn't stop it.
    got = _reach(planner, target, obstacles=Obstacles(np.array(floor)), base_box=box)
    assert got is not None and got.base == free.base


def test_something_already_beside_the_base_blocks_only_moves_toward_it(
    planner: JogPlanner,
) -> None:
    """On the Thor something stood 3 cm off the base's right side, and the
    cameras saw Jelly's own sides: no base move at all was allowed, even
    straight ahead, away from both."""
    target = (0.9, 0.2, 0.5)
    box = base_box(planner.kinematics, 0.5)
    assert box is not None
    free = _reach(planner, target, base_box=box)
    assert free is not None and free.base[0] >= 0.2 and free.base[1] >= -1e-9
    cx, cy = box.centre
    hx, hy = box.half
    xs = np.arange(cx - hx, cx + hx, 0.02)
    zs = np.arange(box.floor + 0.06, box.floor + 0.3, 0.02)
    # A cabinet 3 cm off the right side, and points of Jelly's own side.
    cabinet = [[x, y, z] for x in xs for y in np.arange(cy - hy - 0.03, cy - hy - 0.3, -0.02) for z in zs]  # fmt: skip
    own = [[x, cy + hy - 0.01, z] for x in xs for z in zs]
    got = _reach(planner, target, obstacles=Obstacles(np.array(cabinet + own)), base_box=box)  # fmt: skip
    assert got is not None and got.base[1] >= -1e-9, got and got.base
    # A move toward the cabinet is refused, one along it allowed.
    scene = Obstacles(np.array(cabinet + own))

    def clear(shift: tuple[float, float]) -> bool:
        return planner._body_clear(  # noqa: SLF001
            scene, set(), 0.5, np.array([*shift, 0.0]), box.floor, box
        )

    assert clear((0.2, 0.0)) and clear((0.0, 0.1))
    assert not clear((0.0, -0.05))


def test_a_reachable_target_needs_no_move_and_hopeless_ones_get_none(
    planner: JogPlanner,
) -> None:
    assert _reach(planner, (3.0, 0.0, 0.5)) is None
    assert _reach(planner, (0.5, 0.2, -0.9)) is None


# -- the drive ---------------------------------------------------------------------


class _Robot:
    """A lift and base that follow the autopilot's commands."""

    def __init__(self, raised: float = 0.5, pose=(1.0, 2.0, math.pi / 2)) -> None:
        self.raised = raised
        self.pose = list(pose)
        self.pilot: Any = None
        self.lift_travel_s = 10.0

    def step(self, dt: float) -> None:
        pilot = self.pilot
        if pilot is None:
            return
        lift = pilot.lift_command(0.0)
        if lift:
            self.raised = min(
                1.0, max(0.0, self.raised + lift * dt / self.lift_travel_s)
            )
        command = pilot.base_command(0.0)
        if command:
            vx, vy, wz = command
            x, y, yaw = self.pose
            c, s = math.cos(yaw), math.sin(yaw)
            self.pose = [
                x + (c * vx - s * vy) * FULL[0] * dt,
                y + (s * vx + c * vy) * FULL[0] * dt,
                yaw + wz * FULL[1] * dt,
            ]


def _drive(robot: _Robot, pilot: rc.ReachAutopilot, seconds: float = 30.0) -> None:
    robot.pilot = pilot
    for _ in range(int(seconds / 0.02)):
        if pilot.done or pilot.stopped:
            return
        robot.step(0.02)


def test_the_autopilot_moves_the_lift_then_the_base_in_its_own_frame() -> None:
    robot = _Robot()
    pilot = rc.ReachAutopilot(
        0.2, (0.3, -0.1), lambda: robot.raised, lambda: tuple(robot.pose), FULL
    )
    assert pilot.stage == "lift"
    # The base holds still while the lift moves.
    assert pilot.base_command(0.0) == (0.0, 0.0, 0.0)
    assert pilot.lift_command(0.0) == -1
    _drive(robot, pilot)
    assert pilot.done and pilot.stopped is None
    assert abs(robot.raised - 0.2) <= rc.LIFT_TOLERANCE + 0.01
    # Facing +y: forward 0.3 is +y, right 0.1 is +x.
    assert math.hypot(robot.pose[0] - 1.1, robot.pose[1] - 2.3) <= 0.03
    assert abs(robot.pose[2] - math.pi / 2) < 0.02


def test_the_autopilot_stops_when_it_loses_the_pose_or_is_taken_over() -> None:
    robot = _Robot()
    seen = {"pose": True}
    pilot = rc.ReachAutopilot(
        None,
        (0.3, 0.0),
        lambda: robot.raised,
        lambda: tuple(robot.pose) if seen["pose"] else None,
        FULL,
    )
    robot.pilot = pilot
    robot.step(0.1)
    seen["pose"] = False
    assert pilot.base_command(0.0) is None
    assert pilot.stopped == rc.LOST
    pilot = rc.ReachAutopilot(0.9, (0.0, 0.0), lambda: 0.5, lambda: None, FULL)
    pilot.take_over("Stopped: you took over the controls.")
    assert pilot.lift_command(0.0) is None and pilot.base_command(0.0) is None


def test_the_controller_takes_the_lift_from_an_autopilot_that_drives_it() -> None:
    session = JogSession(HardwareBackend(_FakeAxol(), _FakeJelly()), _FakePlanner)
    pilot = rc.ReachAutopilot(0.9, (0.0, 0.0), lambda: 0.5, lambda: None, FULL)
    session.controller._autopilot = pilot
    assert session.controller.base_command(_IDLE, 0.0) == ((0.0, 0.0, 0.0, 1), True)


# -- the job -----------------------------------------------------------------------


class _Host:
    """A robot for a ReachJob: the drive steps on each of the job's sleeps."""

    def __init__(self, robot: _Robot, travel: float = 0.33) -> None:
        self.robot = robot
        self.travel = travel
        self.planned: list[np.ndarray] = []
        self.executed: list[int] = []
        self.reachable = True
        self.cleared = 0
        self.cancelled = 0
        self.on_sleep: Any = None

    def lift_raised(self) -> float:
        return self.robot.raised

    def base_pose(self) -> tuple[float, float, float]:
        return tuple(self.robot.pose)  # type: ignore[return-value]

    def base_speed(self) -> tuple[float, float]:
        return FULL

    def set_autopilot(self, autopilot: Any) -> None:
        self.robot.pilot = autopilot

    def clear_autopilot(self, autopilot: Any) -> None:
        if self.robot.pilot is autopilot:
            self.robot.pilot = None
            self.cleared += 1

    def torso_from_scene(self) -> np.ndarray:
        # The torso: on the base, risen with the lift.
        x, y, yaw = self.robot.pose
        T = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:3, 3] = (x, y, 1.0 + self.robot.raised * self.travel)
        return np.linalg.inv(T)

    def plan(self, arm, T_torso_target, grips) -> dict[str, Any]:
        self.planned.append(np.asarray(T_torso_target))
        return {
            "id": 7,
            "arms": {arm: {"reachable": self.reachable, "positionError": 0.0}},
        }

    def execute(self, plan_id: int) -> dict[str, Any]:
        self.executed.append(plan_id)
        return {"id": plan_id}

    def last_execution(self) -> dict[str, Any] | None:
        return {"id": 7, "status": "done"} if self.executed else None

    def cancel(self) -> bool:
        self.cancelled += 1
        return True

    def sleep(self, dt: float) -> None:
        if self.on_sleep is not None:
            self.on_sleep()
        self.robot.step(max(dt, 0.02))


def _job(host: _Host, goal: rc.ReachGoal) -> rc.ReachJob:
    t = [0.0]

    def clock() -> float:
        return t[0]

    def sleep(dt: float) -> None:
        t[0] += max(dt, 0.02)
        host.sleep(dt)

    return rc.ReachJob(host, goal, settle_s=0.0, clock=clock, sleep=sleep)


def _goal(host: _Host, target_torso=(0.9, 0.2, 0.5), **kw: Any) -> rc.ReachGoal:
    T = np.eye(4)
    T[:3, 3] = target_torso
    return rc.ReachGoal(
        arm="left",
        lift_raised=kw.get("lift", 0.2),
        base=kw.get("base", (0.3, 0.0)),
        T_scene_target=np.linalg.inv(host.torso_from_scene()) @ T,
    )


def test_the_job_moves_the_lift_and_base_then_plans_the_arm_from_there() -> None:
    host = _Host(_Robot())
    job = _job(host, _goal(host))
    job._run()
    assert job.status()["state"] == "done"
    assert host.executed == [7]
    # The target stayed put in the scene: from the moved torso it is 0.3 m
    # closer and higher by the lift's drop.
    got = host.planned[-1][:3, 3]
    drop = (0.5 - host.robot.raised) * host.travel
    assert np.allclose(got, (0.6, 0.2, 0.5 + drop), atol=0.03)
    assert host.cleared == 1


def test_stop_ends_the_job_mid_drive_and_a_short_plan_stops_it() -> None:
    host = _Host(_Robot())
    job = _job(host, _goal(host, lift=None, base=(0.5, 0.0)))
    steps = [0]

    def stop_soon() -> None:
        steps[0] += 1
        if steps[0] == 5:
            job.stop()

    host.on_sleep = stop_soon
    job._run()
    assert job.status()["state"] == "stopped"
    assert host.executed == [] and host.cancelled == 1
    assert host.robot.pose[1] < 2.4  # facing +y, stopped short of 0.5 m

    host = _Host(_Robot())
    host.reachable = False
    job = _job(host, _goal(host))
    job._run()
    assert job.status() == {"state": "stopped", "message": rc.FELL_SHORT}
    assert host.executed == []


# -- the pose the base steers on ---------------------------------------------------


def _sample(x: float, t: float, epoch: int = 3, source: str = "lidar"):
    T = np.eye(4)
    T[0, 3] = x
    return SimpleNamespace(T_world_base=T, t=t, epoch=epoch, source=source)


def test_the_base_steers_on_the_lidar_when_it_has_a_fresh_pose() -> None:
    now = [10.0]
    latest = [_sample(1.5, 9.9)]
    with patch.object(reach_link.scene_feed, "latest_base", lambda: latest[0]):
        pose = reach_link.BasePose(lambda: (0.0, 0.0, 0.0), clock=lambda: now[0])
        assert pose() == (1.5, 0.0, 0.0) and pose.source == "lidar"
        # Stale, or on a new map: lost, not the wheel estimate.
        now[0] = 11.0
        assert pose() is None
        latest[0] = _sample(1.6, 10.95, epoch=4)
        assert pose() is None
        latest[0] = _sample(1.6, 10.95)
        assert pose() == (1.6, 0.0, 0.0)
        # No lidar at the start: the wheel estimate for the whole drive.
        latest[0] = _sample(1.0, 0.0, source="odometry")
        pose = reach_link.BasePose(lambda: (0.2, 0.0, 0.0), clock=lambda: now[0])
        assert pose() == (0.2, 0.0, 0.0) and pose.source == "estimate"
        latest[0] = _sample(1.6, 10.95)
        assert pose() == (0.2, 0.0, 0.0)


def test_only_a_one_arm_plan_that_falls_short_tries_reaching_further() -> None:
    short = {"arms": {"left": {"reachable": False, "positionError": 0.2}}}
    fine = {"arms": {"left": {"reachable": True, "positionError": 0.001}}}
    blocked = {"arms": {"left": {"reachable": True, "blocked": True}}}
    both = {"arms": {"left": short["arms"]["left"], "right": fine["arms"]["left"]}}
    assert reach_link.falls_short(short) and reach_link.falls_short(blocked)
    assert not reach_link.falls_short(fine) and not reach_link.falls_short(both)


# -- the whole loop on the sim robot -----------------------------------------------


class _Hub:
    """The scene hub's part: the torso's pose from the sim base and lift."""

    def __init__(self, session: JogSession) -> None:
        from almond_axol.constants import urdf_path
        from almond_axol.scene.urdf_chain import BASE_LINKS, UrdfChain, lift_travel

        path = urdf_path("mobile", gripper="parallel", jelly="v1")
        self.chain = UrdfChain.load(path)
        self.base = next(b for b in BASE_LINKS if b in self.chain.links)
        self.travel = lift_travel(path)
        self.session = session

    def torso_from_scene(self) -> np.ndarray:
        x, y, yaw = self.session.controller.base_pose()
        raised = self.session.controller.lift_raised()
        T_world_base = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        T_world_base[:2, :2] = [[c, -s], [s, c]]
        T_world_base[:2, 3] = (x, y)
        T_base_torso = self.chain.relative(
            "root", self.base, {"lift": (1.0 - raised) * self.travel}
        )
        return np.linalg.inv(T_world_base @ T_base_torso)

    def obstacles(self) -> None:
        return None


def test_a_reach_plan_runs_on_the_sim_robot_and_ends_on_the_target() -> None:
    import threading
    import time

    from scipy.spatial.transform import Rotation

    from almond_axol.jog.backends import SimBackend
    from tests.test_jog import _kinematics, _start, _wait

    planner = JogPlanner(_kinematics())
    session = JogSession(SimBackend("mobile"), lambda: planner, rate=200.0)
    session.controller._sim_navigation = True
    thread, stop = _start(session)
    holding = threading.Event()

    def hold() -> None:
        # The page, connected and holding nothing.
        while not holding.is_set():
            session.hold(0.0, 0.0, 0.0, 0)
            time.sleep(0.05)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert _wait(lambda: session.state()["ready"], 20.0)
        hub = _Hub(session)
        T0 = hub.torso_from_scene()
        target = (0.9, 0.2, 0.5)
        quat = [float(v) for v in Rotation.from_matrix(DOWN).as_quat()]
        plan = session.plan_arms({"left": (list(target), quat)})
        assert reach_link.falls_short(plan)
        got = reach_link.plan_reach(
            session, hub, "left", list(target), quat, None, None
        )
        assert got is not None and got["reach"]["base"][0] > 0.0
        assert reach_link.start_reach(session, hub, got["id"]) == {
            "id": got["id"],
            "reach": True,
        }
        assert _wait(
            lambda: (session.state().get("reach") or {}).get("state")
            in ("done", "stopped", "failed"),
            60.0,
        ), session.state().get("reach")
        assert session.state()["reach"]["state"] == "done", session.state()["reach"]
        # The gripper is on the target where it was in the scene.
        tip = planner.tips(session.current_q())[0][0]
        in_scene = np.linalg.inv(hub.torso_from_scene()) @ [*tip, 1.0]
        wanted = np.linalg.inv(T0) @ [*target, 1.0]
        assert np.linalg.norm(in_scene[:3] - wanted[:3]) < 0.02
    finally:
        holding.set()
        holder.join(2)
        stop.set()
        thread.join(5)
