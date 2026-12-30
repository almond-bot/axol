"""The agent steering an arm itself (agent/direct.py): gripper moves in the
torso's, the wrist camera's and the gripper's frame, turns, absolute poses,
joint moves, poses kept by name, and watching the operator show a task.

Most run on the fake Teleop session of ``tests/test_agent.py``, whose
gripper points down and closes along the robot's forward axis; the joint
moves also run on the sim robot, planned and guarded as on hardware.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent.chat import server_tools
from almond_axol.agent.grasp import quat_axes
from almond_axol.agent.robot import AgentError, RobotTools
from tests.test_agent import (
    _camera_cloud,
    _chat,
    _Clock,
    _FakeSession,
    _looking_down,
    _SimRobot,
    _TableHub,
    _WristHub,
)

AT = np.array([0.5, 0.25, 0.2])
START = [0.3, 0.2, 0.4]


class _JointSession(_FakeSession):
    """The fake session with joints: a joint move lands at once."""

    def __init__(self) -> None:
        super().__init__()
        self.q = np.zeros(14)
        self.joint_goals: list[np.ndarray] = []
        self.raised: float | None = 0.4

    def current_q(self) -> np.ndarray:
        return self.q.copy()

    def lift_raised(self) -> float | None:
        return self.raised

    def go_to_joints(self, goal: Any, *, obstacles: Any = None) -> dict[str, Any]:
        goal = np.asarray(goal, np.float64)
        if np.allclose(goal, self.q):
            return {"id": None, "duration": 0.0}
        self._id += 1
        self.joint_goals.append(goal.copy())
        self.q = goal.copy()
        self._last = {"id": self._id, "status": "done"}
        return {"id": self._id, "duration": 1.0, "reached": True}


def _setup(
    session: _FakeSession | None = None, wrist: bool = True
) -> tuple[RobotTools, Any]:
    session = session or _FakeSession()
    cloud = _camera_cloud(_looking_down(AT, 1.0), 1.0)
    hub = _WristHub(cloud, z=0.2) if wrist else _TableHub(cloud, z=0.2)
    clock = _Clock()
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)
    return tools, session


def _json(reply: dict[str, Any]) -> dict[str, Any]:
    text = next(c["text"] for c in reply["content"] if c["type"] == "text")
    return json.loads(text)


# -- gripper moves -----------------------------------------------------------------


def test_a_gripper_move_follows_the_frame_it_is_given_in() -> None:
    tools, session = _setup()
    out = tools.move_gripper("left", 0.05, 0.0, -0.02)
    assert session.moves[-1] == ("left", pytest.approx([0.35, 0.2, 0.38]))
    assert out["moved_cm"] == [5.0, 0.0, -2.0]
    assert out["gripper_cm"] == [35.0, 20.0, 38.0]
    assert out["fingers_point"] == [0.0, 0.0, -1.0]

    # The gripper's own frame: dz is the way the fingers point, here down.
    session.tip = {"position": START, "quaternion": [0.0, 0.0, 0.0, 1.0]}
    out = tools.move_gripper("left", 0.01, 0.02, 0.03, frame="gripper")
    assert session.moves[-1][1] == pytest.approx([0.31, 0.22, 0.37])

    # The wrist camera looks down with its image's right along the robot's
    # forward axis: right is forward, down the image is to the robot's
    # right, into the image is down.
    session.tip = {"position": START, "quaternion": [0.0, 0.0, 0.0, 1.0]}
    out = tools.move_gripper("left", 0.02, 0.03, 0.05, frame="wrist_camera")
    assert session.moves[-1][1] == pytest.approx([0.32, 0.17, 0.35])
    assert out["moved_cm"] == [2.0, -3.0, -5.0]

    with pytest.raises(AgentError, match="frame is one of"):
        tools.move_gripper("left", 0.01, 0.0, 0.0, frame="world")
    with pytest.raises(AgentError, match="at most 50 cm"):
        tools.move_gripper("left", 0.6, 0.0, 0.0)
    with pytest.raises(AgentError, match="at most 90 degrees"):
        tools.move_gripper("left", twist_deg=120.0)
    with pytest.raises(AgentError, match="distance to move or an angle"):
        tools.move_gripper("left")
    # Without that arm's wrist camera its frame can't be used.
    bare, _ = _setup(wrist=False)
    with pytest.raises(AgentError, match="wrist camera isn't in the scene"):
        bare.move_gripper("left", 0.01, 0.0, 0.0, frame="wrist_camera")


def test_the_wrist_camera_frame_follows_the_gripper_on_a_tilted_camera() -> None:
    """The ZED X Nano looks along the fingers from a mount tilted 35
    degrees, so its own "down the image" also runs along the fingers. The
    wrist_camera frame is the gripper's axes: a step down the image keeps
    the height of a gripper that points down."""
    tilt = math.radians(35.0)
    c, s = math.cos(tilt), math.sin(tilt)
    T = _looking_down(AT, 1.0)
    T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]) @ T[:3, :3]
    down_the_image = T[:3, 1]
    assert abs(down_the_image[2]) > 0.5
    session = _FakeSession()
    clock = _Clock()
    hub = _WristHub(_camera_cloud(T, 1.0), z=0.2)
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)

    out = tools.move_gripper("left", 0.0, 0.03, 0.0, frame="wrist_camera")
    moved = np.asarray(session.moves[-1][1]) - START
    assert moved[2] == pytest.approx(0.0, abs=1e-9)
    assert np.linalg.norm(moved) == pytest.approx(0.03)
    assert float(moved @ down_the_image) > 0.02
    assert out["wrist_camera_axes"] == {
        "dx": "along the line the fingers close on",
        "dy": "across the fingers' closing line",
        "dz": "the way the fingers point",
    }
    # dx is across the jaws, to the image's right; dz along the fingers,
    # here down.
    session.tip = {"position": START, "quaternion": [0.0, 0.0, 0.0, 1.0]}
    tools.move_gripper("left", 0.02, 0.0, 0.05, frame="wrist_camera")
    assert session.moves[-1][1] == pytest.approx([0.32, 0.2, 0.35])


def test_on_the_nano_mount_the_wrist_frame_is_the_grippers_axes() -> None:
    """From the camera's pose in the gripper in the robot model: the image's
    right is across the jaws, down it is across the fingers, and into it
    is the way the fingers point."""
    from almond_axol.agent.direct import _wrist_frame
    from almond_axol.constants import urdf_path
    from almond_axol.recording.mcap.urdf_tree import UrdfTree

    tree = UrdfTree.load(urdf_path("mobile", jelly="v2", wrist_camera="zed_x_nano"))
    for side in ("left", "right"):
        T = np.asarray(
            tree.fk(f"{side}_gripper", f"{side}_wrist_nano_left_optical", {})
        )
        steer, names = _wrist_frame(T[:3, :3], np.eye(3))
        assert np.allclose(np.abs(steer), np.eye(3))
        assert steer[2, 2] == -1.0 and names[2] == "the way the fingers point"


def test_a_steered_move_comes_back_with_the_wrist_image_and_its_guides(
    tmp_path: Path,
) -> None:
    tools = RobotTools(lambda: None, None)
    guides = {"fingertips": [690, 528], "surface_cm": 7.5}
    shown: list[str] = []

    def wrist_view(arm: str) -> tuple[bytes, dict[str, Any]]:
        shown.append(arm)
        return b"jpeg", {
            "camera": f"{arm}_arm",
            "width": 4,
            "height": 3,
            "guides": guides,
        }

    tools.wrist_view = wrist_view  # type: ignore[method-assign]
    chat = _chat(tmp_path, tools)
    out = asyncio.run(chat.steer("move_gripper", "left", lambda: {"done": True}))
    image, text = out["content"]
    result = json.loads(text["text"])
    assert image["type"] == "image" and shown == ["left"]
    assert result["guides"] == guides and "yellow line" in result["wrist_camera"]
    # Without a wrist camera, the result alone.
    tools.wrist_view = lambda arm: None  # type: ignore[method-assign]
    out = asyncio.run(chat.steer("move_gripper", "right", lambda: {"done": True}))
    assert [c["type"] for c in out["content"]] == ["text"]


def test_a_gripper_turns_about_its_own_axes_with_the_tip_in_place() -> None:
    tools, session = _setup()
    # A twist is about the way the fingers point: the closing line turns
    # clockwise seen from behind the gripper, and the fingers still point down.
    tools.move_gripper("left", twist_deg=90.0)
    position, quaternion = session.targets[-1]
    assert position == pytest.approx(START)
    xa, _ya, za = quat_axes(quaternion)
    assert np.allclose(xa, [0.0, -1.0, 0.0], atol=1e-6)
    assert np.allclose(za, [0.0, 0.0, 1.0], atol=1e-6)

    # A tilt is about the line the fingers close on, which stays.
    session.tip = {"position": START, "quaternion": [0.0, 0.0, 0.0, 1.0]}
    tools.move_gripper("left", tilt_deg=30.0)
    xa, _ya, za = quat_axes(session.targets[-1][1])
    assert np.allclose(xa, [1.0, 0.0, 0.0], atol=1e-6)
    s, c = math.sin(math.radians(30)), math.cos(math.radians(30))
    assert np.allclose(-za, [0.0, s, -c], atol=1e-6)

    # A roll is about the third axis; a move and a turn go together.
    session.tip = {"position": START, "quaternion": [0.0, 0.0, 0.0, 1.0]}
    tools.move_gripper("left", 0.0, 0.0, 0.05, roll_deg=-20.0)
    position, quaternion = session.targets[-1]
    assert position == pytest.approx([0.3, 0.2, 0.45])
    xa, ya, _za = quat_axes(quaternion)
    assert np.allclose(ya, [0.0, 1.0, 0.0], atol=1e-6)
    assert xa[2] == pytest.approx(math.sin(math.radians(20)), abs=1e-6)


def test_a_gripper_goes_to_a_position_pointing_a_chosen_way() -> None:
    tools, session = _setup()
    out = tools.move_gripper_to("left", (0.45, 0.1, 0.3), pointing="forward")
    position, quaternion = session.targets[-1]
    assert position == pytest.approx([0.45, 0.1, 0.3])
    assert np.allclose(-quat_axes(quaternion)[2], [1.0, 0.0, 0.0], atol=1e-6)
    assert out["gripper_cm"] == [45.0, 10.0, 30.0]

    # Pointing down with the fingers closing 90 degrees from forward.
    tools.move_gripper_to("left", (0.4, 0.2, 0.3), pointing="down", fingers_deg=90.0)
    xa, _ya, za = quat_axes(session.targets[-1][1])
    assert np.allclose(za, [0.0, 0.0, 1.0], atol=1e-6)
    assert abs(xa[1]) == pytest.approx(1.0, abs=1e-6)

    # keep leaves the orientation; opening sets the gripper on the way.
    tools.move_gripper_to("left", (0.4, 0.2, 0.35), opening=1.0)
    assert session.targets[-1][1] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert session.plan_grips[-1] is not None
    with pytest.raises(AgentError, match="pointing is keep or one of"):
        tools.move_gripper_to("left", (0.4, 0.2, 0.3), pointing="sideways")
    with pytest.raises(AgentError, match="x, y and z"):
        tools.move_gripper_to("left", (0.4, float("nan"), 0.3))
    # A position the arm can't reach is refused, not reached for with the base.
    session.short = True
    with pytest.raises(AgentError):
        tools.move_gripper_to("left", (1.5, 0.2, 0.3))


def test_closing_the_gripper_says_whether_it_holds_something() -> None:
    tools, session = _setup()
    session.measured_grip = lambda: (0.4, 0.4)  # type: ignore[attr-defined]
    out = tools.grip("left", 0.0)
    assert out["holding"] == "yes" and out["jaws_stopped_cm"] > 1.0
    session.measured_grip = lambda: (0.0, 0.0)  # type: ignore[attr-defined]
    out = tools.grip("left", 0.0)
    assert out["holding"] == "no" and out["jaws_stopped_cm"] == 0.0
    # Opening reports nothing about a hold.
    assert "holding" not in tools.grip("left", 1.0)


# -- joints and poses --------------------------------------------------------------


def test_joints_turn_to_an_angle_or_by_one_and_the_rest_stay() -> None:
    session = _JointSession()
    session.q = np.radians(np.arange(14, dtype=np.float64))
    tools, _ = _setup(session)
    out = tools.move_joints("left", {7: 30.0})
    goal = session.joint_goals[-1]
    assert math.degrees(goal[6]) == pytest.approx(30.0)
    assert np.allclose(goal[:6], np.radians(np.arange(6)))
    assert np.allclose(goal[7:], np.radians(np.arange(7, 14)))
    assert out["arm"] == "left" and out["joints_deg"][6] == 30.0
    assert out["done"] is True and "gripper_cm" in out

    # The chat sends joint numbers as text; relative turns by an angle.
    tools.move_joints("right", {"2": -10.0, "7": 5.0}, relative=True)
    goal = session.joint_goals[-1]
    assert math.degrees(goal[8]) == pytest.approx(8.0 - 10.0)
    assert math.degrees(goal[13]) == pytest.approx(13.0 + 5.0)
    assert math.degrees(goal[6]) == pytest.approx(30.0)  # the left arm stayed

    out = tools.move_joints("right", {7: 18.0})
    assert out["note"] == "The arms were already there."
    for bad in ({0: 5.0}, {8: 5.0}, {"wrist": 5.0}, {3: float("inf")}):
        with pytest.raises(AgentError, match="numbered 1 to 7"):
            tools.move_joints("left", bad)
    with pytest.raises(AgentError, match="at least one joint"):
        tools.move_joints("left", {})
    with pytest.raises(AgentError, match="left or right"):
        tools.move_joints("both", {1: 5.0})


def test_a_pose_is_kept_by_name_and_gone_back_to(tmp_path: Path) -> None:
    session = _JointSession()
    session.q = np.radians(np.arange(14, dtype=np.float64) * 3.0)
    tools, _ = _setup(session)
    chat = _chat(tmp_path, tools)
    by_name = {t.name: t for t in server_tools(chat)}
    kept = session.q.copy()

    saved = _json(asyncio.run(by_name["save_pose"].handler({"name": "Over the table"})))
    assert saved == {"saved": "Over the table", "poses": ["Over the table"]}
    assert chat.state()["poses"] == ["Over the table"]
    assert "Over the table" in chat.memory.prompt_section()

    # The arms go elsewhere, then back, joint for joint.
    session.q = np.zeros(14)
    reply = asyncio.run(by_name["go_to_pose"].handler({"name": "over the table"}))
    assert not reply.get("is_error"), reply
    assert np.allclose(session.joint_goals[-1], kept, atol=1e-4)
    assert set(_json(reply)["arms"]) == {"left", "right"}

    # One arm alone: the other stays where it is.
    session.q = np.zeros(14)
    reply = asyncio.run(
        by_name["go_to_pose"].handler({"name": "over the table", "arms": "right"})
    )
    goal = session.joint_goals[-1]
    assert np.allclose(goal[:7], 0.0) and np.allclose(goal[7:], kept[7:], atol=1e-4)
    assert set(_json(reply)["arms"]) == {"right"}

    reply = asyncio.run(by_name["go_to_pose"].handler({"name": "shelf"}))
    assert reply["is_error"]
    assert (
        "No pose called 'shelf'. Poses: Over the table" in reply["content"][0]["text"]
    )
    with pytest.raises(AgentError, match="arms is both, left or right"):
        tools.go_to_pose(chat.memory.pose("over the table"), arms="none")
    with pytest.raises(AgentError, match="has no left arm"):
        tools.go_to_pose({"arms": {"right": [0.0] * 7}})

    # A pose kept at another lift height moves the lift first.
    lifted: list[float] = []
    tools.set_lift = lambda percent: lifted.append(percent) or {}  # type: ignore[method-assign]
    pose = {**chat.memory.pose("over the table"), "lift": 0.7}
    out = tools.go_to_pose(pose)
    assert lifted == [pytest.approx(70.0)] and out["lift_percent"] == 70.0


def test_joint_moves_run_planned_and_guarded_on_the_sim_robot() -> None:
    robot = _SimRobot()
    try:

        class _Hub:
            epoch = 1

            def torso_from_scene(self) -> np.ndarray:
                return robot.torso.torso_from_scene()

            def obstacles(self) -> None:
                return None

            def cloud_slots(self) -> list[str]:
                return []

            def latest_cloud(self, slot: str) -> None:
                return None

        tools = RobotTools(lambda: robot.session, _Hub(), grip_s=0.2)
        before = np.asarray(robot.session.current_q(), np.float64)
        out = tools.move_joints("left", {7: 20.0}, relative=True)
        turned = np.asarray(robot.session.current_q(), np.float64)
        assert math.degrees(turned[6] - before[6]) == pytest.approx(20.0, abs=1.0)
        assert np.allclose(np.delete(turned, 6), np.delete(before, 6), atol=0.02)
        assert out["joints_deg"][6] == pytest.approx(math.degrees(turned[6]), abs=0.2)

        pose = tools.read_pose()
        assert len(pose["arms"]["left"]) == 7 and len(pose["arms"]["right"]) == 7
        tools.move_joints("right", {6: 15.0, 7: -20.0}, relative=True)
        assert not np.allclose(robot.session.current_q(), turned, atol=0.05)
        tools.go_to_pose(pose)
        assert np.allclose(robot.session.current_q(), turned, atol=0.02)

        # A joint past its limit is refused with the limits, and nothing moves.
        with pytest.raises(AgentError, match=r"Joint 4 of the left arm goes from"):
            tools.move_joints("left", {4: 400.0})
        assert np.allclose(robot.session.current_q(), turned, atol=0.02)
    finally:
        robot.close()


# -- watching the operator ----------------------------------------------------------

PICKED = np.array([0.55, 0.22, 0.27])
DROPPED = np.array([0.40, 0.33, 0.30])


class _Demo(_FakeSession):
    """An operator moving the left gripper: to an object, closing on it,
    over to another place, and opening. The clock sets where it is."""

    def __init__(self, clock: _Clock) -> None:
        super().__init__()
        self.clock = clock

    def _now(self) -> tuple[np.ndarray, float]:
        t, start = self.clock.t, np.array(START)
        if t < 1.0:
            return start, 1.0
        if t < 3.0:
            return start + (PICKED - start) * (t - 1.0) / 2.0, 1.0
        if t < 4.0:
            return PICKED, 0.0
        if t < 6.0:
            return PICKED + (DROPPED - PICKED) * (t - 4.0) / 2.0, 0.0
        return DROPPED, 1.0

    def state(self) -> dict[str, Any]:
        position, grip = self._now()
        tip = {"position": position.tolist(), "quaternion": [0.0, 0.0, 0.0, 1.0]}
        return {
            **super().state(),
            "tips": {"left": tip, "right": self.tip},
            "grip": [grip, 0.5],
        }

    def measured_grip(self) -> tuple[float, float]:
        return (0.4 if self._now()[1] == 0.0 else 1.0, 0.5)


def test_watching_the_operator_gives_where_each_gripper_closed_and_opened(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    session = _Demo(clock)
    hub = _TableHub(_camera_cloud(_looking_down(AT, 1.0), 1.0), z=0.2)
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)
    images, info = tools.watch(seconds=60.0, still_s=2.0)
    assert len(images) == 2 and all(j[:2] == b"\xff\xd8" for j in images)
    assert info["ended"] == "the arms were still" and info["watched_s"] < 15
    closed, opened = info["events"]
    assert (closed["n"], closed["arm"], closed["did"]) == (1, "left", "closed")
    assert closed["gripper_cm"] == pytest.approx([55.0, 22.0, 27.0], abs=0.1)
    assert closed["fingers_point"] == [0.0, 0.0, -1.0]
    assert closed["jaws_cm"] > 1.0 and 3.0 <= closed["at_s"] <= 4.0
    assert (opened["n"], opened["did"]) == (2, "opened")
    assert opened["gripper_cm"] == pytest.approx([40.0, 33.0, 30.0], abs=0.1)
    # Each event is marked on its image, where the gripper was.
    look = tools.last_look("overhead")
    for event, at in ((closed, PICKED), (opened, DROPPED)):
        assert event["pixel"] == pytest.approx(list(tools.project(look, at)), abs=1)
        assert "_scene" not in event
    # The left arm's path is kept; the right arm never moved.
    path = info["paths_cm"]["left"]
    assert len(path) >= 4 and path[0] == [30.0, 20.0, 40.0]
    assert "right" not in info["paths_cm"]

    # Through the chat the agent gets both images and the events.
    clock.t = 0.0
    chat = _chat(tmp_path, tools)
    reply = asyncio.run(chat.watch_operator(60.0, 2.0))
    kinds = [c["type"] for c in reply["content"]]
    assert kinds == ["image", "image", "text"]
    assert len(_json(reply)["events"]) == 2


def test_watching_arms_that_never_move_says_so() -> None:
    tools, _session = _setup(wrist=False)
    images, info = tools.watch(seconds=5.0, still_s=2.0)
    assert info["events"] == [] and info["paths_cm"] == {}
    assert info["ended"] == "the time ran out" and "Nothing moved" in info["note"]
    assert len(images) == 2


# -- through the chat ----------------------------------------------------------------


def test_the_agent_reaches_each_tool_through_the_chat(tmp_path: Path) -> None:
    """Each tool answers with numbers the agent reads, and input it can't
    use comes back as a sentence, not an exception."""
    from tests.test_agent_perceive import _Hub, _scene_cloud

    session = _JointSession()
    session.measured_grip = lambda: (0.4, 0.4)  # type: ignore[attr-defined]
    hub = _Hub(
        {
            "overhead": _scene_cloud(_looking_down(AT, 1.0)),
            "left_arm": _scene_cloud(
                _looking_down(AT + [0.0, -0.15, 0.0], 0.8), slot="left_arm"
            ),
        }
    )
    clock = _Clock()
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)
    chat = _chat(tmp_path, tools)
    by_name = {t.name: t for t in server_tools(chat)}

    def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return asyncio.run(by_name[name].handler(args))

    def error(name: str, args: dict[str, Any]) -> str:
        reply = call(name, args)
        assert reply.get("is_error"), reply
        return reply["content"][0]["text"]

    call("look", {"camera": "overhead"})
    call("look", {"camera": "left_arm"})
    box = {"camera": "overhead", "x1": 300, "y1": 170, "x2": 400, "y2": 270}
    reply = call("heights", {**box, "rows": 4, "cols": 4})
    assert reply["content"][0]["type"] == "image"
    assert _json(reply)["highest_cm"] == pytest.approx(25.0, abs=0.2)
    assert "x1, y1, x2, y2" in error("heights", {"camera": "overhead", "x1": 300})

    top = np.array([0.55, 0.22, 0.25])
    a = tools.project(tools.last_look("overhead"), top)
    b = tools.project(tools.last_look("left_arm"), top)
    assert a is not None and b is not None
    placed = _json(
        call(
            "triangulate",
            {
                "camera_a": "overhead", "xa": a[0], "ya": a[1],
                "camera_b": "left_arm", "xb": b[0], "yb": b[1],
            },
        )
    )  # fmt: skip
    assert placed["point_cm"] == pytest.approx([55.0, 22.0, 25.0], abs=0.3)
    assert "both pixels" in error("triangulate", {"camera_a": "overhead", "xa": 1})

    readings = _json(call("sensors", {}))
    assert readings["arms"]["left"]["fingers_point"] == [0.0, 0.0, -1.0]
    assert "-0.0" not in json.dumps(readings)

    # Steering by the wrist camera's image, turning, and a position.
    moved = _json(
        call("move_gripper", {"arm": "left", "dx_cm": 2, "frame": "wrist_camera"})
    )
    assert moved["moved_cm"] == [2.0, 0.0, 0.0] and moved["done"] is True
    assert _json(call("move_gripper", {"arm": "left", "twist_deg": 30}))["done"]
    assert "distance to move or an angle" in error("move_gripper", {"arm": "left"})
    assert "at most 50 cm" in error("move_gripper", {"arm": "left", "dz_cm": 80})
    there = {"arm": "left", "x_cm": 45, "y_cm": 20, "z_cm": 35, "pointing": "down"}
    assert _json(call("move_gripper_to", there))["gripper_cm"] == [45.0, 20.0, 35.0]
    assert "x_cm, y_cm and z_cm" in error("move_gripper_to", {"arm": "left", "x_cm": 4})

    turned = _json(
        call("move_joints", {"arm": "left", "joints": {"7": 20}, "relative": True})
    )
    assert turned["joints_deg"][6] == 20.0
    assert "numbers 1 to 7" in error("move_joints", {"arm": "left", "joints": {}})

    closed = _json(call("set_gripper", {"arm": "left", "opening": 0}))
    assert closed["holding"] == "yes" and closed["jaws_stopped_cm"] > 1.0
    assert "name of a few words" in error("save_pose", {"name": ""})
    # Finding by name needs a vision model, which this robot doesn't have.
    assert "no vision model" in error("find", {"camera": "overhead", "text": "block"})
    assert "no vision model" in error("pick", {"camera": "overhead", "object": "block"})
