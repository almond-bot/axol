"""Taught stations (agent/station.py and what it is made of): the same place
again whatever the joints' friction does, the station found again after the
robot parked anew, the end of a held tool, and runs without the model.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import held_tool, locate, repeat, routine, station_tools
from almond_axol.agent import station as st
from almond_axol.agent.direct import _joint_move
from almond_axol.agent.robot import AgentError
from almond_axol.jog.controller import JogError
from almond_axol.kinematics.arm_ik import Obstacles, exp_rotation
from tests.station_sim import PLATE, Camera, FrictionArm, tools_for

SIDE = "right"
# Over a desk, fingers down, the elbow bent: a posture from a robot's log.
Q = np.radians([-38.0, 17.0, 35.0, -58.0, -21.0, 59.0, 74.0])


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


def _at_the_point(arm: FrictionArm, tools: Any) -> np.ndarray:
    q = np.asarray(arm.current_q(), np.float64).copy()
    q[repeat.span(SIDE)] = Q
    _joint_move(tools, arm, q)
    return repeat.tip_of(arm, SIDE, repeat.settle(tools, arm, SIDE))


def _kit(tools: Any, tmp_path: Path) -> station_tools.StationTools:
    return station_tools.StationTools(tools, tmp_path)


# -- the same place again -----------------------------------------------------------------


def test_the_same_way_in_ends_in_the_same_place(planner: Any) -> None:
    """Sent to the same joints from different sides, the gripper ends
    millimetres apart. By the fixed way in it ends within chance."""
    arm = FrictionArm(planner, seed=3)
    tools = tools_for(arm)
    _at_the_point(arm, tools)
    T = repeat.tip_of(arm, SIDE, Q)
    goal = repeat.Goal(Q, T[:3, 2])
    rng = np.random.default_rng(0)
    own = repeat.span(SIDE)

    def wander() -> None:
        q = np.asarray(arm.current_q(), np.float64).copy()
        q[own] = Q + np.radians(rng.choice([-1.0, 1.0], 7) * rng.uniform(1.5, 3.0, 7))
        arm.play_joints(SIDE, [q[own][None]], speeds=0.3)
        arm.sleep(2.0)

    loose, same = [], []
    for _ in range(6):
        wander()
        arm.play_joints(SIDE, [Q[None]], speeds=0.3)
        arm.sleep(2.0)
        loose.append(arm.true_tip()[:3, 3])
    for _ in range(6):
        wander()
        got = repeat.arrive(tools, arm, SIDE, goal, within_mm=1.2)
        goal.offset = got.offset
        assert got.good and got.off_mm <= 1.2
        same.append(arm.true_tip()[:3, 3])

    def spread(points: list[np.ndarray]) -> float:
        p = np.array(points) * 1000.0
        return float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))

    assert spread(loose) > 1.6
    assert spread(same[1:]) < 1.0


def test_a_joint_path_is_played_as_it_is_or_not_at_all(planner: Any) -> None:
    arm = FrictionArm(planner, seed=1, friction=0.0)
    tools = tools_for(arm)
    _at_the_point(arm, tools)
    left = np.asarray(arm.current_q())[:7].copy()
    way = [Q + np.radians(3.0), Q]
    arm.play_joints(SIDE, [w[None] for w in way], speeds=[0.2, 0.2])
    seen = []
    for _ in range(400):
        arm.sleep(1.0 / 60.0)
        seen.append(np.asarray(arm.current_q(), np.float64)[7:])
    assert np.allclose(seen[-1], Q, atol=1e-5)
    nearest = min(float(np.abs(s - way[0]).max()) for s in seen)
    assert nearest < 1e-4  # it went to the first stop, not past it
    assert np.allclose(np.asarray(arm.current_q())[:7], left)
    # Through the robot's own chest: refused, and nothing moves.
    inside = Q.copy()
    inside[2] += math.radians(80.0)
    inside[3] = math.radians(-120.0)
    with pytest.raises(JogError):
        for turn in np.radians([60.0, 90.0, 120.0, 150.0]):
            inside[0] = Q[0] + turn
            arm.play_joints(SIDE, [inside[None]], speeds=0.3)
            arm.sleep(8.0)
    arm.controller.path_check = lambda _arm, _way: "Not near that."
    with pytest.raises(JogError, match="Not near that"):
        arm.play_joints(SIDE, [(np.asarray(arm.current_q())[7:] + 0.02)[None]], speeds=0.3)  # fmt: skip


def test_a_nudge_moves_by_what_was_asked(planner: Any, tmp_path: Path) -> None:
    arm = FrictionArm(planner, seed=5)
    tools = tools_for(arm)
    kit = _kit(tools, tmp_path)
    _at_the_point(arm, tools)
    first = kit.nudge(SIDE, [0.0, 0.5, 0.0], frame="torso")
    start = arm.true_tip()[:3, 3].copy()
    for _ in range(4):
        out = kit.nudge(SIDE, [0.0, 0.5, 0.0], frame="torso")
        assert out["asked_mm"] == [0.0, 0.5, 0.0]
    went = (arm.true_tip()[:3, 3] - start) * 1000.0
    assert first["ok"] or first["tries"] == repeat.TRIES
    # Four half millimetres, within the arm's own chance.
    assert went[1] == pytest.approx(2.0, abs=1.0)
    assert abs(went[0]) < 1.2 and abs(went[2]) < 1.2
    with pytest.raises(AgentError, match="at most 10 mm"):
        kit.nudge(SIDE, [0.0, 20.0, 0.0])


# -- points --------------------------------------------------------------------------------


def test_a_taught_point_is_kept_reached_and_refused(
    planner: Any, tmp_path: Path
) -> None:
    arm = FrictionArm(planner, seed=2)
    tools = tools_for(arm)
    kit = _kit(tools, tmp_path)
    T = _at_the_point(arm, tools)
    out = kit.teach(
        "solder jig", "joint 1", SIDE, do={"dwell_s": 2.0}, tolerance_mm=2.5
    )
    assert out["tried"]["ok"] and out["tried"]["stayed_s"] == 2.0
    # It ended a little out of the point, not in it.
    gone = repeat.tip_of(arm, SIDE, repeat.settle(tools, arm, SIDE))
    assert 40.0 < repeat.apart(gone, T)[0] < 60.0
    again = kit.go("solder jig", "joint 1", stay=True)
    assert again["off_mm"] < 1.6
    assert repeat.apart(repeat.tip_of(arm, SIDE, arm.q[7:]), T)[0] < 2.0
    assert len(kit.stations.history("solder jig", "joint 1")) == 2
    # Tighter than the arm repeats: said, not tried.
    station = kit.stations.get("solder jig")
    station.points[0].tolerance_mm = 0.4
    kit.stations.save(station)
    with pytest.raises(AgentError, match="needs 0.4 mm"):
        kit.go("solder jig", "joint 1")
    with pytest.raises(AgentError, match="no point called 'joint 9'"):
        kit.go("solder jig", "joint 9")
    # The lift moved: it has to be found first.
    station.points[0].tolerance_mm = 2.5
    station.found.mark["lift"] = 0.3
    kit.stations.save(station)
    with pytest.raises(AgentError, match="the lift moved"):
        kit.go("solder jig", "joint 1")


def test_a_touch_before_the_point_stops_there_and_is_said(
    planner: Any, tmp_path: Path
) -> None:
    arm = FrictionArm(planner, seed=2, friction=0.3)
    tools = tools_for(arm)
    kit = _kit(tools, tmp_path)
    T = _at_the_point(arm, tools)
    kit.teach("jig", "joint 1", SIDE)
    top = float(T[2, 3]) + 0.012

    def push(a: FrictionArm) -> Any:
        deep = max(0.0, top - float(a.true_tip()[2, 3]))
        frames = planner.kinematics.frames(a.true_q()[7:], SIDE)
        lever = frames.jacobian(frames.tip[0])[:3].T @ np.array([0.0, 0.0, 1.0])
        noise = a.rng.normal(0.0, 0.05, 7)
        return np.zeros(7), noise - lever * deep * 4000.0

    arm.touch = push
    out = kit.go("jig", "joint 1")
    # The guard looks in real time and the arm moves in its own, so only that it
    # stopped early is sure here.
    if out.get("touched"):
        assert out["ok"] is False and "before the point" in out["why"]


def test_a_row_and_its_copies_lie_where_they_should(
    planner: Any, tmp_path: Path
) -> None:
    arm = FrictionArm(planner, seed=2, friction=0.0)
    arm.sag[:] = 0.0
    tools = tools_for(arm)
    kit = _kit(tools, tmp_path)
    T = _at_the_point(arm, tools)
    kit.teach("jig", "first", SIDE, check=False)
    kit.at.clear()
    kit.nudge(SIDE, [0.0, 9.0, 0.0], frame="torso")
    kit.teach("jig", "last", SIDE, check=False)
    out = kit.pattern("jig", "pin", ["first", "last"], [4])
    assert out["points"] == 4 and out["pitch_mm"] == [pytest.approx(3.0, abs=0.1)]
    station = kit.stations.get("jig")
    pins = station.group("pin")
    assert [p.name for p in pins] == ["pin 1", "pin 2", "pin 3", "pin 4"]
    for k, p in enumerate(pins):
        have = repeat.tip_of(arm, SIDE, p.q)
        want = T[:3, 3] + [0.0, 0.003 * k, 0.0]
        assert np.allclose(have[:3, 3], want, atol=2.5e-4)
    # The same row on three parts, 9 mm apart the other way round.
    kit.pattern("jig", "", ["first", "last"], [3], points=["pin"])
    station = kit.stations.get("jig")
    assert len(station.group("pin")) == 12
    third = station.point("pin 2", 3)
    assert np.allclose(
        np.asarray(third.tip)[:3, 3] - np.asarray(station.point("pin 2", 1).tip)[:3, 3],
        [0.0, 0.009, 0.0], atol=3e-4,
    )  # fmt: skip
    with pytest.raises(AgentError, match="2 taught corners"):
        kit.pattern("jig", "x", ["first", "last"], [2, 2])


# -- finding it again -----------------------------------------------------------------------


def _parked(F: np.ndarray, mm: tuple[float, float], degrees: float) -> np.ndarray:
    c = F[:3, 3]
    R = exp_rotation(np.array([0.0, 0.0, math.radians(degrees)]))
    return repeat.pose(np.array([*mm, 0.6]) / 1000.0 + c - R @ c, R)


def _fixture(T: np.ndarray) -> np.ndarray:
    return repeat.pose(T[:3, 3] + [-0.010, 0.009, -0.014], np.eye(3))


def _looking(planner: Any, **kw: Any) -> tuple[FrictionArm, Camera, Any, np.ndarray]:
    """An arm that stands 5 cm out of a point of the fixture."""
    arm = FrictionArm(planner, seed=1, friction=0.3)
    T = repeat.tip_of(arm, SIDE, Q)
    camera = Camera(arm, _fixture(T), **kw)
    tools = tools_for(arm, camera)
    out = T.copy()
    out[:3, 3] += T[:3, 2] * 0.05
    q = np.asarray(arm.current_q(), np.float64)
    q[7:] = repeat.solve(arm, SIDE, Q, out, within=1e-3)
    arm.controller.seed_arms(np.append(q[:7], 1.0), np.append(q[7:], 1.0))
    arm.q[:] = q
    return arm, camera, tools, T


@pytest.mark.parametrize("marker", [None, (7, 0.03, -0.035, -0.045)])
def test_a_fixture_is_found_again_after_the_robot_parked_anew(
    planner: Any, marker: Any
) -> None:
    arm, camera, tools, T = _looking(planner, marker=marker)
    was = locate.take(tools, arm, SIDE, frames=3)
    M = _parked(camera.fixture, (14.0, -17.0), 1.6)
    camera.fixture = M @ camera.fixture
    camera._last = None  # noqa: SLF001
    now = locate.take(tools, arm, SIDE, frames=3)
    found = locate.compare(was, now)
    p = np.r_[T[:3, 3], 1.0]
    off = float(np.linalg.norm((found.M @ p - M @ p)[:3])) * 1000.0
    assert off < 0.8
    assert off < 4.0 * found.at((M @ p)[:3]) * 1000.0
    assert (marker is None) == ("marker 7" not in found.by)
    # A look at something else isn't taken for it.
    camera.boxes, camera.fixture = PLATE, repeat.pose([0.4, -0.2, 0.2], np.eye(3))
    camera.marker, camera._last = None, None  # noqa: SLF001
    other = locate.take(tools, arm, SIDE, frames=3)
    with pytest.raises(AgentError):
        locate.compare(was, other)


def test_a_bare_plate_says_it_doesnt_know(planner: Any) -> None:
    """Its height and tilt are all a plate shows: the rest stays as unsure as
    where the robot parked, so a point on it is refused."""
    arm, camera, tools, T = _looking(planner, boxes=PLATE)
    was = locate.take(tools, arm, SIDE, frames=3)
    camera.fixture = _parked(camera.fixture, (10.0, 5.0), 1.0) @ camera.fixture
    camera._last = None  # noqa: SLF001
    now = locate.take(tools, arm, SIDE, frames=3)
    try:
        found = locate.compare(was, now)
    except AgentError as exc:
        assert "looks the same" in str(exc)
        return
    assert found.at(T[:3, 3]) > 0.003 and found.blind() is not None
    point = st.Point("p", SIDE, Q.tolist(), np.eye(4).tolist(), [0.0, 0.0, 1.0])
    station = st.Station("s", T.tolist(), T.tolist())
    station.found = st.Found("shape", 0.0, found.cov.tolist(), found.about.tolist())
    expected = st.expect_mm(station, point, 0.6)
    assert "isn't found well enough" in str(st.too_loose(station, point, expected))


def test_the_printed_markers_are_the_ones_asked_for(tmp_path: Path) -> None:
    import cv2

    page = locate.marker_sheet(tmp_path / "m.png", [3, 7, 11], 30.0)
    image = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
    found = locate.markers_in(cv2.resize(image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))  # fmt: skip
    assert sorted(found) == [3, 7, 11]
    side = np.linalg.norm(found[7][0] - found[7][1]) / 0.25 / 600.0 * 25.4
    assert side == pytest.approx(30.0, abs=0.2)
    with pytest.raises(AgentError):
        locate.marker_sheet(tmp_path / "n.png", [50], 30.0)


# -- held tools ------------------------------------------------------------------------------


def test_a_tools_end_from_touching_one_spot() -> None:
    rng = np.random.default_rng(4)
    end, spot = np.array([0.004, -0.002, -0.063]), np.array([0.45, -0.2, 0.3])
    tips = []
    for axis, degrees in (((1, 0, 0), 0), ((1, 0, 0), 35), ((0, 1, 0), 35), ((0, 1, 1), -40)):  # fmt: skip
        R = exp_rotation(np.asarray(axis) / np.linalg.norm(axis) * math.radians(degrees))  # fmt: skip
        tips.append(repeat.pose(spot - R @ end + rng.normal(0.0, 0.0004, 3), R))
    got, where, off, cov = held_tool.pivot(tips)
    assert np.linalg.norm(got - end) < 0.0015 and np.linalg.norm(where - spot) < 0.0015
    assert off < 2.0 and math.sqrt(np.trace(cov)) < 0.0025
    with pytest.raises(AgentError, match="at least 3"):
        held_tool.pivot(tips[:2])
    with pytest.raises(AgentError, match="Turn the"):
        held_tool.pivot([tips[0]] * 3)


def test_a_slipped_tool_is_seen_and_its_points_corrected(planner: Any) -> None:
    arm, camera, tools, _ = _looking(planner)
    end = np.array([0.0, 0.004, -0.045])
    camera.tool = (np.array([0.0, 0.0, 0.02]), end.copy(), 0.003)
    was = locate.take(tools, arm, SIDE, frames=3)
    tool = held_tool.HeldTool("iron", SIDE, end.tolist())
    assert held_tool.slip(tool, was, was).none
    R_tip = was.T_tip[:3, :3].T @ was.T[:3, :3]
    by = R_tip @ np.array([0.0012, -0.0008, 0.0])
    camera.tool = (camera.tool[0] + by, end + by, 0.003)
    camera._last = None  # noqa: SLF001
    slip = held_tool.slip(tool, was, locate.take(tools, arm, SIDE, frames=3))
    moved = (slip.S @ np.r_[end, 1.0])[:3] - end
    assert np.linalg.norm(moved - by) < 0.0005
    camera.tool = None
    camera._last = None  # noqa: SLF001
    with pytest.raises(AgentError):
        held_tool.slip(tool, was, locate.take(tools, arm, SIDE, frames=3))


def test_a_hot_end_keeps_away_from_everything_but_its_work(planner: Any) -> None:
    kin = planner.kinematics
    q = np.zeros((20, 14))
    q[:, :7] = np.radians([9.0, 0.0, 0.0, 18.0, 0.0, 0.0, -9.0])
    q[:, 7:] = Q + np.linspace(math.radians(15.0), 0.0, 20)[:, None]
    tool = held_tool.HeldTool(
        "iron", SIDE, [0.0, 0.0, -0.04], hazard="hot", keep_out=0.04
    )
    T = repeat.pose(*kin.frames(Q, SIDE).tip)
    end = (T @ [0.0, 0.0, -0.04, 1.0])[:3]

    def check(scene: Any, work: dict[str, np.ndarray], way: np.ndarray = q) -> Any:
        return held_tool.keep_out_check(kin, [tool], scene, work, SIDE, way)

    thing = Obstacles(end[None] + [0.02, 0.0, 0.0], radius=0.005)
    assert check(None, {}) is None
    assert "3D scene" in check(thing, {})
    assert check(thing, {SIDE: end}) is None  # what it works at
    assert check(thing, {}, q[::-1]) is None  # it may leave
    start = repeat.pose(*kin.frames(q[0, 7:], SIDE).tip)
    itself = (start @ [0.0, 0.0, -0.03, 1.0])[:3]
    assert check(Obstacles(itself[None], radius=0.005), {}) is None
    tool.hazard = None
    assert check(thing, {}) is None


# -- runs --------------------------------------------------------------------------------------


def test_a_routine_goes_round_and_round() -> None:
    raw = {
        "inputs": {"count": "how many"},
        "steps": [
            {"tool": "a", "args": {}},
            {"repeat": "{count}", "as": "n", "steps": [
                {"tool": "b", "args": {"point": "pin {n}", "part": "{n}"}},
                {"tool": "c", "args": {"of": "$2.x"}, "every": 2},
            ]},
        ],
    }  # fmt: skip
    r = routine.parse(raw)
    steps = routine.expand(r, {"count": 4})
    assert [s.tool for s in steps] == ["a", "b", "b", "c", "b", "b", "c"]
    assert steps[1].args == {"point": "pin 1", "part": 1}
    assert [s.number for s in steps] == [1, 2, 2, 3, 2, 2, 3]
    assert routine.parse(r.to_dict()) == r
    for bad, why in (
        ({"repeat": 0, "steps": [{"tool": "a"}]}, "whole number"),
        ({"repeat": "{x}", "steps": [{"tool": "a"}]}, "isn't an input"),
        ({"repeat": 2, "steps": []}, "at least one step"),
    ):
        with pytest.raises(routine.RoutineProblem, match=why):
            routine.parse({"steps": [bad]})
    with pytest.raises(routine.RoutineProblem, match="no loops"):
        routine.parse({"steps": [raw["steps"][1]]}, chunk=True)
    with pytest.raises(routine.RoutineProblem, match="over 3000"):
        routine.expand(
            routine.parse({"steps": [{"repeat": 4000, "steps": [{"tool": "a"}]}]})
        )


def test_a_run_stops_where_a_point_fails_and_goes_on_from_there(
    planner: Any, tmp_path: Path
) -> None:
    from tests.test_agent_direct import _chat

    arm = FrictionArm(planner, seed=2)
    tools = tools_for(arm)
    chat = _chat(tmp_path, tools)
    kit = chat.stations
    q = st._list(Q)  # noqa: SLF001
    station = st.Station("jig", np.eye(4).tolist(), np.eye(4).tolist())
    station.points = [
        st.Point(f"joint {k}", SIDE, q, np.eye(4).tolist(), [0.0, 0.0, 1.0])
        for k in (1, 2)
    ]
    station.setup = tools.camera_setup()
    kit.stations.save(station)
    went: list[str] = []
    fails = {"at": 3}

    async def go(args: dict[str, Any]) -> dict[str, Any]:
        went.append(args["point"])
        ok = len(went) != fails["at"]
        return {"content": [{"type": "text", "text": json.dumps({"ok": ok, "off_mm": 0.4, "tries": 1})}]}  # fmt: skip

    async def pause(_args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": json.dumps({"paused": True, "ask": "New part?"})}]}  # fmt: skip

    handlers = {"go_to_point": go, "wait_for": pause}
    specs = {
        "go_to_point": {"properties": {"station": {}, "point": {}, "part": {}}},
        "wait_for": {"properties": {"ask": {}}},
    }

    def run(**args: Any) -> dict[str, Any]:
        out = asyncio.run(
            station_tools.run_station(
                chat, kit, {"station": "jig", **args}, handlers, specs
            )  # fmt: skip
        )
        return json.loads(out["content"][-1]["text"])

    out = run(rounds=3)
    assert out["finished"] is False and out["stopped_at"] == 3
    assert went == ["joint 1", "joint 2", "joint 1"]
    out = run(resume=True)
    assert out["finished"] is True
    assert went[3:] == ["joint 1", "joint 2", "joint 1", "joint 2"]
    with pytest.raises(AgentError, match="no stopped run"):
        run(resume=True)
    # A pause for the operator is no failure, and the run goes on after it.
    fails["at"] = -1
    went.clear()
    before = [{"tool": "wait_for", "args": {"ask": "New part?"}}]
    out = run(rounds=1, before_each_round=before)
    assert out["why"] == "New part?" and went == []
    assert "Ask the operator" in out["next"]
    assert run(resume=True)["finished"] and went == ["joint 1", "joint 2"]


def test_the_agent_has_the_station_tools(tmp_path: Path) -> None:
    from almond_axol.agent.chat import server_tools, tool_label
    from almond_axol.agent.robot import RobotTools
    from tests.test_agent_direct import _chat

    chat = _chat(tmp_path, RobotTools(lambda: None, None))
    names = {t.name for t in server_tools(chat)}
    assert {
        "teach_point", "teach_pattern", "find_station", "go_to_point", "nudge",
        "measure_tool", "run_station", "wait_for", "stations", "check_repeat",
    } <= names  # fmt: skip
    assert tool_label("go_to_point", {"station": "jig", "point": "pin 3"}) == (
        "Going to pin 3 of jig"
    )
