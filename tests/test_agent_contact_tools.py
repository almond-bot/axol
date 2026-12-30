"""The agent's tools by feel: what the model asks for, what it is told, and what
is refused. The arm is the one of ``tests/contact_lab.py``."""

from __future__ import annotations

import asyncio
import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from almond_axol.agent import contact_tools, robot
from almond_axol.agent.chat import MOVE_TOOLS, SYSTEM_PROMPT, server_tools, tool_label
from almond_axol.agent.comply import Arc, Line, Turn
from almond_axol.agent.contact import Weight
from almond_axol.agent.robot import STOPPED, AgentError, RobotTools
from tests.contact_lab import DOWN, Lab, planner
from tests.test_agent import _chat

X, Y, Z = np.eye(3)
DESK = (0.45, 0.10, 0.35)
BOX = mujoco.mjtGeom.mjGEOM_BOX


def desk(gap: float) -> Any:
    def world(spec: Any, lab: Lab) -> None:
        spec.worldbody.add_geom(
            type=BOX, size=(0.2, 0.2, 0.02), pos=lab.p0 - Z * (gap + 0.02)
        )

    return world


class Scene:
    """A 3D scene with these points in it (torso frame)."""

    def __init__(self, points: Any = ()) -> None:
        self.points = np.asarray(points, np.float64).reshape(-1, 3)

    def obstacles(self) -> Any:
        from almond_axol.kinematics.arm_ik import Obstacles

        return Obstacles(self.points, radius=0.01) if len(self.points) else None


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: Any) -> Path:
    for name in ("MOVES_DIR", "GRIP_CLOSED_PATH", "HEIGHTS_PATH"):
        monkeypatch.setattr(robot, name, tmp_path / name.lower())
    return tmp_path


def tools_on(lab: Lab, scene: Any = None) -> RobotTools:
    tools = RobotTools(
        lambda: lab, scene or Scene(), clock=lab.clock, sleep=lab.sleep, grip_s=0.2
    )
    tools._stroke = lambda _session: 0.09  # type: ignore[method-assign]  # noqa: SLF001
    return tools


# -- words ------------------------------------------------------------------------


def test_a_direction_is_a_word_or_three_numbers() -> None:
    assert contact_tools.way("forward", DOWN) == pytest.approx(X)
    assert contact_tools.way("in", DOWN) == pytest.approx(-Z)
    assert contact_tools.way("out", DOWN) == pytest.approx(Z)
    assert contact_tools.way([0, 2, 0], DOWN) == pytest.approx(Y)
    for bad in ("sideways", [0, 0, 0], [1, 2], ["a", 0, 0], [math.nan, 0, 1], None, 3):
        with pytest.raises(AgentError, match="direction is in, out"):
            contact_tools.way(bad, DOWN)


def test_the_tools_are_the_chats(tmp_path: Path) -> None:
    chat = _chat(tmp_path, RobotTools(lambda: None, None))
    by_name = {t.name: t for t in server_tools(chat)}
    assert set(contact_tools.TOOL_NAMES) == set(contact_tools.RUN) <= set(by_name)
    assert set(contact_tools.TOOL_NAMES) <= MOVE_TOOLS
    for name in contact_tools.TOOL_NAMES:
        tool = by_name[name]
        assert "wrist image" in tool.description
        assert tool.input_schema["required"][0] == "arm"
        assert tool.input_schema["additionalProperties"] is False
        text = json.dumps(tool.input_schema) + tool.description
        assert not any(mark in text for mark in ("\\u2014", "\\u2192", "—", "→"))
        assert len(tool.description) < 620
    assert "insert (a plug" in SYSTEM_PROMPT
    # Without Teleop each says so.
    for name in contact_tools.TOOL_NAMES:
        args = {"arm": "left", "angle_deg": 90, "depth_cm": 1, "tip_cm": 2}
        args |= {"direction": "in", "distance_cm": 3}
        out = asyncio.run(by_name[name].handler(args))
        assert out["is_error"] and "Teleop isn't running" in out["content"][0]["text"]


def test_the_labels_say_what_it_does() -> None:
    for name, args, want in (
        ("push", {"arm": "left"}, "Pushing with the left gripper"),
        ("push", {"arm": "left", "until": ["touch"]}, "Touching with the left gripper"),
        ("pull", {"arm": "right"}, "Pulling with the right gripper"),
        ("twist", {"arm": "left", "angle_deg": -90}, "Undoing with the left gripper"),
        ("twist", {"arm": "left", "angle_deg": 90}, "Turning with the left gripper"),
        ("slide", {"arm": "left"}, "Sliding the left gripper along a surface"),
        ("insert", {"arm": "left"}, "Inserting with the left gripper"),
        ("set_down", {"arm": "left"}, "Setting down what the left gripper holds"),
        ("weigh", {"arm": "left"}, "Weighing what the left gripper holds"),
        ("weigh", {"arm": "left", "empty": True}, "Weighing the empty left gripper"),
        ("take_hold", {"arm": "left"}, "Taking hold with the left gripper"),
    ):
        assert tool_label(f"mcp__axol__{name}", args) == want


# -- what is refused ------------------------------------------------------------------


def test_what_makes_no_sense_is_refused_before_anything_moves() -> None:
    lab = Lab(DESK)
    tools = tools_on(lab)
    push, slide = contact_tools.push, contact_tools.slide
    for run, args, why in (
        (push, {}, "Say which arm"),
        (push, {"arm": "left", "force_n": 90}, "force_n must be between"),
        (push, {"arm": "left", "force_n": "hard"}, "force_n must be a number"),
        (push, {"arm": "left", "distance_cm": True}, "distance_cm must be a number"),
        (push, {"arm": "left", "until": ["magic"]}, "until is a list of"),
        (push, {"arm": "left", "hinge": {"point_cm": [1]}}, "point_cm as"),
        (push, {"arm": "left", "image_changes": {"camera": "head"}}, "Look through"),
        (contact_tools.twist, {"arm": "left", "angle_deg": 0.1}, "at least 1"),
        (slide, {"arm": "left", "distance_cm": 5, "direction": "down"}, "along"),
        (contact_tools.insert, {"arm": "left", "tip_cm": 2}, "depth_cm"),
        (contact_tools.take_hold, {"arm": "left"}, "Give the handle's place"),
        (contact_tools.take_hold, {"arm": "left", "style": "bite"}, "pinch or hook"),
    ):
        with pytest.raises(AgentError, match=why):
            run(tools, args)
    assert float(np.linalg.norm(lab.tip - lab.p0)) < 0.002


def test_without_feeling_nothing_moves() -> None:
    lab = Lab(DESK)
    lab.readings = False
    with pytest.raises(AgentError, match="can't feel"):
        contact_tools.push(tools_on(lab), {"arm": "left"})


def test_a_way_the_arm_cannot_go_is_refused() -> None:
    lab = Lab(DESK)
    with pytest.raises(AgentError, match="can pull only"):
        contact_tools.pull(
            tools_on(lab), {"arm": "left", "direction": "forward", "distance_cm": 60}
        )


def test_the_scene_is_kept_clear_of_the_arm_but_not_of_the_gripper() -> None:
    from almond_axol.jog.backends import rest_q
    from almond_axol.kinematics.arm_ik import ArmKinematics

    # The lab's own arm goes without its shapes, to be quick: here they matter.
    kin = ArmKinematics("mobile", gripper="parallel", jelly="v2")
    q0, there = rest_q().astype(float), Lab(DESK).q0[:7]
    a, b, _r, hand = kin.capsules(there, "left")
    tip = kin.frames(there, "left").tip[0]
    far = np.linalg.norm((a + b) / 2.0 - tip, axis=1) * ~hand
    k = int(np.argmin(np.where(far > 0.2, far, np.inf)))
    post = (a[k] + b[k]) / 2.0

    def watch(points: Any) -> contact_tools.SceneWatch:
        tools = RobotTools(lambda: None, Scene(points))
        return contact_tools.SceneWatch(tools, kin, q0, "left", tip[None])

    why = watch([post])(there, there)
    assert why is not None and "something in the 3D scene" in why
    assert watch([post])(q0[:7], q0[:7]) is None
    # What the gripper is about to meet is what it is there for.
    assert watch([tip - Z * 0.01, tip + X * 0.05])(there, there) is None
    assert watch([])(there, there) is None


def test_something_in_the_way_of_the_arm_is_refused(monkeypatch: Any) -> None:
    lab = Lab(DESK)
    calls: list[int] = []

    def seen(_self: Any, _measured: Any, _sent: Any) -> str | None:
        calls.append(1)
        return "The left arm came 1 cm from a post." if len(calls) > 3 else None

    monkeypatch.setattr(contact_tools.SceneWatch, "__call__", seen)
    with pytest.raises(AgentError, match="from a post. It would on this way"):
        contact_tools.push(
            tools_on(lab), {"arm": "left", "direction": "forward", "distance_cm": 15}
        )
    assert float(np.linalg.norm(lab.tip - lab.p0)) < 0.002


def test_reach_along_stops_where_the_arm_does() -> None:
    kin = planner().kinematics
    lab = Lab(DESK)
    far, way_q = contact_tools.reach_along(kin, lab.q0, "left", Line(X, 0.6))
    assert 0.1 < far < 0.5
    assert kin.tip(way_q[-1], "left")[0] == pytest.approx(lab.p0 + X * far, abs=0.005)
    far, _ = contact_tools.reach_along(kin, lab.q0, "left", Turn(Z, 0.5))
    assert far == pytest.approx(0.5, abs=0.01)
    arc = Arc(lab.p0 + Y * 0.3, Z, 0.4)
    assert contact_tools.reach_along(kin, lab.q0, "left", arc)[0] > 0.05


# -- what it says -----------------------------------------------------------------------


def test_a_push_says_what_happened_and_where(folder: Path) -> None:
    lab = Lab(DESK, world=desk(0.03), seed=1)
    tools = tools_on(lab)
    out = contact_tools.push(tools, {"arm": "left", "force_n": 5, "distance_cm": 8})
    assert out["done"] and out["backed_off"]
    assert out["ended"] in ("force", "stuck")
    assert out["moved_cm"] == pytest.approx(3.0, abs=0.4)
    assert 4.5 < out["push_n"]["most"] < 8.0
    assert len(out["push_along_the_way"]) <= 10
    found = out["found"]
    assert found["what"] == "surface" and found["how"] == "contact"
    assert len(found["q"]) == 7 and found["sigma_mm"] < 1.0
    assert found["known_only_along"] == [0.0, 0.0, -1.0]
    assert found["tip_cm"][2] == pytest.approx(100 * (lab.p0[2] - 0.03), abs=0.15)
    assert contact_tools.last_found(tools, "left") == found
    json.dumps(out)
    # It is kept with the agent's moves, the push at every tick with it.
    kept = [p for p in (folder / "moves_dir").glob("*push.pkl")]
    snapshot = pickle.loads(kept[0].read_bytes())
    assert snapshot["kind"] == "push" and snapshot["logs"][0].shape[1] == 9
    assert snapshot["residuals"].shape[1] == 7


def test_a_push_into_nothing_is_no_success() -> None:
    lab = Lab(DESK, seed=2)
    out = contact_tools.push(tools_on(lab), {"arm": "left", "distance_cm": 4})
    assert not out["done"] and "nothing pushed back" in out["why"]
    assert "found" not in out


def test_a_push_harder_than_the_settings_is_held_back(monkeypatch: Any) -> None:
    from almond_axol.agent.comply import Limits

    monkeypatch.setattr(contact_tools, "limits", lambda: Limits(force_n=4.0))
    lab = Lab(DESK, world=desk(0.03), seed=3)
    out = contact_tools.push(tools_on(lab), {"arm": "left", "force_n": 20})
    assert out["held_to"] == 4.0 and "Most push by feel" in out["limit"]
    assert out["push_n"]["most"] < 8.0


def test_stop_ends_a_tool() -> None:
    lab = Lab(DESK, seed=4)
    tools = tools_on(lab)
    lab.at.append((lab.time + 1.5, tools.interrupt))
    with pytest.raises(AgentError, match=STOPPED):
        contact_tools.push(tools, {"arm": "left", "distance_cm": 20})
    assert float(np.linalg.norm(lab.tip - lab.p0)) < 0.05
    with pytest.raises(AgentError, match=STOPPED):
        contact_tools.push(tools, {"arm": "left"})


def test_the_weight_is_kept_until_the_jaws_open() -> None:
    lab = Lab(DESK, seed=5, load_kg=0.8, load_at=(0.0, 0.0, -0.02))
    tools = tools_on(lab)
    tools._grips["left"] = robot.hold.Grip(0.03, None, "yes")  # noqa: SLF001
    out = contact_tools.weigh(tools, {"arm": "left"})
    assert out["grams"] == pytest.approx(800, abs=200)
    assert not out["compared_with_empty"] and "empty true" in out["better"]
    memory = contact_tools.kept(tools)
    assert isinstance(memory.weights["left"], Weight)
    with contact_tools.ready(tools, "left") as arm:
        assert arm.feeler.load is not None
    tools._grips.clear()  # noqa: SLF001
    with contact_tools.ready(tools, "left") as arm:
        assert arm.feeler.load is None


def test_weighing_against_the_empty_gripper() -> None:
    empty = Lab(DESK, seed=6)
    tools = tools_on(empty)
    out = contact_tools.weigh(tools, {"arm": "left", "empty": True})
    assert "Kept the empty gripper's reading" in out["note"]
    full = Lab(DESK, seed=6, load_kg=0.5)
    tools._session_fn = lambda: full  # noqa: SLF001
    tools._clock, tools._sleep = full.clock, full.sleep  # noqa: SLF001
    tools._grips["left"] = robot.hold.Grip(0.03, None, "yes")  # noqa: SLF001
    out = contact_tools.weigh(tools, {"arm": "left"})
    assert out["compared_with_empty"]
    assert out["grams"] == pytest.approx(500, abs=110)


def test_a_change_in_the_image_is_seen() -> None:
    rgb = np.full((100, 200, 3), 90, np.uint8)
    look = SimpleNamespace(full=(200, 100), to_full=lambda x, y: (x, y), rgb=rgb)
    tools = SimpleNamespace(
        last_look=lambda _c: look, _take_look=lambda _c: (look, b"")
    )
    clock = [0.0]
    check = contact_tools.image_changes(tools, "head", [50, 20, 80, 50])  # type: ignore[arg-type]
    contact_tools.time = SimpleNamespace(  # type: ignore[attr-defined]
        monotonic=lambda: clock[0], time=lambda: 0.0
    )
    try:

        def looked() -> str | None:
            clock[0] += 0.2
            return check()

        assert looked() is None
        look.rgb = rgb + 20  # a little brighter all over: the exposure
        assert looked() is None and looked() is None
        lit = rgb.copy()
        lit[25:45, 55:75, 1] = 255
        look.rgb = lit
        assert looked() is None  # once may be a glitch
        assert "head camera" in str(looked())
    finally:
        import time

        contact_tools.time = time  # type: ignore[attr-defined]
    with pytest.raises(AgentError, match="too small"):
        contact_tools.image_changes(tools, "head", [50, 20, 51, 21])  # type: ignore[arg-type]
