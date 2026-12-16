"""Bringing a gripper onto an object by sight (agent/servoing.py and
agent/servo_watch.py): the far part planned, the rest steered by the best
camera, and nothing but a contact taken for one.

``tests/data`` holds numbers recorded on a robot: the joint torques of eight
descents, parts seen in a wrist camera, and parts between its fingertips. The
rest runs on the desk world of test_agent_flow.py, or on the simulated robot
with friction that turns round as each joint does.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import flow, servoing, sight
from almond_axol.agent import robot as agent_robot
from almond_axol.agent import workspace as ws
from almond_axol.agent.match import Kept, match
from almond_axol.agent.robot import STANDOFF_M, AgentError, RobotTools
from almond_axol.agent.servo_watch import NEAR_M
from almond_axol.servo import contact
from almond_axol.servo.runner import ServoRunner
from almond_axol.servo.segmenter import ColourSegmenter
from almond_axol.servo.things import Thing, ThingsRequest, find_things
from almond_axol.servo.types import ServoFrame
from tests.test_agent_flow import (
    PATIENT,
    TABLE_Z,
    _Desk,
    _SimDesk,
    _surveyed,
    _world,
    finder,  # noqa: F401 - the fixture
)
from tests.test_agent_gentle import _Bench
from tests.test_agent_sight import RED_AT, _Holding, reds  # noqa: F401

DATA = Path(__file__).parent / "data"
PAST = agent_robot.PARALLEL.reach_m - 0.145
UP = np.array([0.0, 0.0, 1.0])


def _recorded(name: str) -> dict[str, Any]:
    return json.loads((DATA / name).read_text())


# -- contact, on what a robot felt -------------------------------------------------------


def test_an_arm_that_moves_in_free_air_touches_nothing() -> None:
    """Eight descents on a robot. The residual at the start as a baseline, and
    1.5 Nm from it as a contact, stops seven of them on the way.
    The limit every guarded move has stops none, with the jolt of 54 Nm that
    lasted 20 ms among them."""
    old, now, worst = 0, 0, 0.0
    for descent in _recorded("servo_residuals.json")["descents"]:
        r = np.array(descent["residuals_nm"])
        clock = [0.0]
        row = [r[0]]
        sensor = contact.TorqueContact(
            lambda row=row: (row[0], None), "left", clock=lambda clock=clock: clock[0]
        )
        since = None
        tripped = False
        for t, values in zip(descent["t"], r):
            clock[0], row[0] = t, values
            now += sensor() is not None
            if (np.abs(values - r[0]) > 1.5).any():
                since = t if since is None else since
                tripped |= t - since >= 0.06
            else:
                since = None
        old += tripped
        worst = max(worst, float(np.abs(r).max()))
    assert old == 7 and worst > 50.0
    assert now == 0


def test_a_hard_push_is_a_contact_whatever_it_started_from() -> None:
    clock = [0.0]
    values = [np.full(7, 5.0)]
    sensor = contact.TorqueContact(
        lambda: (values[0], None), "left", clock=lambda: clock[0]
    )
    assert sensor() is None
    values[0] = np.array([0, 0, -6.5, 0, 0, 0, 0])
    assert sensor() is None
    clock[0] = 0.2
    assert sensor() == "something"


# -- which one it is, on what a robot saw ---------------------------------------------------


@pytest.mark.parametrize("name", sorted(_recorded("wrist_match_cases.json")["cases"]))
def test_the_right_part_is_found_in_recorded_wrist_images(name: str) -> None:
    case = _recorded("wrist_match_cases.json")["cases"][name]
    T, K = np.linalg.inv(np.array(case["T"])), case["K"]

    def shows(p: np.ndarray) -> bool:
        c = T[:3, :3] @ p + T[:3, 3]
        x, y = (K[0] * c[0] / c[2] + K[2]) * 2, (K[1] * c[1] / c[2] + K[3]) * 2
        return bool(c[2] > 0.05 and 38 <= x < 1242 and 38 <= y < 762)

    def boxed(thing: Thing, shift: np.ndarray) -> bool:
        if case["boxed"] is None:
            return False
        middle, half = np.array(case["boxed"][0]), np.array(case["boxed"][1])
        return bool((np.abs(np.array(thing.top[:2]) - shift - middle) < half).all())

    kept = [Kept(**{**i, "at": np.array(i["at"])}) for i in case["items"]]
    things = [Thing.from_dict(t) for t in case["things"]]
    found = match(
        kept, things, case["want"], prior=np.zeros(3), in_view=shows, ignore=boxed,
        aim_m=sight.AIM_KNOWN_M,
    )  # fmt: skip
    if "wrong pose" in name:
        # The camera's pose is of 5 s later, 30 degrees off: four screws still
        # fit 7 cm away. That is no reason to call the part gone.
        assert not found.sure and "from where this arm aims" in found.why
        return
    assert found.sure and found.thing is not None, found
    # The part nearest the middle of the image, between the fingers.
    assert abs(things[found.thing].pixel[0] - 680) < 60
    assert things[found.thing].length_m > 0.04


def test_a_long_part_that_lies_across_is_another() -> None:
    long = {"width": 0.015, "length": 0.05}
    kept = [Kept("bar", np.zeros(3), across=np.array([1.0, 0, 0]), **long)]

    def bar(x: float, axis: Any) -> Thing:
        return Thing(
            box=[0, 0, 1, 1], pixel=[0, 0], top=[x, 0.0, 0.0], grasp_axis=axis,
            width_m=0.015, length_m=0.05, look=[-0.8, 0, 0, 0.1], score=0.9,
        )  # fmt: skip

    things = [bar(0.005, [0.0, 1.0, 0.0]), bar(-0.02, [-0.99, 0.1, 0.0])]
    found = match(kept, things, "bar")
    assert found.sure and found.thing == 1


# -- between the fingers, on what a robot saw ----------------------------------------------------


class _Outline:
    """The vision model's answer: one outline, for the words given."""

    name = "outline"
    knows_words = True

    def __init__(self, outline: Any, words: str) -> None:
        self.outline, self.words = np.array(outline, np.float64), words
        self.region = (0.0, 0.0, 1.0)

    def everything(self, *_a: Any) -> list[Any]:
        return []

    def concept(self, rgb: Any, words: str, size: Any) -> list[Any]:
        import cv2

        if words != self.words:
            return []
        x, y, scale = self.region
        mask = np.zeros((size[1], size[0]), np.uint8)
        at = np.round((self.outline - [x, y]) * scale).astype(np.int32)
        cv2.fillPoly(mask, [at], 1)
        return [(mask > 0, 0.9)]


@pytest.mark.parametrize("name", ["resistor", "screw"])
def test_a_held_part_has_its_own_size_at_the_fingertips(name: str) -> None:
    part = _recorded("held_parts.json")["parts"][name]
    T, K = np.array(part["T"]), part["K"]
    tips = np.array(part["tips"])
    cam = np.linalg.inv(T)
    at = cam[:3, :3] @ tips + cam[:3, 3]
    # The desk 12 cm further down, and nothing where the gripper is masked.
    v, u = np.mgrid[0:400, 0:640]
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1)
    desk = ((tips[2] - 0.12) - T[2, 3]) / (rays @ T[:3, :3].T)[..., 2]
    desk = np.where((desk > 0.1) & (desk < 1.5), desk, 0.0).astype(np.float32)
    model = _Outline(part["outline"], name)
    outline = np.array(part["outline"])
    masked = desk.copy()
    x1, y1 = (outline.min(0) / 2 - 4).astype(int)
    x2, y2 = (outline.max(0) / 2 + 4).astype(int)
    masked[y1:y2, x1:x2] = 0.0
    side = 0.07 / at[2] * K[0] * 2
    x, y = (K[0] * at[0] / at[2] + K[2]) * 2, (K[1] * at[1] / at[2] + K[3]) * 2
    region = (x - side, y - side, x + side, y + side)
    left, top = max(0.0, np.floor(region[0])), max(0.0, np.floor(region[1]))
    right, low = min(1280.0, np.ceil(region[2])), min(800.0, np.ceil(region[3]))
    model.region = (left, top, 640 / max(right - left, low - top))

    def found(depth: np.ndarray, at_depth: float | None) -> list[Thing]:
        frame = ServoFrame("right_arm", 1, 0.0, np.full((800, 1280, 3), 60, np.uint8),
                           depth, tuple(K), T)  # fmt: skip
        return find_things(model, frame, ThingsRequest(
            sizes=((part["width"], part["length"]),), region=region, words=(name,),
            grid=False, at_depth=at_depth,
        ))  # fmt: skip

    (held,) = found(masked, float(at[2]))
    off = np.array(held.top) - tips
    along = float(off @ np.array(part["fingers"]))
    across = float(np.linalg.norm(off - np.array(part["fingers"]) * along))
    assert abs(along) < sight.HELD_AHEAD_M and across < sight.HELD_ACROSS_M
    assert held.length_m == pytest.approx(part["length"], rel=0.3)
    # The same outline with the desk behind it is something on the desk.
    assert found(desk, float(at[2])) == []


def test_a_held_part_without_depth_is_seen_between_the_fingers(reds: Any) -> None:  # noqa: F811
    _, out = flow.pick_item(reds.tools, reds.space, "near one")
    assert out["ok"] is True, out
    assert out["by_sight"]["seen"] == "yes", out["by_sight"]
    # Dropped on the way: nothing is between them now, and nothing says so.
    reds.desk.blocks["near one"]["where"] = "gone"
    assert not reds.eyes.between_fingers("left", "near one").yes


# -- a pick's servo -----------------------------------------------------------------------------


def _during(tools: RobotTools, act: Any, when: Any) -> None:
    """Run ``act`` once, from the servo's own loop, when ``when(status)``."""
    done: list[int] = []

    def guard(status: Any) -> None:
        if not done and when(status):
            done.append(1)
            act()

    tools.servo_guards.append(guard)


def test_a_part_pushed_while_the_gripper_comes_down_is_followed(reds: Any) -> None:  # noqa: F811
    tools, desk = reds.tools, reds.desk
    top = TABLE_Z + 0.02

    def push() -> None:
        desk.blocks["near one"]["at"] = np.array([0.50, 0.19])

    _during(tools, push, lambda s: s.tip[0][2] < top + 0.08)
    _, out = flow.pick_item(tools, reds.space, "near one")
    assert out["ok"] is True, out
    assert desk.where()["near one"] == "held"
    assert out["centred"]["servo"]["target_moved_cm"] == pytest.approx(2.0, abs=0.3)
    # Down to where the fingers begin to hide it, and no further by the servo.
    assert reds.space.get("near one").torso[1] == pytest.approx(0.19, abs=0.004)


def test_a_part_taken_away_stops_the_gripper_open(reds: Any) -> None:  # noqa: F811
    tools, desk, session = reds.tools, reds.desk, reds.session

    def take() -> None:
        for block in desk.blocks.values():
            block["where"] = "gone"

    _during(tools, take, lambda s: s.tip[0][2] < TABLE_Z + 0.09)
    _, out = flow.pick_item(tools, reds.space, "near one")
    assert out["ok"] is False and out["stage"] == "centre", out
    assert all(opening > 0.05 for _arm, opening in session.grips)
    # It never went on without seeing: at most as far as before it was lost.
    assert min(m[1][2] for m in session.moves) > TABLE_Z + 0.05
    assert any("out of sight" in s for s in out["steps"])


def test_the_gripper_comes_down_only_while_it_is_centred(reds: Any) -> None:  # noqa: F811
    heights: list[tuple[float, float]] = []

    def watch(status: Any) -> None:
        if status.goal is not None:
            off = np.asarray(status.goal[0]) - status.tip[0]
            heights.append((float(np.linalg.norm(off[:2])), float(status.tip[0][2])))

    reds.tools.servo_guards.append(watch)
    _, out = flow.pick_item(reds.tools, reds.space, "near one")
    assert out["ok"] is True, out
    start = heights[0][1]
    assert heights[0][0] > 0.03
    assert all(z > start - 0.001 for off, z in heights if off > servoing.FUNNEL_M)
    assert min(z for _off, z in heights) == pytest.approx(
        TABLE_Z + 0.02 + servoing.HIDES_M + PAST, abs=0.004
    )


# -- one question when it isn't sure -----------------------------------------------------------------


@pytest.fixture
def twins(finder: Any, tmp_path: Path) -> Any:  # noqa: F811
    """One kept red block, and another like it that nobody surveyed, each 3 cm
    from where it was kept."""
    from tests.test_agent_flow import COLOURS

    tools, session, desk = _world(finder)
    desk.__class__ = _Holding
    first = desk.blocks.pop("red")
    desk.blocks.clear()
    desk.blocks["mine"] = {**first, "at": np.array([0.50, 0.17]), "where": "desk"}
    space = ws.Workspace(tmp_path / "workspace.json")
    COLOURS.setdefault("mine", COLOURS["red"])
    COLOURS.setdefault("other", COLOURS["red"])
    things = [{"name": "part", "words": "red block"},
              {"name": "bin", "words": "blue bin", "container": True}]  # fmt: skip
    flow.survey(tools, space, things)
    desk.blocks["mine"]["at"] = np.array([0.50, 0.20])
    desk.blocks["other"] = {**first, "at": np.array([0.50, 0.14]), "where": "desk"}
    return SimpleNamespace(tools=tools, session=session, desk=desk, space=space)


def test_two_alike_are_asked_about_once_and_the_pick_goes_on(twins: Any) -> None:
    tools, session = twins.tools, twins.session
    jpeg, out = flow.pick_and_place(tools, twins.space, "part", "bin")
    assert out["ok"] is False and jpeg[:2] == b"\xff\xd8"
    assert "numbered" in out["next"] and "don't use align" in out["next"]
    rows = out["candidates"]
    assert [r["number"] for r in rows] == [1, 2]
    assert [r["from_its_place_cm"] for r in rows] == pytest.approx([3.0, 3.0], abs=0.4)
    assert session.grips == []
    moves = len(session.moves)
    # The one at y = 0.20 shows higher or lower than the other in the image.
    number = next(
        r["number"] for r in rows
        if sight.of(tools, twins.space)._unsure["left"].things[  # noqa: SLF001
            sight.of(tools, twins.space)._unsure["left"].numbers[r["number"] - 1]  # noqa: SLF001
        ].top[1] > 0.17
    )  # fmt: skip
    _, out = flow.pick_and_place(tools, twins.space, "part", "bin", number=number)
    assert out["ok"] is True, out
    assert twins.desk.where() == {"mine": "bin", "other": "desk"}
    # It went on from where it stood: no second line-up.
    assert out["pick"]["steps"][0] == "went on from where it was lined up"
    assert session.moves[moves][1][2] < TABLE_Z + STANDOFF_M


def test_a_pixel_answers_too_and_an_answer_to_nothing_is_refused(twins: Any) -> None:
    tools, space = twins.tools, twins.space
    with pytest.raises(AgentError, match="no question open"):
        sight.of(tools, space).told("left", space.get("part"), number=1)
    _, out = flow.pick_item(tools, space, "part", number=1)
    assert out["ok"] is False and "no question open" in out["stopped"]
    _, out = flow.pick_item(tools, space, "part")
    x, y = out["candidates"][0]["pixel"]
    _, bad = flow.pick_item(tools, space, "part", number=7)
    assert "no number 7" in bad["stopped"]
    _, out = flow.pick_item(tools, space, "part", pixel=(x, y))
    assert out["ok"] is True, out
    # Told 3 cm from where it was kept: it moved. The arm's aim is as it was.
    aim = sight.of(tools, space).aim("left")
    assert aim is None


# -- align and grasp --------------------------------------------------------------------------------------


def test_align_hands_over_to_the_servo_and_so_does_grasp(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    flow.line_up_item(tools, space, "red block")
    desk.blocks["red"]["at"] = np.array([0.47, 0.15])
    tools.look("left_arm")
    look = tools.last_look("left_arm")
    ends = [tools.project(look, np.array([x, 0.15, TABLE_Z + 0.02])) for x in (0.46, 0.48)]  # fmt: skip
    _, out = tools.align("left", *ends[0], *ends[1])
    assert out["servo"]["result"] == "done" and len(session.moves) == 1, out
    assert session.tip["position"][:2] == pytest.approx([0.47, 0.15], abs=0.004)
    assert session.tip["position"][2] == pytest.approx(
        TABLE_Z + 0.02 + STANDOFF_M, abs=0.006
    )
    # It moves again before the grasp: the wrist camera takes the gripper there.
    _during(
        tools,
        lambda: desk.blocks["red"].update(at=np.array([0.47, 0.165])),
        lambda s: s.tip[0][2] < TABLE_Z + 0.10,
    )
    out = tools.grasp("left")
    assert out["holding"] == "yes", out
    assert any("left_arm camera" in s for s in out["steps"])


# -- servo_to ---------------------------------------------------------------------------------------------------


def _pixel(tools: RobotTools, at: Any) -> tuple[float, float]:
    tools.look("overhead")
    x, y = tools.project(tools.last_look("overhead"), np.array([*at, TABLE_Z + 0.02]))
    return x, y


def test_servo_to_plans_the_way_from_rest_and_ends_by_the_wrist_camera(
    finder: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools, session, desk = _world(finder)
    planned: list[dict[str, Any]] = []
    move = tools.move_to

    def move_to(arm: str, position: Any, quaternion: Any, **kw: Any) -> Any:
        planned.append({"to": np.asarray(position), **kw})
        return move(arm, position, quaternion, **kw)

    monkeypatch.setattr(tools, "move_to", move_to)
    # The overhead camera is 2 cm off. The wrist camera puts it right.
    desk.overhead_off = np.array([0.02, 0.0])
    x, y = _pixel(tools, (0.48, 0.14))
    out = tools.servo_to("overhead", x=x, y=y, standoff_cm=5)
    assert out["ok"] and out["result"] == "done", out
    assert out["camera"] == "left_arm" and "planned path" in out["steps"][0]
    # One planned move, to 10 cm above it whatever the standoff, then the servo.
    (far,) = planned
    assert far["to"][2] == pytest.approx(TABLE_Z + 0.02 + STANDOFF_M + PAST, abs=0.004)
    assert not far.get("touch")
    assert session.tip["position"] == pytest.approx(
        [0.46, 0.14, TABLE_Z + 0.02 + 0.05 + PAST], abs=0.005
    )
    # It may be picked up from there.
    assert "grasp" in out["next"]
    assert tools.grasp("left")["holding"] == "yes"


def test_servo_to_from_above_the_desk_needs_no_planned_move(finder: Any) -> None:  # noqa: F811
    tools, session, desk = _world(finder)
    session.tip["position"] = [0.47, 0.16, TABLE_Z + 0.02 + STANDOFF_M]
    x, y = _pixel(tools, (0.46, 0.14))
    _during(
        tools,
        lambda: desk.blocks["red"].update(at=np.array([0.46, 0.11])),
        lambda s: s.error_m is not None and s.error_m < 0.006,
    )
    out = tools.servo_to("overhead", x=x, y=y, arm="left")
    assert out["ok"], out
    assert session.moves == []
    assert session.tip["position"][1] == pytest.approx(0.11, abs=0.006)


def test_servo_to_says_when_the_part_is_lost_or_not_there(finder: Any) -> None:  # noqa: F811
    tools, session, desk = _world(finder)
    desk.overhead_off = np.array([0.03, 0.0])
    x, y = _pixel(tools, (0.49, 0.14))
    _during(
        tools,
        lambda: desk.blocks["red"].update(where="gone"),
        lambda s: s.error_m is not None,
    )
    out = tools.servo_to("overhead", x=x, y=y)
    assert out["ok"] is False and out["result"] == "lost", out
    was = list(session.tip["position"])
    session.moves.clear()
    with pytest.raises(AgentError, match="Nothing moved"):
        tools.servo_to("overhead", x=x, y=y)
    assert session.moves == [] and session.tip["position"] == was


def test_servo_to_keeps_the_overhead_camera_when_two_look_alike(
    finder: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_agent_flow import COLOURS

    tools, _session, desk = _world(finder)
    monkeypatch.setitem(COLOURS, "twin", COLOURS["red"])
    desk.blocks["twin"] = {**desk.blocks["red"], "at": np.array([0.50, 0.14])}
    # Halfway between the two, as the arm finds things.
    monkeypatch.setattr(tools, "learned_offset", lambda arm: np.array([0.02, 0, 0]))
    x, y = _pixel(tools, (0.46, 0.14))
    out = tools.servo_to("overhead", x=x, y=y)
    assert out["camera"] == "overhead"
    assert "more than one" in out["steps"][-1]


def test_a_wrist_camera_is_trusted_on_a_robot_only_when_calibrated(
    finder: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from almond_axol.kinematics import calibrated

    tools, _session, _desk = _world(finder)
    assert servoing.calibrated(tools, "left")
    monkeypatch.setattr(tools, "_on_hardware", lambda: True)
    model = SimpleNamespace(applied=("head_camera", "left_wrist_camera"))
    monkeypatch.setattr(calibrated, "session", lambda: model)
    assert servoing.calibrated(tools, "left") and not servoing.calibrated(
        tools, "right"
    )
    monkeypatch.setattr(calibrated, "session", lambda: None)
    assert not servoing.calibrated(tools, "left")
    with pytest.raises(AgentError, match="isn't calibrated"):
        tools.servo_to("left_arm", x=100, y=100)


# -- on the simulated robot, with friction ----------------------------------------------------------------------------


class _Friction:
    """The simulated robot over the desk world. Each joint reads friction
    that turns round with it, noise, and what the table (and ``wall``, a
    height the fingertips can't pass) pushes back with."""

    STIFF = 2500.0

    def __init__(self) -> None:
        from tests.test_agent import _SimRobot

        self.robot = _SimRobot()
        self.desk = _SimDesk(self.robot, (-0.08, 0.0, 0.2))
        self.servo = ServoRunner(
            self.desk, factory=ColourSegmenter, mode="inline", config=PATIENT
        )
        self.tools = RobotTools(
            lambda: self.robot.session, self.desk, grip_s=0.05, servo=self.servo
        )
        self.wall = -1.0
        self.over = False
        self.pushed = 0.0
        self.seen: list[float] = []
        self._rng = np.random.default_rng(2)
        self._last = np.zeros(14)
        self._way = np.zeros(14)
        self.robot.backend.contact_torques = self.torques

    def torques(self) -> Any:
        q = np.asarray(self.robot.session.current_q(), np.float64)
        step, self._last = q - self._last, q
        self._way = np.where(np.abs(step) > 1e-6, np.sign(step), self._way)
        frames = self.robot.planner.kinematics.frames(q[:7], "left")
        at = self.desk.tip_scene()
        low = float(at[2]) - PAST
        if np.linalg.norm(at[:2] - self.desk.at[:2]) > 0.2:
            self.over = False
        elif low > self.desk.table_z + 0.05:
            self.over = True
        if not self.over:
            low = np.inf  # still on its way up from under the table's edge
        push = self.STIFF * max(0.0, max(self.desk.table_z, self.wall) - low)
        self.pushed = max(self.pushed, push)
        out = self._way[:7] * _Bench.FRICTION + self._rng.normal(0, 0.15, 7)
        self.seen.append(float(np.abs(out).max()))
        return out - frames.jacobian(frames.tip[0])[2] * push, None

    def pixel(self, colour: str) -> tuple[float, float]:
        self.tools.look("overhead")
        block = self.desk.blocks[colour]
        T = self.desk.torso_from_scene()
        top = ws.to_torso(T, [*block["at"], self.desk.table_z + block["h"]])
        x, y = self.tools.project(self.tools.last_look("overhead"), top)
        return x, y

    def close(self) -> None:
        self.servo.close()
        self.robot.close()


def test_servo_to_from_rest_on_the_robot_is_not_stopped_by_its_own_friction() -> None:
    """Run 4, done right: from rest, over the desk, then down until it
    touches, on an arm whose joints each turn their friction round."""
    bench = _Friction()
    try:
        tools = bench.tools
        x, y = bench.pixel("red")
        far = tools.servo_to("overhead", x=x, y=y, arm="left", standoff_cm=8)
        assert far["ok"], far
        assert far["camera"] == "left_arm" and "planned" in far["steps"][0]
        # The torques did what used to stop it.
        assert max(bench.seen) - min(bench.seen) > 0.3
        tip = bench.desk.tip_scene()
        red = bench.desk.blocks["red"]
        assert np.linalg.norm(tip[:2] - red["at"]) < 0.008
        near = tools.servo_to(
            "overhead", x=x, y=y, arm="left", standoff_cm=8, until="contact"
        )
        assert near["result"] == "contact", near
        assert "planned" not in near["steps"][0]
        # Lightly: under what the old touch limit alone stood for (12 to 15 N).
        assert 2.0 < bench.pushed < 10.0
        assert bench.desk.tip_scene()[2] - PAST > bench.desk.table_z - 0.004
    finally:
        bench.close()


def test_a_push_in_free_travel_stops_the_servo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Something holds the fingertips up while the servo comes down to them,
    well above the part."""
    bench = _Friction()
    try:
        tools = bench.tools
        x, y = bench.pixel("red")
        assert tools.servo_to("overhead", x=x, y=y, arm="left", standoff_cm=20)["ok"]
        bench.wall = float(bench.desk.tip_scene()[2]) - PAST - 0.03
        bench.pushed = 0.0
        # All the way by the servo, with no planned move.
        monkeypatch.setattr(servoing, "SERVO_ACROSS_M", 0.2)
        out = tools.servo_to("overhead", x=x, y=y, arm="left", standoff_cm=10)
        stopped = bench.desk.tip_scene()[2] - PAST
        if out["ok"]:
            pytest.fail(f"it went through what was in the way: {out}")
        assert out["result"] == "guard" and "pushed against something" in out["message"]
        assert stopped > bench.desk.table_z + 0.02 + NEAR_M
        time.sleep(0.3)
        assert bench.desk.tip_scene()[2] - PAST == pytest.approx(stopped, abs=0.003)
    finally:
        bench.close()


def test_the_scene_in_the_way_stops_the_servo(monkeypatch: pytest.MonkeyPatch) -> None:
    from almond_axol.kinematics.arm_ik import Obstacles
    from tests.test_agent import _cube

    bench = _Friction()
    try:
        tools, desk = bench.tools, bench.desk
        x, y = bench.pixel("red")
        assert tools.servo_to("overhead", x=x, y=y, arm="left", standoff_cm=30)["ok"]
        # Someone's hand comes in from the side, where the fingers go next.
        # Further from the arm than what the guard takes for its own trace.
        hand = bench.robot.tip() - [0.0, 0.0, 0.11]
        monkeypatch.setattr(
            desk, "obstacles", lambda **_k: Obstacles(_cube(hand, 0.02), radius=0.005)
        )
        monkeypatch.setattr(servoing, "SERVO_ACROSS_M", 0.3)
        before = float(desk.tip_scene()[2])
        out = tools.servo_to("overhead", x=x, y=y, arm="left", standoff_cm=8)
        assert out["ok"] is False and out["result"] == "guard", out
        assert "3D scene" in out["message"]
        # Well before it: not once it is inside what the guard leaves out.
        assert before - desk.tip_scene()[2] < 0.05
    finally:
        bench.close()


# -- statuses ------------------------------------------------------------------------------------------------------------


def test_a_part_let_go_over_a_box_the_survey_outlined_half_is_in_it(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Run 4: released with set_gripper over a box whose kept outline was its
    far half, the part was "on desk"."""
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    box = space.get("bin")
    # Over the near half; the kept opening is the far one, 5.5 cm on.
    session.tip["position"] = [0.56, 0.32, TABLE_Z + 0.16]
    space.update(
        "bin", scene=[0.61, 0.32, box.scene[2]],
        axes=[[0.025, 0.0, 0.0], [0.0, 0.04, 0.0]],
    )  # fmt: skip
    seen: list[str] = []
    eyes = sight.of(tools, space)
    inside = eyes.inside

    def look(container: str, name: str, *, arm: Any = None) -> Any:
        seen.append(name)
        space.update("bin", scene=box.scene, axes=box.axes)
        return inside(container, name, arm=arm)

    eyes.inside = look  # type: ignore[method-assign]
    tools.grip("left", 0.45)
    said = flow.note_grip(tools, space, "left", closed=False)
    assert seen == ["red block"]
    assert said == "red block: placed in bin"
    assert space.get("red block").status == ws.placed_in("bin")


def test_a_part_that_fell_beside_the_box_is_on_the_desk(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    space.update("red block", status=ws.placed_in("bin"))
    desk.blocks["red"]["at"] = np.array([0.50, 0.33])
    session.tip["position"] = [0.55, 0.32, TABLE_Z + 0.2]
    check = sight.of(tools, space).inside("bin", "red block", arm="left")
    assert check.no and "beside it" in check.why
    # Kept where it lies now, for the next pick.
    assert space.get("red block").torso[:2] == pytest.approx([0.50, 0.33], abs=0.01)


def test_what_the_model_misses_in_plain_view_is_not_gone(
    reds: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eyes, desk = reds.eyes, reds.desk
    reds.session.tip = {"position": [0.0, 0.2, 0.45], "quaternion": [0, 0, 0, 1.0]}
    see = eyes._see  # noqa: SLF001

    def blind(*args: Any) -> Any:
        found = see(*args)
        return [t for t in found or [] if abs(t.top[0] - 0.58) > 0.02]

    monkeypatch.setattr(eyes, "_see", blind)
    changes = eyes.changes()
    assert "far one" in changes.hidden and changes.gone == []
    desk.blocks["far one"]["where"] = "gone"
    assert eyes.changes().gone == ["far one"]
    assert RED_AT and isinstance(desk, _Desk) and threading


def test_a_container_a_wrist_camera_measured_is_where_that_arm_finds_it(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, _session, _desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    eyes = sight.of(tools, space)
    aim = np.array([0.03, -0.01, 0.0])
    eyes._measured("left", aim)  # noqa: SLF001
    box = space.get("bin")
    # Kept by the survey: what the arm sees is 3 cm further on.
    assert eyes._to_box(box, "left_arm", aim) == pytest.approx(-aim)  # noqa: SLF001
    assert eyes._to_box(box, "overhead", np.zeros(2)) == pytest.approx(0.0)  # noqa: SLF001
    # Measured by that arm's camera: the same place, and the head camera's is off.
    space.update("bin", refined=True, camera="left_arm")
    box = space.get("bin")
    assert eyes._to_box(box, "left_arm", aim) == pytest.approx(0.0)  # noqa: SLF001
    assert eyes._to_box(box, "overhead", np.zeros(2)) == pytest.approx(aim)  # noqa: SLF001


@pytest.mark.parametrize("speed", [0.04, 0.0005])
def test_the_guard_looks_as_far_ahead_at_any_speed(speed: float) -> None:
    """A starved computer moves the arm a fraction of a millimetre at a time.
    What is in the way has to be seen from as far off as at full speed: nearer,
    the guard takes it for the arm's own trace."""
    from almond_axol.agent.guard import LOOKAHEAD_S, _poses_ahead
    from almond_axol.agent.servo_watch import AHEAD_M, ServoWatch

    clock = [0.0]
    q = np.zeros(14)
    # A slide: the first joint is the gripper's height, down from 0.5 m.
    controller = SimpleNamespace(
        rate=120.0, current_q=lambda: q.copy(), two_moves=False, planner=None
    )
    session = SimpleNamespace(controller=controller)
    watch = ServoWatch(session, None, "left", UP, clock=lambda: clock[0])
    goal = (np.array([0.5, 0.2, 0.2]), np.eye(3))
    ahead: list[float] = []
    for _ in range(20):
        clock[0] += 0.02
        q[0] += speed * 0.02
        tip = (np.array([0.5, 0.2, 0.5 - q[0]]), np.eye(3))
        watch._aim(SimpleNamespace(tip=tip, goal=goal, estimate=None))  # noqa: SLF001
        _id, _arm, path, _sent = watch._running()  # noqa: SLF001
        poses = _poses_ahead(path, 0, round(LOOKAHEAD_S * controller.rate))
        if poses:
            ahead.append(float(poses[-1][0] - q[0]))
    assert ahead[-1] == pytest.approx(AHEAD_M, rel=0.02)


def test_a_servo_that_stops_high_above_the_object_feels_for_no_push() -> None:
    """A pick's wrist servo ends where the fingertips begin to hide the
    object, about 4 cm above it. On the robot the push the arm felt as it
    steered there reached 4.7 N and stopped two picks of screws as touches.
    Only a servo that takes the fingertips near the object feels for one."""
    from almond_axol.agent.servo_watch import NEAR_M, REACH_M, ServoWatch

    controller = SimpleNamespace(
        rate=120.0, current_q=lambda: np.zeros(14), two_moves=False, planner=None
    )
    watch = ServoWatch(
        SimpleNamespace(controller=controller), None, "right", UP,
        top=np.array([0.4, -0.1, 0.3]), clock=lambda: 0.0,
    )  # fmt: skip
    tip = (np.array([0.4, -0.1, 0.3 + NEAR_M - 0.01]), np.eye(3))
    high = (np.array([0.4, -0.1, 0.34]), np.eye(3))
    watch._aim(SimpleNamespace(tip=tip, goal=high, estimate=None))  # noqa: SLF001
    assert not watch.near and not watch.watch.touch
    low = (np.array([0.4, -0.1, 0.3 + REACH_M - 0.005]), np.eye(3))
    watch._aim(SimpleNamespace(tip=tip, goal=low, estimate=None))  # noqa: SLF001
    assert watch.near and watch.watch.touch
