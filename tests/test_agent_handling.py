"""The edge tools (agent/handling.py), each on its own, on the real controller
and planner with made-up joints (tests/station_sim.py). Nothing is really
there to hook or hold, so the jaws are told they hold what they close on; the
simulator's scenes (``shelf_box``, ``tray``, tests/simlab_physics.py) do it
with real objects."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from almond_axol.agent import chat, handling, repeat
from almond_axol.agent.handling import Thing
from almond_axol.agent.robot import AgentError
from almond_axol.kinematics.arm_ik import Obstacles
from tests.station_sim import FrictionArm, Hub, tools_for

# An object where the arms take things easily (m, torso frame): its front,
# middle across, top; 20 cm across, 17 deep, 6 tall; the edge it stands on.
THING = Thing(0.42, -0.01, 0.55, 0.20, 0.17, 0.06)
EDGE = 0.44


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


def _ready(planner: Any) -> tuple[FrictionArm, Any]:
    arm = FrictionArm(planner, seed=3, friction=0.0)
    tools = tools_for(arm)
    grip = tools.grip
    closed: dict[str, bool] = {}

    def close(side: str, opening: float, **kw: Any) -> dict[str, Any]:
        out = grip(side, opening, **kw)
        closed[side] = opening <= 0.0
        if closed[side]:
            out["holding"] = "yes"
        return out

    tools.grip = close  # type: ignore[method-assign]
    tools.holds = lambda side: ("yes" if closed.get(side) else "no", None)  # type: ignore[method-assign]
    return arm, tools


def _tip(arm: FrictionArm, side: str) -> np.ndarray:
    q = np.asarray(arm.current_q(), np.float64)
    return repeat.tip_of(arm, side, q[repeat.span(side)])[:3, 3]


class _Scene(Hub):
    """A shelf board under the object, one over it at ``above`` and boxes
    beside it, as points."""

    def __init__(self, thing: Thing, above: float, beside: float) -> None:
        g = np.mgrid[-0.3:0.3:0.01, -0.4:0.4:0.01]
        board = np.c_[g[0].ravel() + EDGE + 0.3, g[1].ravel(),
                      np.full(g[0].size, thing.bottom - 0.005)]  # fmt: skip
        over = board.copy()
        over[:, 2] = thing.top + above
        sides = []
        for sign in (1.0, -1.0):
            y = thing.y + sign * (thing.across / 2 + beside)
            for z in np.arange(thing.bottom, thing.top + 0.03, 0.01):
                for x in np.arange(thing.front, thing.front + 0.15, 0.01):
                    sides.append((x, y, z))
        self.points = np.vstack([board, over, np.asarray(sides)])

    def obstacles(self, **_kw: Any) -> Obstacles:
        return Obstacles(self.points)


def test_clearance_measures_the_room_round_it(planner: Any) -> None:
    arm = FrictionArm(planner, seed=3, friction=0.0)
    tools = tools_for(arm, _Scene(THING, above=0.09, beside=0.025))
    out = handling.clearance(tools, THING)
    assert out["above_cm"] == pytest.approx(9.0, abs=1.0)
    assert out["left_cm"] == pytest.approx(2.5, abs=1.0)
    assert out["right_cm"] == pytest.approx(2.5, abs=1.0)
    assert out["edge_x_cm"] == pytest.approx(EDGE * 100.0, abs=1.0)
    assert out["overhang_cm"] == pytest.approx((EDGE - THING.front) * 100.0, abs=1.0)
    # The jaws' and the fingers' sizes, from the gripper's model.
    assert out["jaws_open_cm"] == pytest.approx(9.5)
    assert out["fingers_reach_cm"] == pytest.approx(15.0)


def test_the_way_in_follows_the_room_over_it(planner: Any, monkeypatch) -> None:
    # Level first, tilted as far as the room over it lets; from above when
    # asked (or when the tilt doesn't fit).
    for above, force, entry in ((0.09, None, "level"), (None, None, "level"),
                                (None, "above", "above")):  # fmt: skip
        arm, tools = _ready(planner)
        monkeypatch.setattr(
            handling, "measure_room",
            lambda _t, _x, above=above: {"above": above, "left": None,
                                          "right": None, "edge": EDGE},
        )  # fmt: skip
        out = handling.hook_edge(tools, "right", THING, entry=force)
        assert out["entry"] == entry
        tip = _tip(arm, "right")
        # Behind its front, under its top: nothing is there, so it went all the
        # way and says it touched nothing.
        assert THING.front < tip[0] < THING.front + 0.08
        assert tip[2] < THING.top
        assert not out["touched"] and "note" in out
        if entry == "level" and above is not None:
            # Tilted only as far as keeps the wrist under the board over it.
            reach = handling.PARALLEL.reach_m
            wrist = tip[2] + reach * np.sin(np.radians(out["tilted_deg"]))
            assert wrist <= THING.top + above - handling.WRIST_ROOM_M + 0.01
        handling.unhook(tools, "right")
        # Out the way it went in: in front of its front and over its top again.
        out_tip = _tip(arm, "right")
        assert out_tip[0] < THING.front and out_tip[2] > THING.top


def test_with_no_room_for_either_way_in_it_says_so(planner: Any, monkeypatch) -> None:
    _arm, tools = _ready(planner)
    monkeypatch.setattr(
        handling,
        "measure_room",
        lambda *_: {"above": 0.01, "left": None, "right": None, "edge": EDGE},
    )
    with pytest.raises(AgentError, match="No way in fits.*level: only"):
        handling.hook_edge(tools, "right", THING, entry="level")


def test_drag_moves_the_gripper_that_way_and_says_how_hard(planner: Any) -> None:
    arm, tools = _ready(planner)
    handling.hook_edge(tools, "right", THING, entry="above")
    before = _tip(arm, "right")
    out = handling.drag(tools, "right", np.array([-1.0, 0.0, 0.0]), 0.05, THING)
    after = _tip(arm, "right")
    assert after[0] == pytest.approx(before[0] - 0.05, abs=0.006)
    assert out["dragged_cm"] == pytest.approx(5.0, abs=0.6)
    assert "lag_mm" in out
    with pytest.raises(AgentError, match="40 cm"):
        handling.drag(tools, "right", np.array([-1.0, 0.0, 0.0]), 0.5)


def test_pinch_edge_opens_as_the_gripper_does(planner: Any) -> None:
    arm, tools = _ready(planner)
    tall = handling.PARALLEL.gap_m - 0.005
    with pytest.raises(AgentError, match="too little round it"):
        handling.pinch_edge(tools, "right", Thing(0.36, -0.04, 0.55, 0.2, 0.17, tall))
    # Taller than the old fixed limit (6.5 cm) but within the stroke.
    stands_out = Thing(0.36, -0.04, 0.55, 0.20, 0.17, 0.072)
    out = handling.pinch_edge(tools, "right", stands_out, depth=0.04)
    assert out["holding"] == "yes"
    tip = _tip(arm, "right")
    assert tip[0] == pytest.approx(stands_out.front + 0.04, abs=0.006)
    assert tip[2] == pytest.approx(stands_out.top - 0.036, abs=0.006)


def test_support_under_goes_under_from_its_side_and_holds_it_as_one(
    planner: Any,
) -> None:
    arm, tools = _ready(planner)
    thing = Thing(0.36, -0.01, 0.55, 0.20, 0.17, 0.06)
    out = handling.support_under(tools, "left", thing, at_x=0.40)
    assert out["under_cm"] >= 2.0
    tip = _tip(arm, "left")
    assert thing.y < tip[1] < thing.y + thing.across / 2
    # It rose past the floor by its press (nothing is really there).
    assert tip[2] == pytest.approx(thing.bottom + handling.PRESS_M, abs=0.006)
    assert handling.bh.held(tools) is not None
    handling.bh._out_of_contact(tools)  # noqa: SLF001
    del handling.bh._HELD[tools]  # noqa: SLF001


def test_carry_out_backs_the_base_away_by_what_clears_it(planner: Any) -> None:
    _arm, tools = _ready(planner)
    drives: list[tuple[float, float, float]] = []

    def base(forward: float, left: float, turn: float) -> tuple[None, dict]:
        drives.append((forward, left, turn))
        return None, {"moved_forward_cm": forward * 100.0}

    out = handling.carry_out(tools, thing=THING, edge=EDGE, base=base)
    want = THING.back - EDGE + handling.OUT_CLEAR_M
    assert drives == [(pytest.approx(-want), 0.0, 0.0)]
    assert out["base_backed_cm"] == pytest.approx(want * 100.0)


def test_without_a_base_both_arms_draw_back(planner: Any) -> None:
    arm, tools = _ready(planner)
    # Reached out, as after taking something.
    handling.bh.move_both(tools, (0.20, 0.0, 0.30))
    before = {s: _tip(arm, s) for s in ("left", "right")}
    out = handling.carry_out(tools, 0.10)
    for s in ("left", "right"):
        assert _tip(arm, s)[0] == pytest.approx(before[s][0] - 0.10, abs=0.01)
    assert out["arms_drew_back_cm"] == pytest.approx(10.0, abs=1.0)


def test_take_from_shelf_chains_them(planner: Any) -> None:
    arm, tools = _ready(planner)
    drives: list[tuple[float, float, float]] = []

    def base(forward: float, left: float, turn: float) -> tuple[None, dict]:
        drives.append((forward, left, turn))
        return None, {"moved_forward_cm": forward * 100.0}

    thing = Thing(0.42, -0.01, 0.55, 0.20, 0.17, 0.06)
    out = handling.take_from_shelf(tools, thing, edge=EDGE, base=base)
    steps = " | ".join(out["steps"])
    for word in ("hooked its front wall", "slid it out", "jaws took its front",
                 "under it", "lifted it", "base backed away"):  # fmt: skip
        assert word in steps
    assert len(drives) == 1 and drives[0][0] < 0.0
    assert _tip(arm, "left")[1] > thing.y
    assert _tip(arm, "right")[1] < thing.y
    handling.bh._out_of_contact(tools)  # noqa: SLF001
    handling.bh._HELD.pop(tools, None)  # noqa: SLF001


# -- going under a box that stands among others ---------------------------------------

# A box on a shelf with boxes beside it, as on a robot: 18 cm across, 15 deep,
# 5.3 tall, its top at 55.5 cm; the shelf's front edge at 34.6 cm from the
# torso when it stood in place.
SHELF_EDGE = 0.346
BOX = Thing(0.343, -0.084, 0.555, 0.18, 0.15, 0.053)


def _grid(lo: Any, hi: Any) -> np.ndarray:
    axes = [np.arange(a, b + 1e-9, 0.01) if b > a else np.array([a])
            for a, b in zip(lo, hi)]  # fmt: skip
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _box_points(
    front: float, y: float, top: float, across: float, tall: float
) -> np.ndarray:
    lo = (front, y - across / 2, top - tall)
    hi = (front + 0.15, y + across / 2, top)
    return np.vstack([
        _grid((lo[0], lo[1], hi[2]), hi),  # its top
        _grid(lo, (lo[0], hi[1], hi[2])),  # its front
        _grid(lo, (hi[0], lo[1], hi[2])),  # its sides
        _grid((lo[0], hi[1], lo[2]), hi),
    ])  # fmt: skip


class _Shelf(Hub):
    """The shelf's top and front, boxes beside it standing at the edge, and
    the box ``out`` m out past where it stood, the robot ``back`` m further
    away than when it stood there (the box held still as the base backed)."""

    def __init__(self, out: float, back: float = 0.0) -> None:
        edge = SHELF_EDGE + back
        box = BOX.moved(np.array([back - out, 0.0, 0.0]))
        floor = BOX.bottom - 0.002
        shelf = _grid((edge, -0.55, floor), (edge + 0.35, 0.3, floor))
        under_box = (
            (shelf[:, 0] <= box.back) & (np.abs(shelf[:, 1] - box.y) <= box.across / 2)
        )  # fmt: skip
        left = BOX.y + BOX.across / 2 + 0.043 + 0.09
        right = BOX.y - BOX.across / 2 - 0.021 - 0.09
        self.points = np.vstack([
            shelf[~under_box],
            _grid((edge, -0.55, floor - 0.02), (edge, 0.3, floor)),
            _box_points(edge - 0.003, left, BOX.top + 0.005, 0.18, BOX.tall + 0.005),
            _box_points(edge - 0.003, right, BOX.top, 0.18, BOX.tall),
            _box_points(box.front, box.y, box.top, box.across, box.tall),
        ])  # fmt: skip
        self.box = box

    def obstacles(self, **_kw: Any) -> Obstacles:
        return Obstacles(self.points)


def _hooked(planner: Any, out: float, back: float = 0.0) -> tuple[Any, Any, _Shelf]:
    """The right gripper behind the box's front wall, the box slid ``out``
    (the base backed ``back`` of that)."""
    arm, tools = _ready(planner)
    tools._scene = _Shelf(0.0)  # noqa: SLF001
    handling.hook_edge(tools, "right", BOX, y=-0.05, down=0.018, behind=0.044)
    scene = _Shelf(out, back)
    tools._scene = scene  # noqa: SLF001
    # What the base didn't slide out, the arm pulled toward the robot.
    if out - back > 0.0:
        handling.drag(tools, "right", np.array([-1.0, 0.0, 0.0]), out - back, BOX)
    return arm, tools, scene


def test_a_support_finds_a_way_in_clear_of_the_boxes_beside_it(planner: Any) -> None:
    arm, tools, scene = _hooked(planner, out=0.20, back=0.20)
    box = scene.box
    # It goes in under the box's middle (in front of the edge here), from its
    # side, with no way in that meets the boxes beside it.
    out = handling.support_under(tools, "left", box)
    assert out["from"] == "side" and out["under_cm"] >= 2.0
    middle = box.front + box.deep / 2.0
    assert out["at_x_cm"] == pytest.approx(middle * 100.0, abs=3.0)
    tip = _tip(arm, "left")
    assert tip[0] < SHELF_EDGE + 0.20 - 0.05
    assert box.y < tip[1] < box.y + box.across / 2
    # Its wrist camera is to the side, never on top under the box's floor.
    q = np.asarray(arm.current_q(), np.float64)
    turn = repeat.tip_of(arm, "left", q[repeat.span("left")])[:3, :3]
    camera = turn @ handling.CAMERA_SIDE
    assert camera[2] < 0.3
    handling.bh._out_of_contact(tools)  # noqa: SLF001
    handling.bh._HELD.pop(tools, None)  # noqa: SLF001


def test_with_no_clear_way_under_it_it_says_to_back_the_base(planner: Any) -> None:
    # Pulled toward the robot by the arm: the flat gripper meets the shelf's
    # front wherever the left arm reaches under it.
    arm, tools, scene = _hooked(planner, out=0.137)
    before = np.asarray(arm.current_q(), np.float64).copy()
    with pytest.raises(AgentError, match="(?i)back the base with carry_out"):
        handling.support_under(tools, "left", scene.box, at_x=0.291, under=0.08)
    # Refused before anything moved.
    assert np.allclose(np.asarray(arm.current_q(), np.float64), before, atol=1e-6)


def test_a_support_takes_the_size_the_scene_shows(planner: Any) -> None:
    _arm, tools, scene = _hooked(planner, out=0.20, back=0.20)
    box = scene.box
    # Given 2.5 cm low and 2 cm narrow, as an agent guessed them on a robot.
    told = Thing(
        box.front, box.y, box.top - 0.025, box.across - 0.02, box.deep, box.tall
    )
    seen, changed = handling._seen(tools, told, SHELF_EDGE + 0.20)  # noqa: SLF001
    assert seen.top == pytest.approx(box.top, abs=0.006)
    assert seen.across == pytest.approx(box.across, abs=0.015)
    assert "top_cm" in changed and "width_cm" in changed
    # What it was given right is left alone.
    same, none = handling._seen(tools, box, SHELF_EDGE + 0.20)  # noqa: SLF001
    assert none == {} and same == box


def test_a_support_never_turns_the_camera_up() -> None:
    for ahead in (
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.57, -0.82, 0.0],
    ):
        ahead = np.asarray(ahead) / np.linalg.norm(ahead)
        turns = handling._support_turns(ahead)  # noqa: SLF001
        assert len(turns) == 2
        for q in turns:
            axes = np.column_stack(handling.quat_axes(q))
            camera = axes @ handling.CAMERA_SIDE
            assert camera[2] < 0.5
            # Fingers point the way in.
            assert -axes[:, 2] @ ahead == pytest.approx(1.0, abs=1e-6)
        # First: the jaws close up and down, the camera away from the shelf.
        first = np.column_stack(handling.quat_axes(turns[0]))
        assert abs(first[:, 0] @ [0.0, 0.0, 1.0]) == pytest.approx(1.0, abs=1e-6)
        assert (first @ handling.CAMERA_SIDE)[0] < 0.0 or abs(ahead[1]) < 1e-9


def test_a_posture_the_scene_cuts_short_is_refused(planner: Any, monkeypatch) -> None:
    arm, tools = _ready(planner)
    session = tools._session()  # noqa: SLF001
    monkeypatch.setattr(
        session, "go_to_joints",
        lambda q, **kw: {"id": 7, "reached": False,
                         "problem": "The left arm found no clear way there."},
    )  # fmt: skip
    monkeypatch.setattr(tools, "_wait", lambda *a, **kw: {})
    q = np.asarray(arm.current_q(), np.float64)
    with pytest.raises(AgentError, match="found no clear way there"):
        handling._posture(tools, q, THING.region())  # noqa: SLF001


def test_the_object_is_read_as_its_own_size() -> None:
    base = {"y_cm": 0, "top_cm": 55, "width_cm": 15, "height_cm": 6}
    with pytest.raises(AgentError, match="not how far to pull"):
        handling.thing_of({**base, "x_cm": 60, "depth_cm": 70})
    with pytest.raises(AgentError, match="front_x_cm"):
        handling.thing_of({**base, "x_cm": 60})
    hidden = handling.thing_of({**base, "front_x_cm": 41})
    assert hidden.guessed_depth and hidden.front == pytest.approx(0.41)
    middle = handling.thing_of({**base, "x_cm": 50, "depth_cm": 16})
    assert middle.front == pytest.approx(0.42) and not middle.guessed_depth


def test_the_agent_has_them() -> None:
    for name in handling.TOOL_NAMES:
        assert (name in chat.MOVE_TOOLS) == (name in handling.MOVE_NAMES)
        assert handling.label(name, {})
    assert "clearance" not in chat.MOVE_TOOLS
    assert "hook_edge" in chat.SYSTEM_PROMPT
