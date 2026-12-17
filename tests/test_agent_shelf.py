"""Taking a box out of a shelf (agent/shelf.py), on the real controller and
planner with made-up joints (tests/station_sim.py). Nothing is really held
here, so the jaws are told they hold it; the simulator's scene
(``shelf_box``, tests/simlab_physics.py) takes a real box out."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from almond_axol.agent import chat, repeat, shelf
from almond_axol.agent.robot import AgentError
from tests.station_sim import FrictionArm, tools_for

# A box where the simulator's scene has one (m, torso frame): the middle of its
# top, its size across, front to back and up; the board's edge. 20 cm across:
# narrower, the arm model here (the lift fully up) leaves too little room for
# both grippers at its front.
BOX = ((0.53, -0.01, 0.55), 0.20, 0.17, 0.06)
EDGE = 0.438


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


def _tips(arm: FrictionArm) -> dict[str, np.ndarray]:
    q = np.asarray(arm.current_q(), np.float64)
    return {
        s: repeat.tip_of(arm, s, q[repeat.span(s)])[:3, 3] for s in ("left", "right")
    }


def test_it_comes_out_by_its_front_and_the_base_backs_away(planner: Any) -> None:
    arm, tools = _ready(planner)
    drives: list[tuple[float, float, float]] = []

    def base(forward: float, left: float, turn: float) -> tuple[None, dict]:
        drives.append((forward, left, turn))
        return None, {
            "moved_forward_cm": forward * 100.0,
            "moved_left_cm": left * 100.0,
        }

    top, across, deep, tall = BOX
    out = shelf.take_from_shelf(tools, top, across, deep, tall, edge=EDGE, base=base)
    assert out["done"]
    steps = " | ".join(out["steps"])
    for word in ("hooked its front wall", "jaws took its front", "under its floor",
                 "lifted it", "base backed away"):  # fmt: skip
        assert word in steps
    # The base only backed away: the box was where the arms take it.
    assert drives == [(-shelf.OUT_M, 0.0, 0.0)]
    tips = _tips(arm)
    front = top[0] - deep / 2.0
    # The jaws on its front, near its right side; the left gripper under its
    # floor, from its left side, in front of the board's edge.
    assert tips["right"][1] < top[1] - across / 4
    assert tips["left"][1] > top[1]
    assert tips["left"][0] < EDGE
    # Nothing is really there: it rose its press past the floor, then the lift.
    floor = top[2] - tall
    assert tips["left"][2] < floor + shelf.SUPPORT_PRESS_M + shelf.LIFT_M + 0.005
    assert tips["right"][0] < front + shelf.PINCH_IN_M


def test_without_a_base_both_arms_draw_it_back(planner: Any) -> None:
    arm, tools = _ready(planner)
    top, across, deep, tall = BOX
    out = shelf.take_from_shelf(tools, top, across, deep, tall, edge=EDGE)
    assert "both arms drew it back" in out["steps"][-1]
    # Both arms moved back together: the left gripper ends in front of the
    # board's edge by more than it went in.
    assert _tips(arm)["left"][0] < EDGE - shelf.SUPPORT_EDGE_M - 0.02


def test_a_far_box_brings_the_base_first(planner: Any) -> None:
    arm, tools = _ready(planner)
    drives: list[tuple[float, float, float]] = []

    def base(forward: float, left: float, turn: float) -> tuple[None, dict]:
        drives.append((forward, left, turn))
        return None, {
            "moved_forward_cm": forward * 100.0,
            "moved_left_cm": left * 100.0,
        }

    (x, y, z), across, deep, tall = BOX
    out = shelf.take_from_shelf(
        tools, (x + 0.08, y + 0.10, z), across, deep, tall, edge=EDGE + 0.08,
        base=base,
    )  # fmt: skip
    assert out["done"]
    forward, left, _ = drives[0]
    assert forward == pytest.approx(0.08 + (x - deep / 2 - shelf.FRONT_X), abs=1e-6)
    assert left == pytest.approx(y + 0.10, abs=1e-6)
    assert "base moved" in out["steps"][0]


def test_what_it_refuses_before_moving(planner: Any) -> None:
    arm, tools = _ready(planner)
    before = np.asarray(arm.current_q(), np.float64).copy()
    top, across, deep, _ = BOX
    with pytest.raises(AgentError, match="too tall for the jaws"):
        shelf.take_from_shelf(tools, top, across, deep, 0.09, edge=EDGE)
    with pytest.raises(AgentError, match="from where the arms take it"):
        shelf.take_from_shelf(
            tools, (top[0] + 0.5, top[1], top[2]), across, deep, 0.06,
            base=lambda *_: (None, {}),
        )  # fmt: skip
    with pytest.raises(AgentError, match="left or right"):
        shelf.take_from_shelf(tools, top, across, deep, 0.06, pinch="both")
    assert np.allclose(np.asarray(arm.current_q(), np.float64), before)


def test_a_box_too_narrow_for_both_is_said_and_let_be(planner: Any) -> None:
    arm, tools = _ready(planner)
    (x, y, z), _across, deep, tall = BOX
    with pytest.raises(AgentError, match="too narrow for both.*one gripper"):
        shelf.take_from_shelf(tools, (x, y, z), 0.12, deep, tall, edge=EDGE)
    # The support drew back out from under it.
    assert _tips(arm)["left"][1] > y + 0.06 - shelf.SUPPORT_IN_M


def test_a_refusal_says_which_step(planner: Any) -> None:
    _arm, tools = _ready(planner)
    top, across, deep, tall = BOX
    with pytest.raises(AgentError, match=r"\(That was while driving the base"):
        shelf.take_from_shelf(
            tools, (top[0] + 0.1, top[1], top[2]), across, deep, tall, edge=EDGE,
            base=lambda *_: ("Something is in the way.", {}),
        )  # fmt: skip


def test_the_agent_has_it() -> None:
    assert "take_from_shelf" in chat.MOVE_TOOLS
    assert "take_from_shelf" in chat.SYSTEM_PROMPT
    assert shelf.label("take_from_shelf", {}) == "Taking the box out of the shelf"
