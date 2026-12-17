"""Both arms on one object (agent/both_arms.py), on the real controller and
planner with made-up joints (tests/station_sim.py)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from almond_axol.agent import both_arms, repeat
from almond_axol.agent.robot import AgentError
from almond_axol.kinematics.arm_ik import Obstacles
from tests.station_sim import FrictionArm, tools_for


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


def _tips(arm: FrictionArm) -> dict[str, np.ndarray]:
    q = np.asarray(arm.current_q(), np.float64)
    return {
        s: repeat.tip_of(arm, s, q[repeat.span(s)])[:3, 3] for s in ("left", "right")
    }


def _ready(planner: Any) -> tuple[FrictionArm, Any]:
    arm = FrictionArm(planner, seed=3, friction=0.0)
    return arm, tools_for(arm)


def test_both_grippers_move_as_one(planner: Any) -> None:
    arm, tools = _ready(planner)
    before = _tips(arm)
    gap = before["left"] - before["right"]
    seen: list[np.ndarray] = []
    sleep = arm.sleep

    def watch(seconds: float) -> None:
        sleep(seconds)
        t = _tips(arm)
        seen.append(t["left"] - t["right"])

    tools._sleep = watch  # noqa: SLF001
    out = both_arms.move_both(tools, (0.0, 0.0, 0.05))
    after = _tips(arm)
    for side in ("left", "right"):
        assert after[side] - before[side] == pytest.approx([0.0, 0.0, 0.05], abs=2e-3)
    # The two never moved apart on the way: what they hold isn't pulled.
    assert seen
    assert max(float(np.linalg.norm(g - gap)) for g in seen) < 0.004
    assert out["moved_cm"] == [0.0, 0.0, 5.0]
    # A turn about the middle keeps them as far apart.
    both_arms.move_both(tools, (0.0, 0.0, 0.0), turn_deg=10.0)
    turned = _tips(arm)
    assert np.linalg.norm(turned["left"] - turned["right"]) == pytest.approx(
        np.linalg.norm(gap), abs=3e-3
    )


def test_a_hold_on_nothing_backs_out_and_says_so(planner: Any) -> None:
    arm, tools = _ready(planner)
    with pytest.raises(AgentError, match="met nothing"):
        both_arms.hold_with_both(
            tools, (0.36, 0.0, 0.51), 0.346, depth=0.255, height=0.27
        )
    assert both_arms.held(tools) is None
    tips = _tips(arm)
    # Both back where they pressed from, beside where it should have been.
    assert tips["left"][1] > 0.173 + 0.05
    assert tips["right"][1] < -0.173 - 0.05
    # Too far to get along its sides: said, before pressing on anything.
    with pytest.raises(AgentError, match="along its sides|can't reach"):
        both_arms.hold_with_both(
            tools, (0.75, 0.0, 0.51), 0.346, depth=0.255, height=0.27
        )
    assert both_arms.held(tools) is None


def test_the_way_to_its_sides_goes_at_the_planned_speed(planner: Any) -> None:
    # Only the last stretch, pressing in, may touch: the way to in front of
    # it ends 10 cm clear, so it isn't slowed to touching speed.
    arm, tools = _ready(planner)
    touches: list[bool] = []
    move_to = tools.move_to

    def record(*args: Any, **kw: Any) -> Any:
        touches.append(bool(kw.get("touch", False)))
        return move_to(*args, **kw)

    tools.move_to = record  # type: ignore[method-assign]
    with pytest.raises(AgentError, match="met nothing"):
        both_arms.hold_with_both(
            tools, (0.36, 0.0, 0.51), 0.346, depth=0.255, height=0.27
        )
    assert touches
    assert not any(touches)


def test_what_is_held_is_not_in_the_way() -> None:
    inside = np.array([[0.5, 0.0, 0.1], [0.5, 0.12, 0.1]])
    outside = np.array([[0.5, 0.3, 0.1], [0.9, 0.0, 0.1]])
    scene = Obstacles(np.vstack([inside, outside]))

    class _Tools:
        def _obstacles(self) -> Obstacles:
            return scene

    box = both_arms.Held(
        centre=np.array([0.5, 0.0, 0.1]),
        half=np.array([0.1, 0.1, 0.1]),
        across=np.array([0.0, 1.0, 0.0]),
        turn_deg=0.0,
        pressed_m=0.0,
    )
    kept = both_arms._obstacles(_Tools(), box)  # noqa: SLF001
    assert len(kept) == 2
    assert {tuple(p) for p in kept.points} == {tuple(p) for p in outside}


def test_the_agent_has_the_two_arm_tools() -> None:
    names = [spec[0] for spec in both_arms.TOOLS]
    assert names == list(both_arms.TOOL_NAMES)
