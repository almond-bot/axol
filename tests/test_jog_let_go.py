"""Going to rest with the fingers still round what the gripper let go of.

As on the robot: the right gripper had pulled a box by its front wall, 50
degrees down, and opened. The wall was between the fingers and the scene
didn't show it there. The wrist (joint 5) was at its limit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from almond_axol.jog import let_go
from almond_axol.jog.backends import rest_q
from almond_axol.jog.controller import JogController, JogError
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles

OPEN = 0.54
# The right arm where it was stuck, its wrist at the limit (degrees).
STUCK = np.radians([-47.8, -4.5, 15.5, -71.6, -135.0, -67.5, -45.8])
FAR = np.array([[0.9, 0.6, -0.3]])


class _Robot:
    mode = "hardware"
    has_arms = True
    has_base = False
    grips = (0.4, 0.22)

    def lift_state(self) -> dict[str, Any]:
        return {"raised": 1.0}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None

    def measured_arms(self) -> tuple[np.ndarray, np.ndarray]:
        q = _stuck()
        return np.append(q[:7], self.grips[0]), np.append(q[7:], self.grips[1])


def _stuck() -> np.ndarray:
    return np.r_[rest_q()[:7], STUCK].astype(np.float32)


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner

    return JogPlanner(ArmKinematics("mobile", gripper="parallel", jelly="v2"))


@pytest.fixture
def controller(planner: Any) -> JogController:
    out = JogController(_Robot(), lambda: planner, rate=120.0)
    out._build_planner()  # noqa: SLF001
    q = _stuck()
    out.seed_arms(np.append(q[:7], 0.4), np.append(q[7:], 0.0))
    return out


def _way(controller: JogController) -> np.ndarray:
    move = controller.running_move()
    assert move is not None
    return np.asarray(move[2], np.float64)


def _across(planner: Any, way: np.ndarray) -> np.ndarray:
    """How far the tip goes across the wall until the fingers are out (m)."""
    tip, turn = planner.kinematics.tip(_stuck(), "right")
    left = let_go.LetGo(np.array(tip), np.array(turn))
    tips = [planner.kinematics.tip(q, "right")[0] for q in way]
    end = next((i for i, p in enumerate(tips) if left.clear(p)), len(tips))
    return np.array([(p - tip) @ left.jaws for p in tips[:end]])


@pytest.mark.parametrize("scene", [None, Obstacles(FAR)])
def test_the_fingers_come_out_before_the_arm_goes_to_rest(
    planner: Any, controller: JogController, scene: Any
) -> None:
    controller.set_grip("right", OPEN)
    move = controller.go_to_rest(obstacles=scene)
    assert move["reached"]
    way = _way(controller)
    assert np.abs(_across(planner, way)).max() < 0.004
    assert np.allclose(way[-1], rest_q(), atol=0.01)
    assert np.abs(np.diff(way, axis=0)).max() < 0.02  # no jump where the two meet
    # Nor does it swing down through the wall afterwards.
    tip, turn = planner.kinematics.tip(_stuck(), "right")
    wall = Obstacles(let_go.LetGo(np.array(tip), np.array(turn)).sheet(), radius=0.002)
    gaps = [planner.kinematics.capsule_clearances(q, "right", wall).min() for q in way]
    assert min(gaps) > min(gaps[0], 0.0) - 0.003


def test_without_it_the_way_to_rest_goes_through_the_wall(
    planner: Any, controller: JogController
) -> None:
    controller.go_to_rest(obstacles=Obstacles(FAR))
    assert np.abs(_across(planner, _way(controller))).max() > 0.02


def test_jaws_that_held_nothing_leave_nothing(controller: JogController) -> None:
    controller._robot.grips = (0.4, 0.03)  # noqa: SLF001
    controller.set_grip("right", OPEN)
    assert not controller._let_go  # noqa: SLF001


def test_closing_on_it_again_and_coming_out_forget_it(
    controller: JogController,
) -> None:
    controller.set_grip("right", OPEN)
    assert "right" in controller._let_go  # noqa: SLF001
    controller.set_grip("right", 0.0)
    assert not controller._let_go  # noqa: SLF001

    controller.set_grip("right", OPEN)
    controller.go_to_rest()
    for _ in range(3000):
        controller.step_arms(None, 1 / 120)
        if not controller.executing:
            break
    assert not controller._let_go  # noqa: SLF001


def test_an_arm_that_cant_come_out_stays(
    controller: JogController, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(let_go, "_ROLLS", (0.0,))
    monkeypatch.setattr(let_go, "_SIDES", (0.0,))
    controller.set_grip("right", OPEN)
    with pytest.raises(JogError, match="still around what it let go of"):
        controller.go_to_rest()
    assert controller.running_move() is None


def test_what_was_left_is_an_obstacle_beside_the_scene(planner: Any) -> None:
    tip, turn = planner.kinematics.tip(_stuck(), "right")
    left = let_go.LetGo(np.array(tip), np.array(turn))
    out = let_go.with_sheets(Obstacles(FAR, margin=0.03), [left])
    assert out.margin == 0.03
    assert not out.solid[0] and out.solid[1:].all()
    assert np.allclose((out.points[1:] - tip) @ left.jaws, 0.0, atol=1e-6)


# -- open jaws put round something, never closed --------------------------------------


def _wall(planner: Any, solid: bool = True) -> Obstacles:
    """What the scene saw where the wall between the fingers is, as 2 cm cells,
    before the arm came."""
    tip, turn = planner.kinematics.tip(_stuck(), "right")
    left = let_go.LetGo(np.array(tip), np.array(turn))
    a, s = np.meshgrid(np.arange(-0.04, 0.035, 0.02), np.arange(-0.06, 0.061, 0.02))
    points = (
        left.position + a.reshape(-1, 1) * left.back + s.reshape(-1, 1) * turn[:, 1]
    )
    points = np.vstack([points, FAR])
    return Obstacles(points, solid=np.full(len(points), solid))


def _open_round_it(controller: JogController) -> None:
    controller._robot.grips = (0.4, 0.45)  # noqa: SLF001
    controller._grip = (0.4, 0.45)  # noqa: SLF001


@pytest.mark.parametrize("told", [True, False])
def test_open_jaws_round_a_wall_come_out_before_rest(
    planner: Any, controller: JogController, told: bool
) -> None:
    # As on the robot: put round the wall open, then Go to rest. Either the
    # tool that put them there said so, or the scene saw the wall before.
    _open_round_it(controller)
    if told:
        controller.note_around("right")
    controller.go_to_rest(obstacles=Obstacles(FAR) if told else _wall(planner))
    way = _way(controller)
    assert np.abs(_across(planner, way)).max() < 0.004
    assert np.allclose(way[-1], rest_q(), atol=0.01)


def test_what_may_be_the_gripper_s_own_outline_is_not_between_the_jaws(
    planner: Any, controller: JogController
) -> None:
    _open_round_it(controller)
    q = _stuck()
    stray = _wall(planner, solid=False)
    assert not controller._straddles(planner, q, "right", stray)  # noqa: SLF001
    assert controller._straddles(planner, q, "right", _wall(planner))  # noqa: SLF001
    # Nor is what closed jaws hold: that goes along.
    controller._grip = (0.4, 0.0)  # noqa: SLF001
    assert not controller._straddles(planner, q, "right", _wall(planner))  # noqa: SLF001


def test_jaws_that_hold_a_wall_they_pull_don_t_go_to_rest(
    controller: JogController,
) -> None:
    controller.note_around("right", holding=True)
    with pytest.raises(JogError, match="Open the right gripper, then go to rest"):
        controller.go_to_rest()
    assert controller.running_move() is None
    # Opened, the fingers back out first.
    controller.set_grip("right", OPEN)
    assert "right" in controller._let_go and not controller._holding  # noqa: SLF001
    assert controller.go_to_rest()["reached"]
