"""Pulling an open box out by its front wall (agent/wall_pull.py), its front
measured from the head camera's depth (agent/front_face.py): the measurement on
made-up depth images with a camera's errors, the choice of how to take the wall,
and the whole pull on the real controller and planner in a made-up shelf."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import chat, front_face, handling, repeat, wall_pull
from almond_axol.agent.front_face import Front
from almond_axol.agent.handling import Thing
from almond_axol.agent.robot import AgentError
from almond_axol.constants import urdf_path
from almond_axol.kinematics.arm_ik import Obstacles
from almond_axol.scene import clouds
from tests import shelf_depth
from tests.station_sim import FrictionArm, Hub, tools_for

# As on the robot: a carton 18 cm wide and 15 deep, its front wall 5 cm high, on
# a shelf that ends 2 cm in front of it, the next shelf 9 cm over it (m).
FRONT, Y, RIM = 0.60, -0.10, 0.60
ACROSS, DEEP, TALL = 0.18, 0.15, 0.05
AHEAD, OVER = 0.02, 0.09
STROKE = 0.095


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(
        ArmKinematics(
            "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
        )
    )


@pytest.fixture(scope="module")
def model() -> str:
    return str(
        urdf_path("mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano")
    )


@pytest.fixture(scope="module")
def camera(model: str) -> np.ndarray:
    from almond_axol.scene.posing import SLOT_LINKS, TORSO_LINK

    chain = front_face._poser(model).chain  # noqa: SLF001
    return chain.relative(SLOT_LINKS["overhead"], TORSO_LINK, {})


def _told(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Thing:
    return Thing(FRONT + dx, Y + dy, RIM + dz, ACROSS, DEEP, TALL)


def _find(camera: np.ndarray, solids: list[Any], seed: int, told: Thing) -> Front:
    rng = np.random.default_rng(seed)
    clean = shelf_depth.depth(camera, solids)
    frames = [shelf_depth.seen(clean, rng) for _ in range(5)]
    return front_face.find(front_face.combine(frames), shelf_depth.K, camera, told)


def _shelf() -> list[Any]:
    return shelf_depth.shelf(FRONT - AHEAD, RIM - TALL, RIM + OVER)


# -- the measurement ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("gap", [None, 0.0, 0.02])
def test_the_front_is_measured_to_two_millimetres(
    camera: np.ndarray, seed: int, gap: float | None
) -> None:
    solids = _shelf() + shelf_depth.open_box(FRONT, Y, RIM)
    if gap is not None:
        # A taller box beside it, its front in the same plane.
        side = Y + ACROSS / 2 + gap
        solids.append(((FRONT, side, RIM - TALL), (FRONT + 0.15, side + 0.2, RIM + 0.02)))  # fmt: skip
    rng = np.random.default_rng(100 + seed)
    told = _told(*rng.uniform(-0.012, 0.012, 2), rng.uniform(-0.01, 0.01))
    front = _find(camera, solids, seed, told)
    assert front.rim == pytest.approx(RIM, abs=0.002)
    assert front.middle[0] == pytest.approx(FRONT, abs=0.002)
    assert front.y == pytest.approx(Y, abs=0.004)
    assert front.width == pytest.approx(ACROSS, abs=0.006)
    assert front.bottom == pytest.approx(RIM - TALL, abs=0.002)
    assert front.board == pytest.approx(-AHEAD, abs=0.004)
    assert front.over == pytest.approx(OVER, abs=0.006)
    assert abs(math.degrees(front.turn)) < 1.0
    # Touching it, only the width given says where its side is.
    assert bool(front.notes) == (gap == 0.0)


def test_a_lower_shelf_in_its_plane_is_not_its_side(camera: np.ndarray) -> None:
    solids = _shelf() + shelf_depth.open_box(FRONT, Y, RIM)
    for low, high in ((-0.6, Y - ACROSS / 2), (Y + ACROSS / 2, 0.5)):
        solids.append(((FRONT, low, RIM - TALL), (FRONT + 0.15, high, RIM - 0.024)))
    front = _find(camera, solids, 0, _told())
    assert front.y == pytest.approx(Y, abs=0.004)
    assert front.rim == pytest.approx(RIM, abs=0.002)


def test_a_turned_box_says_how_far(camera: np.ndarray) -> None:
    box = shelf_depth.open_box(FRONT, Y, RIM)
    box = shelf_depth.turned(box, (FRONT, Y, 0.0), math.radians(6.0))
    front = _find(camera, _shelf() + box, 1, _told())
    assert math.degrees(front.turn) == pytest.approx(6.0, abs=0.7)
    assert front.rim == pytest.approx(RIM, abs=0.002)
    # Into the box, square to its face.
    assert front.inward[1] > 0.0


def test_a_box_that_isn_t_seen_is_refused(camera: np.ndarray) -> None:
    with pytest.raises(AgentError, match="Bring the arms to rest"):
        _find(camera, _shelf(), 0, _told())


# -- how the wall is taken --------------------------------------------------------------


def _front(**kw: Any) -> Front:
    a: dict[str, Any] = {
        "k0": 0.0, "k1": 0.0, "c": FRONT, "rim": RIM, "y": Y, "width": ACROSS,
        "bottom": RIM - TALL, "board": -AHEAD, "over": OVER, "over_from": -AHEAD,
    }  # fmt: skip
    return Front(**{**a, **kw})


def test_the_grasp_with_the_most_room_is_like_the_one_that_worked(model: str) -> None:
    hand = wall_pull.hand_of(model, "right")
    assert hand is not None
    found = wall_pull.grasps(_front(), hand, STROKE)
    assert found[0].room >= 0.004
    assert [g.room for g in found] == sorted((g.room for g in found), reverse=True)
    # On the robot: 46 degrees, 43 mm, with about 5 mm all round.
    near = [g for g in found if round(math.degrees(g.pitch)) == 46]
    assert near and near[0].opening == pytest.approx(0.043, abs=0.008)


def test_jaws_too_wide_or_too_shut_have_less_room(model: str) -> None:
    hand = wall_pull.hand_of(model, "right")
    assert hand is not None
    solids = wall_pull._solids(_front())  # noqa: SLF001
    spot = wall_pull.Spot(0.004, -0.025, math.radians(46.0))

    def room(opening: float) -> float:
        return wall_pull._room(hand.outline(opening), spot, solids)  # noqa: SLF001

    assert room(0.043) > 0.003
    assert room(0.065) == 0.0 or room(0.065) < room(0.043)
    assert room(0.020) < room(0.043)


def test_no_grasp_fits_under_a_board_just_over_the_rim(model: str) -> None:
    hand = wall_pull.hand_of(model, "right")
    assert hand is not None
    assert not wall_pull.grasps(_front(over=0.03), hand, STROKE)
    # Nor round a wall lower than the jaws reach down on both sides.
    assert not wall_pull.grasps(_front(bottom=RIM - 0.02), hand, STROKE)


# -- a made-up shelf ---------------------------------------------------------------------


class _World(Hub):
    """The box on its shelf as the head camera and the 3D scene show it. The box
    comes along while the jaws are shut round its wall."""

    def __init__(self, camera: np.ndarray, over: float = OVER) -> None:
        self.camera, self.over = camera, over
        self.arm: FrictionArm | None = None
        self.out = 0.0
        self.turned = 0.0
        self.rng = np.random.default_rng(5)
        self.shut: dict[str, tuple[float, float]] = {}
        self._seq = 0
        self._clean: tuple[Any, np.ndarray] | None = None

    def solids(self) -> list[Any]:
        shelf = shelf_depth.shelf(FRONT - AHEAD, RIM - TALL, RIM + self.over)
        box = shelf_depth.open_box(FRONT - self.out, Y, RIM)
        return shelf + shelf_depth.turned(
            box, (FRONT - self.out, Y, 0.0), math.radians(self.turned)
        )

    def follow(self) -> None:
        assert self.arm is not None
        for side, (x, out) in self.shut.items():
            self.out = max(out, out + x - _tip(self.arm, side)[0])

    def latest_cloud(self, slot: str) -> bytes | None:
        if slot != "overhead":
            return None
        assert self.arm is not None
        key = (round(self.out, 4), self.turned)
        if self._clean is None or self._clean[0] != key:
            self._clean = (key, shelf_depth.depth(self.camera, self.solids()))
        self._seq += 1
        return clouds.encode_cloud(
            1, self._seq, self.arm.now, slot, shelf_depth.K,
            # Off by the floor's correction, which must not be used.
            self.camera + [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0.015], [0, 0, 0, 0]],
            shelf_depth.seen(self._clean[1], self.rng), b"", (1280, 800),
        )  # fmt: skip

    def obstacles(self, **_kw: Any) -> Obstacles:
        cells = []
        for lo, hi, *_ in self.solids():
            axes = [np.arange(a, b + 0.01, 0.01) for a, b in zip(lo, hi)]
            cells.append(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3))
        p = np.unique((np.vstack(cells) // 0.02).astype(int), axis=0) * 0.02 + 0.01
        near = np.linalg.norm(p - [0.3, Y, RIM], axis=1) < 0.6
        return Obstacles(p[near], solid=np.ones(int(near.sum()), bool))


def _tip(arm: FrictionArm, side: str) -> np.ndarray:
    q = np.asarray(arm.current_q(), np.float64)
    return repeat.tip_of(arm, side, q[repeat.span(side)])[:3, 3]


def _ready(
    planner: Any, camera: np.ndarray, *, wall: bool = True, over: float = OVER
) -> tuple[FrictionArm, Any, _World]:
    """The robot at rest in front of the shelf. Jaws that shut round the wall stop
    on it (``wall``; else on nothing)."""
    arm = FrictionArm(planner, seed=3, friction=0.0)
    world = _World(camera, over)
    world.arm = arm
    tools = tools_for(arm, world)
    arm.measured_grips = lambda: tuple(arm.grips)  # type: ignore[attr-defined]
    send = arm.set_grip

    def set_grip(side: str, opening: float) -> dict[str, Any]:
        out = send(side, opening)
        if opening <= 0.0 and wall:
            arm.grips[SIDE[side]] = 0.21
            world.shut[side] = (float(_tip(arm, side)[0]), world.out)
        else:
            world.shut.pop(side, None)
        return out

    arm.set_grip = set_grip  # type: ignore[method-assign]
    tick = arm._tick  # noqa: SLF001

    def _tick() -> None:
        tick()
        world.follow()

    arm._tick = _tick  # type: ignore[method-assign]  # noqa: SLF001
    return arm, tools, world


SIDE = {"left": 0, "right": 1}


@pytest.fixture(autouse=True)
def _own_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from almond_axol.agent import robot

    for name in ("MOVES_DIR", "HEIGHTS_PATH", "CORRECTIONS_PATH"):
        if hasattr(robot, name):
            monkeypatch.setattr(robot, name, tmp_path / name.lower())


def test_it_pulls_the_box_out_and_comes_away(planner: Any, camera: np.ndarray) -> None:
    from almond_axol.jog.backends import rest_q

    arm, tools, world = _ready(planner, camera)
    out = handling.run(
        tools, "pull_by_wall",
        {"front_x_cm": 60.8, "y_cm": -9.2, "top_cm": 60.7, "width_cm": 18,
         "depth_cm": 15, "height_cm": 5},
    )  # fmt: skip
    assert out["arm"] == "right"
    assert world.out == pytest.approx(0.05, abs=0.006)
    assert out["came_out_cm"] == pytest.approx(world.out * 100.0, abs=0.4)
    assert abs(out["turned_deg"]) < 1.0
    assert out["least_room_mm"] >= 3.0
    assert out["at_rest"], out
    assert np.allclose(arm.current_q(), rest_q(), atol=0.02)
    assert not handling._memory(tools).walls  # noqa: SLF001
    assert not arm.controller._let_go and not arm.controller._holding  # noqa: SLF001


def _args(**kw: Any) -> dict[str, Any]:
    return {
        "front_x_cm": FRONT * 100, "y_cm": Y * 100, "top_cm": RIM * 100,
        "width_cm": 18, "depth_cm": 15, "height_cm": 5, **kw,
    }  # fmt: skip


def test_a_turned_box_comes_out_along_its_own_sides(
    planner: Any, camera: np.ndarray
) -> None:
    _arm, tools, world = _ready(planner, camera)
    world.turned = 5.0
    out = handling.run(tools, "pull_by_wall", _args(distance_cm=3))
    assert out["came_out_cm"] == pytest.approx(3.0, abs=0.5)
    assert abs(out["turned_deg"]) < 1.0


def test_nothing_moves_when_the_way_out_doesn_t_solve(
    planner: Any, camera: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm, tools, _world = _ready(planner, camera)
    before = arm.current_q().copy()
    solve, rows = wall_pull._solve, []  # noqa: SLF001

    def no_way_out(session: Any, q: np.ndarray, side: str, T: np.ndarray) -> Any:
        rows.append(T[0, 3])
        # Back from where the pull ended, away from the box.
        if len(rows) > 1 and T[2, 3] > RIM and T[0, 3] < FRONT - 0.09:
            raise AgentError("no")
        return solve(session, q, side, T)

    monkeypatch.setattr(wall_pull, "_solve", no_way_out)
    monkeypatch.setattr(wall_pull, "LEVEL_M", (-0.06, 0.02))
    with pytest.raises(
        AgentError, match="nothing moved: the right arm can't come back"
    ):
        handling.run(tools, "pull_by_wall", _args(arm="right"))
    assert np.allclose(arm.current_q(), before)
    assert not handling._memory(tools).walls  # noqa: SLF001


def test_a_shelf_too_close_over_it_is_refused(planner: Any, camera: np.ndarray) -> None:
    arm, tools, _world = _ready(planner, camera, over=0.045)
    before = arm.current_q().copy()
    with pytest.raises(AgentError, match="doesn't fit round the front wall"):
        handling.run(tools, "pull_by_wall", _args())
    assert np.allclose(arm.current_q(), before)


def test_a_pull_that_would_tip_it_off_the_shelf_is_refused(
    planner: Any, camera: np.ndarray
) -> None:
    _arm, tools, world = _ready(planner, camera)
    with pytest.raises(AgentError, match="tip over the edge"):
        handling.run(tools, "pull_by_wall", _args(distance_cm=12))
    with pytest.raises(AgentError, match="Pull 1 to 15 cm"):
        handling.run(tools, "pull_by_wall", _args(distance_cm=30))
    assert world.out == 0.0


def test_jaws_that_close_on_nothing_come_back_out(
    planner: Any, camera: np.ndarray
) -> None:
    arm, tools, world = _ready(planner, camera, wall=False)
    with pytest.raises(AgentError, match="closed on nothing"):
        handling.run(tools, "pull_by_wall", _args())
    assert world.out == 0.0
    assert _tip(arm, "right")[0] < FRONT - 0.10
    assert not handling._memory(tools).walls  # noqa: SLF001


def _stuck_going_in(
    tools: Any, monkeypatch: pytest.MonkeyPatch, name: str = "going in", at: int = 4
) -> None:
    """Something holds the arm back at step ``at`` of ``name``."""
    settle, steps = repeat.settle, wall_pull._steps  # noqa: SLF001
    now = {"name": "", "k": 0}

    def watched(t: Any, pull: Any, rows: Any, which: str, *a: Any, **kw: Any) -> None:
        now.update(name=which, k=0)
        steps(t, pull, rows, which, *a, **kw)

    def held(t: Any, session: Any, arm: str) -> np.ndarray:
        now["k"] += 1
        q = settle(t, session, arm)
        if now["name"] == name and now["k"] == at:
            q = q + np.radians([0, 0, 0, 6.0, 0, 0, 0])
        return q

    monkeypatch.setattr(wall_pull, "_steps", watched)
    monkeypatch.setattr(repeat, "settle", held)


@pytest.mark.parametrize("out_by", ["unhook", "rest"])
def test_a_step_held_back_stops_it_there_and_it_comes_out_when_told(
    planner: Any, camera: np.ndarray, monkeypatch: pytest.MonkeyPatch, out_by: str
) -> None:
    from almond_axol.jog.backends import rest_q

    arm, tools, world = _ready(planner, camera)
    _stuck_going_in(tools, monkeypatch)
    with pytest.raises(AgentError, match="step 4 of 5 going in: joint 4.*unhook"):
        handling.run(tools, "pull_by_wall", _args())
    stopped = arm.current_q().copy()
    arm.sleep(1.0)
    assert np.allclose(arm.current_q(), stopped)
    tip, turn = planner.kinematics.tip(stopped, "right")
    assert tip[0] > FRONT - 0.02
    path: list[np.ndarray] = []
    tick = arm._tick  # noqa: SLF001
    arm._tick = lambda: (tick(), path.append(_tip(arm, "right")))  # type: ignore[method-assign]  # noqa: SLF001
    if out_by == "unhook":
        assert handling.run(tools, "unhook", {"arm": "right"})["unhooked"]
        assert _tip(arm, "right")[0] < FRONT - 0.10
    else:
        assert tools.rest()["done"]
        assert np.allclose(arm.current_q(), rest_q(), atol=0.02)
    # Along the fingers until they are out: never across the wall between them.
    back, jaws = turn[:, 2], turn[:, 0]
    end = next(i for i, p in enumerate(path) if (p - tip) @ back >= 0.04)
    assert max(abs(float((p - tip) @ jaws)) for p in path[:end]) < 0.006
    # Nothing is left to come out of.
    with pytest.raises(AgentError, match="hooks nothing"):
        handling.run(tools, "unhook", {"arm": "right"})
    assert world.out == 0.0


@pytest.mark.parametrize("by", ["unhook", "the page"])
def test_a_pull_that_stops_holding_the_wall_won_t_go_to_rest(
    planner: Any, camera: np.ndarray, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    arm, tools, world = _ready(planner, camera)
    _stuck_going_in(tools, monkeypatch, "pulling", 2)
    with pytest.raises(AgentError, match="step 2 of 5 pulling"):
        handling.run(tools, "pull_by_wall", _args())
    with pytest.raises(AgentError, match="holds the wall of a box"):
        tools.rest()
    with pytest.raises(AgentError, match="still round the wall"):
        handling.run(tools, "pull_by_wall", _args())
    if by == "unhook":
        assert handling.run(tools, "unhook", {"arm": "right"})["unhooked"]
        assert _tip(arm, "right")[0] < FRONT - 0.12
    else:
        # As the page does it: open the gripper, then Go to rest.
        arm.set_grip("right", 0.45)
        arm.sleep(1.0)
    assert tools.rest()["done"]
    assert world.out == pytest.approx(0.02, abs=0.005)


def test_the_agent_has_it() -> None:
    assert "pull_by_wall" in handling.TOOL_NAMES
    assert "pull_by_wall" in chat.MOVE_TOOLS
    assert handling.label("pull_by_wall", {})
    assert "pull_by_wall" in chat.SYSTEM_PROMPT
    spec = next(t for t in handling.TOOLS if t[0] == "pull_by_wall")
    assert {"arm", "distance_cm", "front_x_cm"} <= set(spec[2])
    assert "arm" not in spec[3]


def test_stop_while_the_jaws_close_leaves_no_way_to_drag_the_box(
    planner: Any, camera: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm, tools, _world = _ready(planner, camera)
    close = tools.grip

    def grip(side: str, opening: float, **kw: Any) -> dict[str, Any]:
        if opening > 0.0:
            return close(side, opening, **kw)
        arm.set_grip(side, opening)
        arm.sleep(0.1)
        tools.interrupt()
        raise AgentError("Stopped by the operator.")

    monkeypatch.setattr(tools, "grip", grip)
    with pytest.raises(AgentError, match="Stopped"):
        handling.run(tools, "pull_by_wall", _args())
    tools.resume()
    with pytest.raises(AgentError, match="holds the wall of a box"):
        tools.rest()
    assert handling.run(tools, "unhook", {"arm": "right"})["unhooked"]
    assert tools.rest()["done"]
