"""Go to rest: which arm moves, and the way out of a place.

On the sim robot with a made-up table and a small open box on it, as on the
desk where the robot agent dropped parts into a box and then went to rest:

- an arm that is already at rest (or where the headset's own return to rest
  left it) stays exactly where it is;
- an arm that is low over something goes straight up before it moves away.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from almond_axol.jog.backends import rest_q
from almond_axol.jog.controller import JogController
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles

RATE = 120.0
LIFT = 0.9
TABLE_Z = 0.12
BOX = (0.45, 0.2)
# Where teleop's return to rest leaves the arms on Jelly with the lift up:
# the rest pose, moved clear of the deck.
PARKED = np.array(
    [-0.222, 0.0, 0.0, 0.4531, 0.0, 0.0, -0.2292, 0.222, 0.0, 0.0, -0.4531, 0.0, 0.0, 0.2292]
)  # fmt: skip


class _Robot:
    """A robot with arms and a lift, for a controller without a loop."""

    mode = "sim"
    has_arms = True
    has_base = False

    def __init__(self) -> None:
        self.lift = LIFT

    def lift_state(self) -> dict[str, Any]:
        return {"raised": self.lift}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None


@pytest.fixture(scope="module")
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner

    return JogPlanner(ArmKinematics("mobile", gripper="parallel", jelly="v2"))


def _controller(planner: Any, q: np.ndarray | None = None) -> JogController:
    controller = JogController(_Robot(), lambda: planner, rate=RATE)
    controller._build_planner()  # noqa: SLF001
    q = rest_q() if q is None else q
    controller.seed_arms(np.append(q[:7], 0.4), np.append(q[7:], 1.0))
    return controller


def _table() -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(0.25, 0.75, 0.02), np.arange(-0.5, 0.5, 0.02))
    return np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, TABLE_Z)])


def _box(height: float = 0.06) -> np.ndarray:
    """The walls of an open box on the table, 10 x 14 cm."""
    cx, cy = BOX
    points = []
    for z in np.arange(TABLE_Z + 0.02, TABLE_Z + height + 1e-9, 0.02):
        for x in np.arange(cx - 0.05, cx + 0.05 + 1e-9, 0.02):
            points += [(x, cy - 0.07, z), (x, cy + 0.07, z)]
        for y in np.arange(cy - 0.07, cy + 0.07 + 1e-9, 0.02):
            points += [(cx - 0.05, y, z), (cx + 0.05, y, z)]
    return np.array(points)


def _over_box(planner: Any, z: float) -> np.ndarray:
    """The left gripper pointing down over the box, its tip at height ``z``."""
    rest = rest_q()
    planner.kinematics.set_gripper(0.4, 1.0)
    target = (np.array([*BOX, z], np.float32), np.eye(3, dtype=np.float32))
    solution = planner.solve(rest, "left", target, LIFT)
    assert solution.reached
    return solution.q


def _running(controller: JogController) -> np.ndarray:
    move = controller.running_move()
    assert move is not None
    return np.asarray(move[2], np.float64)


def _box_gap(planner: Any, trajectory: np.ndarray) -> float:
    kin = planner.kinematics
    box = Obstacles(_box())
    return min(
        float(kin.capsule_clearances(q, "left", box).min()) for q in trajectory[::4]
    )


# -- which arm moves -----------------------------------------------------------------


def test_an_arm_at_rest_stays_still_when_the_other_goes_to_rest(planner: Any) -> None:
    """Over a table the way back goes up and over it, through waypoints
    solved for the route. The right arm, at rest, takes no part in it."""
    away = _over_box(planner, 0.3)
    controller = _controller(planner, away)
    move = controller.go_to_rest(obstacles=Obstacles(_table()))
    assert move["id"] is not None and move["reached"] and move["avoided"]
    trajectory = _running(controller)
    assert controller.running_move()[1] == "left"
    np.testing.assert_array_equal(
        trajectory[:, 7:], np.tile(away[7:], (len(trajectory), 1))
    )
    np.testing.assert_allclose(trajectory[-1, :7], rest_q()[:7], atol=1e-5)


def test_an_arm_where_the_headset_parked_it_is_at_rest(planner: Any) -> None:
    """Teleop parks the arms at the rest pose moved clear of Jelly's deck,
    8 degrees from the rest pose itself. Go to rest leaves an arm there."""
    q = PARKED.astype(np.float32)
    q[:7] = _over_box(planner, 0.3)[:7]
    controller = _controller(planner, q)
    move = controller.go_to_rest(parked=PARKED)
    assert move["id"] is not None
    trajectory = _running(controller)
    np.testing.assert_array_equal(
        trajectory[:, 7:], np.tile(q[7:], (len(trajectory), 1))
    )
    np.testing.assert_allclose(trajectory[-1, :7], rest_q()[:7], atol=1e-5)
    # Both arms parked: nothing to do.
    parked = _controller(planner, PARKED.astype(np.float32))
    assert parked.go_to_rest(parked=PARKED) == {"id": None, "duration": 0.0}
    # Without it (a session with no headset side) the rest pose is the goal.
    assert (
        _controller(planner, PARKED.astype(np.float32)).go_to_rest()["id"] is not None
    )


def test_a_pose_far_from_rest_is_not_taken_for_parked(planner: Any) -> None:
    """Where a park to the all-zero pose ended is not rest: the arms go."""
    zero = np.zeros(14, np.float32)
    zero[[3, 10]] = (1.2, -1.2)
    controller = _controller(planner, zero)
    move = controller.go_to_rest(parked=zero)
    assert move["id"] is not None
    assert controller.running_move()[1] == "both"


def test_both_arms_away_both_go_to_rest(planner: Any) -> None:
    controller = _controller(planner, rest_q())
    goal = rest_q().copy()
    goal[3] += 0.4
    goal[10] -= 0.4
    assert controller.go_to_joints(goal)["id"] is not None
    assert controller.running_move()[1] == "both"
    controller.cancel()
    controller.step_arms(None, 1.0 / RATE)
    # A joint move also leaves an arm that is there already.
    one = rest_q().copy()
    one[3] += 0.4
    controller = _controller(planner, rest_q())
    assert controller.go_to_joints(one)["id"] is not None
    assert controller.running_move()[1] == "left"


# -- the way out of a place -------------------------------------------------------------


def test_leaving_a_box_the_gripper_goes_straight_up_first(planner: Any) -> None:
    """The gripper's tip is 4 cm above the rim of the box, fingers down.
    It rises until the hand is clear of the box, and only then moves away:
    it does not sweep sideways (or down) from there."""
    kin = planner.kinematics
    start = _over_box(planner, TABLE_Z + 0.10)
    scene = Obstacles(np.vstack([_table(), _box()]))
    trajectory, avoided = planner.route_to(
        start,
        rest_q(),
        speed=0.2 * np.pi,
        rate=RATE,
        min_duration=1.5,
        lift_raised=LIFT,
        grip=(0.4, 1.0),
        obstacles=scene,
        arms=["left"],
    )
    assert avoided
    q = np.asarray(trajectory, np.float64)
    np.testing.assert_allclose(q[-1], rest_q(), atol=1e-4)
    tips = np.array([kin.tip(row, "left")[0] for row in q])
    first = kin.tip(np.asarray(start, np.float64), "left")[0]
    aside = np.linalg.norm(tips[:, :2] - first[:2], axis=1)
    leaves = int(np.argmax(aside > 0.02))
    assert leaves > 0
    # Up by then, and never lower than it started while still over the box.
    assert tips[leaves, 2] - first[2] > 0.05
    over = aside < 0.10
    assert tips[over, 2].min() > first[2] - 0.005
    # The rise is a move of its own: the arm is at rest at its top.
    pace = np.abs(np.diff(q, axis=0)).max(axis=1) * RATE
    assert pace[: leaves + 1].min() < 0.02 * pace.max()
    # The box is never nearer than where the hand started.
    start_gap = float(
        kin.capsule_clearances(
            np.asarray(start, np.float64), "left", Obstacles(_box())
        ).min()
    )
    assert _box_gap(planner, q) >= start_gap - 0.003


def test_an_arm_well_clear_of_the_scene_does_not_rise_first(planner: Any) -> None:
    start = _over_box(planner, TABLE_Z + 0.30)
    scene = planner.obstacles_for(
        Obstacles(np.vstack([_table(), _box()])), start, [], LIFT, grip=(0.4, 1.0)
    )
    assert planner._retreat(start, ["left"], scene) == []  # noqa: SLF001


def _beside_the_resting_arm(planner: Any) -> np.ndarray:
    """A few scene points 3 cm from the left upper arm where it hangs at
    rest: as the scene shows the robot's own lift and deck beside the arms
    at rest."""
    kin = planner.kinematics
    kin.set_lift(LIFT)
    kin.set_gripper(0.4, 1.0)
    points = np.array([0.039, 0.143, 0.416]) + [(0, 0, -0.02), (0, 0, 0), (0, 0, 0.02)]
    gap = kin.capsule_clearances(rest_q().astype(np.float64), "left", Obstacles(points))
    assert 0.024 < float(gap.min()) < 0.036
    return points


def test_rest_beside_the_robots_own_deck_is_still_reached(planner: Any) -> None:
    """The scene shows something 3 cm from the arm where it hangs at rest.
    A move that keeps 4 cm from the scene all the way can't end there. Go
    to rest keeps 4 cm until the arm is above rest, and the usual 2 cm on
    the way down."""
    beside = _beside_the_resting_arm(planner)
    table = _table()
    scene = Obstacles(np.vstack([table, beside]), margin=0.04)
    start = _over_box(planner, TABLE_Z + 0.25)
    kw = dict(
        speed=0.2 * np.pi, rate=RATE, min_duration=1.5, lift_raised=LIFT,
        grip=(0.4, 1.0), obstacles=scene, arms=["left"],
    )  # fmt: skip
    stuck, _ = planner.route_to(start, rest_q(), **kw)
    assert float(np.max(np.abs(stuck[-1] - rest_q()))) > 0.05
    controller = _controller(planner, start)
    move = controller.go_to_rest(obstacles=scene)
    assert move["reached"]
    trajectory = _running(controller)
    kin = planner.kinematics
    over_table = Obstacles(table)
    near = Obstacles(beside)
    table_gap = min(
        float(kin.capsule_clearances(q, "left", over_table).min())
        for q in trajectory[::4]
    )
    deck_gap = min(
        float(kin.capsule_clearances(q, "left", near).min()) for q in trajectory[::4]
    )
    assert table_gap >= 0.04 - 0.004
    assert 0.02 - 0.004 <= deck_gap < 0.04


# -- the Teleop page's session (the one a real robot runs) ------------------------------


class _Core:
    """The headset side's flags the Teleop arbiter reads, at rest."""

    teleop_enabled = False
    left_enabled = False
    right_enabled = False
    is_resetting = False
    is_parking = False
    ik_paused = False
    seeded_seq = 0

    def __init__(self) -> None:
        self.rest_target: np.ndarray | None = PARKED.astype(np.float32)

    def note_arms_moved(self) -> None:
        pass


def _arbiter(planner: Any, q: np.ndarray) -> tuple[Any, _Core]:
    from almond_axol.teleop.page import TeleopArbiter

    arbiter = TeleopArbiter(lambda: planner, mode="sim", rate=RATE)
    core = _Core()
    arbiter.bind(core, None)  # type: ignore[arg-type]
    arbiter.controller._build_planner()  # noqa: SLF001
    # The first tick seeds the page at the headset side's command.
    arbiter.arm_output(
        np.append(q[:7], 1.0).astype(np.float32),
        np.append(q[7:], 1.0).astype(np.float32),
    )
    return arbiter, core


def test_a_saved_pose_runs_on_the_teleop_session(planner: Any) -> None:
    """The robot agent's go_to_pose asks the session for a joint move. The
    Teleop page's session (what a real robot runs) plans it as a standalone
    jog session does, and refuses it while the headset drives the arms."""
    from almond_axol.jog.controller import JogError
    from almond_axol.teleop.page import HEADSET_DRIVING

    arbiter, core = _arbiter(planner, rest_q())
    goal = rest_q().astype(np.float64)
    goal[3] += 0.5
    move = arbiter.go_to_joints(goal, obstacles=Obstacles(_table()))
    assert move["id"] is not None and move["reached"]
    assert arbiter.controller.running_move()[1] == "left"
    arbiter.cancel()
    core.teleop_enabled = True
    with pytest.raises(JogError, match=HEADSET_DRIVING):
        arbiter.go_to_joints(goal)


def test_go_to_rest_on_the_teleop_session_leaves_a_parked_arm(planner: Any) -> None:
    """Both arms where teleop's own return to rest left them: Go to rest
    has nothing to move. With the left arm away, only it moves."""
    arbiter, _core = _arbiter(planner, PARKED.astype(np.float32))
    assert arbiter.go_to_rest() == {"id": None, "duration": 0.0}
    q = PARKED.astype(np.float32)
    q[:7] = _over_box(planner, 0.3)[:7]
    arbiter, _core = _arbiter(planner, q)
    assert arbiter.go_to_rest()["id"] is not None
    trajectory = _running(arbiter.controller)
    np.testing.assert_array_equal(
        trajectory[:, 7:], np.tile(q[7:], (len(trajectory), 1))
    )
