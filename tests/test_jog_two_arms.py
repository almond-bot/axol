"""Both arms moving at once: apart, past one another, waiting, stopping.

On the sim model over a made-up table, ticked without a clock, so each case
plays the same on any machine. What is checked throughout is the gap between
the arms all the way along, between the planned points too.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.agent.guard import MoveGuard, Watch
from almond_axol.jog import controller as controller_module
from almond_axol.jog import two_arms
from almond_axol.jog.backends import rest_q
from almond_axol.jog.controller import JogController, JogError
from almond_axol.jog.lanes import (
    TWO_ARM_M,
    Crossing,
    Lane,
    agree,
    stop_time,
)
from almond_axol.jog.planner import JogPlanner
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles
from almond_axol.kinematics.timing import limits_for, measure

RATE = 120.0
LIFT = 0.9
DOWN = [0.0, 0.0, 0.7071068, 0.7071068]  # fingers down, closing across
TABLE_Z = 0.12
HIGH = 0.34


class _Robot:
    mode = "sim"
    has_arms = True
    has_base = False

    def lift_state(self) -> dict[str, Any]:
        return {"raised": LIFT}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None


@pytest.fixture(scope="module")
def planner() -> JogPlanner:
    return JogPlanner(ArmKinematics("mobile", gripper="parallel", jelly="v2"))


@pytest.fixture(scope="module")
def over(planner: JogPlanner) -> np.ndarray:
    """Both grippers pointing down over the table, 60 cm apart."""
    q = rest_q()
    for arm, y in (("left", 0.3), ("right", -0.3)):
        got = planner.solve(q, arm, _pose(0.42, y), LIFT, grip=(1.0, 1.0))
        assert got.reached
        q = got.q
    return np.asarray(q, np.float32)


def _pose(x: float, y: float, z: float = HIGH) -> tuple[np.ndarray, np.ndarray]:
    return controller_module._pose_from_request([x, y, z], DOWN)  # noqa: SLF001


def _table() -> Obstacles:
    xs, ys = np.meshgrid(np.arange(0.25, 0.75, 0.02), np.arange(-0.6, 0.6, 0.02))
    return Obstacles(
        np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, TABLE_Z)])
    )


class _Player:
    """A controller ticked by hand, with every command it sent."""

    def __init__(self, planner: Any, q: np.ndarray) -> None:
        self.kin = planner.kinematics
        self.now = 0.0
        self.controller = JogController(_Robot(), lambda: planner, rate=RATE)
        self.controller._build_planner()  # noqa: SLF001
        self.controller._tick_clock = lambda: self.now  # noqa: SLF001
        self.controller.seed_arms(np.append(q[:7], 0.5), np.append(q[7:], 0.5))
        self.sent = [self.controller.current_q()]

    def tick(self, n: int = 1, dt: float = 1.0 / RATE) -> None:
        for _ in range(n):
            self.controller.step_arms(None, dt)
            self.now += dt
            self.sent.append(self.controller.current_q())

    def finish(self, most_s: float = 60.0) -> None:
        for _ in range(int(most_s * RATE)):
            if not self.controller.executing:
                return
            self.tick()
        raise AssertionError("the arms never finished")

    @property
    def q(self) -> np.ndarray:
        return np.asarray(self.sent, np.float64)

    def gaps(self) -> np.ndarray:
        """The gap between the arms at each command and halfway to the next."""
        q = self.q
        q = np.vstack([q, (q[1:] + q[:-1]) / 2.0])
        batch = self.kin.batch
        left = batch.frames(q[:, :7], "left", open_fingers=True)
        right = batch.frames(q[:, 7:], "right", open_fingers=True)
        return np.array(
            [batch.arm_gaps(left[k : k + 1], right[k : k + 1], 1.0)[0, 0]
             for k in range(len(q))]
        )  # fmt: skip

    def moved(self, arm: str) -> np.ndarray:
        own = slice(0, 7) if arm == "left" else slice(7, 14)
        return np.abs(np.diff(self.q[:, own], axis=0)).max(axis=1) > 1e-7


def _both(left: tuple[float, float], right: tuple[float, float]) -> dict[str, Any]:
    return {"left": ([*left, HIGH], DOWN), "right": ([*right, HIGH], DOWN)}


def _at(player: _Player, arm: str, x: float, y: float) -> None:
    tip = player.kin.tip(player.q[-1], arm)[0]
    np.testing.assert_allclose(tip, [x, y, HIGH], atol=0.006)


def _smooth(player: _Player) -> None:
    """The command keeps the limits the moves were planned with."""
    limits = limits_for(0.6, 1.0)
    got = measure(player.q, RATE)
    assert got["velocity"] <= limits.velocity * 1.01
    assert got["acceleration"] <= limits.acceleration * 1.02
    assert got["jerk"] <= limits.jerk * 1.1


# -- both together -----------------------------------------------------------------------


def test_arms_far_apart_each_keep_their_own_time(
    planner: JogPlanner, over: np.ndarray
) -> None:
    player = _Player(planner, over)
    plan = player.controller.plan_both(
        _both((0.5, 0.35), (0.35, -0.2)), obstacles=_table()
    )
    assert plan["problem"] is None and plan["order"] == "together"
    assert plan["waits"] == {"left": 0.0, "right": 0.0}
    moves = player.controller.execute_both(plan["id"])
    player.finish()
    _at(player, "left", 0.5, 0.35)
    _at(player, "right", 0.35, -0.2)
    for arm in ("left", "right"):
        assert player.controller.move_result(moves[arm])["status"] == "done"
        own = plan["arms"][arm]["duration"]
        assert player.moved(arm).sum() / RATE == pytest.approx(own, abs=0.1)
    _smooth(player)


def test_one_arm_waits_where_the_other_is_in_the_way(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """The left gripper is in the middle and leaves; the right one comes to
    where it was. Together, that is shorter than one after the other, and
    they never come closer than the two-arm margin."""
    q = over.copy()
    q[:7] = planner.solve(over, "left", _pose(0.42, 0.02), LIFT).q[:7]
    q[7:] = planner.solve(q, "right", _pose(0.42, -0.38), LIFT).q[7:]
    player = _Player(planner, q)
    plan = player.controller.plan_both(
        _both((0.42, 0.34), (0.42, 0.0)), obstacles=_table()
    )
    assert plan["problem"] is None and plan["order"] == "together"
    times = [plan["arms"][arm]["duration"] for arm in ("left", "right")]
    assert plan["duration"] < sum(times) - 0.3
    player.controller.execute_both(plan["id"])
    player.finish()
    _at(player, "left", 0.42, 0.34)
    _at(player, "right", 0.42, 0.0)
    assert player.gaps().min() >= TWO_ARM_M - 1e-6
    _smooth(player)


def test_an_arm_coming_alongside_waits_until_the_other_stands(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """Two targets closer together than the arms keep while both move: the
    second arm waits short of it until the first is there."""
    player = _Player(planner, over)
    plan = player.controller.plan_both(
        _both((0.42, 0.10), (0.42, -0.09)), obstacles=_table()
    )
    assert plan["problem"] is None
    player.controller.execute_both(plan["id"])
    player.finish()
    gaps = player.gaps()[: len(player.sent)]
    close = np.flatnonzero(gaps < TWO_ARM_M - 1e-6)
    assert len(close)
    left, right = player.moved("left"), player.moved("right")
    assert not np.any(left[close[0] :] & right[close[0] :])
    _smooth(player)


def test_targets_too_close_together_say_so_and_nothing_moves(
    planner: JogPlanner, over: np.ndarray
) -> None:
    player = _Player(planner, over)
    plan = player.controller.plan_both(
        _both((0.42, 0.0), (0.42, -0.02)), obstacles=_table()
    )
    assert plan["id"] is None and plan["problem"]
    assert not player.controller.executing


# -- a second arm beside the first ----------------------------------------------------------


def test_a_second_arm_starts_while_the_first_is_on_its_way(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """The first move was started the ordinary way (``execute``)."""
    player = _Player(planner, over)
    controller = player.controller
    first = controller.plan("left", [0.42, 0.06, HIGH], DOWN, obstacles=_table())
    controller.execute(first["id"])
    player.tick(40)
    plan = controller.plan_beside(
        "right", [0.36, -0.12, HIGH], DOWN, obstacles=_table()
    )
    assert plan["problem"] is None
    second = controller.execute_beside(plan["id"])
    state = controller.state()
    assert set(state["moves"]) == {"left", "right"}
    assert state["execution"]["arm"] == "both"
    assert controller.running_move("left")[0] == first["id"]
    assert controller.running_move("right")[0] == second["id"]
    # The arms are busy for anything else.
    with pytest.raises(JogError, match="already moving"):
        controller.plan_beside("right", [0.4, -0.3, HIGH], DOWN)
    with pytest.raises(JogError, match="already running"):
        controller.go_to_rest()
    player.finish()
    _at(player, "left", 0.42, 0.06)
    _at(player, "right", 0.36, -0.12)
    assert controller.move_result(first["id"])["status"] == "done"
    assert controller.move_result(second["id"])["status"] == "done"
    assert (player.moved("left") & player.moved("right")).any()
    gaps = player.gaps()[: len(player.sent)]
    both = player.moved("left") & player.moved("right")
    assert gaps[1:][both].min() >= TWO_ARM_M - 1e-6
    _smooth(player)


def test_an_arm_waits_for_the_next_move_of_one_in_its_way(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """The left gripper leaves the middle and the right one is on its way
    there. The left is stopped before it is out. The right holds short of
    it, and goes on once the left has moved away."""
    q = over.copy()
    q[:7] = planner.solve(over, "left", _pose(0.42, 0.02), LIFT).q[:7]
    q[7:] = planner.solve(q, "right", _pose(0.42, -0.38), LIFT).q[7:]
    player = _Player(planner, q)
    controller = player.controller
    away = controller.plan_beside("left", [0.42, 0.34, HIGH], DOWN, obstacles=_table())
    away = controller.execute_beside(away["id"])
    plan = controller.plan_beside("right", [0.42, 0.0, HIGH], DOWN, obstacles=_table())
    assert plan["problem"] is None
    move = controller.execute_beside(plan["id"])
    player.tick(60)
    assert controller.cancel_arm("left")
    player.tick(int(8 * RATE))
    # Only the left one stopped. The right waits, held still, short of it.
    assert controller.move_result(away["id"])["status"] == "stopped"
    assert controller.move_result(move["id"]) is None
    assert controller.state()["moves"]["right"]["waiting"]
    assert not player.moved("right")[-30:].any()
    again = controller.plan_beside("left", [0.42, 0.34, HIGH], DOWN, obstacles=_table())
    assert again["problem"] is None
    controller.execute_beside(again["id"])
    player.finish()
    assert controller.move_result(move["id"])["status"] == "done"
    _at(player, "right", 0.42, 0.0)
    assert player.gaps().min() >= TWO_ARM_M - 1e-6


def test_one_gripper_closes_while_the_other_arm_travels(
    planner: JogPlanner, over: np.ndarray
) -> None:
    player = _Player(planner, over)
    controller = player.controller
    plan = controller.plan_beside("right", [0.35, -0.2, HIGH], DOWN, obstacles=_table())
    move = controller.execute_beside(plan["id"])
    player.tick(10)
    controller.set_grip("left", 0.0)
    player.tick(80)
    assert controller.state()["grip"][0] == 0.0
    assert controller.move_result(move["id"]) is None
    player.finish()
    assert controller.move_result(move["id"])["status"] == "done"
    assert not player.moved("left").any()


# -- the rules hold whatever the clocks do ----------------------------------------------------


def test_the_arms_stay_apart_however_their_clocks_run(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """Ticks of uneven length, and an arm held up at random places: who
    goes first is kept, so the gap is too."""
    q = over.copy()
    q[:7] = planner.solve(over, "left", _pose(0.42, 0.02), LIFT).q[:7]
    q[7:] = planner.solve(q, "right", _pose(0.42, -0.38), LIFT).q[7:]
    plan = None
    rng = np.random.default_rng(4)
    for _ in range(6):
        player = _Player(planner, q)
        plan = player.controller.plan_both(
            _both((0.42, 0.34), (0.42, 0.0)), obstacles=_table()
        )
        player.controller.execute_both(plan["id"])
        held = {"left": 0, "right": 0}
        for _ in range(int(60 * RATE)):
            if not player.controller.executing:
                break
            lanes = dict(player.controller._lanes)  # noqa: SLF001
            before = {arm: lane.t for arm, lane in lanes.items()}
            player.tick(dt=float(rng.uniform(0.2, 2.0)) / RATE)
            for arm, lane in lanes.items():
                # Nothing but a clock: the arm lags where it is.
                if held[arm] > 0 and not lane.done:
                    lane.t = before[arm]
                    held[arm] -= 1
                elif rng.random() < 0.01:
                    held[arm] = int(rng.integers(5, 80))
        assert not player.controller.executing
        assert player.gaps().min() >= TWO_ARM_M - 2e-3


def test_moves_that_would_meet_anyway_stop_both_arms(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """The last check, every tick: gates taken away behind its back."""
    q = over.copy()
    q[:7] = planner.solve(over, "left", _pose(0.42, 0.02), LIFT).q[:7]
    q[7:] = planner.solve(q, "right", _pose(0.42, -0.38), LIFT).q[7:]
    player = _Player(planner, q)
    plan = player.controller.plan_both(
        _both((0.42, 0.34), (0.42, 0.0)), obstacles=_table()
    )
    moves = player.controller.execute_both(plan["id"])
    lanes = player.controller._lanes  # noqa: SLF001
    lanes["right"].gates = []
    lanes["left"].gates = []
    slow = lanes["left"]
    for _ in range(int(20 * RATE)):
        if not player.controller.executing:
            break
        slow.t = min(slow.t, 0.2)  # the left arm hardly moves
        player.tick()
    for arm in ("left", "right"):
        result = player.controller.move_result(moves[arm])
        assert result["status"] == "stopped" and result["why"] == two_arms.TOO_CLOSE
    assert player.gaps().min() >= TWO_ARM_M - 2e-3


def test_a_late_tick_stops_both_arms(planner: JogPlanner, over: np.ndarray) -> None:
    player = _Player(planner, over)
    plan = player.controller.plan_both(
        _both((0.5, 0.35), (0.35, -0.2)), obstacles=_table()
    )
    moves = player.controller.execute_both(plan["id"])
    player.tick(30)
    here = player.q[-1].copy()
    player.now += two_arms.LATE_TICK_S + 0.05
    player.tick(5)
    np.testing.assert_array_equal(player.q[-1], here)
    assert player.controller.move_result(moves["left"])["why"] == two_arms.LATE
    assert player.controller.move_result(moves["right"])["why"] == two_arms.LATE
    # Nor does a tick whose length isn't a number move them.
    plan = player.controller.plan_both(
        _both((0.5, 0.35), (0.35, -0.2)), obstacles=_table()
    )
    player.controller.execute_both(plan["id"])
    player.tick(3)
    player.tick(1, dt=float("nan"))
    assert not player.controller.executing


def test_stopping_takes_no_more_than_the_move_itself(planner: JogPlanner) -> None:
    q0, q1 = rest_q().astype(np.float64), rest_q().astype(np.float64)
    q1[:7] += [0.8, 0.3, -0.5, 0.9, 0.4, 0.2, -0.6]
    path = planner.joint_trajectory(q0, q1, speed=0.6, rate=RATE, min_duration=1.0)
    rows = [q0.astype(np.float32), *path]
    own = np.asarray(rows, np.float64)[:, :7]
    limits = limits_for(0.6, 1.0)
    stop = stop_time(own, RATE, limits)
    for at in (0.3, 0.7, 1.1):
        lane = Lane(1, "left", rows, RATE, stop)
        sent = [lane.joints()]
        for k in range(int(20 * RATE)):
            if lane.done:
                break
            closed = at + stop / 2 + 0.1 if k < 5 * RATE else float("inf")
            lane.advance(1.0 / RATE, closed)
            assert lane.t <= closed + 1e-9
            sent.append(lane.joints())
        assert lane.done
        got = measure(np.asarray(sent), RATE)
        assert got["acceleration"] <= limits.acceleration * 1.02
        assert got["jerk"] <= limits.jerk * 1.1


# -- stopping -------------------------------------------------------------------------------


def test_stop_stops_both_arms_at_once(planner: JogPlanner, over: np.ndarray) -> None:
    player = _Player(planner, over)
    plan = player.controller.plan_both(
        _both((0.5, 0.35), (0.35, -0.2)), obstacles=_table()
    )
    moves = player.controller.execute_both(plan["id"])
    player.tick(60)
    here = player.q[-1].copy()
    assert player.controller.cancel()
    player.tick(20)
    np.testing.assert_array_equal(player.q[-1], here)
    for arm in ("left", "right"):
        assert player.controller.move_result(moves[arm])["status"] == "stopped"
    assert not player.controller.executing


class _Session:
    """What the guard needs of a session, with made-up pushes."""

    def __init__(self, controller: JogController) -> None:
        self.controller = controller
        self.push: dict[str, float] = {"left": 0.0, "right": 0.0}

    def cancel(self) -> bool:
        return self.controller.cancel()

    def contact_torques(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.full(7, self.push[a]) for a in ("left", "right"))  # type: ignore[return-value]


def _watch(guard: MoveGuard, player: _Player, ticks: int) -> None:
    """Tick the arms with ``guard`` looking on, as its thread does."""
    guard._clock = lambda: player.now  # noqa: SLF001
    for _ in range(ticks):
        player.tick()
        verdict = guard.tick()
        if verdict is not None:
            guard._trip(verdict)  # noqa: SLF001
            return


@pytest.mark.parametrize("touch", [False, True])
def test_a_contact_in_one_arm(
    planner: JogPlanner, over: np.ndarray, touch: bool
) -> None:
    """On the way, it stops both arms. Where the move is meant to touch (an
    arm going in on an object), it ends that arm's move and the other arm
    goes on."""
    player = _Player(planner, over)
    controller = player.controller
    session = _Session(controller)
    plan = controller.plan_both(_both((0.5, 0.35), (0.35, -0.2)), obstacles=_table())
    moves = controller.execute_both(plan["id"], speed={"left": 0.5} if touch else None)
    guards = {
        "left": MoveGuard(session, SimpleNamespace(), Watch(arm="left", touch=touch)),
        "right": MoveGuard(session, SimpleNamespace(), Watch(arm="right")),
    }
    _watch(guards["right"], player, 20)
    _watch(guards["left"], player, 20)
    assert controller.executing
    session.push["left"] = 9.0
    # The right arm's guard doesn't mind what the left arm feels.
    _watch(guards["right"], player, 20)
    assert guards["right"].verdict is None
    _watch(guards["left"], player, 60)
    assert guards["left"].verdict is not None
    assert guards["left"].verdict.kind == "contact"
    player.tick(2)
    assert controller.move_result(moves["left"])["status"] == "stopped"
    if not touch:
        assert controller.move_result(moves["right"])["status"] == "stopped"
        return
    assert controller.move_result(moves["right"]) is None
    player.finish()
    assert controller.move_result(moves["right"])["status"] == "done"
    _at(player, "right", 0.35, -0.2)


def test_holding_one_arm_where_it_is_leaves_the_other_moving(
    planner: JogPlanner, over: np.ndarray
) -> None:
    player = _Player(planner, over)
    controller = player.controller
    plan = controller.plan_beside("right", [0.35, -0.2, HIGH], DOWN, obstacles=_table())
    controller.execute_beside(plan["id"])
    player.tick(30)
    eased = controller.current_q()[:7] + 0.01
    controller.hold_arm("left", eased)
    controller.hold_arm("right", eased)  # it moves: left alone
    player.tick(5)
    np.testing.assert_allclose(controller.current_q()[:7], eased, atol=1e-6)
    player.finish()
    _at(player, "right", 0.35, -0.2)
    # After a contact the arm is eased back before its stopped move is
    # cleared away by the next tick. That holds.
    for start in ("execute", "execute_beside"):
        plan = controller.plan_beside("left", [0.5, 0.35, HIGH], DOWN)
        if start == "execute":
            plan = controller.plan("left", [0.5, 0.35, HIGH], DOWN)
        getattr(controller, start)(plan["id"])
        player.tick(30)
        controller.cancel_arm("left")
        eased = controller.current_q()[:7] - 0.01
        controller.hold_arm("left", eased)
        player.tick(3)
        np.testing.assert_allclose(controller.current_q()[:7], eased, atol=1e-6)
        back = controller.plan("left", [0.42, 0.3, HIGH], DOWN)
        controller.execute(back["id"])
        player.finish()


# -- one gripper at a time --------------------------------------------------------------------


def test_only_one_gripper_is_over_the_container(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """The left arm has the space over the container. The right arm's move
    there stops at its edge, and goes in once it is free."""
    player = _Player(planner, over)
    controller = player.controller
    box = [0.42, -0.02, 0.2]
    held = controller.reserve("left", box, 0.12, name="white box")
    plan = controller.plan_beside(
        "right", [0.42, -0.06, HIGH], DOWN, obstacles=_table()
    )
    assert plan["problem"] is None
    move = controller.execute_beside(plan["id"])
    player.tick(int(10 * RATE))
    assert controller.move_result(move["id"]) is None
    assert controller.state()["moves"]["right"]["waiting"]
    kin = player.kin
    a, b, r, hand = kin.capsules(player.q[-1][7:], "right")
    assert hand.any()
    ends = np.vstack([a[hand], b[hand]])[:, :2]
    assert np.linalg.norm(ends - box[:2], axis=1).min() > 0.12
    # The other arm can't take it meanwhile.
    with pytest.raises(JogError, match="left arm still has white box"):
        controller.reserve("right", box, 0.12, name="white box", timeout=0.05)
    held.release()
    player.finish()
    assert controller.move_result(move["id"])["status"] == "done"
    # Now the right gripper is in it: the left arm must wait for it.
    with pytest.raises(JogError, match="right arm still has"):
        controller.reserve("left", box, 0.12, timeout=0.05)
    with controller.reserve("right", box, 0.12):
        assert controller._zones  # noqa: SLF001
    assert not controller._zones  # noqa: SLF001


# -- the crossing table itself -------------------------------------------------------------------


def test_the_crossing_knows_every_pair_of_places(
    planner: JogPlanner, over: np.ndarray
) -> None:
    """For any two moments of the two moves, not only the same one: a pair
    it calls clear is at least the margin apart."""
    kin = planner.kinematics
    goal = planner.solve(over, "left", _pose(0.42, -0.1), LIFT).q
    back = planner.solve(over, "right", _pose(0.42, 0.1), LIFT).q
    share = np.linspace(0.0, 1.0, 400)[:, None]
    left = over[:7] + (goal[:7] - over[:7]) * share
    right = over[7:] + (back[7:] - over[7:]) * share
    crossing = Crossing(kin, left, right, TWO_ARM_M)
    assert crossing.bad.any() and not crossing.bad.all()
    rng = np.random.default_rng(1)
    for i, j in rng.integers(0, 399, (400, 2)):
        if crossing.close(int(i), int(j)):
            continue
        # Somewhere between these samples and the next.
        a = left[i] + (left[i + 1] - left[i]) * rng.random()
        b = right[j] + (right[j + 1] - right[j]) * rng.random()
        one = kin.batch.frames(a[None], "left", open_fingers=True)
        two = kin.batch.frames(b[None], "right", open_fingers=True)
        assert kin.batch.arm_gaps(one, two, 0.3)[0, 0] >= TWO_ARM_M - 1e-9
    # Both through the middle: no order keeps them apart and gets both there.
    rows = [over, *np.hstack([left, right]).astype(np.float32)]
    lanes = {
        arm: Lane(k, arm, rows, RATE, 1.0) for k, arm in enumerate(("left", "right"))
    }
    table = Crossing(kin, lanes["left"].own, lanes["right"].own, TWO_ARM_M)
    got = agree(lanes, table, first="left")
    assert got is None or not all(np.isfinite(list(got.finish.values())))


def test_two_arms_asking_at_once_never_both_get_the_space(
    planner: JogPlanner, over: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both arms look and find the space free before either takes it: one
    gets it, and the other waits. With both in, each would wait for the other
    to leave."""
    from almond_axol.jog import two_arms
    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.controller import JogError
    from almond_axol.jog.session import JogSession
    from tests.test_jog import _start, _wait

    session = JogSession(SimBackend("mobile"), lambda: planner, rate=100.0)
    thread, stop = _start(session)
    looked = threading.Barrier(2)
    waited: set[int] = set()
    real = two_arms.gripper_in_zone

    def look(*args):
        found = real(*args)
        if threading.get_ident() not in waited:
            waited.add(threading.get_ident())
            looked.wait(20.0)
        return found

    monkeypatch.setattr(two_arms, "gripper_in_zone", look)
    got: list[str] = []
    refused: list[str] = []

    def ask(arm: str) -> None:
        try:
            session.reserve(arm, [2.0, 0.0, 0.2], 0.12, timeout=0.5)
            got.append(arm)
        except JogError:
            refused.append(arm)

    try:
        assert _wait(lambda: session.state()["ready"], 30.0)
        workers = [
            threading.Thread(target=ask, args=(arm,)) for arm in ("left", "right")
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30.0)
        assert len(got) == 1 and len(refused) == 1
    finally:
        stop.set()
        thread.join(10)


# -- a session, with a thread per arm -----------------------------------------------------------


def test_a_thread_per_arm_on_a_running_session(
    planner: JogPlanner, over: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The way a caller uses it, against the clock: each arm goes over the
    container in turn and back to its side, on its own thread. A move whose
    surroundings changed while it was planned is planned again."""
    from almond_axol.jog import two_arms
    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.controller import JogError
    from almond_axol.jog.session import JogSession
    from tests.test_jog import _start, _wait

    # A shared test machine stalls for longer than a robot may.
    monkeypatch.setattr(two_arms, "LATE_TICK_S", 5.0)
    backend = SimBackend("mobile")
    backend.lift.raised = LIFT
    session = JogSession(backend, lambda: planner, rate=100.0, arm_speed=1.2)
    thread, stop = _start(session)
    scene = _table()
    box = [0.42, 0.0, 0.2]
    inside: list[str] = []
    problems: list[str] = []
    try:
        assert _wait(lambda: session.state()["ready"], 30.0)
        session.controller.seed_arms(np.append(over[:7], 0.5), np.append(over[7:], 0.5))

        def go(arm: str, x: float, y: float) -> None:
            for again in range(5):
                plan = session.plan_beside(arm, [x, y, HIGH], DOWN, obstacles=scene)
                if plan["problem"]:
                    raise AssertionError(f"{arm}: {plan['problem']}")
                try:
                    move = session.execute_beside(plan["id"])
                    break
                except JogError as exc:
                    if again == 4 or "Plan the move again" not in str(exc):
                        raise
            result = session.wait_move(move["id"], 60.0)
            assert result["status"] == "done", result

        def work(arm: str, side: float) -> None:
            try:
                with session.reserve(arm, box, 0.12, name="the box", timeout=90.0):
                    inside.append(arm)
                    go(arm, 0.42, side * 0.04)
                    go(arm, 0.42, side * 0.3)
                    assert inside[-1] == arm
                    inside.append(f"{arm} out")
            except BaseException as exc:  # noqa: BLE001 - told by the main thread
                problems.append(f"{arm}: {exc!r}")
                session.cancel()

        workers = [
            threading.Thread(target=work, args=args)
            for args in (("left", 1.0), ("right", -1.0))
        ]
        started = time.monotonic()
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(120.0)
        assert not problems, problems
        assert time.monotonic() - started < 120.0
        assert len(inside) == 4
        assert inside[1] == f"{inside[0]} out" and inside[3] == f"{inside[2]} out"
    finally:
        stop.set()
        thread.join(10)
