"""A planned move settles on its target (jog/settle.py).

The arms are impedance-controlled, so a joint can stop short of its command
(gravity model error, friction catching it as it slows). The settle reads
the joints once the arm is still and moves an offset onto the motors'
command until they reach the target, without changing the command the
planner and the page see.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from almond_axol.jog.controller import JogController
from almond_axol.jog.settle import (
    PUSHED,
    ROUNDS,
    SETTLED,
    TIMEOUT,
    Settle,
    SettleConfig,
    fade,
)

RATE = 120.0
DT = 1.0 / RATE
ELBOW = 3  # the left arm's elbow, in the (14,) joints
QUAT = [0.0, 0.0, 0.0, 1.0]


# -- the settle on its own ---------------------------------------------------------


class _Arm:
    """A joint that stops ``bias`` short of what it is sent, and sticks
    while the spring can't overcome ``band`` of friction."""

    def __init__(self, bias: np.ndarray, band: float = 0.0) -> None:
        self.bias = np.asarray(bias, np.float64)
        self.band = band
        self.q: np.ndarray | None = None

    def follow(self, sent: np.ndarray) -> np.ndarray:
        rest = np.asarray(sent, np.float64) - self.bias
        if self.q is None:
            self.q = rest.copy()
        pull = rest - self.q
        moving = np.abs(pull) > self.band
        self.q = np.where(moving, rest - np.sign(pull) * self.band, self.q)
        return self.q.copy()


def _run(settle: Settle, arm: _Arm, offset: np.ndarray, most_s: float = 10.0) -> Any:
    now = settle.started
    measured = arm.follow(settle.target + offset)
    for _ in range(int(most_s * RATE)):
        offset, ended = settle.step(now, measured, offset)
        measured = arm.follow(settle.target + offset)
        now += DT
        if ended is not None:
            return offset, ended, measured
    raise AssertionError("the settle never ended")


def test_a_joint_that_stops_short_is_brought_to_its_target() -> None:
    target = np.zeros(14)
    bias = np.zeros(14)
    bias[ELBOW] = math.radians(0.6)
    bias[1] = math.radians(-0.2)
    arm = _Arm(bias)
    settle = Settle.of_arms(["left"], target, 0.0)
    offset, ended, measured = _run(settle, arm, np.zeros(14))
    assert ended == SETTLED
    assert settle.rounds == 1
    np.testing.assert_allclose(measured[:7], target[:7], atol=math.radians(0.03))
    np.testing.assert_allclose(offset[:7], bias[:7], atol=1e-9)
    # The other arm isn't touched.
    assert not np.any(offset[7:])


def test_friction_takes_a_few_rounds() -> None:
    target = np.zeros(14)
    bias = np.zeros(14)
    bias[ELBOW] = math.radians(0.5)
    arm = _Arm(bias, band=math.radians(0.02))
    settle = Settle.of_arms(["left"], target, 0.0)
    _offset, ended, measured = _run(settle, arm, np.zeros(14))
    assert ended == SETTLED
    assert abs(measured[ELBOW]) <= math.radians(0.03)


def test_friction_wider_than_the_tolerance_stops_after_the_rounds() -> None:
    bias = np.zeros(14)
    bias[ELBOW] = math.radians(0.5)
    arm = _Arm(bias, band=math.radians(0.2))
    settle = Settle.of_arms(["left"], np.zeros(14), 0.0)
    offset, ended, _measured = _run(settle, arm, np.zeros(14))
    assert ended in (ROUNDS, SETTLED)
    assert settle.rounds <= SettleConfig().rounds
    assert np.max(np.abs(offset)) <= SettleConfig().max_offset_rad + 1e-12


def test_a_push_is_not_corrected() -> None:
    bias = np.zeros(14)
    bias[ELBOW] = math.radians(2.0)  # leaning on something
    settle = Settle.of_arms(["left"], np.zeros(14), 0.0)
    offset, ended, _measured = _run(settle, _Arm(bias), np.zeros(14))
    assert ended == PUSHED
    assert not np.any(offset)


def test_encoder_noise_does_not_hold_it_up() -> None:
    rng = np.random.default_rng(3)
    bias = _elbow_bias(0.5)
    arm = _Arm(bias)
    settle = Settle.of_arms(["left"], np.zeros(14), 0.0)
    offset, now = np.zeros(14), 0.0
    for _ in range(int(5 * RATE)):
        noise = rng.normal(0.0, math.radians(0.01), 14)
        offset, ended = settle.step(now, arm.follow(offset) + noise, offset)
        now += DT
        if ended is not None:
            break
    assert ended == SETTLED
    assert abs(offset[ELBOW] - bias[ELBOW]) < math.radians(0.03)


def test_it_waits_for_the_arm_to_stop() -> None:
    settle = Settle.of_arms(["right"], np.zeros(14), 0.0)
    offset = np.zeros(14)
    now = 0.0
    for k in range(int(3 * RATE)):
        q = np.zeros(14)
        q[7] = math.radians(0.3) * math.sin(k * DT * 10.0)  # still swinging
        offset, ended = settle.step(now, q, offset)
        assert ended is None
        now += DT
    assert not np.any(offset)
    _offset, ended = settle.step(settle.started + 100.0, np.zeros(14), offset)
    assert ended == TIMEOUT


def test_the_correction_ramps_on() -> None:
    bias = np.zeros(14)
    bias[ELBOW] = math.radians(0.6)
    arm = _Arm(bias)
    settle = Settle.of_arms(["left"], np.zeros(14), 0.0)
    offset = np.zeros(14)
    now, steps = 0.0, []
    measured = arm.follow(offset)
    for _ in range(int(2 * RATE)):
        new, _ended = settle.step(now, measured, offset)
        steps.append(abs(new[ELBOW] - offset[ELBOW]))
        offset = new
        measured = arm.follow(offset)
        now += DT
    # No tick moves the command by more than the ramp's share.
    assert max(steps) <= bias[ELBOW] * DT / SettleConfig().ramp_s * 1.01


def test_the_next_move_fades_the_offset() -> None:
    offset = np.zeros(14)
    offset[ELBOW] = math.radians(0.6)
    offset[9] = math.radians(-1.0)
    for _ in range(int(0.25 * RATE)):
        offset = fade(offset, DT)
    assert 0.0 < offset[ELBOW] < math.radians(0.6)
    for _ in range(int(0.3 * RATE)):
        offset = fade(offset, DT)
    assert not np.any(offset)


# -- in the controller -------------------------------------------------------------


class _Planner:
    """Solves exactly, on a straight joint-space path."""

    def __init__(self) -> None:
        from almond_axol.jog.planner import IkSolution, JogPlan

        self._solution = IkSolution
        self._plan = JogPlan
        # Each arm's (position, orientation) error the solve ends with.
        self.errors: dict[str, tuple[float, float]] = {}

    def indices(self, arm: str) -> list[int]:
        return list(range(7)) if arm == "left" else list(range(7, 14))

    def tips(self, q: np.ndarray, *, blocking: bool = True) -> Any:
        pose = (np.zeros(3, np.float32), np.eye(3, dtype=np.float32))
        return pose, pose

    def joint_trajectory(self, q_from: np.ndarray, q_to: np.ndarray, **kw: Any) -> list:
        steps = 30
        return [q_from + (q_to - q_from) * (i + 1) / steps for i in range(steps)]

    def plan_arms(self, q_now: np.ndarray, targets: dict, **kw: Any) -> Any:
        from almond_axol.jog.planner import ArmMove

        q_to = q_now.copy()
        for arm in targets:
            q_to[self.indices(arm)[ELBOW]] += 0.2
        steps = 60
        trajectory = [q_now + (q_to - q_now) * (i + 1) / steps for i in range(steps)]
        moves = {
            arm: ArmMove(
                target,
                self._solution(q_to, target, *self.errors.get(arm, (0.0, 0.0))),
                [],
            )
            for arm, target in targets.items()
        }
        return self._plan(moves, q_now.copy(), trajectory, kw["rate"])


class _Robot:
    """The robot: its arms stop short of what they are sent."""

    mode = "hardware"
    has_arms = True
    has_base = False

    def __init__(self, bias: np.ndarray, reports: bool = True) -> None:
        self.arm = _Arm(bias)
        self.measured: np.ndarray | None = None
        if not reports:
            self.measured_arms = None  # type: ignore[assignment]

    def lift_state(self) -> dict[str, Any]:
        return {"raised": 1.0}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None

    def send(self, left: np.ndarray, right: np.ndarray) -> None:
        self.measured = self.arm.follow(np.concatenate([left[:7], right[:7]]))

    def measured_arms(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.measured is None:
            return None
        return np.append(self.measured[:7], 0.0), np.append(self.measured[7:], 0.0)


class _Player:
    def __init__(self, robot: _Robot) -> None:
        self.robot = robot
        self.now = 0.0
        self.controller = JogController(robot, _Planner, rate=RATE)
        self.controller._build_planner()  # noqa: SLF001
        self.controller._tick_clock = lambda: self.now  # noqa: SLF001
        self.controller.seed_arms(np.zeros(8), np.zeros(8))
        self.robot.send(np.zeros(8), np.zeros(8))

    def tick(self, seconds: float) -> None:
        for _ in range(int(seconds * RATE)):
            out = self.controller.step_arms(None, DT)
            assert out is not None
            self.robot.send(*out)
            self.now += DT

    def move(self, arm: str, speed: float = 1.0) -> None:
        plan = self.controller.plan(arm, [0.4, 0.1, 0.4], QUAT)
        self.controller.execute(plan["id"], speed=speed)
        self.tick(0.1)
        assert self.controller.executing


def _elbow_bias(deg: float = 0.6) -> np.ndarray:
    bias = np.zeros(14)
    bias[ELBOW] = math.radians(deg)
    return bias


def test_a_move_ends_with_the_arm_on_its_target() -> None:
    player = _Player(_Robot(_elbow_bias()))
    player.move("left")
    player.tick(3.0)
    controller = player.controller
    target = controller.current_q()
    # The command the planner and the page see is the target ...
    assert abs(target[ELBOW] - 0.2) < 1e-6
    # ... and the arm is on it.
    measured = player.robot.measured
    assert measured is not None
    assert abs(measured[ELBOW] - target[ELBOW]) <= math.radians(0.03)
    state = controller.state()
    assert state["settle"]["active"] is False
    assert state["settle"]["last"]["status"] == SETTLED
    assert state["arms"]["left"][ELBOW] == target[ELBOW]
    # The motors get the target plus what the joint falls short by.
    sent = controller.arm_command()
    assert sent is not None
    assert abs(sent[0][ELBOW] - (target[ELBOW] + math.radians(0.6))) < 1e-5


def test_the_next_move_starts_smoothly_and_settles_again() -> None:
    player = _Player(_Robot(_elbow_bias()))
    player.move("left")
    player.tick(3.0)
    before = player.controller.arm_command()
    assert before is not None
    plan = player.controller.plan("left", [0.4, 0.1, 0.4], QUAT)
    player.controller.execute(plan["id"])
    out = player.controller.step_arms(None, DT)
    assert out is not None
    # No jump on the first tick of the next move.
    assert abs(out[0][ELBOW] - before[0][ELBOW]) < math.radians(0.2)
    player.tick(4.0)
    measured = player.robot.measured
    assert measured is not None
    assert abs(measured[ELBOW] - 0.4) <= math.radians(0.03)


def test_a_move_that_may_touch_does_not_settle() -> None:
    player = _Player(_Robot(_elbow_bias()))
    player.move("left", speed=0.5)
    player.tick(4.0)
    state = player.controller.state()
    assert state["lastExecution"]["status"] == "done"
    assert state["settle"]["last"] is None
    sent = player.controller.arm_command()
    assert sent is not None
    assert abs(sent[0][ELBOW] - player.controller.current_q()[ELBOW]) < 1e-6


def test_another_source_taking_the_arms_drops_the_offset() -> None:
    player = _Player(_Robot(_elbow_bias()))
    player.move("left")
    player.tick(3.0)
    held = player.controller.arm_command()
    assert held is not None
    # The headset takes over from where the arm is commanded.
    player.controller.follow(held[0], held[1])
    after = player.controller.arm_command()
    assert after is not None
    np.testing.assert_allclose(after[0], held[0], atol=1e-6)
    assert player.controller.current_q()[ELBOW] == after[0][ELBOW]


def test_a_robot_that_does_not_report_its_joints_does_not_settle() -> None:
    player = _Player(_Robot(_elbow_bias(), reports=False))
    player.move("left")
    player.tick(3.0)
    assert player.controller.state()["settle"]["last"] is None


def test_settling_can_be_turned_off() -> None:
    robot = _Robot(_elbow_bias())
    player = _Player(robot)
    player.controller = JogController(robot, _Planner, rate=RATE, settle=None)
    player.controller._build_planner()  # noqa: SLF001
    player.controller.seed_arms(np.zeros(8), np.zeros(8))
    player.move("left")
    player.tick(3.0)
    assert player.controller.state()["settle"]["last"] is None


def test_a_two_arm_plan_reports_the_arm_that_falls_short() -> None:
    player = _Player(_Robot(np.zeros(14)))
    planner = player.controller.planner
    assert isinstance(planner, _Planner)
    planner.errors["right"] = (0.07, 0.1)  # 7 cm short
    plan = player.controller.plan_arms(
        {"left": ([0.37, 0.1, 0.46], QUAT), "right": ([0.37, -0.1, 0.46], QUAT)}
    )
    assert plan["arms"]["left"]["reachable"] is True
    assert plan["arms"]["right"]["reachable"] is False
    assert plan["reachable"] is False
    assert plan["positionError"] == 0.07
    assert plan["orientationError"] == 0.1


def test_teleop_reads_the_motors_not_the_command() -> None:
    from types import SimpleNamespace

    from almond_axol.teleop.page import TeleopArbiter
    from almond_axol.teleop.teleop import VRTeleop

    arbiter = TeleopArbiter(_Planner, mode="hardware", rate=RATE)
    link = arbiter.controller._robot  # noqa: SLF001
    assert link.measured_arms() is None  # nothing bound: no settle
    q = np.arange(8, dtype=np.float32)
    teleop = SimpleNamespace(
        _motors_on=True,
        _robot=SimpleNamespace(
            left=SimpleNamespace(positions=q), right=SimpleNamespace(positions=-q)
        ),
    )
    read = lambda: VRTeleop.measured_arms(teleop)  # noqa: E731
    arbiter.bind_measured(read)
    left, right = link.measured_arms()
    np.testing.assert_array_equal(left, q)
    np.testing.assert_array_equal(right, -q)
    teleop._motors_on = False  # noqa: SLF001
    assert link.measured_arms() is None
    teleop._motors_on = True  # noqa: SLF001
    teleop._robot.left = SimpleNamespace(positions=np.full(8, np.nan))  # noqa: SLF001
    assert link.measured_arms() is None
    sim = TeleopArbiter(_Planner, mode="sim", rate=RATE)
    sim.bind_measured(read)
    assert sim.controller._robot.measured_arms() is None  # noqa: SLF001


def test_a_move_to_rest_or_along_a_joint_path_does_not_settle() -> None:
    from almond_axol.jog.controller import _Execution

    player = _Player(_Robot(_elbow_bias()))
    q = player.controller.current_q()
    goal = q.copy()
    goal[ELBOW] += 0.2
    trajectory = [q + (goal - q) * (i + 1) / 60 for i in range(60)]
    with player.controller._lock:  # noqa: SLF001
        player.controller._execution = _Execution(7, "left", trajectory, RATE)  # noqa: SLF001
    player.tick(3.0)
    state = player.controller.state()
    assert state["lastExecution"]["status"] == "done"
    assert state["settle"] == {"active": False, "last": None}


def test_a_settle_that_corrected_the_arm_is_logged(tmp_path) -> None:
    from almond_axol.jog.settle_log import SettleLog, read

    log = SettleLog(tmp_path / "settle.jsonl")
    calls: list[tuple] = []

    def record(target, offset, arms):
        calls.append((target, offset, arms))
        log(target, offset, arms)

    player = _Player(_Robot(_elbow_bias(0.5)))
    player.controller._settle_log = record  # noqa: SLF001
    player.move("left")
    player.tick(3.0)
    assert len(calls) == 1
    target, offset, arms = calls[0]
    assert arms == ["left"]
    assert abs(target[ELBOW] - 0.2) < 1e-6
    assert abs(offset[ELBOW] - math.radians(0.5)) < math.radians(0.05)
    log.flush()
    (row,) = read(tmp_path / "settle.jsonl")
    assert row["arms"] == ["left"] and len(row["offset"]) == 14


def test_a_move_already_on_target_is_not_logged() -> None:
    calls: list[tuple] = []
    player = _Player(_Robot(np.zeros(14)))
    player.controller._settle_log = lambda *a: calls.append(a)  # noqa: SLF001
    player.move("left")
    player.tick(3.0)
    assert player.controller.state()["settle"]["last"]["status"] == SETTLED
    assert calls == []
