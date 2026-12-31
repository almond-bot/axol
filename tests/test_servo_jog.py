"""The servo through the real Teleop jog path, in real time.

A sim :class:`~almond_axol.teleop.page.TeleopArbiter` (the Teleop session
the agent drives) is ticked at 120 Hz as the Teleop control loop ticks it
(``arm_output`` once per tick), with Axol on Jelly v2's parcel gripper. The
servo drives it through :class:`~almond_axol.servo.arm.SessionArm`: the
page's gripper jog, whose Cartesian IK step moves the arm. The head camera
renders the Teleop table on its own thread (a render takes a good part of a
second: on the servo's thread it would outlast the jog's command timeout
and stop the arm once a frame), and the tracker runs on its own thread with
a segmenter that knows the true mask.

Checks: the gripper lines up over a static item; follows the item when it
is pushed mid-servo; the operator's Stop halts the arm at once; and a
headset that takes the arms stops the servo.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest

from almond_axol.cli import teleop as teleop_cli
from almond_axol.cli.config import TeleopCmdConfig
from almond_axol.servo.arm import SOURCE, SessionArm
from almond_axol.servo.control import Servo, ServoConfig, ServoTarget
from almond_axol.servo.sim import IdSegmenter
from almond_axol.servo.types import Prompt
from almond_axol.servo.worker import TrackerHandle
from almond_axol.teleop.page import TeleopArbiter
from tests.servo_sim import DOWN, RED, sim_camera

UP = np.array([0.0, 0.0, 1.0])
RATE = 120.0


def _cfg() -> TeleopCmdConfig:
    cfg = TeleopCmdConfig(sim=True)
    cfg.kinematics.robot_model = "mobile"
    cfg.kinematics.jelly_design = "v2"
    cfg.kinematics.gripper = "parcel_v2"
    cfg.kinematics.wrist_camera = "zed_x_nano"
    return cfg


class _Loop:
    """The Teleop control loop's arm side: ``arm_output`` at 120 Hz."""

    def __init__(self, arbiter: TeleopArbiter) -> None:
        self.arbiter = arbiter
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        out = self.arbiter.controller.arm_command()
        assert out is not None
        left, right = out
        period = 1.0 / RATE
        while not self._stop.is_set():
            began = time.perf_counter()
            left, right = self.arbiter.arm_output(left, right)
            time.sleep(max(0.0, period - (time.perf_counter() - began)))

    def __enter__(self) -> _Loop:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(2.0)


@pytest.fixture(scope="module")
def planner_factory():
    return teleop_cli._page_planner(_cfg())  # noqa: SLF001


@pytest.fixture
def session(planner_factory) -> Iterator[TeleopArbiter]:
    arbiter = TeleopArbiter(planner_factory, mode="sim", has_arms=True, rate=RATE)
    controller = arbiter.controller
    controller.start_planner()
    end = time.monotonic() + 60.0
    while not controller.planner_ready and time.monotonic() < end:
        time.sleep(0.02)
    assert controller.planner is not None
    yield arbiter


def _seat(arbiter: TeleopArbiter, position: np.ndarray) -> None:
    """Put the left gripper at ``position``, pointing down."""
    planner = arbiter.controller.planner
    solution = planner.solve(np.zeros(14), "left", (position, DOWN))
    assert solution.reached, solution.position_error
    q = solution.q
    arbiter.controller.seed_arms(
        np.append(q[:7], 1.0).astype(np.float32),
        np.append(q[7:], 0.0).astype(np.float32),
    )


def _servo(arbiter, camera, prompt, target, **kwargs) -> tuple[Servo, SessionArm]:
    seg = IdSegmenter(camera)
    handle = TrackerHandle(lambda: seg, mode="thread")
    arm = SessionArm(arbiter, "left")
    # The loop below ticks by the clock: on a busy machine the arm gets fewer
    # ticks, so it is given longer before it counts as slow or stalled.
    kwargs.setdefault("config", ServoConfig(timeout_s=60.0, stall_s=10.0))
    servo = Servo(arm, handle, camera, prompt, target, **kwargs)
    servo._handle = handle  # noqa: SLF001 - closed by the test
    return servo, arm


def test_jog_path_lines_up_and_follows_a_pushed_item(session: TeleopArbiter) -> None:
    camera = sim_camera(time.monotonic)
    top = camera.box_top(RED)
    _seat(session, top + [0.03, 0.03, 0.15])
    prompt = Prompt(point=camera.pixel_of(top))
    servo, arm = _servo(
        session, camera, prompt, ServoTarget(approach=UP, standoff_m=0.06)
    )

    def push() -> None:
        time.sleep(1.2)
        camera.move_box(RED, 0.0, -0.03)  # 3 cm to the robot's right

    pusher = threading.Thread(target=push, daemon=True)
    with camera.streaming(), _Loop(session):
        pusher.start()
        result = servo.run()
        pusher.join()
        tip = arm.tip()
    servo._handle.close()  # noqa: SLF001
    assert result.outcome == "done", result.message
    goal = camera.box_top(RED) + UP * 0.06
    assert np.linalg.norm(tip[0] - goal) < 0.01
    assert abs(tip[1][:, 2] @ UP) > 0.99
    assert result.shift_m > 0.02
    # Lined up and let go: the page's command source is idle.
    hold = session.controller.effective_hold(time.monotonic())
    assert hold is None or not hold.jogging


def test_jog_path_stop_halts_the_arm(session: TeleopArbiter) -> None:
    camera = sim_camera(time.monotonic)
    top = camera.box_top(RED)
    _seat(session, top + [0.0, 0.08, 0.2])
    stop = threading.Event()
    servo, arm = _servo(
        session, camera, Prompt(point=camera.pixel_of(top)),
        ServoTarget(approach=UP, standoff_m=0.03), stopped=stop.is_set,
    )  # fmt: skip
    threading.Timer(1.0, stop.set).start()
    with camera.streaming(), _Loop(session):
        result = servo.run()
        before = arm.tip()[0]
        time.sleep(0.3)
        after = arm.tip()[0]
    servo._handle.close()  # noqa: SLF001
    assert result.outcome == "stopped"
    assert np.linalg.norm(after - before) < 0.001
    assert np.linalg.norm(before - (top + UP * 0.03)) > 0.02  # it was on its way


def test_jog_path_stops_when_the_headset_takes_the_arms(session: TeleopArbiter) -> None:
    camera = sim_camera(time.monotonic)
    top = camera.box_top(RED)
    _seat(session, top + [0.0, 0.0, 0.2])

    class Headset:
        """A teleop core whose user engages after a moment."""

        teleop_enabled = False
        is_resetting = False
        is_parking = False
        ik_paused = False
        seeded_seq = 0

        def note_arms_moved(self) -> None:
            pass

    core = Headset()
    session.bind(core, None)  # type: ignore[arg-type]
    threading.Timer(0.8, lambda: setattr(core, "teleop_enabled", True)).start()
    servo, _arm = _servo(
        session, camera, Prompt(point=camera.pixel_of(top)),
        ServoTarget(approach=UP, standoff_m=0.03),
    )  # fmt: skip
    with camera.streaming(), _Loop(session):
        result = servo.run()
    servo._handle.close()  # noqa: SLF001
    assert result.outcome == "guard"
    assert "headset" in result.message.lower()
    assert SOURCE == "agent-servo"


def test_jog_path_page_stop_motion_stops_the_servo(session: TeleopArbiter) -> None:
    """The page's Stop motion (``/api/jog/cancel``) stops a servo the agent
    runs, through the runner as ``axol serve`` builds it."""
    from almond_axol.servo.runner import ServoRunner

    camera = sim_camera(time.monotonic)
    top = camera.box_top(RED)
    _seat(session, top + [0.0, 0.08, 0.2])
    seg = IdSegmenter(camera)
    runner = ServoRunner(
        None,
        factory=lambda: seg,
        mode="thread",
        source_factory=lambda slot: camera,
        contact_factory=lambda arm: None,
    )
    pressed: list[bool] = []
    threading.Timer(1.0, lambda: pressed.append(session.cancel())).start()
    with camera.streaming(), _Loop(session):
        result = runner.run(
            session, "left", "overhead", Prompt(point=camera.pixel_of(top)),
            ServoTarget(approach=UP, standoff_m=0.03), sim=True,
        )  # fmt: skip
        before = session.controller.planner.tips(session.current_q())[0][0]
        time.sleep(0.3)
        after = session.controller.planner.tips(session.current_q())[0][0]
    runner.close()
    assert pressed == [True]
    assert result.outcome == "stopped", result.message
    assert np.linalg.norm(np.asarray(after) - before) < 0.001
    # Stop hooks last only as long as the servo.
    assert session.cancel() is False
