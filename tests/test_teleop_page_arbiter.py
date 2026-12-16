"""The Teleop page and the headset sharing one session (TeleopArbiter)."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.jog.backends import rest_q
from almond_axol.jog.controller import JogError
from almond_axol.jog.sim import SimJelly
from almond_axol.robot.jelly import JellyConfig
from almond_axol.teleop.page import (
    ARMS_LIMP,
    ARMS_RESETTING,
    HEADSET_DRIVING,
    MOTORS_OFF,
    TOUCH_LIMP_FACTOR,
    PagePlanConfig,
    TeleopArbiter,
)
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401

QUAT = [0.0, 0.0, 0.0, 1.0]
RATE = 200.0


class _FakePlanner:
    """Planner stand-in: solves exactly, with a straight joint-space path."""

    def __init__(self) -> None:
        from almond_axol.jog.planner import IkSolution, JogPlan

        self._solution = IkSolution
        self._plan = JogPlan

    def indices(self, arm: str) -> list[int]:
        return list(range(7)) if arm == "left" else list(range(7, 14))

    def tips(self, q: np.ndarray, *, blocking: bool = True) -> Any:
        pose = (np.zeros(3, np.float32), np.eye(3, dtype=np.float32))
        return pose, pose

    def joint_trajectory(self, q_from: np.ndarray, q_to: np.ndarray, **kw: Any) -> list:
        steps = 20
        return [q_from + (q_to - q_from) * (i + 1) / steps for i in range(steps)]

    def plan_arms(self, q_now: np.ndarray, targets: dict, **kw: Any) -> Any:
        from almond_axol.jog.planner import ArmMove

        q_to = q_now.copy()
        for arm in targets:
            q_to[self.indices(arm)[0]] += 0.2
        steps = 20
        trajectory = [q_now + (q_to - q_now) * (i + 1) / steps for i in range(steps)]
        moves = {
            arm: ArmMove(target, self._solution(q_to, target, 0.0, 0.0), [])
            for arm, target in targets.items()
        }
        return self._plan(moves, q_now.copy(), trajectory, kw["rate"])

    def preview(self, *args: Any, **kw: Any) -> Any:
        raise AssertionError("not used")


class _FakeCore:
    """The headset side's flags the arbiter reads."""

    def __init__(self) -> None:
        self.teleop_enabled = False
        self.left_enabled = False
        self.right_enabled = False
        self.is_resetting = False
        self.is_parking = False
        self.ik_paused = False
        self.seeded_seq = 0
        self.at_rest = True
        self.reset_requests = 0
        self.handover: Any = None

    def note_arms_moved(self) -> None:
        self.at_rest = False

    def request_reset(self) -> None:
        self.reset_requests += 1

    def release_hold(self) -> None:
        self.releases = getattr(self, "releases", 0) + 1


def _vr_pose() -> tuple[np.ndarray, np.ndarray]:
    q = rest_q()
    left = np.append(q[:7], 0.0).astype(np.float32)
    right = np.append(q[7:], 0.0).astype(np.float32)
    return left, right


def _arbiter(**kw: Any) -> tuple[TeleopArbiter, _FakeCore]:
    planner = _FakePlanner()
    arbiter = TeleopArbiter(lambda: planner, mode="sim", rate=RATE, **kw)
    core = _FakeCore()
    arbiter.bind(core, None)  # type: ignore[arg-type]
    arbiter.controller.start_planner()
    deadline = time.monotonic() + 5
    while not arbiter.controller.planner_ready and time.monotonic() < deadline:
        time.sleep(0.01)
    # The first tick seeds the page at the headset side's command.
    arbiter.arm_output(*_vr_pose())
    return arbiter, core


def _tick(arbiter: TeleopArbiter, n: int = 1) -> tuple[np.ndarray, np.ndarray]:
    out = None
    for _ in range(n):
        out = arbiter.arm_output(*_vr_pose())
        time.sleep(1.0 / RATE)
    assert out is not None
    return out


def _start_move(arbiter: TeleopArbiter) -> dict[str, Any]:
    plan = arbiter.plan("left", [0.3, 0.2, 0.3], QUAT)
    return arbiter.execute(plan["id"])


def test_nobody_drives_until_the_page_moves_the_arms() -> None:
    arbiter, core = _arbiter()
    assert arbiter.owner() == "none"
    left, right = _tick(arbiter)
    np.testing.assert_allclose(left, _vr_pose()[0])
    np.testing.assert_allclose(right, _vr_pose()[1])
    assert core.at_rest


def test_a_page_move_takes_the_arms_and_keeps_them_when_done() -> None:
    arbiter, core = _arbiter()
    _start_move(arbiter)
    left, _ = _tick(arbiter)
    assert arbiter.owner() == "page"
    assert not core.at_rest  # a stop now parks the arms
    assert left[0] > _vr_pose()[0][0]
    _tick(arbiter, 40)
    state = arbiter.state()
    assert state["lastExecution"]["status"] == "done"
    # Sticky: the page goes on holding its pose, not the headset's old one.
    left, _ = _tick(arbiter)
    assert left[0] == pytest.approx(_vr_pose()[0][0] + 0.2, abs=1e-5)
    assert arbiter.owner() == "page"
    assert state["owner"] == "page"


def test_a_gripper_opening_takes_the_arms_and_moves_only_the_gripper() -> None:
    arbiter, _ = _arbiter()
    start_left, start_right = _tick(arbiter)
    arbiter.set_grip("left", 1.0)
    left, right = _tick(arbiter, int(1.5 * RATE))
    assert arbiter.owner() == "page"
    assert left[7] == pytest.approx(1.0)
    np.testing.assert_allclose(left[:7], start_left[:7], atol=1e-6)
    np.testing.assert_allclose(right, start_right, atol=1e-6)


def test_the_headset_driving_refuses_page_moves_but_not_previews() -> None:
    arbiter, core = _arbiter()
    core.teleop_enabled = core.left_enabled = True
    with pytest.raises(JogError, match=HEADSET_DRIVING):
        arbiter.plan("left", [0.3, 0.2, 0.3], QUAT)
    with pytest.raises(JogError, match=HEADSET_DRIVING):
        arbiter.go_to_rest()
    with pytest.raises(JogError, match=HEADSET_DRIVING):
        arbiter.set_grip("left", 0.5)
    with pytest.raises(JogError, match=HEADSET_DRIVING):
        arbiter.hold(0.5, 0, 0, 0, arms={"left": [0, 0, 1, 0, 0, 0]})
    # The drive pad in that same hold still drives.
    assert arbiter.state()["hold"]["drive"] == [0.5, 0.0, 0.0]
    assert arbiter.owner() == "headset"
    headset = arbiter.state()["headset"]
    assert headset["engaged"] == {"left": True, "right": False}
    assert headset["owner"] == "headset"


def test_a_return_to_rest_or_a_contact_stop_refuses_page_moves() -> None:
    arbiter, core = _arbiter()
    core.is_resetting = True
    with pytest.raises(JogError, match=ARMS_RESETTING):
        arbiter.plan("left", [0.3, 0.2, 0.3], QUAT)
    core.is_resetting = False
    core.ik_paused = True
    with pytest.raises(JogError, match=ARMS_LIMP):
        arbiter.plan("left", [0.3, 0.2, 0.3], QUAT)
    # Go to rest after a contact plays the headset's guarded return.
    assert arbiter.go_to_rest() == {"id": None, "duration": 0.0}
    assert core.reset_requests == 1


class _FakeMotors:
    """The session's Motors switch (VRTeleop) as the arbiter sees it."""

    def __init__(self, *, on: bool) -> None:
        self.on = on
        self.requests: list[tuple[bool, float | None]] = []

    def motors_state(self) -> dict[str, Any]:
        return {"on": self.on, "changing": None, "error": None, "switchable": True}

    def request_motors(self, on: bool, timeout: float | None = None) -> dict:
        self.requests.append((on, timeout))
        self.on = on
        return self.motors_state()


def test_with_the_motors_off_the_page_cannot_move_the_arms() -> None:
    arbiter, core = _arbiter()
    arbiter.bind_motors(_FakeMotors(on=False))
    # The motors come first, ahead of a limp hold or a reset.
    core.ik_paused = True
    with pytest.raises(JogError, match=MOTORS_OFF):
        arbiter.plan("left", [0.3, 0.2, 0.3], QUAT)
    with pytest.raises(JogError, match=MOTORS_OFF):
        arbiter.go_to_rest()
    with pytest.raises(JogError, match=MOTORS_OFF):
        arbiter.set_grip("left", 0.5)
    with pytest.raises(JogError, match=MOTORS_OFF):
        arbiter.hold(0.5, 0, 0, 0, arms={"left": [0, 0, 1, 0, 0, 0]})
    # Go to rest did not ask the headset side for a reset either.
    assert core.reset_requests == 0
    # Jelly still drives: the drive pad in that same hold is latched.
    assert arbiter.state()["hold"]["drive"] == [0.5, 0.0, 0.0]
    assert arbiter.state()["motors"]["on"] is False


def test_the_motors_switch_goes_through_the_session() -> None:
    arbiter, _ = _arbiter()
    motors = _FakeMotors(on=False)
    arbiter.bind_motors(motors)
    cancels: list[bool] = []
    real_cancel = arbiter.cancel

    def cancel() -> bool:
        cancels.append(True)
        return real_cancel()

    arbiter.cancel = cancel  # type: ignore[method-assign]

    on = arbiter.set_motors(True, timeout=3.0)
    assert on["on"] is True
    assert cancels == []
    assert arbiter.state()["motors"]["on"] is True

    off = arbiter.set_motors(False)
    assert off["on"] is False
    # Turning off stops any page move first.
    assert cancels == [True]
    assert motors.requests[0] == (True, 3.0)
    assert motors.requests[1][0] is False


def test_without_a_motors_switch_the_motors_read_on_and_cannot_switch() -> None:
    arbiter, _ = _arbiter()
    assert arbiter.motors_state() == {
        "on": True,
        "changing": None,
        "error": None,
        "switchable": False,
    }
    assert arbiter.state()["motors"]["switchable"] is False
    with pytest.raises(JogError):
        arbiter.set_motors(False)


def test_engaging_stops_a_page_move_and_hands_over_after_the_sync() -> None:
    arbiter, core = _arbiter()
    _start_move(arbiter)
    _tick(arbiter, 5)
    core.teleop_enabled = core.right_enabled = True
    held = _tick(arbiter)
    # The page holds still where the move stopped until the headset syncs.
    again = _tick(arbiter, 3)
    np.testing.assert_array_equal(held[0], again[0])
    assert arbiter.state()["lastExecution"]["status"] == "stopped"
    assert arbiter.sync_needed()
    # The IK thread asks where to take over from: the page's pose.
    pose = arbiter.handover_pose()
    assert pose is not None
    np.testing.assert_array_equal(pose[0], held[0])
    assert arbiter.handover_pose() is None  # one handover at a time
    arbiter.handover_synced(3)
    # Until the core's output is at that pose, the page keeps the arms.
    np.testing.assert_array_equal(_tick(arbiter)[0], held[0])
    core.seeded_seq = 3
    left, _ = _tick(arbiter)
    np.testing.assert_allclose(left, _vr_pose()[0])
    assert arbiter.owner() == "headset"
    assert not arbiter.sync_needed()


def test_a_failed_sync_leaves_the_arms_with_the_page() -> None:
    arbiter, core = _arbiter()
    _start_move(arbiter)
    _tick(arbiter, 5)
    assert arbiter.handover_pose() is not None
    arbiter.handover_failed()
    assert arbiter.owner() == "page"
    # The next engage tries again.
    assert arbiter.handover_pose() is not None


def test_a_reset_with_nothing_on_the_page_passes_straight_through() -> None:
    arbiter, core = _arbiter()
    assert arbiter.handover_pose() is None
    core.is_resetting = True
    left, _ = _tick(arbiter)
    np.testing.assert_allclose(left, _vr_pose()[0])


def test_a_contact_stop_takes_the_arms_from_the_page() -> None:
    arbiter, core = _arbiter()
    _start_move(arbiter)
    _tick(arbiter, 5)
    arbiter.release_page_arms()
    assert arbiter.owner() == "none"
    left, _ = _tick(arbiter)
    np.testing.assert_allclose(left, _vr_pose()[0])


def test_a_page_move_is_watched_for_collisions_and_can_go_limp() -> None:
    """While a page or agent move runs, the control loop watches it with
    the return to rest's contact stop (a higher limit for a move meant to
    touch), and a limp request waits for the loop once."""
    arbiter, core = _arbiter()
    core.config = SimpleNamespace(reset_torque_threshold=6.0)  # type: ignore[attr-defined]
    assert arbiter.move_contact_limit() is None
    _start_move(arbiter)
    _tick(arbiter)
    assert arbiter.move_contact_limit() == 6.0
    arbiter.cancel()
    _tick(arbiter)
    assert arbiter.move_contact_limit() is None
    plan = arbiter.plan("left", [0.3, 0.25, 0.3], QUAT)
    arbiter.execute(plan["id"], speed=0.3)
    _tick(arbiter)
    assert arbiter.move_contact_limit() == pytest.approx(6.0 * TOUCH_LIMP_FACTOR)
    # The contact stop turned off: no watch.
    core.config.reset_torque_threshold = 0.0  # type: ignore[attr-defined]
    assert arbiter.move_contact_limit() is None
    assert arbiter.take_limp() is None
    arbiter.request_limp("pushed")
    assert arbiter.take_limp() == "pushed"
    assert arbiter.take_limp() is None


def test_go_to_rest_after_a_page_contact_plans_around_the_scene() -> None:
    """After a page or agent move's contact, Go to rest ends the limp hold
    where the arms are and plans the page's way to rest (around the 3D
    scene); after a headset contact it plays the headset's return."""
    arbiter, core = _arbiter()
    planned: list[Any] = []
    arbiter.controller.go_to_rest = lambda *, obstacles=None, parked=None: (  # type: ignore[method-assign]
        planned.append(obstacles) or {"id": 7, "duration": 1.0}
    )
    # A headset contact: the headset's return.
    core.ik_paused = True
    assert arbiter.go_to_rest(obstacles="scene") == {"id": None, "duration": 0.0}
    assert core.reset_requests == 1 and planned == []
    # A page or agent move's contact: the hold ends, then the page plans.
    arbiter.note_limp(True)

    def resume() -> None:
        time.sleep(0.05)
        core.ik_paused = False
        arbiter.note_limp(False)

    threading.Thread(target=resume, daemon=True).start()
    assert arbiter.go_to_rest(obstacles="scene")["id"] == 7
    assert getattr(core, "releases", 0) == 1
    assert core.reset_requests == 1 and planned == ["scene"]


def test_page_speeds_reach_the_planner() -> None:
    arbiter, _ = _arbiter(page=PagePlanConfig(arm_speed=0.3, gripper_speed=0.02))
    assert arbiter.controller._arm_speed == 0.3
    assert arbiter.controller._jog_limits.linear_speed == 0.02
    with pytest.raises(ValueError):
        PagePlanConfig(arm_speed=0).validate()


# -- the base and lift ---------------------------------------------------------


def _frame(**kw: Any) -> SimpleNamespace:
    fields = dict(
        l_stick_x=0.0,
        l_stick_y=0.0,
        r_stick_x=0.0,
        r_stick_y=0.0,
        l_stick_click=False,
        r_stick_click=False,
        reset=False,
        view="controllers",
    )
    fields.update(kw)
    return SimpleNamespace(**fields)


class _FakeAutopilot:
    def __init__(self, command: tuple[float, float, float]) -> None:
        self.command = command
        self.navigating = True
        self.messages: list[str] = []

    def base_command(self, now: float) -> tuple[float, float, float] | None:
        return self.command if self.navigating else None

    def take_over(self, message: str) -> None:
        if self.navigating:
            self.messages.append(message)
        self.navigating = False


def _run_with_jelly(body: Any, *, snap_deg: float = 0.0) -> Any:
    """Run ``body(arbiter, jelly)`` with the base loop and a simulated Jelly."""
    from almond_axol.jog.session import active_session

    config = JellyConfig(axis_snap_deg=0.0)
    jelly = SimJelly(config)
    arbiter = TeleopArbiter(
        _FakePlanner, jelly=jelly, mode="sim", has_arms=False, snap_deg=snap_deg
    )

    async def main() -> Any:
        await jelly.enable()
        try:
            async with arbiter.running():
                assert active_session() is arbiter
                return await body(arbiter, jelly)
        finally:
            await jelly.disable()

    result = asyncio.run(main())
    assert active_session() is None
    return result


async def _stream(arbiter: TeleopArbiter, seconds: float, **kw: Any) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        arbiter.headset_frame(_frame(**kw))
        await asyncio.sleep(0.02)


def test_headset_sticks_drive_a_simulated_jelly() -> None:
    async def body(arbiter: TeleopArbiter, jelly: SimJelly) -> None:
        await _stream(arbiter, 0.6, l_stick_y=1.0)
        assert abs(jelly.pose[0]) + abs(jelly.pose[1]) > 0.01
        state = arbiter.state()
        assert state["base"]["moving"]
        assert state["headset"]["view"] == "controllers"
        assert state["headset"]["poseAgeMs"] is not None
        # The headset goes quiet while driving: Jelly stops on its timeout.
        await asyncio.sleep(0.8)
        assert jelly.base.command == (0.0, 0.0, 0.0)

    _run_with_jelly(body)


def test_the_page_drive_pad_snaps_onto_an_axis_but_navigation_does_not() -> None:
    async def body(arbiter: TeleopArbiter, jelly: SimJelly) -> None:
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            arbiter.hold(1.0, 0.05, 0.0, 0)
            await asyncio.sleep(0.02)
        assert jelly._target[1] == 0.0  # snapped
        arbiter.release()
        assert arbiter.navigation_blocker() is None  # sim navigation works
        pilot = _FakeAutopilot((1.0, 0.05, 0.0))
        arbiter.set_autopilot(pilot)
        # A connected headset holding nothing keeps navigation live.
        await _stream(arbiter, 0.3)
        assert jelly._target[1] == pytest.approx(0.05)
        # A stick push takes over from navigation.
        await _stream(arbiter, 0.1, l_stick_x=1.0)
        assert pilot.messages == ["Stopped: you took over the controls."]

    _run_with_jelly(body, snap_deg=10.0)


def test_the_base_pose_reaches_the_scene_feed() -> None:
    from almond_axol.scene import feed

    feed.clear_history()

    async def body(arbiter: TeleopArbiter, jelly: SimJelly) -> None:
        jelly.set_pose(1.0, 2.0, 0.5)
        await asyncio.sleep(0.2)

    _run_with_jelly(body)
    sample = feed.latest_base()
    assert sample is not None and sample.source == "odometry"
    np.testing.assert_allclose(np.asarray(sample.T_world_base)[:2, 3], [1.0, 2.0])
    feed.clear_history()


def test_a_static_mount_publishes_a_fixed_base() -> None:
    from almond_axol.scene import feed

    feed.clear_history()
    arbiter = TeleopArbiter(_FakePlanner, mode="sim", has_arms=True)

    async def main() -> None:
        async with arbiter.running():
            await asyncio.sleep(0.15)

    asyncio.run(main())
    sample = feed.latest_base()
    assert sample is not None and sample.source == "fixed"
    feed.clear_history()


def test_a_connected_headset_with_its_map_open_keeps_navigation_going() -> None:
    # The headset's map pauses its frames while it is open. With no page
    # open, the connected headset is what keeps a drive to a goal alive.
    server = SimpleNamespace(connected=True)

    async def body(arbiter: TeleopArbiter, jelly: SimJelly) -> None:
        arbiter.bind(None, server)  # type: ignore[arg-type]
        pilot = _FakeAutopilot((1.0, 0.0, 0.0))
        arbiter.set_autopilot(pilot)
        await asyncio.sleep(0.4)  # no frames, no page
        assert pilot.navigating and pilot.messages == []
        assert jelly._target[0] == pytest.approx(1.0)
        # The headset disconnects: the wheels stop and the goal waits out
        # the grace before it is dropped.
        server.connected = False
        await asyncio.sleep(0.8)
        assert jelly.base.command == (0.0, 0.0, 0.0)
        assert pilot.navigating

    _run_with_jelly(body)


# -- a move per arm (jog/two_arms.py) ----------------------------------------------


def _start_both(arbiter: TeleopArbiter, touch: tuple[bool, bool] = (False, False)):
    """A second of motion on each arm, each its own move."""
    from almond_axol.jog.lanes import Lane

    q = arbiter.current_q()
    lanes = {}
    for k, arm in enumerate(("left", "right")):
        goal = q.copy()
        goal[7 * k] += 0.2
        share = np.linspace(0.0, 1.0, int(RATE))[:, None]
        rows = list((q + (goal - q) * share).astype(np.float32))
        lanes[arm] = Lane(500 + k, arm, rows, RATE, 0.6, touch=touch[k])
    with arbiter.controller._lock:  # noqa: SLF001
        arbiter.controller._lanes = lanes  # noqa: SLF001
    return lanes


def test_the_headset_taking_over_stops_both_arms_moves() -> None:
    arbiter, core = _arbiter()
    _start_both(arbiter)
    _tick(arbiter, 5)
    assert arbiter.owner() == "page"
    assert set(arbiter.state()["moves"]) == {"left", "right"}
    core.teleop_enabled = core.left_enabled = True
    _tick(arbiter, 3)
    assert arbiter.state()["moves"] == {}
    for move in (500, 501):
        assert arbiter.move_result(move)["status"] == "stopped"
    for ask in (
        lambda: arbiter.plan_beside("left", [0.3, 0.2, 0.3], QUAT),
        lambda: arbiter.execute_beside(1),
        lambda: arbiter.plan_both({}),
        lambda: arbiter.execute_both(1),
    ):
        with pytest.raises(JogError, match=HEADSET_DRIVING):
            ask()


def test_the_pages_stop_stops_both_arms_and_one_arm_can_stop_alone() -> None:
    arbiter, _core = _arbiter()
    _start_both(arbiter)
    _tick(arbiter, 5)
    assert arbiter.cancel_arm("left")
    _tick(arbiter, 3)
    assert arbiter.move_result(500)["status"] == "stopped"
    assert arbiter.move_result(501) is None
    assert arbiter.cancel()
    _tick(arbiter, 3)
    assert arbiter.move_result(501)["status"] == "stopped"


def test_each_arm_has_its_own_contact_limit() -> None:
    """An arm going in on an object may push harder. The arm on its way
    past may not, whatever the other one does."""
    arbiter, core = _arbiter()
    core.config = SimpleNamespace(reset_torque_threshold=6.0)  # type: ignore[attr-defined]
    assert arbiter.move_contact_limits() == (None, None)
    _start_move(arbiter)
    _tick(arbiter)
    assert arbiter.move_contact_limits() == (6.0, 6.0)
    arbiter.cancel()
    _tick(arbiter, 2)
    _start_both(arbiter, touch=(True, False))
    _tick(arbiter)
    assert arbiter.move_contact_limits() == (
        pytest.approx(6.0 * TOUCH_LIMP_FACTOR),
        6.0,
    )
    assert arbiter.move_contact_limit() == 6.0
