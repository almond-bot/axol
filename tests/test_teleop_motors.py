"""Teleop's Motors switch: a session that runs with the arm motors off.

The service's Teleop starts with ``start_motors`` off: it reads the arms where
they hang, keeps the IK, the page and the 3D scene on them, and turns the
motors on (then moves to rest) or off (after moving to rest) on request,
without ending the session.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from almond_axol.scene.history import MAX_JOINT_GAP_S
from almond_axol.teleop import teleop as teleop_module
from almond_axol.teleop.teleop import MOTORS_OFF_HELD, MOTORS_STAYED_ON, VRTeleop


def _arm(*degrees: float) -> np.ndarray:
    q = np.zeros(8, dtype=np.float32)
    q[: len(degrees)] = np.deg2rad(degrees)
    return q


class _Robot:
    """Axol as the switch drives it: buses open for reading, or enabled."""

    def __init__(self, *, holding: bool = False) -> None:
        self.calls: list[str] = []
        self.holding = holding
        self.positions = (_arm(), _arm())
        self.enable_error: Exception | None = None
        self.hold_after_disable = False
        # The guarded engine's hooks: this is hardware.
        self.torque_residuals = Mock()
        self.gravity_compensate = AsyncMock()
        self.reset_command_state = Mock()

    async def connect(self) -> None:
        self.calls.append("connect")

    async def enable(self) -> None:
        self.calls.append("enable")
        if self.enable_error is not None:
            raise self.enable_error
        self.holding = True

    async def disable(self) -> None:
        self.calls.append("disable")
        self.holding = self.hold_after_disable

    async def get_holding(self) -> tuple[list[bool], list[bool]]:
        return [self.holding] * 8, [False] * 8

    async def get_positions(self) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append("read")
        return self.positions


class _Core:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.resynced: list[tuple[np.ndarray, np.ndarray]] = []

    def pause_ik(self) -> None:
        self.calls.append("pause_ik")

    def resume_ik(self) -> None:
        self.calls.append("resume_ik")

    def request_reset(self) -> None:
        self.calls.append("request_reset")

    def resync_to_positions(self, left: Any, right: Any) -> None:
        self.calls.append("resync")
        self.resynced.append((left, right))

    def maybe_broadcast_joints(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def _teleop(*, start_motors: bool = False, robot: Any = None) -> VRTeleop:
    teleop = object.__new__(VRTeleop)
    teleop._config = SimpleNamespace(start_motors=start_motors)
    teleop._robot = robot if robot is not None else _Robot()
    teleop._core = _Core()
    teleop._arbiter = None
    teleop._jelly = None
    teleop._scene_warned = False
    teleop._motors_on = True
    teleop._motors_request = None
    teleop._motors_changing = None
    teleop._motors_error = None
    teleop._motors_lock = threading.Lock()
    teleop._motors_waiters = []
    teleop._motors_read_failed = False
    teleop._limp_joints = None
    teleop._limp_next_read = 0.0
    return teleop


def _arbiter() -> SimpleNamespace:
    return SimpleNamespace(
        cancel=Mock(),
        release_page_arms=Mock(),
        sync_needed=Mock(return_value=False),
        controller=SimpleNamespace(follow=Mock()),
    )


async def _switch(teleop: VRTeleop, on: bool) -> dict[str, Any]:
    """Ask from another thread, as the server does, and run the loop's tick."""
    asked = asyncio.create_task(asyncio.to_thread(teleop.request_motors, on, 5.0))
    for _ in range(200):
        if teleop._motors_request is not None:
            break
        await asyncio.sleep(0.005)
    await teleop._motors_step()
    return await asked


class TeleopMotorsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    # -- starting ------------------------------------------------------------------

    async def test_the_motorized_head_follows_the_motors_switch(self) -> None:
        """Opening the page must never power (and so turn) the head."""
        head = SimpleNamespace(enable=AsyncMock(), disable=AsyncMock(), watch=Mock())
        teleop = _teleop(start_motors=False)
        teleop._head, teleop._live = head, Mock()
        await teleop._connect_arms()
        teleop._motors_on = False
        await teleop._watch_head()
        head.enable.assert_not_awaited()
        head.watch.assert_called_once()

        with patch.object(teleop_module, "enable_or_warn", AsyncMock()) as start:
            await _switch(teleop, True)
        self.assertTrue(teleop._motors_on)
        start.assert_awaited_once_with(head)

    async def test_a_motors_off_start_only_opens_the_buses(self) -> None:
        teleop = _teleop(start_motors=False)

        motors_off = await teleop._connect_arms()

        assert motors_off is True
        assert teleop._robot.calls == ["connect"]

    async def test_motors_found_holding_are_taken_over_as_on(self) -> None:
        teleop = _teleop(start_motors=False, robot=_Robot(holding=True))

        motors_off = await teleop._connect_arms()

        assert motors_off is False
        assert teleop._robot.calls == ["connect", "enable"]
        # On, but held where they are: nothing moves until the switch.
        assert teleop._motors_held is True
        assert teleop.motors_state()["on"] is True

    async def test_a_default_start_is_never_held(self) -> None:
        teleop = _teleop(start_motors=True, robot=_Robot(holding=True))
        teleop._motors_held = True

        await teleop._connect_arms()

        assert teleop._motors_held is False

    async def test_the_default_start_turns_the_motors_on(self) -> None:
        teleop = _teleop(start_motors=True)

        assert await teleop._connect_arms() is False
        assert teleop._robot.calls == ["enable"]

    async def test_the_simulator_always_starts_with_its_motors_on(self) -> None:
        sim = SimpleNamespace(enable=AsyncMock(), calls=[])
        teleop = _teleop(start_motors=False, robot=sim)

        assert await teleop._connect_arms() is False
        sim.enable.assert_awaited_once()
        state = teleop.request_motors(False, 0.1)
        assert state["on"] is True
        assert state["switchable"] is False
        assert state["error"] == "The simulator's motors are always on."

    async def test_a_motors_off_session_reads_off(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False

        assert teleop.motors_state() == {
            "on": False,
            "changing": None,
            "error": None,
            "switchable": True,
        }

    # -- turning the motors on -------------------------------------------------------

    async def test_turning_on_enables_then_moves_the_arms_to_rest(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False
        teleop._arbiter = _arbiter()

        state = await _switch(teleop, True)

        assert state["on"] is True
        assert state["error"] is None
        assert "enable" in teleop._robot.calls
        # Hold where the arms are, then plan the return to rest from there.
        assert teleop._core.calls == ["resync", "request_reset", "resume_ik"]
        teleop._arbiter.release_page_arms.assert_called_once()
        assert teleop._motors_request is None

    async def test_arms_far_from_zero_keep_the_motors_off(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False
        teleop._robot.positions = (_arm(90, 0, 0, 0), _arm())

        state = await _switch(teleop, True)

        assert state["on"] is False
        assert state["error"]
        assert "enable" not in teleop._robot.calls
        assert teleop._core.calls == []

    async def test_a_failed_enable_reports_and_goes_on_reading(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False
        teleop._robot.enable_error = RuntimeError("left elbow did not answer")

        state = await _switch(teleop, True)

        assert state["on"] is False
        assert "left elbow did not answer" in state["error"]
        assert teleop._robot.calls[-2:] == ["enable", "connect"]

    async def test_turning_on_held_motors_moves_the_arms_to_rest(self) -> None:
        teleop = _teleop()
        teleop._motors_held = True
        teleop._arbiter = _arbiter()

        state = await _switch(teleop, True)

        assert state["on"] is True
        assert state["error"] is None
        assert teleop._motors_held is False
        # Already enabled: only the move to rest and the IK are started.
        assert "enable" not in teleop._robot.calls
        assert teleop._core.calls == ["resync", "request_reset", "resume_ik"]
        teleop._arbiter.release_page_arms.assert_called_once()

    async def test_held_arms_far_from_zero_stay_held(self) -> None:
        teleop = _teleop()
        teleop._motors_held = True
        teleop._robot.positions = (_arm(90, 0, 0, 0), _arm())

        state = await _switch(teleop, True)

        assert state["on"] is True
        assert state["error"]
        assert teleop._motors_held is True
        assert teleop._core.calls == []

    # -- turning the motors off ------------------------------------------------------

    async def test_turning_held_motors_off_parks_with_the_ik_running(self) -> None:
        teleop = _teleop()
        teleop._motors_held = True
        order: list[str] = []

        async def park() -> bool:
            order.append("park")
            assert teleop._core.calls == ["resume_ik"]
            return False

        teleop._park_arms = park  # type: ignore[method-assign]

        state = await _switch(teleop, False)

        assert state["on"] is False
        assert order == ["park"]
        assert teleop._motors_held is False
        assert teleop._robot.calls[:2] == ["disable", "connect"]

    async def test_turning_off_parks_then_disables_and_reads_on(self) -> None:
        teleop = _teleop()
        teleop._arbiter = _arbiter()
        order: list[str] = []

        async def park() -> bool:
            order.append("park")
            return False

        teleop._park_arms = park  # type: ignore[method-assign]

        state = await _switch(teleop, False)

        assert state["on"] is False
        assert state["error"] is None
        teleop._arbiter.cancel.assert_called_once()
        assert order == ["park"]
        assert teleop._robot.calls[:2] == ["disable", "connect"]
        assert teleop._core.calls == ["pause_ik", "resync"]
        # The page lets go of the arms only once the motors are off: the
        # park takes them over from the pose it holds.
        teleop._arbiter.release_page_arms.assert_called_once()

    async def test_a_page_holding_the_arms_marks_them_away_from_rest(self) -> None:
        teleop = _teleop()
        teleop._arbiter = _arbiter()
        teleop._arbiter.sync_needed.return_value = True
        released: list[bool] = []

        async def park() -> bool:
            released.append(teleop._arbiter.release_page_arms.called)
            return True  # stopped early: the motors stay on

        teleop._park_arms = park  # type: ignore[method-assign]
        moved = Mock()
        teleop._core.note_arms_moved = moved

        state = await _switch(teleop, False)

        moved.assert_called_once()
        assert released == [False]
        assert state["on"] is True
        teleop._arbiter.release_page_arms.assert_not_called()

    async def test_a_park_that_stops_early_keeps_the_motors_on(self) -> None:
        teleop = _teleop()
        teleop._park_arms = AsyncMock(return_value=True)  # type: ignore[method-assign]

        state = await _switch(teleop, False)

        assert state["on"] is True
        assert state["error"] == MOTORS_OFF_HELD
        assert "disable" not in teleop._robot.calls

    async def test_motors_still_holding_after_the_disable_are_taken_over(self) -> None:
        teleop = _teleop()
        teleop._park_arms = AsyncMock(return_value=False)  # type: ignore[method-assign]
        teleop._robot.hold_after_disable = True

        state = await _switch(teleop, False)

        assert state["on"] is True
        assert state["error"] == MOTORS_STAYED_ON
        assert teleop._robot.calls[:3] == ["disable", "connect", "enable"]

    async def test_a_request_for_the_state_it_is_in_returns_at_once(self) -> None:
        teleop = _teleop()

        state = await _switch(teleop, True)

        assert state["on"] is True
        assert teleop._robot.calls == []

    async def test_the_park_and_the_stop_prompt_skip_motors_that_are_off(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False

        assert await teleop._park_arms() is False
        assert teleop._arms_away_from_rest() is False

    # -- with the motors off ---------------------------------------------------------

    async def test_with_the_motors_off_the_loop_follows_the_arms(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False
        teleop._arbiter = _arbiter()
        teleop._robot.positions = (_arm(10), _arm(-10))

        with patch("almond_axol.scene.feed.publish_joints") as publish:
            spent = await teleop._motors_step()

        assert spent is True
        assert teleop._core.calls == ["resync"]
        teleop._arbiter.controller.follow.assert_called_once()
        publish.assert_called_once()

    async def test_with_the_motors_on_the_loop_commands_as_usual(self) -> None:
        teleop = _teleop()

        assert await teleop._motors_step() is False
        assert teleop._robot.calls == []

    async def test_a_failed_read_is_retried_without_stopping_the_loop(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False
        teleop._robot.get_positions = AsyncMock(side_effect=OSError("bus down"))

        assert await teleop._motors_step() is True
        assert teleop._motors_read_failed is True
        assert teleop._core.calls == []

    async def test_with_the_motors_off_the_scene_gets_joints_often_enough(self) -> None:
        # The scene's joint history needs a sample at least every
        # MAX_JOINT_GAP_S; the bus is read at a lower rate, so the loop
        # republishes the last reading in between.
        assert teleop_module._MOTORS_OFF_TICK_S < MAX_JOINT_GAP_S
        teleop = _teleop()
        teleop._motors_on = False
        clock = [100.0]
        published: list[float] = []

        def publish(*_args: Any, **_kwargs: Any) -> None:
            published.append(clock[0])

        fake_time = SimpleNamespace(perf_counter=lambda: clock[0])
        with (
            patch.object(teleop_module, "time", fake_time),
            patch.object(teleop_module, "_MOTORS_OFF_TICK_S", 0.0),
            patch("almond_axol.scene.feed.publish_joints", side_effect=publish),
            patch("almond_axol.scene.feed.now", side_effect=lambda: clock[0]),
        ):
            for _ in range(60):
                await teleop._motors_step()
                clock[0] += 0.01

        reads = teleop._robot.calls.count("read")
        assert len(published) == 60
        gaps = np.diff(published)
        assert gaps.max() <= MAX_JOINT_GAP_S + 1e-9
        # The bus itself is read at _MOTORS_OFF_READ_HZ, not every tick.
        expected = 0.6 * teleop_module._MOTORS_OFF_READ_HZ
        assert expected - 2 <= reads <= expected + 2

    async def test_a_waiting_request_is_released_when_the_loop_ends(self) -> None:
        teleop = _teleop()
        teleop._motors_on = False
        done = threading.Event()

        def ask() -> None:
            teleop.request_motors(True, 5.0)
            done.set()

        thread = threading.Thread(target=ask, daemon=True)
        thread.start()
        for _ in range(200):
            if teleop._motors_waiters:
                break
            await asyncio.sleep(0.005)
        teleop._motors_done()
        thread.join(1.0)

        assert done.is_set()


class _HeldCore(_Core):
    """The core as enable() drives it after the IK worker is up."""

    def __init__(self) -> None:
        super().__init__()
        self.trajectories: list[Any] = []

    def set_initial_grips(self, *_args: Any) -> None:
        pass

    def set_solution(self, *_args: Any) -> None:
        pass

    def seed_filters(self, *_args: Any) -> None:
        pass

    def prepare_haptics(self) -> None:
        pass

    def set_startup_trajectory(self, trajectory: Any) -> None:
        self.calls.append("startup_trajectory")
        self.trajectories.append(trajectory)


class _HeldRobot(_Robot):
    """Axol on hardware with its guarded engine and a disconnect that holds."""

    def __init__(self, *, holding: bool, positions: Any) -> None:
        super().__init__(holding=holding)
        self.positions = positions

    async def disconnect(self) -> None:
        self.calls.append("disconnect")


def _enable_teleop(robot: _HeldRobot) -> VRTeleop:
    """A motors-off session with the VR server, IK worker and loop faked."""
    teleop = _teleop(start_motors=False, robot=robot)
    teleop._config = SimpleNamespace(start_motors=False, park_to_zero=False)
    teleop._core = _HeldCore()
    teleop._vr_server = SimpleNamespace(enable=AsyncMock(), disable=AsyncMock())
    teleop._vr_thread = None
    teleop._vr_loop = None
    teleop._vr_stop = threading.Event()
    teleop._vr_ready = threading.Event()
    teleop._vr_start_error = None
    teleop._vr_cleanup_error = None
    teleop._ik_thread = None
    teleop._ik_stop = threading.Event()
    teleop._parent_conn = None
    teleop._ik_process = None
    teleop._kinematics_config = None
    teleop._live = SimpleNamespace(announce=Mock(), apply=Mock())
    teleop._ik_loop = lambda: None  # type: ignore[method-assign]
    return teleop


class HeldMotorsStartTest(unittest.IsolatedAsyncioTestCase):
    """A motors-off start that finds the motors holding never moves the arms."""

    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    async def _enable(self, teleop: VRTeleop) -> None:
        ctx = SimpleNamespace(
            Pipe=lambda: (Mock(), Mock()),
            Process=lambda **_kwargs: Mock(pid=1),
        )
        ready = ("ready", np.zeros(14), list(range(7)), list(range(7, 14)), ["traj"])
        try:
            with (
                patch.object(
                    teleop_module.multiprocessing, "get_context", return_value=ctx
                ),
                patch.object(teleop_module, "wait_for_ik_ready", return_value=ready),
            ):
                async with asyncio.timeout(5.0):
                    await teleop.enable()
        finally:
            teleop._vr_stop.set()
            if teleop._vr_thread is not None:
                teleop._vr_thread.join(2.0)
            if teleop._ik_thread is not None:
                teleop._ik_thread.join(2.0)

    async def test_held_arms_near_zero_get_no_startup_trajectory(self) -> None:
        # Within the start-pose tolerance a motors-on start would play the
        # trajectory to rest: a motors-off start must not.
        robot = _HeldRobot(holding=True, positions=(_arm(5, 0, 0, 10), _arm(-5)))
        teleop = _enable_teleop(robot)

        await self._enable(teleop)

        assert teleop._core.trajectories == []
        assert "startup_trajectory" not in teleop._core.calls
        assert teleop._core.calls[-2:] == ["pause_ik", "resync"]
        assert teleop._motors_held is True
        assert teleop.motors_state()["on"] is True
        assert robot.calls[:2] == ["connect", "enable"]

    async def test_held_arms_far_from_zero_start_without_a_refusal(self) -> None:
        # The motors-on start refuses this pose (and the keeper would retry
        # it forever); held in place, the session starts and stays up.
        robot = _HeldRobot(holding=True, positions=(_arm(90, 0, 0, 60), _arm(-90)))
        teleop = _enable_teleop(robot)

        await self._enable(teleop)

        assert teleop._core.trajectories == []
        assert teleop._motors_held is True
        assert not getattr(teleop, "_hold_on_disable", False)

    async def test_limp_arms_still_start_with_the_motors_off(self) -> None:
        robot = _HeldRobot(holding=False, positions=(_arm(5), _arm()))
        teleop = _enable_teleop(robot)

        await self._enable(teleop)

        assert teleop._core.trajectories == []
        assert teleop._motors_on is False
        assert teleop._motors_held is False
        assert "enable" not in robot.calls

    async def test_a_plain_stop_leaves_held_arms_holding(self) -> None:
        robot = _HeldRobot(holding=True, positions=(_arm(30), _arm()))
        teleop = _teleop(robot=robot)
        teleop._motors_held = True
        teleop._park_arms = AsyncMock(return_value=False)  # type: ignore[method-assign]
        teleop._ik_thread = None
        teleop._vr_thread = None
        teleop._parent_conn = None
        teleop._ik_process = None

        with patch.object(
            teleop_module, "take_requested_stop_choice", return_value=None
        ):
            await teleop._disable()

        assert "disconnect" in robot.calls
        assert "disable" not in robot.calls
        teleop._park_arms.assert_not_awaited()

    async def test_a_stop_that_chose_rest_parks_held_arms(self) -> None:
        robot = _HeldRobot(holding=True, positions=(_arm(30), _arm()))
        teleop = _teleop(robot=robot)
        teleop._motors_held = True
        teleop._park_arms = AsyncMock(return_value=False)  # type: ignore[method-assign]
        teleop._ik_thread = None
        teleop._vr_thread = None
        teleop._parent_conn = None
        teleop._ik_process = None

        with patch.object(
            teleop_module, "take_requested_stop_choice", return_value="rest"
        ):
            await teleop._disable()

        teleop._park_arms.assert_awaited_once()
        assert teleop._core.calls == ["resume_ik"]
        assert "disable" in robot.calls


if __name__ == "__main__":
    unittest.main()
