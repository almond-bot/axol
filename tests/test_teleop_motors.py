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

    # -- turning the motors off ------------------------------------------------------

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


if __name__ == "__main__":
    unittest.main()
