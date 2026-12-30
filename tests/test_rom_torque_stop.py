"""How the arm cycle ends when the torque check finds a wrong motor.

The setting may only be written with the motors off, and the motors may only
go off once every gripper has let go of its item.
"""

from __future__ import annotations

import asyncio
import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np

from almond_axol.constants import Joint
from almond_axol.diagnostics.rom import enable as rom
from almond_axol.diagnostics.rom.push_check import PushReading, PushSampler
from almond_axol.diagnostics.rom.torque_check import TorqueReading, TorqueSampler

BAD = [
    TorqueReading("left", Joint.SHOULDER_1, 0.55),
    TorqueReading("left", Joint.ELBOW, 1.0),
]
GOOD = [TorqueReading("left", Joint.SHOULDER_1, 0.98)]


class _Robot:
    corrected_motors: set[tuple[str, str]] = set()

    def add_state_listener(self, _listener: Any) -> None:
        pass

    def remove_state_listener(self, _listener: Any) -> None:
        pass

    def __init__(self, events: list[str]) -> None:
        self.limp = None
        self.events = events

    async def enable(self) -> None:
        pass

    async def get_positions(self) -> tuple[Any, Any]:
        return np.zeros(rom.NUM_JOINTS), np.zeros(rom.NUM_JOINTS)

    async def get_torques(self) -> tuple[Any, Any]:
        return np.zeros(rom.NUM_JOINTS), np.zeros(rom.NUM_JOINTS)

    async def motion_control(self, left: Any, right: Any) -> None:
        pass

    def set_payload(self, *_: Any) -> None:
        pass

    async def disconnect(self) -> None:
        self.events.append("left enabled")

    async def disable(self) -> None:
        self.events.append("disabled")


class TorqueStopTest(unittest.IsolatedAsyncioTestCase):
    async def _run(
        self,
        readings: list[TorqueReading],
        corrected: bool = True,
        stop_at_release: bool = False,
        pushes: list[PushReading] | None = None,
        ignore_push: bool = False,
    ) -> tuple[list[str], BaseException | None]:
        events: list[str] = []

        async def confirm(instruction: str, *_: Any) -> None:
            if "Get ready to catch" in instruction:
                if stop_at_release:
                    raise asyncio.CancelledError
                events.append("RIGHT open" if "RIGHT" in instruction else "LEFT open")

        async def grip(_robot: Any, left_q: Any, right_q: Any, *_: Any, **__: Any):
            return left_q, right_q

        async def no_wait(*_: Any, **__: Any) -> None:
            await asyncio.sleep(0)

        async def correct(got: Any, channels: Any, _kg: float) -> bool:
            events.append(f"correct {sorted(channels)}")
            self.assertEqual(got, readings)
            return corrected

        async def probe(_channel: str, joints: Any) -> set[Joint]:
            return set(joints)

        raised: BaseException | None = None
        with (
            patch.object(rom, "resolve_gripper", return_value="parallel"),
            patch.object(rom, "probe_bus_joints", probe),
            patch.object(rom, "Axol", lambda **_: _Robot(events)),
            patch.object(rom, "sweep_unchecked", no_wait),
            patch.object(rom, "sweep_to_target", grip),
            patch.object(rom, "_confirm", confirm),
            patch.object(rom, "move_grippers", grip),
            patch.object(rom, "hold_pose", no_wait),
            patch.object(rom, "measure_grip_hold", AsyncMock(return_value={})),
            patch.object(rom, "run_rom_cycle", grip),
            patch.object(rom, "correct_motors", correct),
            patch.object(TorqueSampler, "readings", lambda _self: readings),
            patch.object(PushSampler, "readings", lambda _self: pushes or []),
            patch("builtins.print") as printed,
        ):
            try:
                await rom.run_axol(
                    capture=False, duration_min=0.005, ignore_push_check=ignore_push
                )
            except (SystemExit, asyncio.CancelledError) as exc:
                raised = exc
        self.printed = [str(c.args[0]) for c in printed.call_args_list if c.args]
        return events, raised

    async def test_items_out_then_motors_off_then_the_setting(self) -> None:
        events, raised = await self._run(BAD)
        self.assertEqual(
            events,
            ["RIGHT open", "LEFT open", "disabled", "correct ['left', 'right']"],
        )
        self.assertIsInstance(raised, SystemExit)
        self.assertIn("left shoulder_1", str(raised))
        self.assertIn("run this test again to confirm", str(raised))

    async def test_an_uneven_push_ends_safely_and_names_the_correction(self) -> None:
        events, raised = await self._run(
            GOOD, pushes=[PushReading("right", Joint.SHOULDER_1, 0.3)]
        )
        self.assertEqual(events, ["RIGHT open", "LEFT open", "disabled"])
        self.assertIsInstance(raised, SystemExit)
        self.assertIn("Right shoulder_1 pushes unevenly", str(raised))
        self.assertIn("axol tune.motor --r --joint shoulder_1", str(raised))

    async def test_an_ignored_uneven_push_finishes_and_is_repeated_at_the_end(
        self,
    ) -> None:
        events, raised = await self._run(
            GOOD, pushes=[PushReading("right", Joint.SHOULDER_1, 0.3)], ignore_push=True
        )
        self.assertEqual(events, ["left enabled"])
        self.assertIsNone(raised)
        self.assertIn("The push check was ignored", self.printed[-1])
        self.assertIn("axol tune.motor --r --joint shoulder_1", self.printed[-1])

    async def test_ignoring_the_push_check_keeps_the_torque_check(self) -> None:
        _, raised = await self._run(BAD, ignore_push=True)
        self.assertIsInstance(raised, SystemExit)
        self.assertIn("left shoulder_1", str(raised))

    async def test_an_uncorrected_motor_does_not_ask_for_a_confirming_run(self) -> None:
        _, raised = await self._run(BAD, corrected=False)
        self.assertIn("Don't use the arms", str(raised))

    async def test_a_stop_while_releasing_keeps_the_grip_and_writes_nothing(
        self,
    ) -> None:
        events, raised = await self._run(BAD, stop_at_release=True)
        self.assertEqual(events, ["left enabled"])
        self.assertIsInstance(raised, asyncio.CancelledError)

    async def test_good_torque_finishes_as_before(self) -> None:
        events, raised = await self._run(GOOD)
        self.assertEqual(events, ["left enabled"])
        self.assertIsNone(raised)


if __name__ == "__main__":
    unittest.main()
