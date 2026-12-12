"""Arm cycle release: open only the grippers on the bus, never drop an item.

Any arm cycle on an arm with a gripper ends holding the item, so the release
must work on partial arms and on an arm without a gripper. It brings up only
the motors that answer, opens only grippers that exist, and turns the motors
off only once every gripper is open.
"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

from almond_axol.constants import ARM_JOINTS, Joint
from almond_axol.diagnostics.rom import disable as release


class _Arm:
    def __init__(self, joints: set[Joint]) -> None:
        self.motors = {j: object() for j in joints}


class _Hardware:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        left = kwargs["left_joints"]
        right = kwargs["right_joints"]
        self.left = None if kwargs["left_channel"] is None else _Arm(set(left))
        self.right = None if kwargs["right_channel"] is None else _Arm(set(right))
        self.disabled = False
        self.disconnected = False

    async def connect(self) -> None:
        pass

    async def disable(self) -> None:
        self.disabled = True

    async def disconnect(self) -> None:
        self.disconnected = True


class ReleaseTest(unittest.IsolatedAsyncioTestCase):
    async def _run(
        self,
        buses: dict[str, set[Joint]],
        fail: set[str] = frozenset(),
        **kwargs: Any,
    ) -> tuple[_Hardware, list[str]]:
        made: list[_Hardware] = []
        opened: list[str] = []

        async def probe(channel: str, _joints: Any) -> set[Joint]:
            return buses[channel]

        async def open_gripper(_arm: Any, side: str) -> None:
            if side.lower() in fail:
                raise RuntimeError("no reply")
            opened.append(side.lower())

        def hardware(**kw: Any) -> _Hardware:
            made.append(_Hardware(**kw))
            return made[-1]

        with (
            patch.object(release, "probe_bus_joints", probe),
            patch.object(release, "AxolHardware", hardware),
            patch.object(release, "open_gripper", open_gripper),
            patch("builtins.input", lambda *_: ""),
            patch("builtins.print"),
        ):
            await release.run(
                no_left=kwargs.get("no_left", False),
                no_right=kwargs.get("no_right", False),
                left_channel="l",
                right_channel="r",
            )
        return made[0], opened

    async def test_full_robot_opens_both_then_disables(self) -> None:
        hw, opened = await self._run({"l": set(Joint), "r": set(Joint)})
        self.assertEqual(opened, ["right", "left"])
        self.assertTrue(hw.disabled)

    async def test_only_answering_motors_are_brought_up(self) -> None:
        bench = {Joint.WRIST_2, Joint.WRIST_3, Joint.GRIPPER}
        hw, opened = await self._run({"l": bench, "r": set(Joint)})
        self.assertEqual(hw.kwargs["left_joints"], bench)
        self.assertEqual(opened, ["right", "left"])
        self.assertTrue(hw.disabled)

    async def test_an_arm_without_a_gripper_is_skipped(self) -> None:
        hw, opened = await self._run({"l": set(Joint), "r": set(ARM_JOINTS)})
        self.assertEqual(opened, ["left"])
        self.assertTrue(hw.disabled)

    async def test_a_failed_open_keeps_the_other_grip(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            await self._run({"l": set(Joint), "r": set(Joint)}, fail={"right"})
        self.assertIn("right gripper did not open", str(ctx.exception))

    async def test_a_failed_open_leaves_the_motors_enabled(self) -> None:
        made: list[_Hardware] = []
        real = _Hardware

        def capture(**kw: Any) -> _Hardware:
            made.append(real(**kw))
            return made[-1]

        async def probe(_channel: str, _joints: Any) -> set[Joint]:
            return set(Joint)

        async def open_gripper(_arm: Any, side: str) -> None:
            if side == "RIGHT":
                raise RuntimeError("no reply")

        with (
            patch.object(release, "probe_bus_joints", probe),
            patch.object(release, "AxolHardware", capture),
            patch.object(release, "open_gripper", open_gripper),
            patch("builtins.input", lambda *_: ""),
            patch("builtins.print"),
            self.assertRaises(SystemExit),
        ):
            await release.run(no_left=False, no_right=False)
        self.assertFalse(made[0].disabled)
        self.assertTrue(made[0].disconnected)

    async def test_an_empty_bus_fails_before_anything_is_opened(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            await self._run({"l": set(), "r": set(Joint)})
        self.assertIn("--no-left", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
