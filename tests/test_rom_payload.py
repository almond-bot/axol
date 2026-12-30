"""ROM soak payload: the gripped item's mass reaches the gravity model.

A ``diag.arm-cycle`` run clamps an item in each gripper on the bus, whatever
``--joints`` selects; the ``--payload-kg`` mass (default 2 kg) is added to the
gravity model as each gripper closes. The panel renders the option as a number field from the
argparse schema, so the default and the emitted flag are part of the contract.
"""

from __future__ import annotations

import argparse
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from almond_axol.constants import ARM_JOINTS, GRIPPER_TIP_OFFSET, Joint
from almond_axol.diagnostics.rom import enable as rom
from almond_axol.robot.gravity import MAX_PAYLOAD_KG
from almond_axol.serve.commands import build_argv
from almond_axol.serve.introspect import build_argparse_schema


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    rom._add_arguments(parser)
    return parser.parse_args(argv)


def _fields(nodes: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for node in nodes:
        if node.get("kind") == "field":
            out[node["key"]] = node
        out.update(_fields(node.get("children", [])))
    return out


class PayloadArgumentTest(unittest.TestCase):
    def test_default_is_two_kg(self) -> None:
        self.assertEqual(_parse([]).payload_kg, 2.0)
        self.assertEqual(rom.DEFAULT_PAYLOAD_KG, 2.0)

    def test_value_is_parsed_as_kg(self) -> None:
        self.assertEqual(_parse(["--payload-kg", "3.5"]).payload_kg, 3.5)

    def test_check_accepts_zero_through_the_model_limit(self) -> None:
        self.assertEqual(rom.check_payload_kg(0.0), 0.0)
        self.assertEqual(rom.check_payload_kg(MAX_PAYLOAD_KG), MAX_PAYLOAD_KG)

    def test_check_refuses_out_of_range_before_bring_up(self) -> None:
        for bad in (-0.5, MAX_PAYLOAD_KG + 0.1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                rom.check_payload_kg(bad)

    def test_run_cli_passes_the_payload_to_the_run(self) -> None:
        captured: dict = {}

        async def fake_run_axol(**kwargs: object) -> None:
            captured.update(kwargs)

        with patch.object(rom, "run_axol", fake_run_axol):
            rom.run_cli(_parse(["--payload-kg", "1.5"]))
        self.assertEqual(captured["payload_kg"], 1.5)

    def test_run_cli_refuses_a_bad_payload_without_starting(self) -> None:
        run = MagicMock()
        with patch.object(rom, "run_axol", run), self.assertRaises(SystemExit):
            rom.run_cli(_parse(["--payload-kg", "9"]))
        run.assert_not_called()


class PanelFieldTest(unittest.TestCase):
    def test_panel_renders_a_number_field_defaulting_to_two_kg(self) -> None:
        schema = build_argparse_schema(rom.add_parser)
        field = _fields(schema.nodes)["payload_kg"]
        self.assertEqual(field["type"], "number")
        self.assertEqual(field["default"], 2.0)
        self.assertEqual(field["label"], "Payload kg per gripper")

    def test_panel_value_becomes_the_flag(self) -> None:
        argv = build_argv("diag.arm-cycle", {"payload_kg": 2.5})
        self.assertEqual(argv[argv.index("--payload-kg") + 1], "2.5")


class ApplyGraspPayloadTest(unittest.TestCase):
    def test_item_is_a_point_mass_at_the_fingertips(self) -> None:
        robot = MagicMock()
        rom.apply_grasp_payload(robot, "right", 2.0)
        robot.set_payload.assert_called_once_with("right", 2.0, GRIPPER_TIP_OFFSET)

    def test_zero_leaves_the_model_alone(self) -> None:
        robot = MagicMock()
        rom.apply_grasp_payload(robot, "left", 0.0)
        robot.set_payload.assert_not_called()


class _Robot:
    """Enough of ``rt.Axol`` for a run whose soak is stubbed out."""

    corrected_motors: set = set()

    def add_state_listener(self, _listener) -> None:
        pass

    def remove_state_listener(self, _listener) -> None:
        pass

    def __init__(self) -> None:
        self.limp = None
        self.payloads: list[tuple[str, float]] = []
        self.disconnected = False
        self.disabled = False

    async def enable(self) -> None:
        pass

    async def get_positions(self) -> tuple[Any, Any]:
        return np.zeros(rom.NUM_JOINTS), np.zeros(rom.NUM_JOINTS)

    async def get_torques(self) -> tuple[Any, Any]:
        torques = np.zeros(rom.NUM_JOINTS)
        torques[rom.JOINT_INDEX[Joint.GRIPPER]] = 2.0
        return torques, -torques

    async def motion_control(self, left: Any, right: Any) -> None:
        pass

    def set_payload(self, side: str, mass: float, _com: Any) -> None:
        self.payloads.append((side, mass))

    async def disconnect(self) -> None:
        self.disconnected = True

    async def disable(self) -> None:
        self.disabled = True


class GraspAnySelectionTest(unittest.IsolatedAsyncioTestCase):
    async def _run(
        self, present: set[Joint], on_bus: set[Joint], payload_kg: float = 1.5
    ) -> tuple[_Robot, list[str], dict[str, Any]]:
        robot = _Robot()
        prompts: list[str] = []
        seen: dict[str, Any] = {}

        async def probe(_channel: str, joints: Any) -> set[Joint]:
            return set(joints) & on_bus

        async def confirm(instruction: str, *_: Any) -> None:
            prompts.append(instruction)

        async def no_wait(*_: Any, **__: Any) -> None:
            pass

        async def grip(_robot: Any, left_q: Any, right_q: Any, *_: Any):
            return left_q, right_q

        async def cycle(_robot: Any, left_q: Any, right_q: Any, **kwargs: Any):
            seen.update(kwargs)
            return left_q, right_q

        async def held(*_: Any, **__: Any) -> dict[str, float]:
            return {}

        def make_axol(*, config: Any, **_: Any) -> _Robot:
            seen["config"] = config
            return robot

        with (
            patch.object(rom, "resolve_gripper", return_value="parallel"),
            patch.object(rom, "probe_bus_joints", probe),
            patch.object(rom, "Axol", make_axol),
            patch.object(rom, "sweep_unchecked", no_wait),
            patch.object(rom, "sweep_to_target", grip),
            patch.object(rom, "_confirm", confirm),
            patch.object(rom, "move_grippers", grip),
            patch.object(rom, "hold_pose", no_wait),
            patch.object(rom, "measure_grip_hold", held),
            patch.object(rom, "run_rom_cycle", cycle),
            patch("builtins.print"),
        ):
            await rom.run_axol(
                present=present,
                capture=False,
                payload_kg=payload_kg,
                duration_min=0.005,
            )
        return robot, prompts, seen

    async def test_a_joint_subset_still_grips_with_the_payload(self) -> None:
        robot, prompts, seen = await self._run({Joint.WRIST_1}, set(Joint))
        self.assertEqual(len(prompts), 2)
        self.assertEqual(robot.payloads, [("right", 1.5), ("left", 1.5)])
        self.assertFalse(seen["sweep_gripper"])
        self.assertEqual(
            seen["config"].left.gripper.torque_limit, rom.GRIPPER_TORQUE_LIMIT
        )
        # Still holding the item: stay enabled for rom.disable.
        self.assertTrue(robot.disconnected)
        self.assertFalse(robot.disabled)

    async def test_a_selected_gripper_grips_instead_of_sweeping(self) -> None:
        robot, prompts, seen = await self._run({Joint.GRIPPER}, set(Joint))
        self.assertEqual(len(prompts), 2)
        self.assertFalse(seen["sweep_gripper"])

    async def test_no_gripper_on_the_bus_skips_the_grip(self) -> None:
        robot, prompts, seen = await self._run({Joint.WRIST_1}, set(ARM_JOINTS))
        self.assertEqual(prompts, [])
        self.assertEqual(robot.payloads, [])
        self.assertTrue(robot.disabled)

    async def test_a_bench_arm_grips_but_leaves_gravity_alone(self) -> None:
        bench = {Joint.WRIST_2, Joint.WRIST_3, Joint.GRIPPER}
        robot, prompts, _ = await self._run({Joint.WRIST_2}, bench)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(robot.payloads, [])


if __name__ == "__main__":
    unittest.main()
