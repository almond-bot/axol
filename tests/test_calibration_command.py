"""Calibrate cameras in the control panel: its form, its command line, and the
steps it asks the operator for."""

from __future__ import annotations

import asyncio
import contextlib
import io
import unittest
from typing import Any
from unittest import mock

from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.serve import commands
from almond_axol.serve.introspect import Schema, restrict_schema


class CommandTest(unittest.TestCase):
    def test_the_form_asks_only_for_the_board_id(self) -> None:
        schema = commands.get_schema("calibration.cameras")
        self.assertEqual([n["key"] for n in schema.nodes], ["board.id", "web_prompts"])
        board = schema.nodes[0]
        self.assertEqual(board["label"], "Board ID")
        self.assertTrue(board["required"])
        self.assertIsNone(board["default"])
        self.assertEqual(schema.required, ["board.id"])

    def test_other_values_never_reach_the_command_line(self) -> None:
        argv = commands.build_argv(
            "calibration.cameras",
            {"board.id": "CB-0042", "web_prompts": True, "sim": True, "axol.kd": 3},
        )
        self.assertEqual(argv, ["--board.id", "CB-0042", "--web_prompts", "true"])

    def test_it_is_a_diagnostics_test_that_owns_the_arms_and_cameras(self) -> None:
        cmd = commands.COMMANDS["calibration.cameras"]
        self.assertEqual((cmd.category, cmd.section), ("Diagnostics", "test"))
        self.assertFalse(cmd.is_operation)
        self.assertTrue(cmd.uses_can_bus and cmd.drives_motors)
        self.assertTrue(cmd.uses_cameras and cmd.requires_cameras)
        self.assertEqual(cmd.hardware_profiles, ("axol",))

    def test_restrict_schema_refuses_an_unknown_key(self) -> None:
        schema = Schema(
            nodes=[{"kind": "field", "key": "a", "label": "a", "default": 1}],
            required=[],
            emit={"a": {"t": "opt", "flag": "--a"}},
        )
        with self.assertRaises(KeyError):
            restrict_schema(schema, {"b": {}})

    def test_form_fields_are_for_draccus_commands(self) -> None:
        with self.assertRaises(ValueError):
            commands.CommandDef(
                "x", "x", "X", "", "Diagnostics", "argparse", lambda: None,
                form_fields={"a": {}},
            )  # fmt: skip


def _session(web: bool) -> Any:
    session = object.__new__(robot_mod.RobotSession)
    session.web_prompts = web
    return session


class PromptTest(unittest.TestCase):
    def test_the_terminal_asks_for_enter(self) -> None:
        asked: list[str] = []

        async def ask(prompt: str) -> str:
            asked.append(prompt)
            return "\n"

        with mock.patch.object(robot_mod, "_ask", ask):
            asyncio.run(_session(False).ask("Hold the board up.", button="Start"))
        self.assertEqual(asked, ["Hold the board up. Press Enter to start. "])

    def test_the_panel_gets_the_step_with_its_button_until_it_is_answered(
        self,
    ) -> None:
        async def read(prompt: str = "") -> str:
            await asyncio.sleep(0.05)
            return "\n"

        out = io.StringIO()
        with (
            mock.patch.object(robot_mod, "_read_line", read),
            mock.patch.object(robot_mod, "_PROMPT_REPEAT_S", 0.01),
            contextlib.redirect_stdout(out),
        ):
            asyncio.run(
                _session(True).ask("Support both arms.", button="Turn off arms")
            )
        lines = out.getvalue().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        self.assertEqual(
            set(lines), {"[prompt] Support both arms. [button: Turn off arms]"}
        )

    def test_a_line_is_read_from_stdin(self) -> None:
        with mock.patch("sys.stdin", io.StringIO("done\n")):
            self.assertEqual(asyncio.run(robot_mod._read_line()), "done\n")


if __name__ == "__main__":
    unittest.main()
