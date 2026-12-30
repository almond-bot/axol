"""Calibrate cameras in the control panel: its form, its command line, the
steps it asks the operator for, and the board size check."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.board import (
    BOARD_SIZES,
    OTHER_SIZE,
    Board,
    BoardConfig,
    Detection,
)
from almond_axol.camera_calibration.checks import ProcedureLimits, changed_limits
from almond_axol.camera_calibration.optics import Lens
from almond_axol.cli.calibration_cameras import CameraCalibrationCmdConfig
from almond_axol.cli.config import parse
from almond_axol.serve import commands
from almond_axol.serve.introspect import Schema, restrict_schema

_LIMIT_FIELDS = (
    "pass_limits",
    "checks.max_cad_mm",
    "checks.max_cad_deg",
    "checks.arm_translation_rmse_mm",
    "checks.arm_rotation_rmse_deg",
    "checks.max_joint_offset_deg",
    "checks.max_arm_mount_deg",
    "checks.head_level_deg",
    "checks.median_px",
    "checks.p95_px",
)


class CommandTest(unittest.TestCase):
    def test_the_pass_limits_show_only_when_custom(self) -> None:
        schema = commands.get_schema("calibration.cameras")
        nodes = {n["key"]: n for n in schema.nodes}
        switch = nodes["pass_limits"]
        self.assertEqual((switch["label"], switch["type"]), ("Pass limits", "select"))
        self.assertEqual(switch["options"], ["Standard", "Custom"])
        self.assertEqual(switch["default"], "Standard")
        standard = ProcedureLimits()
        for key in _LIMIT_FIELDS[1:]:
            self.assertEqual(
                nodes[key]["showWhen"], {"key": "pass_limits", "equals": "Custom"}
            )
            # The form starts each limit at the standard value.
            self.assertEqual(
                nodes[key]["default"], getattr(standard, key.removeprefix("checks."))
            )
        self.assertEqual(nodes["checks.max_cad_mm"]["label"], "Distance from CAD (mm)")

    def test_a_custom_limit_reaches_the_command_line_and_the_switch_does_not(
        self,
    ) -> None:
        argv = commands.build_argv(
            "calibration.cameras",
            {
                "board.id": "A3-01",
                "pass_limits": "Custom",
                "checks.max_cad_mm": 35,
                "checks.arm_translation_rmse_mm": 11,
            },
        )
        self.assertEqual(
            argv,
            [
                "--board.id", "A3-01",
                "--checks.max_cad_mm", "35",
                "--checks.arm_translation_rmse_mm", "11",
            ],
        )  # fmt: skip
        cfg = parse(CameraCalibrationCmdConfig, argv)
        self.assertEqual(cfg.checks.max_cad_mm, 35)
        self.assertEqual(cfg.checks.arm_translation_rmse_mm, 11)
        self.assertEqual(cfg.checks.max_cad_deg, ProcedureLimits().max_cad_deg)

    def test_a_form_only_field_is_shown_but_never_emitted(self) -> None:
        schema = Schema(
            nodes=[{"kind": "field", "key": "a", "label": "a", "default": 1}],
            required=[],
            emit={"a": {"t": "opt", "flag": "--a"}},
        )
        out = restrict_schema(
            schema,
            {
                "mode": {"formOnly": True, "type": "select", "default": "x"},
                "a": {"showWhen": {"key": "mode", "equals": "y"}},
            },
        )
        self.assertEqual([n["key"] for n in out.nodes], ["mode", "a"])
        self.assertEqual(out.nodes[0]["type"], "select")
        self.assertEqual(list(out.emit), ["a"])
        # A real field can't be declared form-only by mistake.
        with self.assertRaises(KeyError):
            restrict_schema(schema, {"a": {"formOnly": True, "type": "number"}})

    def test_the_result_lists_the_changed_limits(self) -> None:
        self.assertEqual(changed_limits(ProcedureLimits()), {})
        changed = changed_limits(
            ProcedureLimits(max_cad_mm=35.0, arm_translation_rmse_mm=None)
        )
        self.assertEqual(
            changed,
            {
                "max_cad_mm": {"value": 35.0, "standard": 25.0},
                "arm_translation_rmse_mm": {"value": None, "standard": 10.0},
            },
        )

    def test_the_result_reads_the_board_size_check_back(self) -> None:
        from almond_axol.camera_calibration.procedure import board_size_check

        def rec(episode: dict[str, str]) -> Any:
            return SimpleNamespace(metadata={"episode": episode})

        check = {"measured_square_mm": 31.02, "square_mm": 30.0, "kept": True}
        self.assertEqual(
            board_size_check(rec({"board_size_check": json.dumps(check)})), check
        )
        self.assertIsNone(board_size_check(rec({})))
        self.assertIsNone(board_size_check(rec({"board_size_check": "not json"})))

    def test_the_form_asks_for_the_board(self) -> None:
        schema = commands.get_schema("calibration.cameras")
        nodes = {n["key"]: n for n in schema.nodes}
        self.assertEqual(
            list(nodes),
            [
                "resume",
                "board.id",
                "board.size",
                "board.squares_x",
                "board.squares_y",
                "board.square_mm",
                "board.marker_mm",
                "wall",
                "gripper",
                *_LIMIT_FIELDS,
                "web_prompts",
            ],
        )
        self.assertEqual(nodes["board.id"]["label"], "Board ID")
        # The wall step is a switch, off unless the operator turns it on.
        self.assertEqual(nodes["wall"]["label"], "Wall step")
        self.assertIs(nodes["wall"]["default"], False)
        self.assertTrue(nodes["board.id"]["required"])
        self.assertIsNone(nodes["board.id"]["default"])
        self.assertEqual(schema.required, ["board.id"])
        # The boards Almond sells or hosts, the bought one first.
        size = nodes["board.size"]
        self.assertEqual((size["label"], size["type"]), ("Board", "select"))
        self.assertEqual(size["options"], [*BOARD_SIZES, OTHER_SIZE])
        self.assertEqual(size["default"], "12 x 9 squares, 30 mm")
        # The size fields show only for a board of another size.
        for key in ("board.squares_x", "board.squares_y", "board.square_mm"):
            self.assertEqual(
                nodes[key]["showWhen"], {"key": "board.size", "equals": OTHER_SIZE}
            )
        self.assertEqual(nodes["board.square_mm"]["label"], "Square size (mm)")

    def test_other_values_never_reach_the_command_line(self) -> None:
        argv = commands.build_argv(
            "calibration.cameras",
            {
                "board.id": "LETTER-01",
                "board.size": "8 x 6 squares, 30 mm",
                "board.dictionary": "DICT_4X4_50",
                "web_prompts": True,
                "sim": True,
                "axol.kd": 3,
            },
        )
        self.assertEqual(
            argv,
            [
                "--board.id", "LETTER-01",
                "--board.size", "8 x 6 squares, 30 mm",
                "--web_prompts", "true",
            ],
        )  # fmt: skip

    def test_the_wall_step_reaches_the_command_line(self) -> None:
        argv = commands.build_argv(
            "calibration.cameras", {"board.id": "A3-01", "wall": True}
        )
        self.assertEqual(argv, ["--board.id", "A3-01", "--wall", "true"])
        self.assertTrue(parse(CameraCalibrationCmdConfig, argv).wall)
        self.assertFalse(parse(CameraCalibrationCmdConfig, argv[:2]).wall)
        # A run records the wall step only when it is on.
        self.assertFalse(robot_mod.RobotPlan().wall)

    def test_the_gripper_step_reaches_the_command_line(self) -> None:
        argv = commands.build_argv(
            "calibration.cameras", {"board.id": "A3-01", "gripper": True}
        )
        self.assertEqual(argv, ["--board.id", "A3-01", "--gripper", "true"])
        self.assertTrue(parse(CameraCalibrationCmdConfig, argv).gripper)
        # Off unless the operator turns it on.
        self.assertFalse(parse(CameraCalibrationCmdConfig, argv[:2]).gripper)
        self.assertFalse(robot_mod.RobotPlan().held)

    def test_it_is_a_calibration_card_that_owns_the_arms_and_cameras(self) -> None:
        cmd = commands.COMMANDS["calibration.cameras"]
        self.assertEqual((cmd.category, cmd.section), ("Diagnostics", "calibration"))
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

    def test_factory_card_shows_five_fields(self) -> None:
        cmd = commands.COMMANDS["tune.factory"]
        self.assertEqual((cmd.category, cmd.section), ("Diagnostics", "calibration"))
        schema = commands.get_schema("tune.factory")
        self.assertEqual(
            [node["key"] for node in schema.nodes],
            ["arms", "joints", "held_poses_only", "velocities", "hub_serial"],
        )
        # Free text, so an operator can name more than one joint.
        joints = next(node for node in schema.nodes if node["key"] == "joints")
        self.assertNotEqual(joints["type"], "select")
        self.assertEqual(
            commands.build_argv("tune.factory", {"joints": "shoulder_2 shoulder_1"}),
            ["--joints", "shoulder_2", "shoulder_1"],
        )
        self.assertEqual(
            commands.build_argv("tune.factory", {"held_poses_only": True}),
            ["--held-poses-only"],
        )
        self.assertEqual(
            commands.build_argv(
                "tune.factory",
                {"arms": "left", "velocities": "1 5", "hub_serial": "HUB", "mass": "1"},
            ),
            ["--arms", "left", "--velocities", "1", "5", "--hub-serial", "HUB"],
        )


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
        self.assertGreaterEqual(len(lines), 3)
        self.assertEqual(
            set(lines[:-1]), {"[prompt] Support both arms. [button: Turn off arms]"}
        )
        # The answer read, the panel hides the step's button.
        self.assertEqual(lines[-1], "[prompt-done]")

    def test_a_line_is_read_from_stdin(self) -> None:
        with mock.patch("sys.stdin", io.StringIO("done\n")):
            self.assertEqual(asyncio.run(robot_mod._read_line()), "done\n")


# A ZED X Mini at HD1200: 50 mm between the eyes, the right eye turned a
# little.
_LENS = Lens(
    width=1920,
    height=1200,
    k=np.array([[735.0, 0.0, 974.0], [0.0, 735.0, 609.0], [0.0, 0.0, 1.0]]),
    d=np.zeros(5),
    fisheye=False,
)


def _rot(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [a for a in range(3) if a != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


_STEREO = np.eye(4)
_STEREO[:3, :3] = _rot(1, 0.3) @ _rot(0, -0.1)
_STEREO[:3, 3] = (0.0498, 0.0001, -0.0003)


def _seen(real: Board, distance: float = 0.9) -> tuple[Detection, Detection]:
    """``real`` lying on a table, seen by both eyes from ``distance``."""
    board_in_left = np.eye(4)
    board_in_left[:3, :3] = _rot(0, -150.0) @ _rot(2, 8.0)
    w, h = real.size_m
    board_in_left[:3, 3] = (0.0, 0.0, distance)
    board_in_left[:3, 3] -= board_in_left[:3, :3] @ np.array([w / 2, h / 2, 0.0])
    pts = real.points @ board_in_left[:3, :3].T + board_in_left[:3, 3]
    in_right = (pts - _STEREO[:3, 3]) @ _STEREO[:3, :3]
    ids = np.arange(len(real.points))
    rng = np.random.default_rng(3)
    left = _LENS.project(pts) + rng.normal(0.0, 0.1, (len(ids), 2))
    right = _LENS.project(in_right) + rng.normal(0.0, 0.1, (len(ids), 2))
    # The right eye misses a few corners the left one sees.
    return (
        Detection(ids=ids, pixels=left, markers=20),
        Detection(ids=ids[3:], pixels=right[3:], markers=20),
    )


def _board(squares: tuple[int, int], square_mm: float, marker_mm: float) -> Board:
    return Board(BoardConfig(*squares, square_mm, marker_mm, id="T"))


class BoardSizeTest(unittest.TestCase):
    def test_a_board_that_matches_its_settings_measures_one(self) -> None:
        board = _board((8, 6), 32.0, 24.0)
        left, right = _seen(board)
        scale = robot_mod.measured_scale(_LENS, _LENS, _STEREO, board, left, right)
        self.assertAlmostEqual(scale, 1.0, delta=0.005)

    def test_a_smaller_board_measures_its_real_size(self) -> None:
        # 20 mm squares printed, 30 mm entered.
        left, right = _seen(_board((12, 9), 20.0, 15.0))
        entered = _board((12, 9), 30.0, 22.0)
        scale = robot_mod.measured_scale(_LENS, _LENS, _STEREO, entered, left, right)
        self.assertAlmostEqual(scale, 20.0 / 30.0, delta=0.005)

    def test_too_few_corners_in_both_eyes_is_no_measurement(self) -> None:
        board = _board((8, 6), 32.0, 24.0)
        left, right = _seen(board)
        right = Detection(ids=right.ids[:8], pixels=right.pixels[:8], markers=4)
        self.assertIsNone(
            robot_mod.measured_scale(_LENS, _LENS, _STEREO, board, left, right)
        )


class _Eye:
    def __init__(self, seen: Detection | None) -> None:
        self.lens = _LENS
        self.seen = seen

    def detection(self) -> Detection | None:
        return self.seen


def _sized_session(
    real: Board, entered: Board, right_eye: bool = True, web_prompts: bool = True
) -> tuple[Any, list[tuple[str, str]], list[str]]:
    left, right = _seen(real)
    session = object.__new__(robot_mod.RobotSession)
    session.board = entered
    session.head = _Eye(left)
    session.head_right = _Eye(right) if right_eye else None
    session.head_stereo = _STEREO
    session._size_unchecked_said = False
    session.board_size = None
    session.web_prompts = web_prompts
    asked: list[tuple[str, str]] = []
    said: list[str] = []

    async def ask(text: str, button: str = "Continue") -> None:
        asked.append((text, button))

    session.ask = ask
    session.say = said.append
    return session, asked, said


class SizeCheckTest(unittest.TestCase):
    def test_a_matching_board_carries_on(self) -> None:
        board = _board((8, 6), 32.0, 24.0)
        session, asked, _ = _sized_session(board, board)
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertEqual(asked, [])

    def test_another_size_stops_the_run(self) -> None:
        session, asked, _ = _sized_session(
            _board((12, 9), 20.0, 15.0), _board((12, 9), 30.0, 22.0)
        )
        with self.assertRaises(robot_mod.BoardSizeError) as stop:
            asyncio.run(session._check_size())
        # The stop handler shows the prompt while the arms float.
        self.assertEqual(asked, [])
        self.assertIn(
            "measure about 20 mm, but the board picked has 30 mm squares",
            stop.exception.prompt,
        )
        self.assertIn("Nothing was saved", str(stop.exception))

    def test_a_board_a_little_off_can_be_kept_after_a_ruler_check(self) -> None:
        # A 30 mm board that the head camera measures at 31 mm.
        session, asked, said = _sized_session(
            _board((8, 6), 31.0, 22.0), _board((8, 6), 30.0, 22.0)
        )
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertEqual(len(asked), 1)
        text, button = asked[0]
        self.assertEqual(button, "Keep 30 mm")
        self.assertIn("squares at about 31.0 mm", text)
        self.assertIn("all 8 squares with a ruler. If they span 240 mm", text)
        self.assertIn("press Keep 30 mm", text)
        self.assertEqual(
            (session.board_size["square_mm"], session.board_size["kept"]), (30.0, True)
        )
        self.assertAlmostEqual(
            session.board_size["measured_square_mm"], 31.0, delta=0.2
        )
        self.assertEqual(len(said), 1)
        # Kept for the rest of the run: the next placement doesn't ask again.
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertEqual(len(asked), 1)

    def test_the_terminal_step_says_which_keys_to_press(self) -> None:
        session, asked, _ = _sized_session(
            _board((8, 6), 31.0, 22.0), _board((8, 6), 30.0, 22.0), web_prompts=False
        )
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertIn("press Enter. If not, press Ctrl+C", asked[0][0])

    def test_a_matching_board_is_recorded_as_measured(self) -> None:
        board = _board((8, 6), 32.0, 24.0)
        session, _, _ = _sized_session(board, board)
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertFalse(session.board_size["kept"])
        self.assertAlmostEqual(
            session.board_size["measured_square_mm"], 32.0, delta=0.2
        )

    def test_one_eye_is_not_checked(self) -> None:
        board = _board((8, 6), 32.0, 24.0)
        session, asked, said = _sized_session(board, board, right_eye=False)
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertTrue(asyncio.run(session._check_size()))
        self.assertEqual(asked, [])
        self.assertEqual(len(said), 1)

    def test_a_board_the_right_eye_doesnt_see_is_not_found_yet(self) -> None:
        board = _board((8, 6), 32.0, 24.0)
        session, asked, _ = _sized_session(board, board)
        session.head_right = _Eye(None)
        with mock.patch.object(asyncio, "sleep", mock.AsyncMock()):
            self.assertFalse(asyncio.run(session._check_size()))
        self.assertEqual(asked, [])


class BoardPickTest(unittest.TestCase):
    def test_a_picked_board_wins_over_sizes_sent_with_it(self) -> None:
        argv = commands.build_argv(
            "calibration.cameras",
            {
                "board.id": "L",
                "board.size": "8 x 6 squares, 30 mm",
                "board.squares_x": 12,
                "board.square_mm": 32,
            },
        )
        cfg = parse(CameraCalibrationCmdConfig, argv)
        c = Board(cfg.board).config
        self.assertEqual((c.squares_x, c.square_mm), (8, 30.0))

    def test_a_picked_board_sets_its_sizes(self) -> None:
        board = Board(BoardConfig(size="8 x 6 squares, 30 mm", squares_x=12))
        c = board.config
        self.assertEqual(
            (c.squares_x, c.squares_y, c.square_mm, c.marker_mm), (8, 6, 30.0, 22.0)
        )

    def test_other_size_keeps_the_sizes_given(self) -> None:
        c = Board(
            BoardConfig(
                size=OTHER_SIZE, squares_x=8, squares_y=6, square_mm=32, marker_mm=24
            )
        ).config
        self.assertEqual((c.squares_x, c.squares_y, c.square_mm), (8, 6, 32))

    def test_no_pick_keeps_the_sizes_given(self) -> None:
        c = Board(
            BoardConfig(squares_x=8, squares_y=6, square_mm=32, marker_mm=24)
        ).config
        self.assertEqual((c.squares_x, c.square_mm), (8, 32))

    def test_an_unknown_board_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            Board(BoardConfig(size="10 x 7 squares, 25 mm"))  # type: ignore[arg-type]


class CollectConfigTest(unittest.TestCase):
    def test_the_recordings_use_the_saved_cameras(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from almond_axol.serve import runner
        from almond_axol.serve.settings import SettingsStore

        saved = {
            # A recording setting that would leave most frames undecodable.
            "values": {"recording.mcap_keyframe_interval": 30},
            "cameras": {
                "serials": {
                    "overhead": "53553582",
                    "left_arm": "308393615",
                    "right_arm": "303202487",
                },
                "stream_resolution": "SVGA",
                "record_resolution": "HD1200",
                "stream": {"overhead": "both", "left_arm": True, "right_arm": True},
                "record": {"overhead": "both", "left_arm": True, "right_arm": True},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(saved))
            with mock.patch.object(runner, "stereo_serials", return_value={53553582}):
                cfg = robot_mod.collect_config(SettingsStore(path, strict=True))
        cams = cfg.robot_config.cameras
        self.assertEqual(
            {slot: cam.serial for slot, cam in cams.items()},
            {"overhead": 53553582, "left_arm": 308393615, "right_arm": 303202487},
        )
        self.assertTrue(cams["overhead"].stereo)
        self.assertEqual(cams["overhead"].eyes, "both")
        # Recorded at the recording resolution; nothing streams.
        self.assertEqual(cfg.dataset_resolution, "HD1200")
        for cam in cams.values():
            self.assertEqual((cam.width, cam.height), (1920, 1200))
            self.assertTrue(cam.record)
            self.assertFalse(cam.stream)
        self.assertEqual(cfg.format, "mcap")
        # Every frame a keyframe, whatever the recording settings say.
        self.assertEqual(cfg.mcap_keyframe_interval, 1)


class StereoWristTest(unittest.TestCase):
    """A robot with ZED X Nano (stereo) wrist cameras on Jelly v2."""

    def _config(self, record: object) -> object:
        import tempfile

        from almond_axol.camera_calibration import robot as robot_mod
        from almond_axol.serve import runner
        from almond_axol.serve.settings import SettingsStore

        serials = {"overhead": 51000001, "left_arm": 97000002, "right_arm": 91000003}
        saved = {
            "values": {},
            "cameras": {
                "serials": {slot: str(sn) for slot, sn in serials.items()},
                "stream_resolution": "HD1200",
                # Episodes at the small size; the calibration needs the full one.
                "record_resolution": "SVGA",
                "stream": {slot: "both" for slot in serials},
                "record": {
                    "overhead": "both",
                    "left_arm": record,
                    "right_arm": record,
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(saved))
            detected = set(serials.values())
            with mock.patch.object(runner, "stereo_serials", return_value=detected):
                config = robot_mod.collect_config(SettingsStore(path, strict=True))
        config.robot_config.apply_detected_stereo(detected)
        return config

    def test_each_wrist_records_its_left_eye_under_its_plain_name(self) -> None:
        # With both eyes of the wrists saved for recording, episodes get
        # left_arm_left and left_arm_right; the calibration looks for left_arm.
        for record in ("both", "left", "right", True):
            with self.subTest(record=record):
                config = self._config(record)
                self.assertEqual(config.dataset_resolution, "HD1200")
                for cam in config.robot_config.cameras.values():
                    self.assertEqual((cam.width, cam.height), (1920, 1200))
                cams = config.robot_config.observation_cameras()
                self.assertTrue({"left_arm", "right_arm", "overhead_left"} <= set(cams))
                self.assertEqual(cams["left_arm"][1], "left")
                self.assertEqual(cams["right_arm"][1], "left")

    def test_the_camera_tools_load_the_jelly_the_robot_rides_on(self) -> None:
        from almond_axol.constants import camera_urdf_path

        def name(**options: str) -> str:
            return camera_urdf_path("mobile", gripper="parallel", **options).name

        self.assertEqual(
            name(jelly="v2", wrist_camera="zed_x_nano"), "axol_jelly_v2_nano.urdf"
        )
        self.assertEqual(name(wrist_camera="zed_x_nano"), "axol_jelly_nano.urdf")


class SavedRecordingsTest(unittest.TestCase):
    """Checking the recordings a run saved, without the robot (when the run
    ended before its checks did)."""

    def test_the_command_checks_the_folder_given(self) -> None:
        import tempfile

        from almond_axol.cli import calibration_cameras as cli

        with tempfile.TemporaryDirectory() as folder:
            result = SimpleNamespace()
            with (
                mock.patch.object(
                    robot_mod, "solve_recordings", return_value=result
                ) as solve,
                mock.patch(
                    "almond_axol.camera_calibration.procedure.report",
                    return_value=["PASS"],
                ),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                cli.main(["--recordings", folder, "--board.id", "B-1"])
            _cfg, board, given = solve.call_args.args
            self.assertEqual(str(given), folder)
            self.assertEqual(board.config.id, "B-1")
            self.assertIn("PASS", out.getvalue())

    def test_it_needs_the_board_id(self) -> None:
        from almond_axol.cli import calibration_cameras as cli

        with self.assertRaises(SystemExit) as caught:
            cli.main(["--recordings", "/nowhere"])
        self.assertIn("--board.id", str(caught.exception))

    def test_a_folder_without_both_recordings_stops(self) -> None:
        import tempfile

        cfg = parse(CameraCalibrationCmdConfig, ["--board.id", "B-1"])
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "episode_000000.mcap").write_bytes(b"")
            with self.assertRaises(robot_mod.StopRun) as caught:
                robot_mod.solve_recordings(cfg, Board(cfg.board), Path(folder))
        self.assertIn("found 1", str(caught.exception))

    def test_an_evidence_package_keeps_its_recordings(self) -> None:
        import tempfile

        from almond_axol.camera_calibration.package import store_recording

        cfg = parse(CameraCalibrationCmdConfig, ["--board.id", "B-1"])
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder, "old")
            old.mkdir()
            for label in ("A", "B"):
                Path(old, f"recording_{label}.mcap").write_bytes(label.encode())
            with mock.patch(
                "almond_axol.camera_calibration.procedure.run", return_value="done"
            ) as run:
                result = robot_mod.solve_recordings(
                    cfg,
                    Board(cfg.board),
                    old,
                    tree=object(),
                    collect=SimpleNamespace(
                        mcap_video_codec="h265", dataset_resolution="HD", fps=30
                    ),
                )
            self.assertEqual(result, "done")
            a, b = run.call_args.args
            self.assertEqual((a.name, b.name), ("recording_A.mcap", "recording_B.mcap"))
            self.assertTrue(run.call_args.kwargs["keep_recordings"])
            new = Path(folder, "new")
            new.mkdir()
            kept = store_recording(a, new, "recording_A.mcap", keep=True)
            self.assertEqual(kept.read_bytes(), b"A")
            self.assertTrue(a.is_file())
            moved = store_recording(b, new, "recording_B.mcap")
            self.assertEqual(moved.read_bytes(), b"B")
            self.assertFalse(b.exists())


if __name__ == "__main__":
    unittest.main()
