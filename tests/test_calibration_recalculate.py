"""Calculating a camera calibration again from the recordings it saved: which
calibrations are offered, what is carried over, and what stays in use."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.camera_calibration import file as calibration_file
from almond_axol.camera_calibration import procedure, saved
from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.checks import Outcome
from almond_axol.cli import calibration_cameras_recalculate as cli
from almond_axol.serve import commands


def _package(
    packages: Path,
    calibration_id: str,
    *,
    at: str = "2026-12-19T14:00:00Z",
    sha: str = "a",
    made: float = 0.0,
    result: str = "PASS",
    robot: str = "HUB1",
    due: str = "",
    board: str = "CB-1",
    recordings: str = "AB",
) -> Path:
    folder = packages / calibration_id
    folder.mkdir(parents=True)
    for label in recordings:
        (folder / f"recording_{label}.mcap").write_bytes(label.encode())
    doc = {
        "format": "almond-camera-calibration-package",
        "result": result,
        "identity": {
            "robot_serial": robot,
            "calibration_id": calibration_id,
            "calibrated_at": at,
            "due_at": due,
            "board": {
                "id": board,
                "squares": [8, 6],
                "square_mm": 29.7,
                "marker_mm": 21.8,
                "dictionary": "DICT_5X5_100",
            },
            "image_mode_setting": "HD1200 30 fps h265",
        },
        "recordings": {"A": {"sha256": f"{sha}-A"}, "B": {"sha256": f"{sha}-B"}},
    }
    path = folder / "package.json"
    path.write_text(json.dumps(doc))
    os.utime(path, (made, made))
    return folder


class _Folder(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.packages = self.root / "packages"
        self.packages.mkdir()


class ListTest(_Folder):
    def _ids(self, robot: str = "HUB1") -> list[str]:
        return [s.calibration_id for s in saved.listed(self.packages, robot)]

    def test_the_last_measured_comes_first(self) -> None:
        _package(self.packages, "new", at="2026-12-20T10:00:00Z", sha="n", made=2)
        _package(self.packages, "old", at="2026-12-10T10:00:00Z", sha="o", made=1)
        self.assertEqual(self._ids(), ["new", "old"])
        self.assertEqual(saved.find(self.packages, "HUB1").calibration_id, "new")

    def test_recordings_are_listed_once_and_keep_their_date(self) -> None:
        # "again" was calculated from old's recordings after "new" was made.
        _package(self.packages, "old", at="2026-12-10T10:00:00Z", sha="o", made=1)
        _package(self.packages, "new", at="2026-12-20T10:00:00Z", sha="n", made=2)
        _package(
            self.packages,
            "again",
            at="2026-12-30T10:00:00Z",
            sha="o",
            made=3,
            board="CB-2",
        )
        self.assertEqual(self._ids(), ["new", "again"])
        again = saved.listed(self.packages, "HUB1")[1]
        self.assertEqual(again.calibrated_at, "2026-12-10T10:00:00Z")
        self.assertEqual(again.board.id, "CB-2")
        # One that isn't listed can still be named.
        self.assertEqual(
            saved.find(self.packages, "HUB1", "old").folder, self.packages / "old"
        )

    def test_the_first_packages_expiry_counts(self) -> None:
        # Checked again with --recordings, which dates its result anew.
        due = "2026-12-20T00:00:00Z"
        _package(self.packages, "old", at="2026-12-01T00:00:00Z", made=1, due=due)
        _package(self.packages, "again", at="2026-12-30T00:00:00Z", made=2)
        for calibration_id in ("", "again", "old"):
            item = saved.find(self.packages, "HUB1", calibration_id)
            self.assertEqual(
                (item.calibrated_at, item.due_at), ("2026-12-01T00:00:00Z", due)
            )

    def test_what_cant_be_calculated_again_is_left_out(self) -> None:
        _package(self.packages, "half", recordings="A")
        _package(self.packages, "other", robot="HUB2", sha="x")
        (_package(self.packages, "broken", sha="y") / "package.json").write_text("{")
        (self.packages / "recordings" / "20261219T090000").mkdir(parents=True)
        self.assertEqual(self._ids(), [])
        # Without a hub to compare with, every robot's are offered.
        self.assertEqual(self._ids(""), ["other"])
        with self.assertRaises(saved.NoSavedCalibration):
            saved.find(self.packages, "HUB1")
        with self.assertRaises(saved.NoSavedCalibration) as caught:
            saved.find(self.packages, "HUB1", "other")
        self.assertIn("other", str(caught.exception))
        self.assertEqual(saved.listed(self.root / "missing"), [])

    def test_a_failed_calibration_is_offered_too(self) -> None:
        _package(self.packages, "bad", result="FAIL")
        text = saved.listed(self.packages, "HUB1")[0].describe()
        self.assertTrue(text.endswith(", board CB-1, failed"), text)
        self.assertIn("2026", text)


class CommandTest(_Folder):
    def _main(self, *extra: str, hub: str | None = "HUB1") -> tuple[str, mock.Mock]:
        out = io.StringIO()
        with (
            mock.patch.object(procedure, "run", return_value="result") as run,
            mock.patch.object(procedure, "report", return_value=["Calibration: PASS."]),
            mock.patch.object(cli, "_settings_overlay", return_value={}),
            mock.patch.object(
                robot_mod, "collect_config", side_effect=AssertionError("not needed")
            ),
            mock.patch("almond_axol.robot.identity.hub_serial", return_value=hub),
            contextlib.redirect_stdout(out),
        ):
            try:
                cli.main(
                    [
                        "--packages",
                        str(self.packages),
                        "--output",
                        str(self.root / "camera_calibration.json"),
                        *extra,
                    ]
                )
            except SystemExit as exc:
                return str(exc.code), run
        return out.getvalue(), run

    def test_it_uses_the_last_calibrations_recordings_and_board(self) -> None:
        folder = _package(self.packages, "HUB1-1", due="2999-01-01T00:00:00Z")
        for hub in ("HUB1", None):
            with self.subTest(hub=hub):
                text, run = self._main("--checks.median_px", "0.9", hub=hub)
                self.assertIn("HUB1-1", text)
                self.assertIn("PASS", text)
                self.assertEqual(
                    run.call_args.args,
                    (folder / "recording_A.mcap", folder / "recording_B.mcap"),
                )
                kwargs = run.call_args.kwargs
                board = kwargs["board"].config
                self.assertEqual(
                    (board.id, board.squares_x, board.squares_y, board.square_mm),
                    ("CB-1", 8, 6, 29.7),
                )
                self.assertEqual(kwargs["robot_serial"], "HUB1")
                self.assertEqual(
                    kwargs["measured"], ("2026-12-19T14:00:00Z", "2999-01-01T00:00:00Z")
                )
                self.assertTrue(kwargs["keep_passing"])
                self.assertTrue(kwargs["keep_recordings"])
                self.assertEqual(kwargs["limits"].median_px, 0.9)
                self.assertEqual(kwargs["identity"]["recalculated_from"], "HUB1-1")
                self.assertEqual(
                    kwargs["identity"]["image_mode_setting"], "HD1200 30 fps h265"
                )
        self.assertTrue((folder / "recording_A.mcap").is_file())

    def test_a_calibration_can_be_picked(self) -> None:
        old = _package(self.packages, "old", at="2026-12-01T00:00:00Z", sha="o")
        _package(self.packages, "new", sha="n")
        _text, run = self._main("--calibration", "old")
        self.assertEqual(run.call_args.args[0].parent, old)

    def test_it_stops_without_one_to_use(self) -> None:
        text, run = self._main()
        self.assertIn("Run Calibrate cameras first", text)
        run.assert_not_called()

    def test_an_expired_calibration_is_refused(self) -> None:
        _package(self.packages, "HUB1-1", due="2026-01-01T00:00:00Z")
        text, run = self._main()
        self.assertIn("expired on 2026-01-01", text)
        run.assert_not_called()


class RunTest(_Folder):
    """What ``procedure.run`` writes, with the maths left out."""

    def _run(self, *, passes: bool, **kwargs: Any) -> procedure.SessionResult:
        for label in "AB":
            (self.root / f"{label}.mcap").write_bytes(label.encode())
        recording = SimpleNamespace(
            sha256="s",
            recording_id="r",
            metadata={},
            frames={},
            lenses={},
            intrinsics={},
            stereo=None,
            corners=[],
            phases=[],
        )
        solution = SimpleNamespace(joint_offsets={}, arm_mounts={}, joint_axes={})
        outcome = Outcome()
        outcome.add("distance from CAD", "head", "1 mm", "limit", passes)
        links = {"head": "head", "left_wrist": "left", "right_wrist": "right"}
        mounts = {key: np.eye(4) for key in links}
        stubs: dict[str, Any] = {
            "read": recording,
            "_check_head": None,
            "mounts_for": links,
            "held_views": [],
            "fit": (mounts, solution),
            "Rig": None,
            "placements": {},
            "camera_errors": {},
            "view_counts": {},
            "motorized": False,
            "judge": outcome,
            "lens_errors": {},
            "intrinsics_validation": ([], {}),
            "tool_points": {},
            "arm_accuracy": ([], {}),
            "reach_poses": {},
            "level_and_reach": ([], {}),
            "level_lines": [],
            "agreement": {},
            "_measure_head_depth": None,
        }
        with contextlib.ExitStack() as stack:
            for name, value in stubs.items():
                stack.enter_context(
                    mock.patch.object(procedure, name, return_value=value)
                )
            return procedure.run(
                self.root / "A.mcap",
                self.root / "B.mcap",
                board=procedure.Board(),
                tree=SimpleNamespace(fk=lambda *_: np.eye(4), joints={}),
                arm_joints={"left": [], "right": []},
                robot_serial="HUB1",
                packages=self.packages,
                calibration_path=self.root / "camera_calibration.json",
                progress=lambda _line: None,
                keep_recordings=True,
                **kwargs,
            )

    def _in_use(self) -> Any:
        return calibration_file.load(self.root / "camera_calibration.json")

    def test_the_date_and_expiry_stay_the_measurements(self) -> None:
        # The date says which arm zeroing the calibration belongs to.
        measured = ("2026-12-01T00:00:00Z", "2999-01-01T00:00:00Z")
        result = self._run(passes=True, measured=measured, keep_passing=True)
        in_use = self._in_use()
        self.assertEqual((in_use.calibrated_at, in_use.due_at), measured)
        self.assertEqual(in_use.calibration_id, result.calibration_id)
        # Its package can be calculated again in turn.
        again = saved.find(self.packages, "HUB1")
        self.assertEqual((again.calibrated_at, again.due_at), measured)

    def test_a_failure_leaves_the_passing_calibration_in_use(self) -> None:
        good = self._run(passes=True)
        bad = self._run(passes=False, keep_passing=True)
        self.assertEqual(self._in_use().calibration_id, good.calibration_id)
        self.assertEqual((bad.kept, bad.file), (good.calibration_id, None))
        self.assertTrue((bad.package / "package.json").is_file())
        text = "\n".join(procedure.report(bad))
        self.assertIn(f"passing calibration {good.calibration_id} stays in use", text)
        self.assertNotIn("Saved the", text)

    def test_a_new_recordings_failure_still_replaces_it(self) -> None:
        good = self._run(passes=True)
        bad = self._run(passes=False)
        self.assertEqual(self._in_use().calibration_id, bad.calibration_id)
        self.assertEqual((bad.kept, bad.replaced), (None, good.calibration_id))

    def test_a_failure_is_saved_when_nothing_passing_is_in_use(self) -> None:
        bad = self._run(passes=False, keep_passing=True)
        self.assertIsNone(bad.kept)
        self.assertEqual(self._in_use().status, "fail")


class PanelTest(_Folder):
    _ID = "calibration.cameras-recalculate"

    def test_it_takes_no_hardware(self) -> None:
        cmd = commands.COMMANDS[self._ID]
        self.assertFalse(cmd.uses_can_bus or cmd.drives_motors or cmd.uses_cameras)
        self.assertFalse(cmd.requires_cameras or cmd.requires_hardware)
        self.assertEqual(cmd.section, "calibration")

    def test_the_form_needs_nothing_filled_in(self) -> None:
        schema = commands.get_schema(self._ID)
        self.assertEqual(schema.required, [])
        keys = [n["key"] for n in schema.nodes]
        self.assertEqual(keys[:2], ["calibration", "pass_limits"])
        self.assertNotIn("board.id", keys)
        self.assertEqual(commands.build_argv(self._ID, {}), [])
        self.assertEqual(
            commands.build_argv(
                self._ID, {"calibration": "HUB1-1", "pass_limits": "Standard"}
            ),
            ["--calibration", "HUB1-1"],
        )

    def test_the_form_offers_the_saved_calibrations(self) -> None:
        _package(self.packages, "HUB1-1")
        with (
            mock.patch.object(calibration_file, "REPORTS_DIR", self.packages),
            mock.patch("almond_axol.robot.identity.hub_serial", return_value="HUB1"),
        ):
            rows = commands.field_suggestions(self._ID, "calibration")
        self.assertEqual([r["value"] for r in rows], ["HUB1-1"])
        self.assertIn("board CB-1, passed", rows[0]["label"])


if __name__ == "__main__":
    unittest.main()
