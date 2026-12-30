"""Continuing a camera calibration run that stopped: which run is continued,
when it is refused, what it records, and what is cleaned up."""

from __future__ import annotations

import asyncio
import contextlib
import io
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.camera_calibration import resume
from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.board import Board, BoardConfig
from almond_axol.cli import calibration_cameras
from almond_axol.cli.calibration_cameras import CameraCalibrationCmdConfig
from almond_axol.cli.config import parse
from almond_axol.serve import commands

_NOW = datetime(2026, 12, 19, 14, 0, tzinfo=UTC)
_ZERO = {"left shoulder_1": "Z-L1", "right shoulder_1": "Z-R1"}


def _collect(**over: Any) -> SimpleNamespace:
    serials = over.pop("serials", {"overhead": 11, "left_arm": 22, "right_arm": 33})
    return SimpleNamespace(
        robot_config=SimpleNamespace(
            cameras={k: SimpleNamespace(serial=v) for k, v in serials.items()},
            apply_detected_stereo=lambda detected: None,
        ),
        dataset_resolution=over.pop("resolution", "HD1200"),
        fps=over.pop("fps", 30),
        mcap_video_codec=over.pop("codec", "h264"),
    )


def _board(**over: Any) -> Board:
    return Board(BoardConfig(id=over.pop("id", "CB-1"), **over))


def _ident(
    collect: Any = None, board: Board | None = None, serial: str = "HUB1", zero=None
) -> dict[str, Any]:
    with mock.patch.object(resume, "joint_zero_ids", return_value=zero or _ZERO):
        return resume.identity(collect or _collect(), board or _board(), serial)


def _run(
    root: Path,
    name: str,
    *,
    saved: dict[str, float] | None = None,
    ident: dict[str, Any] | None = None,
    files: dict[str, str] | None = None,
) -> Path:
    """A run folder: ``saved`` maps each saved recording to its age (h)."""
    folder = root / name
    folder.mkdir(parents=True)
    resume.start(folder, ident or _ident(), now=_NOW - timedelta(hours=30))
    for i, (label, hours) in enumerate((saved or {}).items()):
        file = (files or {}).get(label, f"episode_{i:06d}.mcap")
        (folder / file).write_bytes(b"mcap")
        resume.mark_saved(folder, label, file, now=_NOW - timedelta(hours=hours))
    return folder


class FindTest(unittest.TestCase):
    def test_the_newest_run_with_recording_a_is_continued(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _run(root, "20261218T100000", saved={"A": 20})
            picked = _run(root, "20261219T090000", saved={"A": 3})
            # Started over, but stopped before its Recording A.
            _run(root, "20261219T120000")
            (root / "notes").mkdir()
            self.assertEqual(resume.newest(root), picked)
            self.assertEqual(resume.resumable(root, now=_NOW), picked)
            self.assertIn("Saved: Recording A,", resume.describe(picked))

    def test_a_run_too_old_or_without_its_file_is_not_offered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = _run(root, "20261218T100000", saved={"A": 30})
            self.assertEqual(resume.newest(root), old)
            self.assertIsNone(resume.resumable(root, 24, now=_NOW))
            self.assertEqual(resume.resumable(root, 48, now=_NOW), old)
            (old / "episode_000000.mcap").unlink()
            self.assertIsNone(resume.newest(root))

    def test_both_recordings_saved_can_be_checked_at_any_age(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            both = _run(root, "20261217T100000", saved={"A": 50, "B": 49})
            self.assertEqual(resume.resumable(root, 24, now=_NOW), both)
            manifest = resume.load(both) or {}
            self.assertEqual(
                resume.problems(manifest, _ident(), max_age_h=24, now=_NOW), []
            )

    def test_a_folder_without_a_session_file_is_not_continued(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "20261201T191008"
            legacy.mkdir()
            (legacy / "episode_000000.mcap").write_bytes(b"mcap")
            self.assertIsNone(resume.newest(root))
            self.assertIsNone(resume.newest(root / "missing"))


class ProblemsTest(unittest.TestCase):
    def _problems(self, current: dict[str, Any], hours: float = 2.0) -> list[str]:
        manifest = {
            **_ident(),
            "recordings": {
                "A": {"saved_at": resume._utc_text(_NOW - timedelta(hours=hours))}
            },
        }
        return resume.problems(manifest, current, max_age_h=24, now=_NOW)

    def test_the_same_robot_can_continue(self) -> None:
        self.assertEqual(self._problems(_ident()), [])

    def test_each_change_is_named(self) -> None:
        cases = {
            "another robot": _ident(serial="HUB2"),
            "The left wrist camera changed: it was serial 22, and is now 99.": _ident(
                _collect(serials={"overhead": 11, "left_arm": 99, "right_arm": 33})
            ),
            "The image mode changed: it was HD1200 30 fps h264, and is now "
            "HD1080 30 fps h264.": _ident(_collect(resolution="HD1080")),
            "The right arm was zeroed again after Recording A.": _ident(
                zero={**_ZERO, "right shoulder_1": "Z-R2"}
            ),
            "The board settings changed": _ident(board=_board(square_mm=40.0)),
        }
        for expected, current in cases.items():
            with self.subTest(expected):
                found = self._problems(current)
                self.assertEqual(len(found), 1, found)
                self.assertIn(expected, found[0])

    def test_recording_a_too_old_is_refused(self) -> None:
        found = self._problems(_ident(), hours=30)
        self.assertEqual(
            found,
            ["Recording A is 30 hours old. A run can continue only within 24 hours."],
        )


class CleanupTest(unittest.TestCase):
    def test_saving_recording_a_deletes_every_other_run_it_started(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            older = _run(root, "20261218T100000", saved={"A": 20})
            stopped = _run(root, "20261219T080000")
            current = _run(root, "20261219T120000")
            # A run from before resume: no session file, its recordings kept.
            legacy = root / "20261217T090000"
            legacy.mkdir()
            (legacy / "episode_000000.mcap").write_bytes(b"mcap")
            (root / "notes").mkdir()
            (current / "episode_000000.mcap").write_bytes(b"mcap")
            robot_mod.note_saved(root, current, "A")
            self.assertFalse(older.exists())
            self.assertFalse(stopped.exists())
            self.assertTrue((legacy / "episode_000000.mcap").exists())
            self.assertTrue((root / "notes").exists())
            self.assertEqual(
                resume.saved(current), {"A": current / "episode_000000.mcap"}
            )
            # Recording B is noted; nothing else is deleted.
            (current / "episode_000001.mcap").write_bytes(b"mcap")
            robot_mod.note_saved(root, current, "B")
            self.assertEqual(set(resume.saved(current)), {"A", "B"})
            self.assertTrue((root / "notes").exists())

    def test_a_run_that_saved_nothing_leaves_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = _run(root, "20261219T120000")
            kept = _run(root, "20261219T090000", saved={"A": 1})
            self.assertTrue(resume.discard_if_unsaved(empty))
            self.assertFalse(empty.exists())
            self.assertFalse(resume.discard_if_unsaved(kept))
            self.assertTrue(kept.exists())

    def test_unfinished_files_are_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = _run(Path(tmp), "20261219T090000", saved={"A": 1})
            (folder / "episode_000001.mcap.partial").write_bytes(b"x")
            resume.drop_partials(folder)
            self.assertEqual(
                sorted(p.name for p in folder.iterdir()),
                ["episode_000000.mcap", "session.json"],
            )


def _session(saved: set[str] | None = None, **kw: Any) -> Any:
    return robot_mod.RobotSession(
        robot=SimpleNamespace(left=None, right=None),
        solver=SimpleNamespace(
            num_joints=14, left_indices=np.arange(7), right_indices=np.arange(7, 14)
        ),
        kin=SimpleNamespace(),
        tree=SimpleNamespace(fk=lambda *a: np.eye(4), has_link=lambda link: False),
        board=Board(),
        relay=SimpleNamespace(set_raw_enabled=lambda on: None),
        recorder=SimpleNamespace(),
        head=SimpleNamespace(),
        wrist_lens={},
        plan=robot_mod.RobotPlan(stop_float_s=0.1),
        work=Path("."),
        say=lambda text: None,
        saved=saved,
        **kw,
    )


class SessionTest(unittest.TestCase):
    def _run(self, saved: set[str] | None) -> list[str]:
        session = _session(saved)
        steps: list[str] = []

        async def step(name: str, *_a: Any, **_k: Any) -> None:
            steps.append(name)

        session._find_table = lambda: step("table")
        session._lift_by_hand = lambda: step("lift")
        session.record = lambda label, *a, **k: step(f"record {label}")
        session.float_arms = lambda *a, **k: step("lower")
        asyncio.run(session.run())
        return steps

    def test_a_new_run_records_both(self) -> None:
        self.assertEqual(
            self._run(None), ["table", "lift", "record A", "record B", "lower"]
        )

    def test_a_continued_run_records_only_b(self) -> None:
        # The table is measured and the arms lifted by hand all the same.
        self.assertEqual(self._run({"A"}), ["table", "lift", "record B", "lower"])

    def test_a_saved_recording_is_noted(self) -> None:
        noted: list[str] = []
        session = _session(on_saved=noted.append)
        session.recorder = SimpleNamespace(
            start_episode=lambda task: None,
            stop_capture=lambda: (10, None),
            save_episode=lambda info: None,
        )

        async def nothing(*_a: Any, **_k: Any) -> None:
            return None

        session._go_raised = nothing
        session._head_phase = nothing
        session._table_phase = nothing
        asyncio.run(session.record("A", 1, 1, 1))
        self.assertEqual(noted, ["A"])
        self.assertEqual(session.saved, {"A"})

    def test_a_stop_after_recording_a_says_how_to_continue(self) -> None:
        for saved, web, expected in (
            ({"A"}, True, "Recording A is saved. Within 24 hours, turn on Continue"),
            ({"A"}, False, "with `--resume true` to record only Recording B."),
            ({"A", "B"}, True, "Both recordings are saved."),
        ):
            with self.subTest(saved=saved, web=web):
                session = _session(saved, web_prompts=web)
                shown: list[str] = []

                async def run() -> None:
                    raise robot_mod.ArmContact("Stopped.", prompt="The arm hit.")

                async def off(prompt: str) -> None:
                    shown.append(prompt)

                session.run = run
                session.float_until_off = off
                with self.assertRaises(robot_mod.ArmContact):
                    asyncio.run(robot_mod.run_safely(session))
                self.assertTrue(shown[0].startswith("The arm hit. "))
                self.assertIn(expected, shown[0])

    def test_a_stop_before_recording_a_says_nothing_more(self) -> None:
        session = _session()
        shown: list[str] = []

        async def run() -> None:
            raise robot_mod.ArmContact("Stopped.", prompt="The arm hit.")

        async def off(prompt: str) -> None:
            shown.append(prompt)

        session.run = run
        session.float_until_off = off
        with self.assertRaises(robot_mod.ArmContact):
            asyncio.run(robot_mod.run_safely(session))
        self.assertEqual(shown, ["The arm hit."])


class _Started(Exception):
    """The cameras were started: the run went on to record."""


class RobotRunTest(unittest.TestCase):
    """``run_robot_session`` with ``--resume``, up to the cameras."""

    def _go(
        self, root: Path, *, current: dict[str, Any] | None = None, axol: Any = None
    ) -> Any:
        cfg = SimpleNamespace(
            axol=axol,
            packages=str(root.parent),
            resume=True,
            resume_within_h=24.0,
            web_prompts=True,
        )
        said: list[str] = []
        solved: list[Path] = []

        def solve(cfg: Any, board: Any, folder: Path, **_k: Any) -> str:
            solved.append(folder)
            return "result"

        def relay(*_a: Any, **_k: Any) -> None:
            raise _Started

        with (
            mock.patch.object(robot_mod, "collect_config", return_value=_collect()),
            mock.patch("almond_axol.robot.identity.hub_serial", return_value="HUB1"),
            mock.patch.object(resume, "identity", return_value=current or _ident()),
            mock.patch.object(robot_mod, "solve_recordings", solve),
            mock.patch("almond_axol.cli.collect_data._start_video_relay", relay),
            mock.patch.object(resume, "age_h", return_value=2.0),
            mock.patch("almond_axol.zed.stereo_serials", return_value=set()),
        ):
            result = asyncio.run(
                robot_mod.run_robot_session(cfg, _board(), say=said.append)
            )
        return result, said, solved

    def test_both_saved_goes_straight_to_the_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            folder = _run(root, "20261219T090000", saved={"A": 3, "B": 2})
            result, said, solved = self._go(root)
            self.assertEqual(result, "result")
            self.assertEqual(solved, [folder])
            self.assertIn("Both recordings of the last run are saved", said[0])

    def test_recording_a_saved_records_b_into_the_same_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            folder = _run(root, "20261219T090000", saved={"A": 3})
            (folder / "episode_000001.mcap.partial").write_bytes(b"x")
            with self.assertRaises(_Started):
                self._go(root)
            self.assertFalse((folder / "episode_000001.mcap.partial").exists())
            self.assertTrue((folder / "episode_000000.mcap").exists())

    def test_the_gripper_step_follows_recording_a(self) -> None:
        arms = SimpleNamespace(has_gripper=True, gripper="parallel")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            folder = _run(root, "20261219T090000", saved={"A": 3})
            resume.update(folder, gripper=True)
            self.assertEqual(set(resume.saved(folder)), {"A"})
            with self.assertRaises(_Started):
                self._go(root, axol=arms)
            # It holds the board in the parallel gripper only.
            for gripper, has in (("parcel_v2", True), ("parallel", False)):
                arms = SimpleNamespace(has_gripper=has, gripper=gripper)
                with self.assertRaisesRegex(RuntimeError, "parallel gripper"):
                    self._go(root, axol=arms)
            # Left out of Recording A, it stays out of B.
            resume.update(folder, gripper=False)
            with self.assertRaises(_Started):
                self._go(root, axol=arms)

    def test_a_changed_robot_is_refused_before_the_cameras_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            folder = _run(root, "20261219T090000", saved={"A": 3})
            changed = _ident(zero={**_ZERO, "left shoulder_1": "Z-L2"})
            with self.assertRaises(robot_mod.CannotResume) as caught:
                self._go(root, current=changed)
            text = str(caught.exception)
            self.assertIn("The left arm was zeroed again after Recording A.", text)
            self.assertIn("Start over: turn off Continue the last run.", text)
            # Refusing deletes nothing.
            self.assertTrue((folder / "episode_000000.mcap").exists())

    def test_nothing_to_continue_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            with self.assertRaises(robot_mod.CannotResume) as caught:
                self._go(root)
            self.assertIn("There is no stopped run to continue", str(caught.exception))


class SolveTest(unittest.TestCase):
    def _cfg(self, root: Path) -> SimpleNamespace:
        return SimpleNamespace(
            packages=str(root),
            output=str(root / "camera_calibration.json"),
            checks=None,
            valid_days=0,
        )

    def test_the_session_file_says_which_is_which_then_the_run_goes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Numbered the other way round from A and B.
            folder = _run(
                root / "recordings",
                "20261219T090000",
                saved={"A": 3, "B": 2},
                files={"A": "episode_000001.mcap", "B": "episode_000000.mcap"},
            )
            calls: list[tuple[Path, Path, bool]] = []

            def run(a: Path, b: Path, **kw: Any) -> str:
                calls.append((a, b, kw["keep_recordings"]))
                return "result"

            collect = SimpleNamespace(
                mcap_video_codec="h264", dataset_resolution="HD1200", fps=30
            )
            with (
                mock.patch("almond_axol.camera_calibration.procedure.run", run),
                mock.patch("almond_axol.robot.identity.hub_serial", return_value=""),
            ):
                result = robot_mod.solve_recordings(
                    self._cfg(root), _board(), folder, tree=object(), collect=collect
                )
            self.assertEqual(result, "result")
            self.assertEqual(
                calls,
                [
                    (
                        folder / "episode_000001.mcap",
                        folder / "episode_000000.mcap",
                        False,
                    )
                ],
            )
            self.assertFalse(folder.exists())

    def test_a_check_that_fails_keeps_the_recordings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = _run(
                root / "recordings", "20261219T090000", saved={"A": 3, "B": 2}
            )

            def run(*_a: Any, **_k: Any) -> None:
                raise RuntimeError("reader crashed")

            collect = SimpleNamespace(
                mcap_video_codec="h264", dataset_resolution="HD1200", fps=30
            )
            with (
                mock.patch("almond_axol.camera_calibration.procedure.run", run),
                mock.patch("almond_axol.robot.identity.hub_serial", return_value=""),
                self.assertRaises(RuntimeError),
            ):
                robot_mod.solve_recordings(
                    self._cfg(root), _board(), folder, tree=object(), collect=collect
                )
            self.assertEqual(set(resume.saved(folder)), {"A", "B"})


class PanelTest(unittest.TestCase):
    def test_the_form_forwards_continue_the_last_run(self) -> None:
        argv = commands.build_argv(
            "calibration.cameras",
            {"resume": True, "board.id": "CB-1", "resume_within_h": 99},
        )
        self.assertEqual(argv, ["--resume", "true", "--board.id", "CB-1"])
        cfg = parse(CameraCalibrationCmdConfig, argv)
        self.assertTrue(cfg.resume)
        self.assertEqual(cfg.resume_within_h, resume.RESUME_WITHIN_H)

    def test_the_switch_shows_only_with_a_run_to_continue(self) -> None:
        node = next(
            n
            for n in commands.get_schema("calibration.cameras").nodes
            if n["key"] == "resume"
        )
        self.assertEqual(node["label"], "Continue the last run")
        self.assertEqual(node["type"], "boolean")
        self.assertTrue(node["hideWithoutSuggestions"])
        spec = next(
            s for s in commands.command_specs() if s["id"] == "calibration.cameras"
        )
        self.assertEqual(spec["suggestedFields"], ["resume"])
        with tempfile.TemporaryDirectory() as tmp:
            packages = Path(tmp)
            with mock.patch(
                "almond_axol.camera_calibration.file.REPORTS_DIR", packages
            ):
                self.assertEqual(
                    commands.field_suggestions("calibration.cameras", "resume"), []
                )
                _run(packages / "recordings", "20261219T090000", saved={"A": 0})
                with mock.patch.object(resume, "age_h", return_value=1.0):
                    rows = commands.field_suggestions("calibration.cameras", "resume")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["value"], "true")
            self.assertTrue(rows[0]["label"].startswith("Saved: Recording A, "))


class CliTest(unittest.TestCase):
    def _main(self, packages: Path, error: BaseException, *extra: str) -> str:
        async def stopped(cfg: Any, board: Any) -> None:
            raise error

        out = io.StringIO()
        with (
            mock.patch.object(robot_mod, "run_robot_session", stopped),
            mock.patch.object(resume, "age_h", return_value=1.0),
            contextlib.redirect_stdout(out),
        ):
            try:
                calibration_cameras.main(
                    ["--board.id", "CB-1", "--packages", str(packages), *extra]
                )
            except SystemExit as exc:
                return str(exc.code)
        return out.getvalue()

    def test_a_stop_after_recording_a_says_how_to_continue(self) -> None:
        contact = robot_mod.ArmContact(
            "Stopped: the left arm hit something. Nothing was saved. Clear the "
            "space around the arms, then run Calibrate cameras again.",
            prompt="",
        )
        with tempfile.TemporaryDirectory() as tmp:
            packages = Path(tmp)
            self.assertIn("Nothing was saved.", self._main(packages, contact))
            _run(packages / "recordings", "20261219T090000", saved={"A": 0})
            text = self._main(packages, contact)
            self.assertNotIn("Nothing was saved", text)
            self.assertTrue(text.startswith("Stopped: the left arm hit something."))
            self.assertIn("with `--resume true` to record only Recording B.", text)
            panel = self._main(packages, contact, "--web_prompts", "true")
            self.assertIn("turn on Continue the last run", panel)
            stop = self._main(packages, KeyboardInterrupt())
            self.assertIn("Stopped. Recording A is saved.", stop)

    def test_a_refused_resume_says_only_why(self) -> None:
        refused = robot_mod.CannotResume("Can't continue the last run. X.", "")
        with tempfile.TemporaryDirectory() as tmp:
            packages = Path(tmp)
            _run(packages / "recordings", "20261219T090000", saved={"A": 0})
            text = self._main(packages, refused, "--resume", "true")
            self.assertEqual(text, "Can't continue the last run. X.")


if __name__ == "__main__":
    unittest.main()
