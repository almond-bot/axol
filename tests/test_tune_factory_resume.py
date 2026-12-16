"""tune.factory --resume: a stopped run picks up at the joint it stopped on,
and refuses whenever the joints it finished were fitted under other conditions
than the run being asked for."""

from __future__ import annotations

import argparse
import asyncio
import functools
import io
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

from almond_axol.cli.tune import factory
from almond_axol.robot import calibration
from almond_axol.tuning import factory_checkpoint as checkpoints

SERIAL = "HUB-TEST-1"
# Distal to proximal, the order a run sweeps them in.
ORDER = [j.value for j in factory._CAL_ORDER]
NOW = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)


def _inputs(**changes: Any) -> checkpoints.RunInputs:
    base: dict[str, Any] = {
        "hub_serial": SERIAL,
        "arms": "left",
        "profile": "slow",
        "velocities_deg": (1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 30.0),
        "stribeck_gain": None,
        "keep_gravity": False,
        "overrides": {},
    }
    base.update(changes)
    return checkpoints.RunInputs(**base)


def _entry(joint: str) -> dict[str, Any]:
    """A fit like the slow profile saves, distinct per joint."""
    i = ORDER.index(joint)
    return {
        "friction": {"fc": 0.1 + i / 100, "k": 100.0, "fv": 0.01, "fo": 0.002},
        "stribeck_dfs": 0.05 + i / 1000,
        "com": [0.001 * i, 0.002, -0.05],
        "mass": 0.5 + i / 10,
    }


class CheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "checkpoint.json"

    def _stopped(self, done: list[str]) -> checkpoints.Checkpoint:
        cp = checkpoints.start(_inputs(), now=NOW - timedelta(hours=1))
        for joint in done:
            checkpoints.record(
                cp, "left", joint, _entry(joint), path=self.path, now=NOW
            )
        return cp

    def test_round_trips_through_the_file(self) -> None:
        cp = self._stopped(ORDER[:3])
        back = checkpoints.read(self.path)
        assert back is not None
        self.assertEqual(back.as_json(), cp.as_json())
        self.assertEqual(back.finished_on("left"), ORDER[:3])
        self.assertEqual(back.inputs, _inputs())

    def test_a_joint_without_a_fit_still_counts_as_finished(self) -> None:
        cp = self._stopped([])
        checkpoints.record(cp, "left", ORDER[0], None, path=self.path, now=NOW)
        self.assertEqual(cp.finished_on("left"), [ORDER[0]])
        self.assertEqual(cp.entries_on("left"), {})

    def test_no_file_reads_as_nothing_and_clear_is_idempotent(self) -> None:
        self.assertIsNone(checkpoints.read(self.path))
        checkpoints.clear(self.path)
        self._stopped(ORDER[:1])
        checkpoints.clear(self.path)
        self.assertFalse(self.path.exists())

    def test_an_unreadable_file_is_an_error_not_a_fresh_start(self) -> None:
        self.path.write_text("{not json")
        with self.assertRaises(checkpoints.CheckpointError):
            checkpoints.read(self.path)
        self.path.write_text('{"version": 99}')
        with self.assertRaisesRegex(checkpoints.CheckpointError, "another version"):
            checkpoints.read(self.path)

    def test_the_same_run_resumes(self) -> None:
        cp = self._stopped(ORDER[:2])
        saved = {"left": {j: _entry(j) for j in ORDER[:2]}, "right": {}}
        self.assertEqual(checkpoints.blockers(cp, _inputs(), saved, now=NOW), [])

    def test_every_changed_input_blocks_and_is_named(self) -> None:
        cp = self._stopped(ORDER[:1])
        saved = {"left": {ORDER[0]: _entry(ORDER[0])}, "right": {}}
        cases = {
            "robot": _inputs(hub_serial="OTHER"),
            "arms": _inputs(arms="both"),
            "profile": _inputs(profile="standard"),
            "swept at": _inputs(velocities_deg=(18.0, 36.0)),
            "Stribeck share": _inputs(stribeck_gain=0.5),
            "keeps it": _inputs(keep_gravity=True),
            "link masses": _inputs(overrides={"left": {"wrist_3": {"mass": 1.1}}}),
        }
        for word, other in cases.items():
            with self.subTest(word):
                reasons = checkpoints.blockers(cp, other, saved, now=NOW)
                self.assertEqual(len(reasons), 1, reasons)
                self.assertIn(word, reasons[0])

    def test_rounding_and_override_shape_do_not_count_as_changes(self) -> None:
        a = _inputs(
            velocities_deg=(1.0, 2.0000001),
            overrides={"left": {"wrist_3": {"mass": 1.1, "com": (0.0, 0.0, -0.1)}}},
        )
        b = _inputs(
            velocities_deg=(1.0, 2.0),
            overrides={"left": {"wrist_3": {"com": [0, 0, -0.1], "mass": 1.1}}},
        )
        self.assertEqual(a.differences(b), [])

    def test_a_stale_stop_blocks(self) -> None:
        cp = self._stopped(ORDER[:1])
        saved = {"left": {ORDER[0]: _entry(ORDER[0])}, "right": {}}
        later = NOW + timedelta(hours=checkpoints.RESUME_MAX_AGE_H + 1)
        (reason,) = checkpoints.blockers(cp, _inputs(), saved, now=later)
        self.assertIn("hours ago", reason)

    def test_a_fit_missing_from_or_changed_in_the_file_blocks(self) -> None:
        cp = self._stopped(ORDER[:2])
        changed = _entry(ORDER[1])
        changed["com"] = [9.0, 9.0, 9.0]
        changed["friction"] = {**changed["friction"], "fc": 9.0}
        saved = {"left": {ORDER[1]: changed}, "right": {}}
        reasons = checkpoints.blockers(cp, _inputs(), saved, now=NOW)
        self.assertEqual(len(reasons), 2, reasons)
        text = "\n".join(reasons)
        self.assertIn(f"no longer holds the left {ORDER[0]}", text)
        self.assertIn(f"left {ORDER[1]} values", text)
        self.assertIn("friction, centre of mass differ", text)


@contextmanager
def _robot(tmp: Path, sweep: Any):
    """tune.factory against a temp calibration + checkpoint, no hardware.

    ``sweep(joint)`` stands in for one joint's calibration: it returns the
    entry (saved to the temp calibration file, as the real one does) or
    raises to stop the run there.
    """
    cal_path = tmp / "calibration.json"
    save = functools.partial(calibration.update_joint_calibration, path=cal_path)
    load = functools.partial(calibration.load_calibration, cal_path)
    swept: list[str] = []

    async def calibrate_joint(motors, joint, *_a, **_k):  # noqa: ANN001
        swept.append(joint.value)
        entry = sweep(joint.value)
        if entry:
            factory.update_joint_calibration(
                "left",
                joint.value,
                friction=entry["friction"],
                stribeck={"stribeck_dfs": entry["stribeck_dfs"]},
                com=tuple(entry["com"]),
                mass=entry["mass"],
                hub_serial=SERIAL,
            )
        return entry

    bus = mock.MagicMock()
    bus.__aenter__ = mock.AsyncMock(return_value=bus)
    bus.__aexit__ = mock.AsyncMock(return_value=False)
    motor = mock.MagicMock()
    motor.enable = mock.AsyncMock()
    with (
        mock.patch.object(checkpoints, "CHECKPOINT_PATH", tmp / "checkpoint.json"),
        mock.patch.object(factory, "update_joint_calibration", save),
        mock.patch.object(factory, "load_calibration", load),
        mock.patch.object(factory, "CALIBRATION_PATH", cal_path),
        mock.patch.object(factory, "supabase_credentials", return_value=None),
        mock.patch.object(factory, "settings_link_overrides", return_value={}),
        mock.patch.object(factory, "CanBus", return_value=bus),
        mock.patch.object(factory, "Motor", return_value=motor),
        mock.patch.object(factory, "note_motor_models"),
        mock.patch.object(factory, "joint_frame_motors", mock.AsyncMock()),
        mock.patch.object(factory, "_enter_impedance_hold", mock.AsyncMock()),
        mock.patch.object(factory, "_home_all", mock.AsyncMock()),
        mock.patch.object(factory, "_safe_torque_off", mock.AsyncMock()),
        mock.patch.object(factory, "_calibrate_joint", calibrate_joint),
    ):
        yield swept, load


def _args(*extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    factory.add_parser(parser.add_subparsers())
    return parser.parse_args(
        ["tune.factory", "--arms", "left", "--hub-serial", SERIAL, *extra]
    )


def _run(*extra: str) -> str:
    out = io.StringIO()
    with redirect_stdout(out):
        asyncio.run(factory._run(_args(*extra)))
    return out.getvalue()


def _stops_at(joint: str):
    def sweep(name: str) -> dict[str, Any]:
        if name == joint:
            raise KeyboardInterrupt
        return _entry(name)

    return sweep


class ResumeRunTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_a_stopped_run_resumes_at_the_joint_it_stopped_on(self) -> None:
        with _robot(self.tmp, _stops_at(ORDER[3])) as (swept, _):
            out = _run()
        self.assertEqual(swept, ORDER[:4])
        self.assertIn("--resume", out)
        cp = checkpoints.read(self.tmp / "checkpoint.json")
        assert cp is not None
        self.assertEqual(cp.finished_on("left"), ORDER[:3])

        with _robot(self.tmp, _entry) as (swept, load):
            out = _run("--resume")
            saved = load()["left"]
        self.assertEqual(swept, ORDER[3:])
        self.assertIn("Calibrated 7 joints", out)
        self.assertIn("3 of them from the stopped run", out)
        self.assertEqual(sorted(saved), sorted(ORDER))
        self.assertIsNone(
            checkpoints.read(self.tmp / "checkpoint.json"),
            "a finished run clears its checkpoint",
        )

    def test_resume_refuses_a_different_run_without_moving(self) -> None:
        with _robot(self.tmp, _stops_at(ORDER[2])):
            _run()
        with _robot(self.tmp, _entry) as (swept, _):
            with self.assertRaises(SystemExit) as stop:
                _run("--resume", "--profile", "standard")
        self.assertIn("this run asks for standard", str(stop.exception.code))
        self.assertEqual(swept, [])
        self.assertIsNotNone(
            checkpoints.read(self.tmp / "checkpoint.json"),
            "a refusal keeps the checkpoint",
        )

    def test_resume_refuses_when_a_pull_replaced_a_finished_fit(self) -> None:
        with _robot(self.tmp, _stops_at(ORDER[2])) as (_, load):
            _run()
            factory.update_joint_calibration(
                "left", ORDER[0], com=(0.3, 0.3, 0.3), hub_serial=SERIAL
            )
            with self.assertRaises(SystemExit) as stop:
                _run("--resume")
        self.assertIn(f"left {ORDER[0]} values", str(stop.exception.code))

    def test_resume_with_nothing_stopped_says_so(self) -> None:
        with _robot(self.tmp, _entry) as (swept, _):
            with self.assertRaises(SystemExit) as stop:
                _run("--resume")
        self.assertIn("no stopped run", str(stop.exception.code))
        self.assertEqual(swept, [])

    def test_resume_keeps_a_finished_joints_fit_over_the_com_seed(self) -> None:
        seed = ["--mass", "wrist_3=1.1", "--com", "left.wrist_3=0,0,-0.2"]
        with _robot(self.tmp, _stops_at(ORDER[2])):
            _run(*seed)
        with _robot(self.tmp, _entry) as (swept, load):
            _run("--resume", *seed)
            wrist_3 = load()["left"]["wrist_3"]
        self.assertEqual(swept, ORDER[2:])
        self.assertEqual(wrist_3["com"], _entry("wrist_3")["com"])

    def test_a_fresh_run_replaces_the_stopped_runs_checkpoint_at_once(self) -> None:
        with _robot(self.tmp, _stops_at(ORDER[3])):
            _run()

        def stops_first(name: str) -> dict[str, Any]:
            raise KeyboardInterrupt

        with _robot(self.tmp, stops_first):
            out = _run()
        self.assertIn("starts over", out)
        cp = checkpoints.read(self.tmp / "checkpoint.json")
        assert cp is not None
        self.assertEqual(cp.total_finished(), 0)


if __name__ == "__main__":
    unittest.main()
