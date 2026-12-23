"""The background IK warm-up: only when idle, once per setup, never in the way."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.serve import app as app_module
from almond_axol.serve import ik_warm
from almond_axol.serve.ik_warm import IkWarmer
from almond_axol.serve.settings import SettingsStore
from tests.test_serve_session_reservation import _Manager, _Runner, _test_app

SLEEP = (sys.executable, "-c", "import time; time.sleep(60)")
DONE = (sys.executable, "-c", "print('IK ready')")
FAIL = (sys.executable, "-c", "raise SystemExit(3)")


class IkWarmerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.setup: object | None = ("classic", "parallel")
        self.busy = False
        self.now = 0.0
        self.spawned = 0
        popen = ik_warm.subprocess.Popen

        def spawn(*args: object, **kwargs: object) -> object:
            self.spawned += 1
            return popen(*args, **kwargs)

        for patcher in (
            patch.object(ik_warm.subprocess, "Popen", spawn),
            patch.object(ik_warm, "prune_damaged_entries"),
        ):
            self.prune = patcher.start()
            self.addCleanup(patcher.stop)

    def warmer(self, command: tuple[str, ...]) -> IkWarmer:
        warmer = IkWarmer(
            lambda: self.setup, lambda: self.busy, command=command, settle_s=10
        )
        self.addCleanup(warmer.shutdown)
        return warmer

    def tick(self, warmer: IkWarmer, seconds: float = 6.0, times: int = 1) -> None:
        for _ in range(times):
            self.now += seconds
            warmer._tick(self.now)

    def finish(self, warmer: IkWarmer) -> None:
        assert warmer._proc is not None
        deadline = time.monotonic() + 10
        while warmer._proc is not None and time.monotonic() < deadline:
            self.tick(warmer, 0.0)
            time.sleep(0.01)
        self.assertIsNone(warmer._proc)

    def test_runs_once_per_setup_after_it_settles(self) -> None:
        warmer = self.warmer(DONE)
        self.tick(warmer, times=2)
        self.assertEqual(self.spawned, 0)
        self.setup = ("mobile", "parallel")  # still being edited: start over
        self.tick(warmer, times=2)
        self.assertEqual(self.spawned, 0)
        self.tick(warmer)
        self.assertEqual(self.spawned, 1)
        self.finish(warmer)
        self.tick(warmer, times=10)
        self.assertEqual(self.spawned, 1)
        self.setup = ("mobile", "parcel_v2")
        self.tick(warmer, times=3)
        self.assertEqual(self.spawned, 2)

    def test_never_while_busy_or_without_a_robot(self) -> None:
        warmer = self.warmer(DONE)
        self.busy = True
        self.tick(warmer, times=10)
        self.busy, self.setup = False, None
        self.tick(warmer, times=10)
        self.assertEqual(self.spawned, 0)

    def test_killed_when_something_starts_and_retried_after(self) -> None:
        warmer = self.warmer(SLEEP)
        self.tick(warmer, times=3)
        proc = warmer._proc
        assert proc is not None
        self.busy = True
        self.tick(warmer)
        self.assertIsNotNone(proc.returncode)
        # A write it was killed in the middle of must not stay behind.
        self.prune.assert_called_once()
        self.busy = False
        self.tick(warmer, times=3)
        self.assertEqual(self.spawned, 2)

    def test_a_new_setup_replaces_the_running_one(self) -> None:
        warmer = self.warmer(SLEEP)
        self.tick(warmer, times=3)
        self.setup = ("owl", "parallel")
        self.tick(warmer)
        self.assertIsNone(warmer._proc)
        self.tick(warmer, times=3)
        self.assertEqual(self.spawned, 2)

    def test_a_failure_is_logged_once_and_not_repeated(self) -> None:
        warmer = self.warmer(FAIL)
        self.tick(warmer, times=3)
        with self.assertLogs(ik_warm.__name__, "WARNING"):
            self.finish(warmer)
        self.tick(warmer, times=10)
        self.assertEqual(self.spawned, 1)

    def test_shutdown_leaves_nothing_running(self) -> None:
        warmer = self.warmer(SLEEP)
        warmer.start()
        self.tick(warmer, times=3)
        proc = warmer._proc
        assert proc is not None
        warmer.shutdown()
        self.assertIsNotNone(proc.returncode)


class ServeWiringTest(unittest.TestCase):
    def test_only_what_the_ik_is_compiled_for_counts(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        settings = SettingsStore(Path(directory.name) / "settings.json")
        runner = _Runner()
        with patch.object(app_module, "IkWarmer") as warmer:
            _test_app(_Manager(), runner, settings=settings)
        setup, busy = (warmer.call_args.kwargs[k] for k in ("setup", "busy"))

        missing = {"robot.left_channel": "no-l", "robot.right_channel": "no-r"}
        settings.update(values=missing)
        self.assertIsNone(setup())  # no Axol plugged in
        settings.update(values={"robot.left_channel": "lo"})
        first = setup()
        self.assertIsNotNone(first)
        settings.update(values={"teleop.position_multiplier": 1.2})
        self.assertEqual(setup(), first)
        for change in ({"kinematics.mount": "owl"}, {"axol.gripper": "parcel_v2"}):
            settings.update(values=change)
            self.assertNotEqual(setup(), first)
            first = setup()

        self.assertFalse(busy())
        with patch.object(runner, "is_running", return_value=True):
            self.assertTrue(busy())


if __name__ == "__main__":
    unittest.main()
