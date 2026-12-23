"""``axol ik.warm``: precompile the IK exactly as a session on this robot would.

The compiled programs are only reused when they match what the session asks
for, so the warm-up must resolve the same robot model and gripper and set
the IK worker's XLA flags (which the compilation cache keys on).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from almond_axol.kinematics import jax_cache
from almond_axol.serve.settings import SettingsStore
from almond_axol.teleop import warm


class WarmIkTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.cache = Path(self._dir.name) / "jax-cache"
        patcher = patch.object(jax_cache, "cache_dir", return_value=self.cache)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = SettingsStore(Path(self._dir.name) / "settings.json", strict=True)

    def _warm(self, jelly_attached: bool, **kwargs: bool) -> MagicMock:
        worker = MagicMock()
        worker.get_rest_q.return_value = np.zeros(14, np.float32)
        with (
            patch("almond_axol.teleop.worker.IKWorker", return_value=worker) as cls,
            patch("almond_axol.robot.jelly._iface_exists", return_value=jelly_attached),
            patch.dict(os.environ, {"XLA_FLAGS": ""}),
        ):
            self.result = warm.warm_ik(self.store, **kwargs)
            self.flags = os.environ["XLA_FLAGS"]
        if not cls.called:
            return cls
        # The worker's startup: rest pose, then the zero -> rest trajectory.
        worker.compute_path_trajectory.assert_called_once()
        self.assertEqual(
            worker.compute_path_trajectory.call_args.args[1], ("zero", "rest")
        )
        return cls

    def test_uses_the_saved_mount_without_jelly(self) -> None:
        self.store.update(values={"kinematics.mount": "owl"})
        cls = self._warm(jelly_attached=False)
        kinematics = cls.call_args.args[1]
        self.assertEqual(kinematics.robot_model, "owl")
        # The worker's XLA flags, which the compilation cache keys on.
        self.assertIn("--xla_cpu_multi_thread_eigen=false", self.flags)

    def test_jelly_with_the_parcel_gripper(self) -> None:
        self.store.update(values={"kinematics.mount": "owl", "axol.gripper": "parcel"})
        cls = self._warm(jelly_attached=True)
        config, kinematics = cls.call_args.args
        self.assertEqual(kinematics.robot_model, "mobile")
        # Saved under the earlier name, read as parcel_v1.
        self.assertEqual(kinematics.gripper, "parcel_v1")
        self.assertEqual(config.gripper, "parcel_v1")

    def test_background_run_skips_a_setup_already_compiled(self) -> None:
        self.store.update(values={"kinematics.mount": "owl"})
        self.assertTrue(self._warm(False, skip_if_warm=True).called)
        self.assertFalse(self._warm(False, skip_if_warm=True).called)
        self.assertIn("already compiled", self.result)
        # Another robot model or gripper is another program.
        self.assertTrue(self._warm(True, skip_if_warm=True).called)
        self.store.update(values={"axol.gripper": "parcel_v2"})
        self.assertTrue(self._warm(True, skip_if_warm=True).called)
        # Going back costs nothing, and by hand it always runs.
        self.assertFalse(self._warm(False, skip_if_warm=True).called)
        self.assertTrue(self._warm(False).called)

    def test_a_damaged_cache_is_compiled_again(self) -> None:
        self._warm(False)
        entry = self.cache / "jit_call-1-cache"
        entry.write_bytes(b"")
        os.utime(entry, (1, 1))
        self.assertTrue(self._warm(False, skip_if_warm=True).called)
        self.assertFalse(entry.exists())

    def test_background_run_is_low_priority_and_off_the_can_cores(self) -> None:
        with (
            patch.object(warm.os, "nice") as nice,
            patch("almond_axol.utils.affinity.pin_off_can") as pin,
            patch.object(warm, "warm_ik", return_value="ok") as run,
            patch("builtins.print"),
        ):
            warm.run_background()
        nice.assert_called_once_with(19)
        pin.assert_called_once_with()
        run.assert_called_once_with(skip_if_warm=True)


if __name__ == "__main__":
    unittest.main()
