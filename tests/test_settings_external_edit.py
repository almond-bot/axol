"""The settings store picks up a settings.json another process rewrote."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from almond_axol.serve.settings import SettingsStore


def _write(path: Path, doc: dict) -> None:
    # Replace the file the way other writers do (a new inode), and move the
    # mtime so the change is visible even on a coarse-clock filesystem.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc))
    os.replace(tmp, path)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))


class ExternalEditTest(unittest.TestCase):
    def test_snapshot_sees_an_external_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            store.update({"axol.left_stiffness": 0.5})
            _write(
                path,
                {
                    "version": 2,
                    "axol": {
                        "left_stiffness": 0.5,
                        "left": {"joint_tracker_model_dir": "/models/left"},
                    },
                },
            )
            values = store.snapshot()["values"]
            self.assertEqual(
                values["axol.left.joint_tracker_model_dir"], "/models/left"
            )

    def test_next_save_keeps_the_external_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            store.update({"axol.left_stiffness": 0.5})
            _write(
                path,
                {
                    "version": 2,
                    "axol": {
                        "left_stiffness": 0.5,
                        "right": {"joint_tracker_model_dir": "/models/right"},
                    },
                },
            )
            store.update({"axol.right_stiffness": 0.7})
            saved = json.loads(path.read_text())
            self.assertEqual(
                saved["axol"]["right"]["joint_tracker_model_dir"], "/models/right"
            )
            self.assertEqual(saved["axol"]["right_stiffness"], 0.7)

    def test_corrupt_external_write_keeps_the_loaded_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            store.update({"axol.left_stiffness": 0.5})
            path.write_text("{not json")
            with self.assertLogs("almond_axol.serve.settings", level="ERROR"):
                values = store.snapshot()["values"]
            self.assertEqual(values["axol.left_stiffness"], 0.5)

    def test_external_write_that_is_not_an_object_keeps_the_loaded_values(self) -> None:
        for text in ("null", "[]", '"settings"'):
            with (
                self.subTest(text=text),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "settings.json"
                store = SettingsStore(path)
                store.update({"axol.left_stiffness": 0.5})
                path.write_text(text)
                with self.assertLogs("almond_axol.serve.settings", level="ERROR"):
                    store.update({"axol.right_stiffness": 0.7})
                saved = json.loads(path.read_text())
                self.assertEqual(saved["axol"]["left_stiffness"], 0.5)
                self.assertEqual(saved["axol"]["right_stiffness"], 0.7)

    def test_own_save_is_not_reread(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            store.update({"axol.left_stiffness": 0.5})
            stamp = store._stamp
            store.snapshot()
            self.assertEqual(store._stamp, stamp)


if __name__ == "__main__":
    unittest.main()
