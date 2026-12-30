"""The motorized head in recordings: dataset columns and MCAP tick rows."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from almond_axol.recording.head_state import (
    HEAD_KEYS,
    HeadRecorder,
    HeadStateReader,
    head_features,
    session_head_features,
)
from almond_axol.recording.mcap.rings import pack_tick
from almond_axol.robot.head import HeadCommand, HeadSample


def _head(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "sample": HeadSample(0.5, -0.2, 0.1, 0.0, 0.3, 0.4, at=5.0),
        "latest_command": HeadCommand(7, 5.01, 0.55, -0.25),
        "running": True,
        "fault": None,
    }
    return SimpleNamespace(**{**values, **overrides})


class SessionHeadFeaturesTest(unittest.TestCase):
    def _dataset(self, *features: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "meta").mkdir()
        (root / "meta" / "info.json").write_text(
            json.dumps({"features": {name: {} for name in features}})
        )
        return root

    def test_follows_the_hardware_on_a_new_dataset(self) -> None:
        self.assertEqual(session_head_features(True, _head()), head_features())
        self.assertEqual(session_head_features(True, None), {})
        self.assertEqual(session_head_features(False, _head()), {})

    def test_a_dataset_without_the_head_stays_without_it(self) -> None:
        root = self._dataset("observation.state")
        with self.assertLogs("almond_axol.recording.head_state", "WARNING"):
            self.assertEqual(session_head_features(True, _head(), root), {})

    def test_a_dataset_with_the_head_needs_it(self) -> None:
        root = self._dataset("observation.state", "observation.head")
        self.assertEqual(session_head_features(True, _head(), root), head_features())
        with self.assertRaisesRegex(ValueError, "not attached"):
            session_head_features(True, None, root)


class HeadStateReaderTest(unittest.TestCase):
    def test_reads_measured_and_commanded_angles(self) -> None:
        reader = HeadStateReader(_head())
        reader.wait_ready(0.0)
        self.assertEqual(
            reader.read(), dict(zip(HEAD_KEYS, (0.5, -0.2, 0.55, -0.25), strict=True))
        )

    def test_a_silent_head_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "isn't reporting"):
            HeadStateReader(_head(latest_command=None)).wait_ready(0.0)

    def test_the_dagger_recorder_adds_the_columns(self) -> None:
        inner = Mock()
        recorder = HeadRecorder(inner, HeadStateReader(_head()))
        recorder.publish({"left_elbow.pos": 1.0}, {"a": 2.0}, 3.0, intervention=True)
        observation = inner.publish.call_args.args[0]
        self.assertEqual(set(observation), {"left_elbow.pos", *HEAD_KEYS})
        self.assertEqual(inner.publish.call_args.kwargs, {"intervention": True})
        recorder.finish_episode()
        inner.finish_episode.assert_called_once_with()


class HeadTickTest(unittest.TestCase):
    def test_a_tick_carries_the_reading_and_the_setpoint(self) -> None:
        row = pack_tick(None, head=_head(), perf_minus_monotonic=100.0)
        self.assertEqual(row["head.t"], 105.0)
        self.assertEqual((row["head.pan"], row["head.tilt"]), (0.5, -0.2))
        self.assertEqual((row["head.cmd_id"], row["head.cmd_pan"]), (7.0, 0.55))

    def test_a_stopped_head_has_no_reading(self) -> None:
        row = pack_tick(None, head=_head(running=False))
        self.assertTrue(math.isnan(row["head.t"]))


if __name__ == "__main__":
    unittest.main()
