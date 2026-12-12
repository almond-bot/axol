"""The panel's per-episode metadata field during Collect data."""

from __future__ import annotations

import threading
import unittest

from almond_axol.cli.collect_data import _NullCollectControl, _QueueCollectControl


def _field(snap: dict) -> dict | None:
    return next((c for c in snap["controls"] if c["command"] == "meta"), None)


class EpisodeMetadataControlTest(unittest.TestCase):
    def test_hidden_unless_enabled(self) -> None:
        control = _QueueCollectControl(threading.Event())
        control.note_ready(1)
        self.assertIsNone(_field(control.snapshot()))

    def test_field_follows_the_episode(self) -> None:
        control = _QueueCollectControl(threading.Event())
        control.enable_episode_metadata()
        control.note_ready(3)
        field = _field(control.snapshot())
        self.assertIsNotNone(field)
        self.assertTrue(field["input"] and field["autoSubmit"] and field["allowEmpty"])
        self.assertIn("Episode 3", field["placeholder"])
        self.assertEqual(field["value"], "")

        control.push("meta object=mug, lighting=dim")
        # Kept at once, not queued behind the episode commands.
        self.assertIsNone(control.poll_command())
        control.note_recording()
        self.assertEqual(
            _field(control.snapshot())["value"], "object=mug, lighting=dim"
        )
        self.assertEqual(
            control.episode_metadata(), {"object": "mug", "lighting": "dim"}
        )

        # Not shown while saving; the next episode starts empty.
        control.note_saving()
        self.assertIsNone(_field(control.snapshot()))
        control.note_saved()
        control.note_ready(4)
        self.assertEqual(_field(control.snapshot())["value"], "")
        self.assertEqual(control.episode_metadata(), {})

    def test_cleared_and_kept_after_a_discard(self) -> None:
        control = _QueueCollectControl(threading.Event())
        control.enable_episode_metadata()
        control.push("meta picked it up twice")
        self.assertEqual(control.episode_metadata(), {"note": "picked it up twice"})
        # A discarded take is recorded again with the same metadata.
        control.note_recording()
        control.note_ready(1)
        self.assertEqual(control.episode_metadata(), {"note": "picked it up twice"})
        control.push("meta")
        self.assertEqual(control.episode_metadata(), {})

    def test_other_commands_still_queue(self) -> None:
        control = _QueueCollectControl(threading.Event())
        control.push("meta a=1")
        control.push("s")
        self.assertEqual(control.poll_command(), "s")

    def test_cli_sessions_have_none(self) -> None:
        control = _NullCollectControl()
        control.enable_episode_metadata()
        self.assertEqual(control.episode_metadata(), {})


if __name__ == "__main__":
    unittest.main()
