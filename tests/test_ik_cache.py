"""Damaged entries in the IK's compilation cache are removed, so they heal."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import zstandard

from almond_axol.kinematics import jax_cache


class PruneDamagedEntriesTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.good = zstandard.ZstdCompressor().compress(os.urandom(5000))

    def _entry(self, name: str, data: bytes, *, old: bool = True) -> Path:
        path = self.dir / f"{name}-cache"
        path.write_bytes(data)
        if old:
            os.utime(path, (1, 1))
        return path

    def test_empty_and_cut_short_entries_go_and_the_rest_stays(self) -> None:
        empty = self._entry("empty", b"")
        short = self._entry("short", self.good[:2000])
        good = self._entry("good", self.good)
        other = self._entry("zlib", b"\x78\x9c rest")
        note = self.dir / jax_cache.WARMED_FILE
        note.write_text("[]")
        self.assertEqual(jax_cache.prune_damaged_entries(self.dir), 2)
        self.assertFalse(empty.exists() or short.exists())
        self.assertTrue(good.exists() and other.exists())
        # What was noted as compiled no longer holds.
        self.assertFalse(note.exists())

    def test_an_entry_being_written_is_left_alone(self) -> None:
        note = self.dir / jax_cache.WARMED_FILE
        note.write_text("[]")
        fresh = self._entry("fresh", b"", old=False)
        self.assertEqual(jax_cache.prune_damaged_entries(self.dir), 0)
        self.assertTrue(fresh.exists() and note.exists())
        self.assertEqual(jax_cache.prune_damaged_entries(self.dir, settled_s=0), 1)

    def test_a_missing_folder_is_fine(self) -> None:
        self.assertEqual(jax_cache.prune_damaged_entries(self.dir / "none"), 0)


if __name__ == "__main__":
    unittest.main()
