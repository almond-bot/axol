"""open_shared_memory: the same arguments on Python 3.12 and 3.13+."""

from __future__ import annotations

import unittest
from multiprocessing import shared_memory

from almond_axol.utils.shm import open_shared_memory
from almond_axol.video.depth_frames import DepthMapReader, DepthMapWriter


class OpenSharedMemoryTest(unittest.TestCase):
    def test_attach_untracked_leaves_the_block(self) -> None:
        owner = open_shared_memory(create=True, size=64)
        try:
            owner.buf[0] = 7
            reader = open_shared_memory(name=owner.name, track=False)
            self.assertEqual(reader.buf[0], 7)
            reader.close()
            # The block outlives the reader that attached without tracking.
            again = shared_memory.SharedMemory(name=owner.name)
            self.assertEqual(again.buf[0], 7)
            again.close()
        finally:
            owner.close()
            owner.unlink()

    def test_depth_reader_attaches(self) -> None:
        # The scene's reader opens the camera's block untracked; on Python
        # 3.12 that used to raise TypeError and the scene got no depth.
        writer = DepthMapWriter("overhead", 4, 3)
        try:
            reader = DepthMapReader(writer.meta)
            self.assertEqual((reader.width, reader.height), (4, 3))
            self.assertEqual(reader.latest_seq(), 0)
            reader.close()
        finally:
            writer.close()

    def test_untracked_create_still_unlinks(self) -> None:
        shm = open_shared_memory(create=True, size=16, track=False)
        name = shm.name
        shm.close()
        shm.unlink()
        with self.assertRaises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


if __name__ == "__main__":
    unittest.main()
