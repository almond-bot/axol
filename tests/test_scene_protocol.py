"""SCN1 encode/decode and the scene feed registry."""

from __future__ import annotations

import struct
import threading
import unittest

import numpy as np

from almond_axol.scene import feed, protocol
from almond_axol.scene.protocol import (
    CHUNK,
    FLAG_DELETE_CHUNK,
    FLAG_REPLACE_ALL,
    HEADER_SIZE,
    MAGIC,
    VOXEL,
    chunk_origin,
    chunk_points,
    decode_chunk,
    encode_chunk,
    encode_clear,
    encode_delete,
    idx_to_xyz,
    is_scene_chunk,
    xyz_to_idx,
)
from almond_axol.scene.types import DepthFrame, DepthSourceSpec, PickHit


def _sample(n: int, lod: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    s = CHUNK >> lod
    idx = rng.choice(s**3, size=n, replace=False).astype(np.uint16)
    rgb = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
    seen = rng.integers(0, 65536, size=n, dtype=np.uint16)
    return idx, rgb, seen


class TestScn1(unittest.TestCase):
    def test_header_layout(self) -> None:
        self.assertEqual(HEADER_SIZE, 28)
        buf = encode_chunk(7, (-3, 4, -32768), 1, 99, [5], [[1, 2, 3]], [42])
        self.assertEqual(len(buf), HEADER_SIZE + 7)
        self.assertEqual(buf[:4], MAGIC)
        epoch, flags, cx, cy, cz, lod, sub, version, n = struct.unpack_from(
            "<IIhhhbBII", buf, 4
        )
        self.assertEqual((epoch, flags, cx, cy, cz), (7, 0, -3, 4, -32768))
        self.assertEqual((lod, sub, version, n), (1, 0, 99, 1))
        self.assertEqual(struct.unpack_from("<H", buf, 28)[0], 5)
        self.assertEqual(buf[30:33], bytes([1, 2, 3]))
        self.assertEqual(struct.unpack_from("<H", buf, 33)[0], 42)

    def test_round_trip_lod0_and_lod1(self) -> None:
        for lod, n in ((0, 500), (1, 77)):
            with self.subTest(lod=lod):
                idx, rgb, seen = _sample(n, lod)
                buf = encode_chunk(0xFFFFFFFF, (1, -2, 3), lod, 12345, idx, rgb, seen)
                c = decode_chunk(buf)
                self.assertEqual(c.epoch, 0xFFFFFFFF)
                self.assertEqual(c.key, (1, -2, 3))
                self.assertEqual((c.lod, c.version, c.n), (lod, 12345, n))
                self.assertFalse(c.replace_all or c.delete_chunk)
                np.testing.assert_array_equal(c.idx, idx)
                np.testing.assert_array_equal(c.rgb, rgb)
                np.testing.assert_array_equal(c.seen, seen)
                self.assertEqual(c.idx.dtype, np.uint16)
                self.assertEqual(c.rgb.shape, (n, 3))

    def test_flat_rgb_and_seen_clip(self) -> None:
        buf = encode_chunk(1, (0, 0, 0), 0, 1, [0, 1], [9, 8, 7, 6, 5, 4], [-5, 1e6])
        c = decode_chunk(buf)
        np.testing.assert_array_equal(c.rgb, [[9, 8, 7], [6, 5, 4]])
        np.testing.assert_array_equal(c.seen, [0, 65535])

    def test_flags(self) -> None:
        idx, rgb, seen = _sample(3, 0)
        c = decode_chunk(
            encode_chunk(1, (0, 0, 0), 0, 1, idx, rgb, seen, flags=FLAG_REPLACE_ALL)
        )
        self.assertTrue(c.replace_all)
        self.assertFalse(c.delete_chunk)

        d = decode_chunk(encode_delete(4, (2, 3, 4), 1, 8))
        self.assertTrue(d.delete_chunk)
        self.assertFalse(d.replace_all)
        self.assertEqual(
            (d.epoch, d.key, d.lod, d.version, d.n), (4, (2, 3, 4), 1, 8, 0)
        )

        e = decode_chunk(encode_clear(9))
        self.assertTrue(e.replace_all and e.delete_chunk)
        self.assertEqual((e.epoch, e.n), (9, 0))

        # Unknown bits survive and are ignored.
        u = decode_chunk(encode_chunk(1, (0, 0, 0), 0, 1, [], [], [], flags=0x100))
        self.assertEqual(u.flags, 0x100)
        self.assertFalse(u.replace_all or u.delete_chunk)

    def test_empty_chunk(self) -> None:
        buf = encode_chunk(1, (5, 5, 5), 0, 3, [], [], [])
        self.assertEqual(len(buf), HEADER_SIZE)
        c = decode_chunk(buf)
        self.assertEqual(c.n, 0)
        self.assertEqual(c.rgb.shape, (0, 3))
        self.assertEqual(chunk_points(c).shape, (0, 3))

    def test_odd_n_unaligned_seen(self) -> None:
        idx, rgb, seen = _sample(3, 0, seed=4)
        c = decode_chunk(bytearray(encode_chunk(1, (0, 0, 0), 0, 1, idx, rgb, seen)))
        np.testing.assert_array_equal(c.seen, seen)

    def test_decode_rejects_bad_input(self) -> None:
        good = encode_chunk(1, (0, 0, 0), 0, 1, [1, 2], [[0] * 3] * 2, [0, 0])
        bad = {
            "short": good[:10],
            "magic": b"SCN2" + good[4:],
            "truncated": good[:-1],
            "trailing": good + b"\0",
            "lod": good[:18] + bytes([2]) + good[19:],
            "delete with cells": good[:8]
            + struct.pack("<I", FLAG_DELETE_CHUNK)
            + good[12:],
        }
        # idx 32768 is past 16^3 at lod 1.
        lod1 = bytearray(encode_chunk(1, (0, 0, 0), 1, 1, [0], [[0, 0, 0]], [0]))
        struct.pack_into("<H", lod1, 28, 16**3)
        bad["idx at lod 1"] = bytes(lod1)
        lod0 = bytearray(good)
        struct.pack_into("<H", lod0, 28, 0xFFFF)
        bad["idx at lod 0"] = bytes(lod0)
        for name, buf in bad.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    decode_chunk(buf)

    def test_idx_bounds(self) -> None:
        last0 = CHUNK**3 - 1
        last1 = (CHUNK // 2) ** 3 - 1
        self.assertEqual(
            decode_chunk(encode_chunk(1, (0, 0, 0), 0, 1, [last0], [[0] * 3], [0])).idx[
                0
            ],
            last0,
        )
        self.assertEqual(
            decode_chunk(encode_chunk(1, (0, 0, 0), 1, 1, [last1], [[0] * 3], [0])).idx[
                0
            ],
            last1,
        )
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), 1, 1, [last1 + 1], [[0] * 3], [0])
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), 0, 1, [-1], [[0] * 3], [0])

    def test_encode_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), 0, 1, [1, 2], [[0] * 3], [0, 0])
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), 0, 1, [1, 2], [[0] * 3] * 2, [0])
        with self.assertRaises(ValueError):
            encode_chunk(1, (40000, 0, 0), 0, 1, [], [], [])
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), 2, 1, [], [], [])
        with self.assertRaises(ValueError):
            encode_chunk(
                1, (0, 0, 0), 0, 1, [1], [[0] * 3], [0], flags=FLAG_DELETE_CHUNK
            )

    def test_is_scene_chunk(self) -> None:
        self.assertTrue(is_scene_chunk(encode_clear(0)))
        self.assertFalse(is_scene_chunk(b"LDM1" + bytes(24)))
        self.assertFalse(is_scene_chunk(b"SC"))

    def test_geometry_helpers(self) -> None:
        np.testing.assert_allclose(chunk_origin(1, -2, 3), [0.64, -1.28, 1.92])
        # The origin is the same at every LOD (one key per cube).
        np.testing.assert_allclose(chunk_origin(1, -2, 3, 1), chunk_origin(1, -2, 3, 0))
        np.testing.assert_allclose(chunk_origin(1, 0, 0, 0, voxel=0.05), [1.6, 0, 0])

        xyz = np.array([[0, 0, 0], [31, 0, 0], [0, 31, 0], [0, 0, 31], [3, 5, 7]])
        idx = xyz_to_idx(xyz, 0)
        np.testing.assert_array_equal(
            idx, [0, 31, 31 * 32, 31 * 1024, 3 + 5 * 32 + 7 * 1024]
        )
        np.testing.assert_array_equal(idx_to_xyz(idx, 0), xyz)
        xyz1 = np.array([[15, 15, 15], [1, 2, 3]])
        idx1 = xyz_to_idx(xyz1, 1)
        np.testing.assert_array_equal(idx1, [4095, 1 + 2 * 16 + 3 * 256])
        np.testing.assert_array_equal(idx_to_xyz(idx1, 1), xyz1)
        with self.assertRaises(ValueError):
            xyz_to_idx([[16, 0, 0]], 1)
        with self.assertRaises(ValueError):
            idx_to_xyz([4096], 1)

        c = decode_chunk(
            encode_chunk(
                1,
                (1, 0, -1),
                1,
                1,
                xyz_to_idx([[0, 0, 0], [15, 1, 2]], 1),
                [[0] * 3] * 2,
                [0, 0],
            )
        )
        cell = 2 * VOXEL
        np.testing.assert_allclose(
            chunk_points(c),
            [
                [0.64 + cell / 2, cell / 2, -0.64 + cell / 2],
                [0.64 + 15.5 * cell, 1.5 * cell, -0.64 + 2.5 * cell],
            ],
            atol=1e-6,
        )
        self.assertEqual(protocol.side(0), 32)
        self.assertEqual(protocol.side(1), 16)
        self.assertAlmostEqual(protocol.cell_size(1), 0.04)

    def test_fine_level_octants(self) -> None:
        # LOD -1: one octant of a chunk, 32^3 cells of 1 cm.
        self.assertEqual(protocol.side(-1), 32)
        self.assertAlmostEqual(protocol.cell_size(-1), 0.01)
        idx = xyz_to_idx([[0, 0, 0], [31, 31, 31]], -1)
        buf = encode_chunk(5, (1, 0, -1), -1, 9, idx, [[1, 2, 3]] * 2, [4, 5], sub=6)
        # The lod byte is signed (0xFF); the old pad byte holds the octant.
        self.assertEqual(buf[18:20], bytes([0xFF, 6]))
        c = decode_chunk(buf)
        self.assertEqual((c.lod, c.sub, c.key, c.n), (-1, 6, (1, 0, -1), 2))
        # Octant 6 = (0, 1, 1): +0.32 m in y and z from the chunk's corner.
        corner = np.array([0.64, 0.32, -0.64 + 0.32])
        np.testing.assert_allclose(chunk_origin(1, 0, -1, -1, sub=6), corner)
        np.testing.assert_allclose(
            chunk_points(c), [corner + 0.005, corner + 0.315], atol=1e-6
        )
        d = decode_chunk(encode_delete(5, (1, 0, -1), -1, 0, sub=3))
        self.assertTrue(d.delete_chunk and d.lod == -1 and d.sub == 3)
        # LOD 0 and 1 messages are unchanged: octant byte 0.
        self.assertEqual(encode_chunk(1, (0, 0, 0), 0, 1, [0], [[0] * 3], [0])[19], 0)

    def test_fine_level_rejects_bad_octants(self) -> None:
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), 0, 1, [], [], [], sub=1)
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), -1, 1, [], [], [], sub=8)
        with self.assertRaises(ValueError):
            encode_chunk(1, (0, 0, 0), -2, 1, [], [], [])
        good = encode_chunk(1, (0, 0, 0), 0, 1, [0], [[0] * 3], [0])
        for name, buf in {
            "octant at lod 0": good[:19] + bytes([3]) + good[20:],
            "octant 8": good[:18] + bytes([0xFF, 8]) + good[20:],
            "lod -2": good[:18] + bytes([0xFE]) + good[19:],
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                decode_chunk(buf)


def _spec(slot: str, serial: int = 1) -> DepthSourceSpec:
    return DepthSourceSpec(
        slot, serial, "ZED X Mini", "stereo-shm", {"name": slot}, "HD1200"
    )


class TestFeed(unittest.TestCase):
    def setUp(self) -> None:
        feed.clear_history()
        self.addCleanup(feed.clear_history)
        self.addCleanup(feed.set_depth_sources, None, [])

    def test_joints_publish_and_read(self) -> None:
        for i in range(5):
            feed.publish_joints(
                100.0 + i * 0.01, np.full(8, i), [i] * 8, 0.5 if i else None
            )
        got = feed.joints_since(100.015)
        self.assertEqual([s.t for s in got], [100.02, 100.03, 100.04])
        self.assertEqual(got[0].q_left.shape, (8,))
        self.assertEqual(got[0].q_left[0], 2.0)
        self.assertEqual(feed.latest_joints().lift_raised, 0.5)
        self.assertIsNone(feed.joints_since(0)[0].lift_raised)
        self.assertEqual(feed.joints_since(200), [])

    def test_joints_copied(self) -> None:
        q = np.zeros(8)
        feed.publish_joints(1.0, q, q, None)
        q[0] = 5
        self.assertEqual(feed.latest_joints().q_left[0], 0)

    def test_joints_validate(self) -> None:
        with self.assertRaises(ValueError):
            feed.publish_joints(1.0, np.zeros(7), np.zeros(8), None)
        with self.assertRaises(ValueError):
            feed.publish_base(1.0, np.eye(3), "lidar", 0)
        with self.assertRaises(ValueError):
            feed.publish_base(1.0, np.eye(4), "gps", 0)  # type: ignore[arg-type]

    def test_history_bounded(self) -> None:
        for i in range(0, 1201):
            feed.publish_joints(i * 0.01, np.zeros(8), np.zeros(8), None)
        got = feed.joints_since(-1)
        self.assertAlmostEqual(got[0].t, 2.0)
        self.assertAlmostEqual(got[-1].t, 12.0)

    def test_base_out_of_order(self) -> None:
        T = np.eye(4)
        feed.publish_base(5.0, T, "lidar", 1)
        feed.publish_base(4.9, T, "lidar", 1)
        feed.publish_base(5.1, T, "odometry", 1)
        self.assertEqual([s.t for s in feed.base_since(4.95)], [5.0, 5.1])
        self.assertEqual([s.t for s in feed.base_since(0)], [4.9, 5.0, 5.1])
        self.assertEqual(feed.latest_base().source, "odometry")
        feed.publish_base(20.0, T, "fixed", 2)
        self.assertEqual([s.t for s in feed.base_since(0)], [20.0])

    def test_read_batch_cursor(self) -> None:
        batch, cur = feed.read_batch(0)
        self.assertFalse(batch)
        feed.publish_joints(1.0, np.zeros(8), np.zeros(8), None)
        feed.publish_base(0.5, np.eye(4), "lidar", 0)
        batch, cur = feed.read_batch(cur)
        self.assertEqual(len(batch.joints), 1)
        self.assertEqual(len(batch.base), 1)
        # A late base pose (older t) still arrives through the cursor.
        feed.publish_joints(1.1, np.zeros(8), np.zeros(8), None)
        feed.publish_base(0.9, np.eye(4), "lidar", 0)
        batch, cur2 = feed.read_batch(cur)
        self.assertEqual([s.t for s in batch.joints], [1.1])
        self.assertEqual([s.t for s in batch.base], [0.9])
        self.assertGreater(cur2, cur)
        batch, _ = feed.read_batch(cur2)
        self.assertFalse(batch)

    def test_clear_history(self) -> None:
        feed.publish_joints(1.0, np.zeros(8), np.zeros(8), None)
        feed.publish_base(1.0, np.eye(4), "fixed", 0)
        feed.clear_history()
        self.assertIsNone(feed.latest_joints())
        self.assertIsNone(feed.latest_base())

    def test_sources_owners_and_clear(self) -> None:
        a, b = object(), object()
        calls: list[list[DepthSourceSpec]] = []
        unsubscribe = feed.subscribe(calls.append)
        self.addCleanup(unsubscribe)

        feed.set_depth_sources(a, [_spec("head")])
        self.assertEqual([s.slot for s in feed.current_sources()], ["head"])
        feed.set_depth_sources(a, [_spec("head")])  # unchanged: no callback
        self.assertEqual(len(calls), 1)

        feed.set_depth_sources(b, [_spec("head"), _spec("left_wrist", 2)])
        self.assertEqual(len(calls), 2)
        feed.clear(a)  # stale owner: ignored
        self.assertEqual(len(feed.current_sources()), 2)
        self.assertEqual(len(calls), 2)
        feed.clear(b)
        self.assertEqual(feed.current_sources(), [])
        self.assertEqual(calls[-1], [])
        self.assertEqual(len(calls), 3)

        unsubscribe()
        feed.set_depth_sources(a, [_spec("head")])
        self.assertEqual(len(calls), 3)
        feed.clear(a)

    def test_subscriber_error_does_not_break_publisher(self) -> None:
        def boom(_: list[DepthSourceSpec]) -> None:
            raise RuntimeError("boom")

        unsubscribe = feed.subscribe(boom)
        self.addCleanup(unsubscribe)
        owner = object()
        with self.assertLogs("almond_axol.scene.feed", "ERROR"):
            feed.set_depth_sources(owner, [_spec("head")])
        self.assertEqual(len(feed.current_sources()), 1)
        feed.clear(owner)

    def test_threaded_publish(self) -> None:
        def pub(k: int) -> None:
            for i in range(200):
                feed.publish_joints(k + i * 1e-4, np.zeros(8), np.zeros(8), None)

        threads = [threading.Thread(target=pub, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        batch, _ = feed.read_batch(0)
        self.assertEqual(len(batch.joints), 800)
        self.assertEqual(len({s.seq for s in batch.joints}), 800)


class TestTypes(unittest.TestCase):
    def test_dataclasses(self) -> None:
        f = DepthFrame(
            "head",
            1.0,
            np.zeros((4, 6), np.float32),
            np.zeros((4, 6, 3), np.uint8),
            (1.0, 1.0, 3.0, 2.0),
            6,
            4,
        )
        self.assertEqual((f.w, f.h), (6, 4))
        with self.assertRaises(AttributeError):
            f.t = 2.0  # type: ignore[misc]
        self.assertEqual(_spec("head"), _spec("head"))
        hit = PickHit(np.zeros(3), np.array([0.0, 0.0, 1.0]))
        self.assertEqual(hit.normal[2], 1.0)


if __name__ == "__main__":
    unittest.main()
