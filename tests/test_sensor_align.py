"""Sensor alignment (scene/align.py): known offsets come back out."""

from __future__ import annotations

import unittest

import numpy as np

from almond_axol.diagnostics.sensor_align import place_scans
from almond_axol.scene import align
from almond_axol.scene.clouds import CloudFrame, decode_cloud, encode_cloud


def _box_room(rng: np.random.Generator, n: int = 60_000) -> np.ndarray:
    """Points on a floor, two walls and a shelf of boxes: edges in every
    direction."""
    parts = []
    k = n // 6
    # floor z=0, x 0..2, y -1..1
    parts.append(np.c_[rng.uniform(0, 2, k), rng.uniform(-1, 1, k), np.zeros(k)])
    # back wall x=2
    parts.append(np.c_[np.full(k, 2.0), rng.uniform(-1, 1, k), rng.uniform(0, 1.5, k)])
    # side wall y=1
    parts.append(np.c_[rng.uniform(0, 2, k), np.ones(k), rng.uniform(0, 1.5, k)])
    # box: front face x=1.2, top z=0.6, side y=-0.2
    parts.append(
        np.c_[np.full(k, 1.2), rng.uniform(-0.2, 0.3, k), rng.uniform(0, 0.6, k)]
    )
    parts.append(
        np.c_[rng.uniform(1.2, 1.6, k), rng.uniform(-0.2, 0.3, k), np.full(k, 0.6)]
    )
    parts.append(
        np.c_[rng.uniform(1.2, 1.6, k), np.full(k, -0.2), rng.uniform(0, 0.6, k)]
    )
    return np.concatenate(parts)


def _turn(deg: tuple[float, float, float]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.radians(deg)).as_matrix()


class RegisterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(3)
        self.room = _box_room(self.rng)
        self.surface = align.Surface.of(self.room)
        self.center = np.array([0.6, 0.1, 0.9])

    def _seen_from_wrong_pose(
        self, shift: np.ndarray, deg: tuple[float, float, float]
    ) -> np.ndarray:
        """The room as a sensor at ``center`` sees it when the model puts the
        sensor ``shift`` away and turned ``deg``: its points come out moved."""
        pts = _box_room(np.random.default_rng(7), 30_000)
        R = _turn(deg)
        return (pts - self.center) @ R.T + self.center + shift

    def test_a_known_offset_comes_back(self) -> None:
        shift = np.array([0.012, -0.008, 0.02])
        seen = self._seen_from_wrong_pose(shift, (0.8, -0.5, 1.0))
        f = align.fit("wrist", seen, "head", self.surface, self.center)
        assert f is not None
        # The correction undoes the error: the sensor moves back by about
        # the shift, and the points land on the room.
        np.testing.assert_allclose(f.shift_mm, -shift * 1000, atol=2.0)
        # The points came out moved by about +shift (plus the turn about the
        # centre), so the sensor puts things that far from the room.
        self.assertGreater(float(f.apart_mm @ shift), 0.0)
        self.assertAlmostEqual(f.angle_deg, np.linalg.norm([0.8, 0.5, 1.0]), delta=0.15)
        self.assertLess(f.after_mm, 1.0)
        self.assertGreater(f.before_mm, f.after_mm)
        self.assertEqual(f.weak, [])

    def test_a_flat_floor_pins_only_height_and_tilt(self) -> None:
        floor = self.room[self.room[:, 2] == 0.0]
        surface = align.Surface.of(floor)
        seen = floor[:20000] + np.array([0.0, 0.0, 0.01])
        f = align.fit("wrist", seen, "head", surface, self.center)
        assert f is not None
        self.assertAlmostEqual(f.shift_mm[2], -10.0, delta=1.0)
        self.assertAlmostEqual(f.apart_mm[2], 10.0, delta=1.0)
        self.assertIn("move along x", f.weak)
        self.assertIn("move along y", f.weak)
        self.assertIn("turn about z", f.weak)

    def test_the_inverse_is_reported_for_the_target(self) -> None:
        shift = np.array([0.0, 0.0, 0.015])
        seen = self._seen_from_wrong_pose(shift, (0.0, 0.0, 0.0))
        f = align.fit("lidar", seen, "head", self.surface, self.center, invert=True)
        assert f is not None
        self.assertEqual(f.source, "head")
        np.testing.assert_allclose(f.shift_mm, shift * 1000, atol=2.0)
        # The lidar's points sat 15 mm high against the room the head sees:
        # the head puts things 15 mm lower than the lidar.
        np.testing.assert_allclose(f.apart_mm, -shift * 1000, atol=2.0)

    def test_depth_scale_explains_a_scaled_camera(self) -> None:
        pts = _box_room(np.random.default_rng(9), 30_000)
        scaled = self.center + 1.04 * (pts - self.center)
        s, mm = align.depth_scale(scaled, self.surface, self.center)
        self.assertAlmostEqual(s, 1 / 1.04, delta=0.003)
        self.assertLess(mm, 1.5)


class CompareTest(unittest.TestCase):
    def _frame(self, slot: str, T: np.ndarray, world: np.ndarray) -> CloudFrame:
        """A depth frame of ``world`` from a pinhole camera at ``T`` (scene
        from camera), through the LPC1 codec."""
        w, h, f = 320, 200, 200.0
        K = (f, f, w / 2, h / 2)
        cam = (world - T[:3, 3]) @ T[:3, :3]
        front = cam[:, 2] > 0.1
        cam = cam[front]
        u = np.round(cam[:, 0] / cam[:, 2] * f + w / 2).astype(int)
        v = np.round(cam[:, 1] / cam[:, 2] * f + h / 2).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        depth = np.full((h, w), np.inf, np.float32)
        np.minimum.at(depth, (v[ok], u[ok]), cam[ok, 2].astype(np.float32))
        depth[~np.isfinite(depth)] = 0
        msg = encode_cloud(1, 1, 0.0, slot, K, T, depth, b"", (w, h))
        return decode_cloud(msg)

    def test_compare_finds_a_wrist_camera_that_sits_low(self) -> None:
        rng = np.random.default_rng(1)
        world = _box_room(rng, 400_000)

        def look(eye: np.ndarray, at: np.ndarray) -> np.ndarray:
            z = (at - eye) / np.linalg.norm(at - eye)
            x = np.cross(z, [0.0, 0.0, 1.0])
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            T = np.eye(4)
            T[:3, :3] = np.c_[x, y, z]
            T[:3, 3] = eye
            return T

        head_T = look(np.array([0.0, 0.0, 1.3]), np.array([1.4, 0.2, 0.3]))
        true_wrist = look(np.array([0.7, -0.4, 0.9]), np.array([1.4, 0.1, 0.4]))
        # The model puts the wrist camera 20 mm lower than it is.
        model_wrist = true_wrist.copy()
        model_wrist[2, 3] -= 0.02
        head = self._frame("overhead", head_T, world)
        wrist = self._frame("left_arm", true_wrist, world)
        wrist = CloudFrame(
            wrist.epoch, wrist.seq, wrist.flags, wrist.t, wrist.slot, wrist.K,
            model_wrist, wrist.depth, wrist.jpeg, wrist.image_size,
        )  # fmt: skip
        lidar = world[np.random.default_rng(2).choice(len(world), 30_000)]
        out = align.compare(
            align.Capture({"overhead": [head], "left_arm": [wrist]}, lidar)
        )
        f = out["left wrist camera to head camera"]
        assert isinstance(f, align.Fit)
        # It puts what it sees 20 mm low.
        self.assertAlmostEqual(f.apart_mm[2], -20.0, delta=3.0)
        self.assertLess(abs(f.apart_mm[0]) + abs(f.apart_mm[1]), 5.0)
        self.assertLess(f.after_mm, f.before_mm)
        lid = out["head camera to lidar"]
        assert isinstance(lid, align.Fit)
        self.assertLess(lid.distance_mm, 4.0)
        self.assertEqual(out["right wrist camera to head camera"], "no frames")
        lines = align.report_lines(out)
        self.assertTrue(any("left wrist camera" in line for line in lines))


class PlaceScansTest(unittest.TestCase):
    """The lidar's scans go where the 3D scene puts the robot."""

    def setUp(self) -> None:
        self.scans = {4: np.array([[1.0, 0.0, 0.2]]), 5: np.array([[2.0, 0.0, 0.2]])}
        T = np.eye(4)
        T[:3, :3] = _turn((0.0, 0.0, 90.0))
        T[:3, 3] = [1.06, 1.13, 0.0]
        self.poses = {4: T}

    def test_a_scene_at_the_base_leaves_the_scans_alone(self) -> None:
        pts, why = place_scans(self.scans, self.poses, "base")
        self.assertIsNone(why)
        np.testing.assert_allclose(pts, [[1.0, 0.0, 0.2], [2.0, 0.0, 0.2]])

    def test_a_scene_on_the_map_moves_each_scan_by_its_pose(self) -> None:
        pts, why = place_scans(self.scans, self.poses, "map")
        self.assertIsNone(why)
        np.testing.assert_allclose(pts, [[1.06, 2.13, 0.2]], atol=1e-9)

    def test_a_scene_on_the_map_needs_a_pose(self) -> None:
        self.assertIsNone(place_scans(self.scans, {}, "map")[0])
        self.assertIsNone(place_scans({}, self.poses, "base")[0])


if __name__ == "__main__":
    unittest.main()
