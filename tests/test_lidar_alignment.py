"""``axol calibration.lidar``: the solve, what is saved and where it is used."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from almond_axol.cli.lidar import align, setup
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.kinematics import calibrated
from almond_axol.lidar import alignment as al
from almond_axol.lidar.config import LidarConfig, LidarMount
from almond_axol.recording.mcap.scene import Scene
from almond_axol.recording.mcap.urdf_tree import UrdfTree

SERIAL = "HUB1"
MOUNT = LidarMount(x=0.215, z=0.153, roll=-8.0, yaw=-90.0)
JELLY_V2 = urdf_path(
    AxolModel.MOBILE, jelly="v2", wrist_camera="zed_x_nano", head=False
)


def pose(x: float, y: float, yaw: float) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    out[:2, 3] = x, y
    return out


def drive(t: np.ndarray) -> np.ndarray:
    """The base's true path: out and back twice, then a turn each way."""
    out = []
    for s in t:
        if s < 40:
            out.append(pose(0.75 * (1 - math.cos(2 * math.pi * s / 20)), 0.0, 0.0))
        else:
            out.append(pose(0, 0, 1.6 * (1 - math.cos(2 * math.pi * (s - 40) / 20))))
    return np.array(out)


def made(
    lidar_yaw: float, body: tuple[float, float], noise: float = 0.002, seconds=80.0
) -> tuple[al.Track, list[al.Pair]]:
    """A drive as the sensors report it: the lidar really at ``lidar_yaw`` but
    set to :data:`MOUNT`, the body really shifted by ``body``."""
    rng = np.random.default_rng(1)
    t = np.arange(0.0, seconds, 0.1)
    true = drive(t)
    real = LidarMount(**{**MOUNT.__dict__, "yaw": lidar_yaw}).matrix()
    wrong = MOUNT.matrix() @ np.linalg.inv(real)
    # The lidar's odometry in the base frame its set mount gives.
    seen = wrong @ true @ np.linalg.inv(wrong)
    track = al.Track(t, seen)
    shift = pose(*body, 0.0)
    pairs = []
    for i in range(0, len(t) - 20, 3):
        motion = np.linalg.inv(true[i]) @ true[i + 20]
        motion = np.linalg.inv(shift) @ motion @ shift
        motion[:3, 3] += rng.normal(0, noise, 3)
        pairs.append(al.Pair(t[i], t[i + 20], motion))
    return track, pairs


class SolveTest(unittest.TestCase):
    def test_finds_the_heading_and_the_body(self) -> None:
        track, pairs = made(-88.7, (0.029, 0.005))
        result = al.measure(track, pairs, MOUNT)
        self.assertAlmostEqual(result.lidar_yaw, -88.7, delta=0.08)
        self.assertAlmostEqual(result.body[0], 0.029, delta=0.002)
        self.assertAlmostEqual(result.body[1], 0.005, delta=0.002)
        self.assertEqual(al.problems(result), [])

    def test_adds_to_the_shift_already_in_use(self) -> None:
        track, pairs = made(-90.0, (0.004, 0.0))
        result = al.measure(track, pairs, MOUNT, (0.025, 0.001))
        self.assertAlmostEqual(result.body[0], 0.029, delta=0.002)
        self.assertAlmostEqual(result.turned, 0.0, delta=0.08)

    def test_refuses_a_drive_without_turns(self) -> None:
        track, pairs = made(-88.7, (0.029, 0.0), seconds=40.0)
        self.assertIn("turned", " ".join(al.problems(al.measure(track, pairs, MOUNT))))

    def test_refuses_what_a_mount_cannot_be(self) -> None:
        track, pairs = made(-80.0, (0.029, 0.0))
        self.assertIn("heading", " ".join(al.problems(al.measure(track, pairs, MOUNT))))
        track, pairs = made(-90.0, (0.1, 0.0))
        self.assertIn(
            "upper body", " ".join(al.problems(al.measure(track, pairs, MOUNT)))
        )

    def test_too_few_views(self) -> None:
        track, pairs = made(-90.0, (0.0, 0.0))
        with self.assertRaises(al.AlignmentError):
            al.solve(track, pairs[:20])

    def test_a_leaning_head_camera_is_not_a_moved_body(self) -> None:
        head = np.array([0.1, 0.0, 1.35])
        track, pairs = made(-88.7, (0.029, 0.005))
        for degrees, refused in ((1.0, False), (3.0, True)):
            lean = np.eye(4)
            lean[:3, :3] = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
            lean[:3, 3] = head - lean[:3, :3] @ head
            leaned = [
                al.Pair(p.t0, p.t1, np.linalg.inv(lean) @ p.motion @ lean)
                for p in pairs
            ]
            result = al.measure(track, leaned, MOUNT, head=head)
            np.testing.assert_allclose(result.body, (0.029, 0.005), atol=0.003)
            self.assertAlmostEqual(result.lean_deg, degrees, delta=0.15)
            self.assertEqual("leans" in " ".join(al.problems(result)), refused)


class CameraMotionTest(unittest.TestCase):
    def test_reads_the_motion_from_two_views_of_a_room(self) -> None:
        """Two textured planes, drawn from two places."""
        rng = np.random.default_rng(3)
        import cv2

        texture = cv2.GaussianBlur(
            rng.integers(0, 255, (900, 1600), np.uint8), (0, 0), 2.0
        )
        texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX)
        w, h, f = 640, 400, 380.0
        k = (f, f, w / 2 - 0.5, h / 2 - 0.5)

        def view(cam: np.ndarray) -> al.Features:
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            ray = np.stack(((u - k[2]) / f, (v - k[3]) / f, np.ones_like(u, float)), -1)
            ray_w = ray @ cam[:3, :3].T
            depth = np.full((h, w), np.inf)
            gray = np.zeros((h, w), np.uint8)
            for z, left in ((3.0, False), (2.2, True)):
                s = (z - cam[2, 3]) / ray_w[..., 2]
                p = cam[:3, 3] + ray_w * s[..., None]
                on = (s < depth) & ((p[..., 0] < -0.2) | (not left))
                img = cv2.remap(
                    texture,
                    (p[..., 0] * 200 + 800).astype(np.float32),
                    (p[..., 1] * 200 + 450).astype(np.float32),
                    cv2.INTER_LINEAR,
                )
                gray[on], depth[on] = img[on], s[on]
            return al.features(0.0, gray, depth, k)

        there = np.eye(4)
        there[:3, :3] = Rotation.from_euler("y", 4, degrees=True).as_matrix()
        there[:3, 3] = 0.05, 0.0, 0.2
        got = al.camera_motion(view(np.eye(4)), view(there))
        assert got is not None
        np.testing.assert_allclose(got[:3, 3], there[:3, 3], atol=0.006)
        turn = Rotation.from_matrix(got[:3, :3].T @ there[:3, :3]).magnitude()
        self.assertLess(math.degrees(turn), 0.15)


class _Home(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        patch = mock.patch.dict(os.environ, {"ALMOND_HOME": tmp.name})
        patch.start()
        self.addCleanup(patch.stop)

    def save(self, body: tuple[float, float] = (0.029, 0.001)) -> None:
        track, pairs = made(-88.7, body)
        result = al.measure(track, pairs, MOUNT)
        al.save(result, robot_serial=SERIAL, measured_at="2026-12-29T00:00:00Z")


class ModelTest(_Home):
    def _root(self, xml: str) -> np.ndarray:
        return UrdfTree(xml).fk("jelly", "root", {})

    def test_teleops_model_moves_the_body(self) -> None:
        self.save()
        model = calibrated.resolve(
            JELLY_V2, robot_serial=SERIAL, cache_dir=self.home / "cache"
        )
        self.assertFalse(model.in_use)
        self.assertIsNotNone(model.urdf)
        self.assertNotEqual(model.status()["model_id"], "")
        moved = self._root(model.path.read_text()) - self._root(JELLY_V2.read_text())
        np.testing.assert_allclose(moved[:3, 3], [0.029, 0.001, 0], atol=0.002)

    def test_not_for_another_robot_sim_or_a_robot_off_jelly(self) -> None:
        self.save()
        for kwargs in (
            {"robot_serial": "OTHER"},
            {"robot_serial": SERIAL, "sim": True},
            {"robot_serial": SERIAL, "enabled": False},
        ):
            with self.subTest(kwargs):
                self.assertIsNone(calibrated.resolve(JELLY_V2, **kwargs).urdf)
        for model in (AxolModel.CLASSIC, AxolModel.OWL):
            nominal = urdf_path(model, head=False)
            with self.subTest(model):
                self.assertIsNone(calibrated.resolve(nominal, robot_serial=SERIAL).urdf)

    def test_recordings_use_the_same_body(self) -> None:
        self.save()
        build = dict(
            has_gripper=True,
            jelly_wheels=True,
            jelly_lift=True,
            cameras={},
            calibration_dir=self.home,
        )
        plain = Scene.build(JELLY_V2, **build)
        moved = Scene.build(JELLY_V2, robot_serial=SERIAL, **build)
        shift = self._root(moved.tree.xml) - self._root(plain.tree.xml)
        np.testing.assert_allclose(shift[:3, 3], [0.029, 0.001, 0], atol=0.002)
        self.assertEqual(plain.body_on_jelly_m, (0.0, 0.0))
        self.assertEqual(moved.body_on_jelly_m, al.body_shift(SERIAL))

    def test_a_damaged_file_is_ignored(self) -> None:
        al.path().write_text("{")
        self.assertEqual(al.body_shift(SERIAL), (0.0, 0.0))
        self.save()
        doc = json.loads(al.path().read_text())
        doc["body_on_jelly_m"] = [0.5, 0.0]
        al.path().write_text(json.dumps(doc))
        self.assertEqual(al.body_shift(SERIAL), (0.0, 0.0))


class CommandTest(_Home):
    def setUp(self) -> None:
        super().setUp()
        LidarConfig(lidar_ip="1.2.3.4", host_ip="1.2.3.5", mount=MOUNT).save()
        self.answers = {
            "/api/op/status": {
                "running": True,
                "session": {"command": "teleop", "args": {}},
            },
            "/api/calibration/status": {"body_on_jelly_m": [0.0, 0.0]},
        }
        self.track, self.pairs = made(-88.7, (0.029, 0.0))
        for name, value in (
            ("_status", lambda _h, _p, path: self.answers[path]),
            ("head_on_base", lambda *_a: np.eye(4)),
            ("motions", lambda *_a: self.pairs),
        ):
            patch = mock.patch.object(align, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_it(self, **flags: bool) -> None:
        async def capture(_host, _port, got, _pool) -> None:
            got.times, got.poses = list(self.track.t), list(self.track.poses)

        args = argparse.Namespace(
            host="localhost", port=8001, **{"dry_run": False, "reset": False, **flags}
        )
        align.run(args, capture=capture, serial=lambda: SERIAL)

    def test_saves_both(self) -> None:
        self.run_it()
        mount = LidarConfig.load().mount
        self.assertAlmostEqual(mount.yaw, -88.7, delta=0.08)
        self.assertEqual((mount.x, mount.roll), (MOUNT.x, MOUNT.roll))
        self.assertAlmostEqual(al.body_shift(SERIAL)[0], 0.029, delta=0.002)
        self.run_it(reset=True)
        self.assertEqual(al.body_shift(SERIAL), (0.0, 0.0))

    def test_saves_nothing(self) -> None:
        self.run_it(dry_run=True)
        self.track, self.pairs = made(-80.0, (0.0, 0.0))
        with self.assertRaisesRegex(SystemExit, "Nothing was saved"):
            self.run_it()
        self.answers["/api/op/status"]["session"]["args"]["sim"] = True
        with self.assertRaisesRegex(SystemExit, "sim"):
            self.run_it()
        del self.answers["/api/op/status"]["session"]["args"]["sim"]
        self.answers["/api/calibration/status"] = {}
        with self.assertRaisesRegex(SystemExit, "which calibration Teleop uses"):
            self.run_it()
        self.answers["/api/op/status"] = {"running": False}
        with self.assertRaisesRegex(SystemExit, "Teleop isn't running"):
            self.run_it()
        self.answers["/api/op/status"] = {}
        with self.assertRaisesRegex(SystemExit, "Can't reach the robot's server"):
            self.run_it()
        self.assertEqual(LidarConfig.load().mount.yaw, -90.0)
        self.assertFalse(al.path().exists())

    def test_a_stop_saves_nothing(self) -> None:
        async def stopped(*_args) -> None:
            raise KeyboardInterrupt

        async def cut_off(*_args) -> None:
            raise ConnectionResetError("gone")

        args = argparse.Namespace(host="h", port=1, dry_run=False, reset=False)
        with self.assertRaisesRegex(SystemExit, "Stopped. Nothing was saved."):
            align.run(args, capture=stopped, serial=lambda: SERIAL)
        with self.assertRaisesRegex(SystemExit, "Lost the connection"):
            align.run(args, capture=cut_off, serial=lambda: SERIAL)
        self.assertFalse(al.path().exists())


class MotionsTest(unittest.TestCase):
    def test_a_long_drive_compares_pairs_from_all_of_it(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        t = np.arange(0.0, 80.0, 0.1)
        track = al.Track(t, drive(t))
        frames = [
            al.Features(s, *(np.empty((0, n)) for n in (2, 3, 128)), np.eye(3))
            for s in np.arange(0.0, 80.0, 0.25)
        ]
        with (
            ThreadPoolExecutor(2) as pool,
            mock.patch.object(al, "camera_motion", lambda *_a: np.eye(4)),
        ):
            pairs = align.motions(frames, np.eye(4), pool, track)
        self.assertEqual(len(pairs), align.MAX_PAIRS)
        self.assertLess(pairs[0].t0, 3.0)
        self.assertGreater(pairs[-1].t0, 74.0)


class ConfigTest(_Home):
    def test_a_damaged_config_means_no_lidar(self) -> None:
        from almond_axol.serve.commands import command_specs

        for text in ("[]", "null", '{"mount": {"yaw": null}}', '{"mount": 3}', "{"):
            (self.home / "lidar.json").write_text(text)
            with self.assertRaises(ValueError, msg=text):
                LidarConfig.load()
            ids = [spec["id"] for spec in command_specs()]
            self.assertIn("teleop", ids)
            self.assertNotIn("calibration.lidar", ids)


class HeadTest(unittest.TestCase):
    """The head camera on the base, from the scene's map frame."""

    def frames(self, moved: float = 0.0) -> tuple[al.Track, list]:
        t = np.arange(0.0, 20.0, 0.25)
        path = np.array([pose(0.1 * min(max(s - 5, 0), 10), 0, 0) for s in t])
        self.head = pose(0.1, 0.0, 0.02)
        out = []
        for i, s in enumerate(t):
            head = self.head.copy()
            head[0, 3] += moved if s > 10 else 0.0
            empty = al.Features(s, *(np.empty((0, n)) for n in (2, 3, 128)), np.eye(3))
            out.append((empty, path[i] @ head))
        return al.Track(t, path), out

    def test_reads_it_from_the_still_moments(self) -> None:
        got = align.head_on_base(*self.frames())
        np.testing.assert_allclose(got, self.head, atol=1e-9)

    def test_a_lift_moved_during_the_drive_is_refused(self) -> None:
        with self.assertRaisesRegex(al.AlignmentError, "head camera moved"):
            align.head_on_base(*self.frames(moved=0.05))

    def test_waits_until_the_scene_settled(self) -> None:
        from concurrent.futures import Future

        def filled(drift: float) -> align.Drive:
            drive = align.Drive()
            for s in np.arange(0.0, 10.0, 0.25):
                drive.times.append(float(s))
                drive.poses.append(np.eye(4))
                head = pose(0.1, 0, 0)
                head[2, 3] = 1.4 + drift * s
                empty = al.Features(
                    s, *(np.empty((0, n)) for n in (2, 3, 128)), np.eye(3)
                )
                future: Future = Future()
                future.set_result((empty, head))
                drive.frames.append(future)
            return drive

        self.assertFalse(filled(0.002).settled())
        self.assertTrue(filled(0.0).settled())

    def test_a_map_that_starts_over_is_refused(self) -> None:
        drive = align.Drive()
        m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
        message = {"type": "pose", "t": 1.0, "m": m, "epoch": 0, "state": "mapping"}
        drive.lidar_message(json.dumps(message))
        # Before the drive, a new map only starts the wait again.
        drive.lidar_message(json.dumps({**message, "t": 1.5, "epoch": 1}))
        self.assertEqual(drive.times, [1.5])
        drive.driving = True
        with self.assertRaises(al.AlignmentError):
            drive.lidar_message(json.dumps({**message, "t": 2.0, "epoch": 2}))


class SetupDefaultTest(unittest.TestCase):
    def test_jelly_v2_has_a_place_for_the_lidar(self) -> None:
        with mock.patch.object(calibrated, "settings_urdf", return_value=JELLY_V2):
            mount = setup.design_mount()
        assert mount is not None
        self.assertAlmostEqual(mount.x, 0.215, delta=0.002)
        self.assertAlmostEqual(mount.y, 0.0, delta=0.002)
        self.assertAlmostEqual(mount.z, 0.153, delta=0.005)
        self.assertAlmostEqual(mount.roll, -8.0, delta=0.2)
        self.assertAlmostEqual(mount.yaw, -90.0, delta=0.2)

    def test_other_robots_have_none(self) -> None:
        owl = urdf_path(AxolModel.OWL, head=False)
        with mock.patch.object(calibrated, "settings_urdf", return_value=owl):
            self.assertIsNone(setup.design_mount())


if __name__ == "__main__":
    unittest.main()
