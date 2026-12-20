"""The calibration procedure: generated poses, view measures, the fit, the checks."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from almond_axol.camera_calibration.board import Board, Detection
from almond_axol.camera_calibration.optics import Lens
from almond_axol.camera_calibration.poses import (
    Coverage,
    distinct,
    image_tilt,
    look_at,
    tilt,
    tilted_indices,
    tilted_views,
)


def _pose(rot: np.ndarray, t) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = t
    return out


def _lens(fisheye: bool) -> Lens:
    return Lens.from_intrinsics(
        SimpleNamespace(
            fx=456.0 if fisheye else 735.0,
            fy=456.0 if fisheye else 735.0,
            cx=960.0,
            cy=600.0,
            width=1920,
            height=1200,
            distortion_model="equidistant" if fisheye else "rational_polynomial",
            d=(0.068, 0.0047, -0.0022, -4e-5)
            if fisheye
            else (0.109, 0.063, -2e-4, -1.6e-4, -0.039, 0.117, 0.1135, -0.0526),
        )
    )


class PoseMeasuresTest(unittest.TestCase):
    def test_look_at_points_the_lens_at_the_target(self) -> None:
        pose = look_at(
            np.array([0.1, 0.2, 0.5]), np.zeros(3), np.array([1.0, 0, 0]), 30
        )
        r = pose[:3, :3]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1.0)
        z = -pose[:3, 3] / np.linalg.norm(pose[:3, 3])
        np.testing.assert_allclose(r[:, 2], z, atol=1e-12)

    def test_tilt_and_distinct_poses(self) -> None:
        facing = _pose(np.eye(3), [0.0, 0.0, -0.3])  # camera on the board's -z side
        distance, angle, _direction = tilt(facing)
        self.assertAlmostEqual(distance, 0.3)
        self.assertAlmostEqual(angle, 0.0)
        tilted = _pose(
            Rotation.from_euler("x", 20, degrees=True).as_matrix(), [0, 0, -0.3]
        )
        self.assertAlmostEqual(tilt(tilted)[1], 20.0, places=6)
        close = _pose(np.eye(3), [0.01, 0.0, -0.3])
        far = _pose(np.eye(3), [0.06, 0.0, -0.3])
        self.assertEqual(distinct([facing, close, far]), [0, 2])

    def test_tilted_views_need_different_directions(self) -> None:
        def view(direction: float) -> np.ndarray:
            r = Rotation.from_euler("ZX", [direction, 20], degrees=True).as_matrix()
            return _pose(r, [0, 0, -0.3])

        self.assertEqual(tilted_views([view(0), view(5), view(90), view(180)]), 3)
        # The views it counts, in direction order.
        self.assertEqual(
            tilted_indices(
                [view(90), view(0), view(5), _pose(np.eye(3), [0, 0, -0.3])]
            ),
            [1, 0],
        )

    def test_image_tilt_points_at_the_edge_nearest_the_camera(self) -> None:
        for axis, turn, expected in (
            ("y", 25.0, 0.0),  # the board's edge on the image's right comes closer
            ("y", -25.0, 180.0),
            ("x", -25.0, 90.0),  # its edge at the image's bottom comes closer
        ):
            board_in_camera = _pose(
                Rotation.from_euler(axis, turn, degrees=True).as_matrix(),
                [0, 0, 0.6],
            )
            camera_in_board = np.linalg.inv(board_in_camera)
            angle, direction = image_tilt(camera_in_board)
            self.assertAlmostEqual(angle, 25.0, places=6)
            self.assertAlmostEqual(angle, tilt(camera_in_board)[1], places=6)
            self.assertAlmostEqual(abs(direction), expected, places=6)
            # The board's nearest edge lies that way from its centre.
            edges = [
                board_in_camera[:3, :3] @ np.array([dx, dy, 0.0])
                for dx, dy in ((0.1, 0), (-0.1, 0), (0, 0.1), (0, -0.1))
            ]
            nearest = min(edges, key=lambda p: p[2])
            toward = np.degrees(np.arctan2(nearest[1], nearest[0]))
            self.assertAlmostEqual(abs(toward), expected, places=6)

    def test_coverage(self) -> None:
        cov = Coverage(1920, 1200)
        cov.add(np.array([[10.0, 10.0], [960.0, 600.0], [1900.0, 1190.0]]))
        self.assertEqual(cov.quadrants, 2)
        self.assertTrue(cov.centre and cov.edge)
        self.assertEqual(len(cov.cells), 3)

    def test_a_wrist_view_can_put_the_board_anywhere_in_the_image(self) -> None:
        from almond_axol.camera_calibration.poses import _turned_to

        lens = _lens(True)
        target = np.array([0.1, -0.05, 0.0])
        camera = look_at(
            np.array([0.15, 0.1, 0.3]), target, np.array([1.0, 0.0, 0.0]), 20
        )
        # Up to 75 degrees off the axis (this lens sees past 90 at its corners).
        for pixel in ((450.0, 330.0), (1550.0, 600.0), (960.0, 1100.0)):
            turned = _turned_to(lens, camera, pixel)
            np.testing.assert_allclose(turned[:3, 3], camera[:3, 3])
            in_camera = np.linalg.inv(turned) @ np.append(target, 1.0)
            np.testing.assert_allclose(
                lens.project(in_camera[None, :3])[0], pixel, atol=0.5
            )

    def test_planned_coverage_counts_only_corners_the_detector_finds(self) -> None:
        from almond_axol.camera_calibration.poses import (
            _detectable,
            _project,
            _turned_to,
        )

        board = Board()
        lens = _lens(True)
        w, h = board.size_m
        # The camera 0.25 m above the board's centre, turned so the board's
        # centre lands near the image's right edge: part of it is cut off.
        centre = np.array([w / 2, h / 2, 0.0])
        camera = look_at(
            centre + np.array([0.0, 0.0, -0.25]), centre, np.array([1.0, 0, 0])
        )
        camera = _turned_to(lens, camera, (1550.0, 600.0))
        visible = _project(lens, camera, board.points)
        found = _detectable(lens, camera, board.points, board.square_m)
        self.assertGreater(len(visible), len(found))
        self.assertGreater(len(found), 12)
        # None of the kept corners sits at the cut edge of the board.
        self.assertLess(found[:, 0].max(), 1920 - 12)
        self.assertTrue(all(any(np.allclose(f, v) for v in visible) for f in found))


class HeadProgressTest(unittest.TestCase):
    """The head camera step's progress line says what's still needed."""

    @staticmethod
    def _cov(cells) -> Coverage:
        cov = Coverage(1920, 1200)
        cov.cells.update(cells)
        return cov

    def test_names_what_is_missing(self) -> None:
        from almond_axol.camera_calibration.robot import head_enough, head_progress

        # Everything but the image's top-right quarter (the robot's right,
        # so the operator's left, and higher) and one bottom-left cell.
        cells = {(u, v) for u in range(4) for v in range(4)}
        cells -= {(2, 0), (3, 0), (2, 1), (3, 1), (0, 3)}
        covs = [self._cov(cells)]
        text = head_progress(24, 24, 2, covs)
        self.assertEqual(
            text,
            "Head camera: 24 of 24 spots. Tilt it 15 degrees toward the camera "
            "from 2 more sides. Hold it higher on your left and lower on your right.",
        )
        self.assertFalse(head_enough(24, 24, 2, covs))

    def test_counts_spots_and_stops_when_enough(self) -> None:
        from almond_axol.camera_calibration.robot import head_enough, head_progress

        full = self._cov({(u, v) for u in range(4) for v in range(4)})
        self.assertEqual(
            head_progress(23, 24, 4, [full, full]),
            "Head camera: 23 of 24 spots. Hold the board still at 1 more spot.",
        )
        self.assertTrue(head_enough(24, 24, 4, [full, full]))
        # The other eye is short: it still counts.
        short = self._cov({(0, 0), (3, 3)})
        self.assertFalse(head_enough(24, 24, 4, [full, short]))
        self.assertIn("Hold it", head_progress(24, 24, 4, [full, short]))

    def test_two_quarters_on_one_side_read_as_one_place(self) -> None:
        from almond_axol.camera_calibration.robot import head_progress

        # Only the image's left half (the operator's right) is seen.
        covs = [self._cov({(u, v) for u in range(2) for v in range(4)})]
        self.assertTrue(
            head_progress(14, 14, 4, covs).endswith(
                "Hold it higher and lower on your left."
            )
        )

    def test_the_spot_count_stops_at_what_is_wanted(self) -> None:
        from almond_axol.camera_calibration.robot import head_progress

        short = self._cov({(0, 0), (3, 3)})
        text = head_progress(21, 14, 4, [short])
        self.assertTrue(text.startswith("Head camera: 14 of 14 spots."), text)


class HeadGuideTest(unittest.TestCase):
    """What the control panel draws for the head camera step."""

    def test_counts_each_cell_by_the_eyes_that_saw_it(self) -> None:
        from almond_axol.camera_calibration.robot import head_guide

        left, right = Coverage(1920, 1200), Coverage(1920, 1200)
        left.cells.update({(0, 0), (1, 0), (3, 3)})
        right.cells.update({(0, 0)})
        board = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.3]]
        guide = head_guide(21, 14, 5, [left, right], board)
        self.assertEqual(guide["kind"], "head")
        self.assertEqual(guide["aspect"], 1.6)
        self.assertEqual(guide["eyes"], 2)
        # Rows top to bottom, columns left to right in the image.
        self.assertEqual(guide["cells"][0], [2, 1, 0, 0])
        self.assertEqual(guide["cells"][3], [0, 0, 0, 1])
        self.assertEqual(guide["board"], board)
        self.assertEqual(guide["spots"], [14, 14])
        self.assertEqual(guide["tilts"], [4, 4])
        # Both eyes are short: the quarters with the most cells missing.
        self.assertEqual(len(guide["targets"]), 2)
        for target in guide["targets"]:
            self.assertIn(target, [[1, 0], [0, 1], [1, 1], [0, 0]])

    def test_says_what_is_still_needed(self) -> None:
        from almond_axol.camera_calibration.robot import head_guide

        full = Coverage(1920, 1200)
        full.cells.update({(u, v) for u in range(4) for v in range(4)})
        short = Coverage(1920, 1200)
        short.cells.update({(u, v) for u in range(4) for v in range(2)})
        guide = head_guide(3, 14, 4, [full, short], None)
        self.assertEqual(guide["needs"], ["spots", "areas"])
        # The eye with the fewest cells.
        self.assertEqual(guide["areas"], [8, 12])
        # No time limit: the step waits for what it needs.
        self.assertNotIn("time_left", guide)
        # Not seen: no tilt, no hold.
        self.assertIsNone(guide["tilt"])
        self.assertEqual(guide["hold"], {"state": "none", "progress": 0.0})
        self.assertEqual(guide["tilt_min"], 15.0)
        self.assertEqual(guide["tilt_done"], [])
        done = head_guide(14, 14, 4, [full, full], None)
        self.assertEqual(done["needs"], [])
        self.assertEqual(done["areas"], [12, 12])

    def test_shows_the_tilt_now_and_the_sides_done(self) -> None:
        from almond_axol.camera_calibration.robot import head_guide

        def held(axis: str, turn: float) -> np.ndarray:
            board_in_camera = _pose(
                Rotation.from_euler(axis, turn, degrees=True).as_matrix(),
                [0, 0, 0.6],
            )
            return np.linalg.inv(board_in_camera)

        cov = Coverage(1920, 1200)
        # Two tilted sides kept (right edge, bottom edge nearer) and one flat.
        poses = [held("y", 20), held("x", -20), held("y", 0)]
        board = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.3]]
        guide = head_guide(
            3,
            14,
            2,
            [cov],
            board,
            poses=poses,
            current=held("y", -18),
            hold="holding",
            hold_progress=0.5,
        )
        self.assertEqual(guide["hold"], {"state": "holding", "progress": 0.5})
        self.assertEqual(sorted(guide["tilt_done"]), [0.0, 90.0])
        tilt_now = guide["tilt"]
        self.assertAlmostEqual(tilt_now["angle"], 18.0)
        self.assertAlmostEqual(abs(tilt_now["direction"]), 180.0)
        self.assertTrue(tilt_now["new"])
        # Tilted the way of a side already kept: not a new side.
        again = head_guide(3, 14, 2, [cov], board, poses=poses, current=held("y", 22))
        self.assertFalse(again["tilt"]["new"])
        # Not tilted enough.
        flat = head_guide(3, 14, 2, [cov], board, poses=poses, current=held("y", -9))
        self.assertFalse(flat["tilt"]["new"])
        # Seen, with no hold given: moving.
        self.assertEqual(flat["hold"]["state"], "moving")

    def test_no_targets_once_every_eye_is_covered(self) -> None:
        from almond_axol.camera_calibration.robot import head_guide

        full = Coverage(1920, 1200)
        full.cells.update({(u, v) for u in range(4) for v in range(4)})
        guide = head_guide(3, 14, 1, [full], None)
        self.assertEqual(guide["targets"], [])
        self.assertIsNone(guide["board"])

    def test_the_board_outline_is_in_image_fractions(self) -> None:
        from almond_axol.camera_calibration.robot import board_outline

        # A grid of corners: its outline is the four outer corners.
        u, v = np.meshgrid(np.linspace(480, 960, 9), np.linspace(300, 600, 6))
        pixels = np.stack([u.ravel(), v.ravel()], axis=1)
        outline = board_outline(pixels, 1920, 1200)
        self.assertEqual(
            sorted(map(tuple, outline)),
            [(0.25, 0.25), (0.25, 0.5), (0.5, 0.25), (0.5, 0.5)],
        )
        self.assertEqual(board_outline(pixels[:2], 1920, 1200), [])


class PackageTest(unittest.TestCase):
    def test_ids_count_up_per_robot_and_day(self) -> None:
        from almond_axol.camera_calibration.package import next_id

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            when = datetime(2026, 12, 1, tzinfo=UTC)
            first = next_id("AXOL-0001", when, root)
            self.assertEqual(first, "AXOL-0001-20261201-01")
            (root / first).mkdir()
            (root / "AXOL-0001-20261201-07").mkdir()
            (root / "AXOL-0002-20261201-09").mkdir()
            self.assertEqual(next_id("AXOL-0001", when, root), "AXOL-0001-20261201-08")


class ProcedureTest(unittest.TestCase):
    """A recording made from exact projections: the fit finds the true
    mounts, and the checks see no error."""

    @classmethod
    def setUpClass(cls) -> None:
        from almond_axol.constants import AxolModel, urdf_path
        from almond_axol.recording.mcap.urdf_tree import UrdfTree
        from almond_axol.synthetic.episode import READY
        from almond_axol.synthetic.motion import ArmKinematics

        cls.board = Board()
        cls.tree = UrdfTree.load(urdf_path(AxolModel.MOBILE))
        cls.kin = ArmKinematics(cls.tree)
        cls.ready = READY
        cls.lenses = {
            "head_left": _lens(False),
            "head_right": _lens(False),
            "left_wrist": _lens(True),
            "right_wrist": _lens(True),
        }
        cad = {
            "head": cls.tree.fk("root", "head_camera_left_optical", {}),
            "left_wrist": cls.tree.fk("left_w2", "left_wrist_camera_optical", {}),
            "right_wrist": cls.tree.fk("right_w2", "right_wrist_camera_optical", {}),
        }

        def nudge(pose: np.ndarray, mm, deg) -> np.ndarray:
            r = Rotation.from_euler("xyz", deg, degrees=True).as_matrix()
            return pose @ _pose(r, np.asarray(mm) / 1000)

        cls.truth = {
            "head": nudge(cad["head"], (2.0, -1.0, 1.5), (0.3, -0.2, 0.1)),
            "left_wrist": nudge(cad["left_wrist"], (1.2, 0.8, -1.4), (-0.5, 0.3, 0.2)),
            "right_wrist": nudge(
                cad["right_wrist"], (-1.0, 1.2, 0.7), (0.4, 0.3, -0.4)
            ),
        }
        cls.stereo = _pose(
            Rotation.from_rotvec([0.002, 0.008, 0.001]).as_matrix(),
            [0.0498, -9e-5, 1.4e-4],
        )
        cls.rng = np.random.default_rng(3)
        cls.recording = cls._recording()
        cls.arm_joints = {
            side: list(cls.kin.joints[side]) for side in ("left", "right")
        }
        # Joints that read off by a fixed angle, as a real arm's do.
        names = cls.arm_joints
        # Shoulder 1 reads off by as much on each arm, which turns them apart
        # (their axes point opposite ways).
        cls.offsets = {
            names["left"][0]: np.radians(1.4),
            names["right"][0]: np.radians(1.4),
            names["left"][1]: np.radians(0.8),
            names["left"][4]: np.radians(-1.1),
            names["right"][2]: np.radians(2.3),
            names["right"][3]: np.radians(0.5),
            names["right"][5]: np.radians(-0.5),
        }
        cls.rng = np.random.default_rng(3)
        cls.offset_recording = cls._recording(cls.offsets)
        # Both arms sit turned on the shoulder bar (the way a common shoulder
        # 1 error and a bent bar would), and each wrist camera's IMU says
        # where up is.
        cls.arm_mounts = {
            names["left"][0]: Rotation.from_rotvec(
                np.radians([2.6, -0.6, 0.9])
            ).as_matrix(),
            names["right"][0]: Rotation.from_rotvec(
                np.radians([3.1, 0.4, 0.7])
            ).as_matrix(),
        }
        cls.mount_offsets = {
            k: v for k, v in cls.offsets.items() if k not in cls.arm_mounts
        }
        # Two joints turn about an axis a little off the drawing's.
        from almond_axol.camera_calibration.solve import tilted_axis

        cls.joint_axes = {
            names["left"][1]: tilted_axis(
                cls.tree.joints[names["left"][1]].axis, np.radians([0.0, 0.6])
            ),
            names["right"][3]: tilted_axis(
                cls.tree.joints[names["right"][3]].axis, np.radians([0.5, 0.0])
            ),
        }
        cls.rng = np.random.default_rng(3)
        cls.mount_recording = cls._recording(
            cls.mount_offsets, mounts=cls.arm_mounts, up=True, axes=cls.joint_axes
        )
        # The same arms, with each wrist camera's IMU sitting a little turned
        # in its camera, and the head camera's IMU read too.
        cls.imu_turns = {
            "left_wrist": Rotation.from_rotvec(np.radians([1.5, 0.4, 0.0])).as_matrix(),
            "right_wrist": Rotation.from_rotvec(
                np.radians([1.2, -0.6, 0.2])
            ).as_matrix(),
        }
        cls.rng = np.random.default_rng(3)
        cls.head_imu_recording = cls._recording(
            cls.mount_offsets,
            mounts=cls.arm_mounts,
            up=True,
            axes=cls.joint_axes,
            imus=cls.imu_turns,
            head_up=True,
        )
        # The same robot leaning 1.2 degrees back and 0.8 to the right.
        cls.stance = Rotation.from_rotvec(np.radians([0.8, -1.2, 0.0])).as_matrix()[
            :, 2
        ]
        cls.rng = np.random.default_rng(3)
        cls.lean_recording = cls._recording(
            cls.mount_offsets,
            mounts=cls.arm_mounts,
            up=True,
            axes=cls.joint_axes,
            imus=cls.imu_turns,
            head_up=True,
            stance=cls.stance,
        )
        # The same arms with the head camera where the drawing puts it, its
        # IMU not read, and boards held in the grippers.
        cad_truth = dict(cls.truth)
        cls.truth = {
            **cls.truth,
            "head": cls.tree.fk("root", "head_camera_left_optical", {}),
        }
        cls.rng = np.random.default_rng(3)
        cls.head_at_cad_recording = cls._recording(
            cls.mount_offsets,
            mounts=cls.arm_mounts,
            up=True,
            axes=cls.joint_axes,
            imus=cls.imu_turns,
        )
        cls.held_frames = cls._held_frames(
            cls.mount_offsets, cls.arm_mounts, cls.joint_axes
        )
        cls.head_at_cad_truth = cls.truth
        cls.truth = cad_truth

    @classmethod
    def _held_frames(cls, offsets, mounts, axes) -> list:
        """The head camera's views of the board clamped in each gripper while
        the arm moves it, through the true joints, mounts and axes."""
        from almond_axol.camera_calibration.recording import Frame
        from almond_axol.camera_calibration.solve import fk_turned

        rng = np.random.default_rng(5)
        head = cls.truth["head"]
        w, h = cls.board.size_m
        frames = []
        stamp = 10_000
        for side in ("left", "right"):
            names = cls.kin.joints[side]
            ready = dict(zip(names, cls.ready[side], strict=True))
            link = f"{side}_gripper"
            # The board faces the head camera with the arm at ready.
            grip = cls.tree.fk("root", link, ready)
            center = grip[:3, 3] + grip[:3, :3] @ np.array([0.0, 0.0, -0.13])
            z = center - head[:3, 3]
            z /= np.linalg.norm(z)
            x = np.cross([0.0, 0.0, 1.0], z)
            x /= np.linalg.norm(x)
            r = np.column_stack([x, np.cross(z, x), z])
            board = _pose(r, center - r @ np.array([w / 2, h / 2, 0.0]))
            in_grip = np.linalg.inv(grip) @ board
            for _ in range(14):
                q = {n: v + rng.normal(0.0, 0.2) for n, v in ready.items()}
                true = {n: v + (offsets or {}).get(n, 0.0) for n, v in q.items()}
                holder = fk_turned(cls.tree, "root", link, true, mounts, axes)
                det = cls._detect(cls.lenses["head_left"], head, holder @ in_grip)
                if det is not None:
                    stamp += 1
                    frames.append(Frame("head_left", stamp, det, q, f"held_{side}", 1))
        return frames

    def test_held_boards_measure_the_arms_against_the_head_camera(self) -> None:
        """Wrist IMUs that sit turned in their cameras turn the arms and the
        head camera together, and without the head camera's IMU nothing in
        the table views tells. The board held in each gripper, with the head
        camera at its CAD pose, measures each arm's turn directly."""
        import dataclasses

        from almond_axol.camera_calibration.checks import change
        from almond_axol.camera_calibration.procedure import fit

        recording = self.head_at_cad_recording
        mounts, solution = fit(recording, self.board, self.tree, self.arm_joints)
        worst = max(
            np.degrees(Rotation.from_matrix(solution.arm_mounts[n] @ t.T).magnitude())
            for n, t in self.arm_mounts.items()
        )
        self.assertGreater(worst, 0.3)
        held = self.held_frames
        self.assertGreaterEqual(sum(f.phase == "held_left" for f in held), 8)
        self.assertGreaterEqual(sum(f.phase == "held_right" for f in held), 8)
        mounts, solution = fit(
            recording, self.board, self.tree, self.arm_joints, held=held
        )
        for name, true in self.arm_mounts.items():
            off = Rotation.from_matrix(solution.arm_mounts[name] @ true.T).magnitude()
            self.assertLess(np.degrees(off), 0.1, name)
        for name, value in solution.joint_offsets.items():
            self.assertAlmostEqual(
                np.degrees(value),
                np.degrees(self.mount_offsets.get(name, 0.0)),
                delta=0.1,
            )
        for key in ("left_wrist", "right_wrist"):
            mm, deg = change(self.truth[key], mounts[key])
            self.assertLess(mm, 1.0, key)
            self.assertLess(deg, 0.1, key)
        mm, deg = change(self.head_at_cad_truth["head"], mounts["head"])
        self.assertLess(mm, 0.5)
        self.assertLess(deg, 0.05)
        # A view the camera can't place in a grip is left out, not an error.
        odd = dataclasses.replace(held[0], phase="table")
        fit(recording, self.board, self.tree, self.arm_joints, held=[odd])

    def test_wrist_views_keep_shoulder_2_off_the_top(self) -> None:
        from almond_axol.camera_calibration.poses import MAX_SHOULDER_2_RAD

        for key in ("left_wrist", "right_wrist"):
            frames = self.recording.frames[key]
            self.assertTrue(frames)
            for frame in frames:
                s2 = next(v for n, v in frame.joints.items() if n.endswith("s2_0"))
                self.assertLessEqual(abs(s2), MAX_SHOULDER_2_RAD)

    @classmethod
    def _detect(
        cls, lens: Lens, camera: np.ndarray, board_pose: np.ndarray
    ) -> Detection | None:
        in_camera = np.linalg.inv(camera) @ board_pose
        pts = cls.board.points @ in_camera[:3, :3].T + in_camera[:3, 3]
        px = lens.project(pts)
        ok = (
            (pts[:, 2] > 0.05)
            & (px[:, 0] >= 0)
            & (px[:, 0] < 1920)
            & (px[:, 1] >= 0)
            & (px[:, 1] < 1200)
        )
        # Far off the axis the lens model folds back into the image, which a
        # real image never shows: keep points whose pixel maps back to them.
        front = np.where(ok)[0]
        if len(front):
            back = lens.normalized(px[front])
            want = pts[front, :2] / pts[front, 2:]
            ok[front[np.linalg.norm(back - want, axis=1) > 1e-6]] = False
        if ok.sum() < 20:
            return None
        return Detection(np.nonzero(ok)[0], px[ok], markers=20)

    @classmethod
    def _recording(
        cls,
        offsets=None,
        mounts=None,
        up=False,
        axes=None,
        imus=None,
        head_up=False,
        stance=None,
    ):
        """Views projected through the true mounts. With ``offsets``, the
        arm's true joint angles are each reading plus its offset. With
        ``mounts``, the arms sit turned on the shoulder bar, and with
        ``axes`` those joints turn about those axes. With ``up``, each wrist
        view carries where its IMU says up is (root's z), turned in the
        camera by ``imus[camera]`` when given. With ``head_up``, so does each
        of the head camera's table views. With ``stance`` (up, in root), the
        robot leans: each IMU reads that up instead of root's z."""
        from almond_axol.camera_calibration.poses import head_board_poses, wrist_poses
        from almond_axol.camera_calibration.recording import Frame, Recording
        from almond_axol.camera_calibration.solve import fk_turned

        frames: dict[str, list] = {k: [] for k in cls.lenses}
        stamp = 0
        table_z = 0.417
        world_up = np.array([0.0, 0.0, 1.0]) if stance is None else np.asarray(stance)
        for placement, (x, y, yaw) in enumerate(
            ((0.56, 0.06, 8.0), (0.54, -0.07, -14.0)), start=1
        ):
            base = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
            r = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ base
            w, h = cls.board.size_m
            board = _pose(
                r, np.array([x, y, table_z]) - r @ np.array([w / 2, h / 2, 0.0])
            )
            for side in ("left", "right"):
                key = f"{side}_wrist"
                found = wrist_poses(
                    cls.kin,
                    side,
                    board_in_root=board,
                    board_size=cls.board.size_m,
                    points=cls.board.points,
                    lens=cls.lenses[key],
                    camera_in_gripper=cls.tree.fk(
                        f"{side}_gripper", f"{side}_wrist_camera_optical", {}
                    ),
                    table_z=table_z,
                    seed=dict(zip(cls.kin.joints[side], cls.ready[side], strict=True)),
                    count=6,
                    rng=cls.rng,
                    tries=80,
                )
                for pose in found:
                    stamp += 1
                    true = {
                        n: v + (offsets or {}).get(n, 0.0)
                        for n, v in pose.joints.items()
                    }
                    camera = (
                        fk_turned(cls.tree, "root", f"{side}_w2", true, mounts, axes)
                        @ cls.truth[key]
                    )
                    det = cls._detect(cls.lenses[key], camera, board)
                    reading = (imus or {}).get(key, np.eye(3)) @ (
                        camera[:3, :3].T @ world_up
                    )
                    if det is not None:
                        frames[key].append(
                            Frame(
                                key,
                                stamp,
                                det,
                                dict(pose.joints),
                                "table",
                                placement,
                                reading if up else None,
                            )
                        )
            # The head camera sees the board at each still moment; with its
            # IMU read, keep a few of them.
            for _ in range(3 if head_up else 1):
                stamp += 1
                for eye, camera in (
                    ("head_left", cls.truth["head"]),
                    ("head_right", cls.truth["head"] @ cls.stereo),
                ):
                    det = cls._detect(cls.lenses[eye], camera, board)
                    level = camera[:3, :3].T @ world_up
                    frames[eye].append(
                        Frame(
                            eye,
                            stamp,
                            det,
                            {},
                            "table",
                            placement,
                            level if head_up and eye == "head_left" else None,
                        )
                    )
        for board in head_board_poses(
            cls.lenses["head_left"],
            cls.truth["head"],
            board_size=cls.board.size_m,
            points=cls.board.points,
            count=8,
            rng=cls.rng,
            min_z=0.55,
        ):
            stamp += 1
            for eye, camera in (
                ("head_left", cls.truth["head"]),
                ("head_right", cls.truth["head"] @ cls.stereo),
            ):
                det = cls._detect(cls.lenses[eye], camera, board)
                if det is not None:
                    frames[eye].append(Frame(eye, stamp, det, {}, "head"))
        return Recording(
            path=Path("synthetic.mcap"),
            recording_id="r",
            sha256="0" * 64,
            metadata={},
            phases=[],
            lenses=cls.lenses,
            intrinsics={},
            frames=frames,
            stereo=cls.stereo,
        )

    def test_head_views_cover_both_eyes(self) -> None:
        from almond_axol.camera_calibration.poses import (
            Coverage,
            _detectable,
            _solid,
            head_board_poses,
        )

        square = self.board.square_m

        def coverage(boards, eye, key):
            lens = self.lenses[key]
            cov = Coverage(lens.width, lens.height)
            for board in boards:
                camera_in_board = np.linalg.inv(board) @ self.truth["head"] @ eye
                cov.add(
                    _solid(
                        _detectable(lens, camera_in_board, self.board.points, square),
                        lens.width,
                        lens.height,
                    )
                )
            return cov

        def plan(extra):
            return head_board_poses(
                self.lenses["head_left"],
                self.truth["head"],
                board_size=self.board.size_m,
                points=self.board.points,
                count=4,
                rng=np.random.default_rng(5),
                min_z=0.45,
                eyes=[(self.lenses["head_right"], self.stereo)],
                extra=extra,
            )

        few = plan(0)
        self.assertEqual(len(few), 4)
        short = coverage(few, np.eye(4), "head_left")
        self.assertLess(len(short.cells), 12)
        more = plan(12)
        self.assertGreater(len(more), 4)
        # The first poses don't change; the added ones fill both eyes.
        for a, b in zip(few, more[:4], strict=True):
            np.testing.assert_allclose(a, b)
        for eye, key in ((np.eye(4), "head_left"), (self.stereo, "head_right")):
            cov = coverage(more, eye, key)
            self.assertGreaterEqual(len(cov.cells), 12, key)
            self.assertEqual(cov.quadrants, 4, key)

    def test_the_fit_finds_the_true_mounts(self) -> None:
        from almond_axol.camera_calibration.checks import change
        from almond_axol.camera_calibration.procedure import fit

        self.assertGreaterEqual(len(self.recording.frames["left_wrist"]), 8)
        mounts, _solution = fit(self.recording, self.board, self.tree)
        for key, true in self.truth.items():
            mm, deg = change(true, mounts[key])
            self.assertLess(mm, 0.05, key)
            self.assertLess(deg, 0.01, key)

    def test_the_fit_finds_joint_offsets(self) -> None:
        from almond_axol.camera_calibration.checks import change
        from almond_axol.camera_calibration.procedure import fit

        mounts, solution = fit(
            self.offset_recording, self.board, self.tree, self.arm_joints
        )
        fitted = solution.joint_offsets
        # Wrist 3 is not fitted. Shoulder 1 is, as how far apart the arms are.
        for side in ("left", "right"):
            self.assertIn(self.arm_joints[side][0], fitted)
            self.assertNotIn(self.arm_joints[side][6], fitted)
        self.assertEqual(len(fitted), 12)
        for name, value in fitted.items():
            self.assertAlmostEqual(
                np.degrees(value), np.degrees(self.offsets.get(name, 0.0)), delta=0.02
            )
        for key, true in self.truth.items():
            mm, deg = change(true, mounts[key])
            self.assertLess(mm, 0.5, key)
            self.assertLess(deg, 0.05, key)
        # Without the offsets, no mount fits every view.
        _mounts, plain = fit(self.offset_recording, self.board, self.tree)
        self.assertEqual(plain.joint_offsets, {})
        self.assertGreater(plain.cameras["right_wrist"].rms_px, 2.0)
        # With none to find, the fitted offsets stay at zero.
        _mounts, clean = fit(self.recording, self.board, self.tree, self.arm_joints)
        for name, value in clean.joint_offsets.items():
            self.assertLess(abs(np.degrees(value)), 0.01, name)

    def test_the_imus_level_the_arms_mounts(self) -> None:
        from almond_axol.camera_calibration.checks import change
        from almond_axol.camera_calibration.procedure import fit

        mounts, solution = fit(
            self.mount_recording, self.board, self.tree, self.arm_joints
        )
        # Each arm's turn on the shoulder bar, shoulder 1's offset in it.
        self.assertEqual(set(solution.arm_mounts), set(self.arm_mounts))
        for name, true in self.arm_mounts.items():
            off = Rotation.from_matrix(solution.arm_mounts[name] @ true.T).magnitude()
            self.assertLess(np.degrees(off), 0.1, name)
            self.assertNotIn(name, solution.joint_offsets)
        self.assertEqual(len(solution.joint_offsets), 10)
        for name, value in solution.joint_offsets.items():
            self.assertAlmostEqual(
                np.degrees(value),
                np.degrees(self.mount_offsets.get(name, 0.0)),
                # The pull on the axis tilts leaves a little in the offsets.
                delta=0.1,
            )
        # The tilted axes are found, and the others stay as drawn.
        self.assertEqual(len(solution.joint_axes), 10)
        for name, axis in solution.joint_axes.items():
            true = self.joint_axes.get(name, self.tree.joints[name].axis)
            off = np.degrees(np.arccos(np.clip(axis @ true, -1.0, 1.0)))
            self.assertLess(off, 0.1, name)
        # The head camera keeps its own place: it doesn't take the arms' tilt
        # (about 3 degrees here, as the next test shows).
        for key, true in self.truth.items():
            mm, deg = change(true, mounts[key])
            self.assertLess(mm, 1.0, key)
            self.assertLess(deg, 0.15, key)

    def test_without_a_level_the_head_camera_takes_the_arms_tilt(self) -> None:
        import dataclasses

        from almond_axol.camera_calibration.checks import change
        from almond_axol.camera_calibration.procedure import fit

        blind = dataclasses.replace(
            self.mount_recording,
            frames={
                k: [dataclasses.replace(f, up=None) for f in v]
                for k, v in self.mount_recording.frames.items()
            },
        )
        mounts, solution = fit(blind, self.board, self.tree, self.arm_joints)
        self.assertEqual(solution.arm_mounts, {})
        self.assertIn(self.arm_joints["left"][0], solution.joint_offsets)
        _mm, deg = change(self.truth["head"], mounts["head"])
        self.assertGreater(deg, 2.0)

    def test_the_head_imu_holds_the_level_when_the_wrist_imus_sit_turned(
        self,
    ) -> None:
        """A wrist IMU turned in its camera turns the arms and the head
        camera together, which the board can't see. Leveled on the wrist
        IMUs alone, the head camera took that turn (about a degree here). The
        head camera's IMU holds it, and each wrist IMU's turn is fitted."""
        from almond_axol.camera_calibration.checks import change
        from almond_axol.camera_calibration.procedure import fit

        import dataclasses

        recording = self.head_imu_recording
        # Without the head camera's IMU, the wrist IMUs' turn tilts it.
        blind = dataclasses.replace(
            recording,
            frames={
                key: [
                    dataclasses.replace(f, up=None) if key == "head_left" else f
                    for f in frames
                ]
                for key, frames in recording.frames.items()
            },
        )
        mounts, solution = fit(blind, self.board, self.tree, self.arm_joints)
        self.assertEqual(solution.imu_turns, {})
        _mm, deg = change(self.truth["head"], mounts["head"])
        self.assertGreater(deg, 0.5)
        # With it, everything comes back.
        mounts, solution = fit(recording, self.board, self.tree, self.arm_joints)
        for key, true in self.truth.items():
            mm, deg = change(true, mounts[key])
            self.assertLess(mm, 1.0, key)
            self.assertLess(deg, 0.1, key)
        for name, true in self.arm_mounts.items():
            off = Rotation.from_matrix(solution.arm_mounts[name] @ true.T).magnitude()
            self.assertLess(np.degrees(off), 0.1, name)
        for name, value in solution.joint_offsets.items():
            self.assertAlmostEqual(
                np.degrees(value),
                np.degrees(self.mount_offsets.get(name, 0.0)),
                delta=0.1,
            )
        # Each wrist IMU's turn takes its readings back to the camera's up
        # (the part of the turn about up changes no reading).
        self.assertEqual(set(solution.imu_turns), set(self.imu_turns))
        for key, true in self.imu_turns.items():
            for frame in recording.frames[key]:
                fitted = solution.imu_turns[key] @ frame.up
                want = true.T @ frame.up
                angle = np.degrees(np.arccos(np.clip(fitted @ want, -1.0, 1.0)))
                self.assertLess(angle, 0.1, key)

    def test_a_leaning_robot_is_leveled_on_its_stance(self) -> None:
        """Taken for straight, a robot that leans turns the arms and the head
        camera by the lean. Leveled on its stance, everything comes back,
        and the level check passes."""
        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            Rig,
            change,
            level_and_reach,
            reach_poses,
        )
        from almond_axol.camera_calibration.procedure import fit

        recording = self.lean_recording
        mounts, solution = fit(recording, self.board, self.tree, self.arm_joints)
        _mm, deg = change(self.truth["head"], mounts["head"])
        self.assertGreater(deg, 1.0)
        mounts, solution = fit(
            recording, self.board, self.tree, self.arm_joints, self.stance
        )
        for key, true in self.truth.items():
            mm, deg = change(true, mounts[key])
            self.assertLess(mm, 1.0, key)
            self.assertLess(deg, 0.1, key)
        for name, true in self.arm_mounts.items():
            off = Rotation.from_matrix(solution.arm_mounts[name] @ true.T).magnitude()
            self.assertLess(np.degrees(off), 0.1, name)
        # The level check judges the head camera against the stance.
        rig = Rig(
            self.tree,
            self.truth,
            self.stereo,
            self.mount_offsets,
            self.arm_mounts,
            self.joint_axes,
        )
        poses = reach_poses(self.tree, ("left",))
        limits = ProcedureLimits()
        checks, block = level_and_reach(limits, rig, recording, rig, poses)
        self.assertGreater(block["head"]["tilt_deg"], 1.0)
        checks, block = level_and_reach(
            limits, rig, recording, rig, poses, stance=self.stance
        )
        self.assertLess(block["head"]["tilt_deg"], 0.01)
        self.assertLess(abs(block["head"]["floor_offset_mm"]), 0.5)
        self.assertTrue(next(c for c in checks if c.name == "head camera level").passed)
        np.testing.assert_allclose(block["stance_up"], self.stance, atol=1e-6)

    def test_a_head_imu_read_in_the_wrong_frame_is_not_used(self) -> None:
        import dataclasses

        from almond_axol.camera_calibration.procedure import head_imu_usable

        self.assertTrue(head_imu_usable(self.head_imu_recording, self.tree))
        # No head camera IMU readings.
        self.assertFalse(head_imu_usable(self.mount_recording, self.tree))
        # Readings in a frame turned a quarter turn from the camera's.
        turn = Rotation.from_rotvec(np.radians([90.0, 0.0, 0.0])).as_matrix()
        wrong = dataclasses.replace(
            self.head_imu_recording,
            frames={
                key: [
                    dataclasses.replace(f, up=turn @ f.up)
                    if key == "head_left" and f.up is not None
                    else f
                    for f in frames
                ]
                for key, frames in self.head_imu_recording.frames.items()
            },
        )
        self.assertFalse(head_imu_usable(wrong, self.tree))

    def test_the_level_check_sees_a_tilted_head_camera(self) -> None:
        from almond_axol.camera_calibration.checks import (
            FLOOR_RANGE_M,
            ProcedureLimits,
            Rig,
            level_and_reach,
            level_lines,
            reach_poses,
        )

        recording = self.head_imu_recording
        rig = Rig(
            self.tree,
            self.truth,
            self.stereo,
            self.mount_offsets,
            self.arm_mounts,
            self.joint_axes,
        )
        poses = reach_poses(self.tree, ("left", "right"))
        self.assertEqual(
            set(poses),
            {"left rest", "left forward reach", "right rest", "right forward reach"},
        )
        limits = ProcedureLimits()
        # The true values: level, and the cameras agree at every pose.
        checks, block = level_and_reach(limits, rig, recording, rig, poses, other=rig)
        self.assertLess(block["head"]["tilt_deg"], 0.01)
        self.assertLess(abs(block["head"]["floor_offset_mm"]), 0.5)
        head = next(c for c in checks if c.name == "head camera level")
        self.assertTrue(head.passed)
        for row in block["reach"].values():
            self.assertLess(row["distance_mm"], 0.1)
            self.assertLess(row["a_and_b_apart_mm"], 0.1)
        # The wrist IMUs read their turn in the camera.
        for key, turn in self.imu_turns.items():
            most = np.degrees(Rotation.from_matrix(turn).magnitude())
            self.assertGreater(block[key]["median_tilt_deg"], 0.3)
            self.assertLess(block[key]["median_tilt_deg"], most + 0.01)
        # The head camera tilted 2 degrees down, as a fit leveled on turned
        # wrist IMUs leaves it: the check fails, and the floor at 1.5 m moves.
        tilted = dict(self.truth)
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_rotvec(np.radians([2.0, 0.0, 0.0])).as_matrix()
        tilted["head"] = self.truth["head"] @ turn
        bad = Rig(
            self.tree,
            tilted,
            self.stereo,
            self.mount_offsets,
            self.arm_mounts,
            self.joint_axes,
        )
        checks, block = level_and_reach(limits, bad, recording, rig, poses)
        self.assertAlmostEqual(block["head"]["tilt_deg"], 2.0, delta=0.01)
        floor = abs(block["head"]["floor_offset_mm"])
        self.assertGreater(floor, 1000 * FLOOR_RANGE_M * np.radians(2.0) * 0.4)
        self.assertLess(floor, 1000 * FLOOR_RANGE_M * np.radians(2.0) * 1.01)
        head = next(c for c in checks if c.name == "head camera level")
        self.assertFalse(head.passed)
        # The arms no longer agree with the head camera away from the table.
        for row in block["reach"].values():
            self.assertGreater(row["distance_mm"], 10.0)
        lines = level_lines(block)
        self.assertIn("Head camera: 2.00 degrees from level by its IMU.", lines[0])
        self.assertTrue(
            any(line.startswith("Left arm, forward reach:") for line in lines)
        )

    def test_the_checks_apply_the_arm_mounts(self) -> None:
        from almond_axol.camera_calibration.checks import (
            Rig,
            camera_errors,
            placements,
        )

        for arms, worst in ((self.arm_mounts, 0.05), ({}, 2.0)):
            axes = self.joint_axes if arms else {}
            rig = Rig(
                self.tree, self.truth, self.stereo, self.mount_offsets, arms, axes
            )
            places = placements(rig, self.mount_recording, self.board)
            errors = camera_errors(rig, self.mount_recording, self.board, places)
            p95 = max(errors[k]["p95_px"] for k in ("left_wrist", "right_wrist"))
            if arms:
                self.assertLess(p95, worst)
            else:
                self.assertGreater(p95, worst)

    def test_shoulder_1_is_fitted_only_with_both_arms(self) -> None:
        from almond_axol.camera_calibration.procedure import offset_joints

        both = offset_joints(self.arm_joints, ("left", "right"))
        self.assertIn(self.arm_joints["left"][0], both)
        self.assertIn(self.arm_joints["right"][0], both)
        self.assertEqual(len(both), 12)
        # One arm alone: the views can't tell it from where the board lies.
        one = offset_joints(self.arm_joints, ("left",))
        self.assertNotIn(self.arm_joints["left"][0], one)
        self.assertEqual(len(one), 5)

    def test_the_checks_apply_the_joint_offsets(self) -> None:
        from almond_axol.camera_calibration.checks import (
            Rig,
            camera_errors,
            placements,
        )

        for offsets, worst in ((self.offsets, 0.05), ({}, 2.0)):
            rig = Rig(self.tree, self.truth, self.stereo, offsets)
            places = placements(rig, self.offset_recording, self.board)
            errors = camera_errors(rig, self.offset_recording, self.board, places)
            p95 = errors["right_wrist"]["p95_px"]
            if offsets:
                self.assertLess(p95, worst)
            else:
                self.assertGreater(p95, worst)

    def test_the_checks_see_no_error_with_the_true_values(self) -> None:
        from almond_axol.camera_calibration.checks import (
            Rig,
            camera_errors,
            cross_camera,
            placements,
        )

        rig = Rig(self.tree, self.truth, self.stereo)
        places = placements(rig, self.recording, self.board)
        self.assertEqual(set(places), {1, 2})
        errors = camera_errors(rig, self.recording, self.board, places)
        for key, stats in errors.items():
            # Only the solvers' own tolerance.
            self.assertLess(stats["p95_px"], 0.05, key)
        cross = cross_camera(self.recording, self.board, self.stereo)
        self.assertGreater(cross["simultaneous_views"], 0)
        self.assertLess(cross["cross_p95_px"], 0.05)
        self.assertLess(cross["epipolar_p95_px"], 0.05)

    def test_the_head_eye_to_eye_transform_is_fitted_from_the_views(self) -> None:
        from scipy.spatial.transform import Rotation

        from almond_axol.camera_calibration.checks import fit_stereo, stereo_change

        # Started 3 mm and 0.5 degrees off, the fit finds the true transform.
        off = _pose(
            Rotation.from_euler("y", 0.5, degrees=True).as_matrix(), [0.003, 0, 0]
        )
        fitted = fit_stereo(self.recording, self.board, self.stereo @ off)
        assert fitted is not None
        d = stereo_change(self.stereo, fitted)
        self.assertLess(d["translation_mm"], 0.05)
        self.assertLess(d["rotation_deg"], 0.01)
        self.assertLess(d["baseline_change_pct"], 0.1)

    def test_a_view_without_joint_readings_doesnt_break_the_placements(
        self,
    ) -> None:
        import dataclasses

        from almond_axol.camera_calibration.checks import Rig, placements

        rig = Rig(self.tree, self.truth, self.stereo)
        want = placements(rig, self.recording, self.board)
        frames = {k: list(v) for k, v in self.recording.frames.items()}
        good = frames["right_wrist"][0]
        frames["right_wrist"].append(
            dataclasses.replace(
                good, joints={n: float("nan") for n in good.joints}, stamp_ns=10_000
            )
        )
        recording = dataclasses.replace(self.recording, frames=frames)
        got = placements(rig, recording, self.board)
        self.assertEqual(set(got), set(want))
        for placement, pose in got.items():
            np.testing.assert_allclose(pose, want[placement], atol=1e-6)

    def test_a_wrong_mount_shows_in_the_errors(self) -> None:
        from almond_axol.camera_calibration.checks import Rig, camera_errors, placements

        wrong = dict(self.truth)
        wrong["head"] = self.truth["head"] @ _pose(
            Rotation.from_euler("x", 1.0, degrees=True).as_matrix(), [0, 0, 0]
        )
        rig = Rig(self.tree, wrong, self.stereo)
        errors = camera_errors(
            rig, self.recording, self.board, placements(rig, self.recording, self.board)
        )
        self.assertGreater(errors["head_left"]["p95_px"], 5.0)
        self.assertLess(errors["left_wrist"]["p95_px"], 0.05)

    def test_the_lens_check_ignores_mounts_and_joints(self) -> None:
        from dataclasses import replace

        from almond_axol.camera_calibration.checks import lens_errors

        errors = lens_errors(self.recording, self.board)
        for key, stats in errors.items():
            self.assertEqual(stats["views"], len(self.recording.frames[key]), key)
            self.assertLess(stats["p95_px"], 0.01, key)
        # A wrist reading that is off (a joint or the mount) moves the whole
        # view, which the per-view fit absorbs: only the lens is tested.
        # A lens that is off shows.
        wrong = dict(self.recording.lenses)
        lens = wrong["left_wrist"]
        k = lens.k.copy()
        k[0, 0] *= 1.02
        wrong["left_wrist"] = replace(lens, k=k)
        errors = lens_errors(replace(self.recording, lenses=wrong), self.board)
        self.assertGreater(errors["left_wrist"]["p95_px"], 0.5)
        self.assertLess(errors["right_wrist"]["p95_px"], 0.01)

    def test_arm_accuracy_with_the_true_values(self) -> None:
        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            Rig,
            arm_accuracy,
        )
        from almond_axol.camera_calibration.procedure import tool_points

        tools = tool_points(self.tree, "parallel")
        self.assertEqual(
            {s: n for s, (n, _) in tools.items()},
            {
                "left": "left_tcp",
                "right": "right_tcp",
            },
        )
        self.assertEqual(tool_points(self.tree, "parcel_v1")["left"][0], "left_gripper")
        limits = ProcedureLimits(
            arm_samples=1, arm_translation_rmse_mm=10.0, arm_rotation_rmse_deg=5.0
        )
        rig = Rig(self.tree, self.truth, self.stereo)
        checks, block = arm_accuracy(limits, rig, self.recording, self.board, tools)
        self.assertEqual(block["result"], "PASS")
        self.assertEqual(len(checks), 4)
        for side in ("left", "right"):
            r = block["results"][side]
            self.assertEqual(r["coordinate_frame"], "root")
            self.assertEqual(
                r["sample_count"], len(self.recording.frames[f"{side}_wrist"])
            )
            # Only the solvers' own tolerance.
            self.assertLess(r["translation_rmse_mm"], 0.05, side)
            self.assertLess(r["rotation_rmse_deg"], 0.01, side)

    def test_arm_accuracy_sees_joints_that_read_off(self) -> None:
        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            Rig,
            arm_accuracy,
        )
        from almond_axol.camera_calibration.procedure import tool_points

        tools = tool_points(self.tree, "parallel")
        limits = ProcedureLimits(arm_samples=1, arm_translation_rmse_mm=5.0)
        # The joints read off and the checks don't add the offsets.
        rig = Rig(self.tree, self.truth, self.stereo)
        checks, block = arm_accuracy(
            limits, rig, self.offset_recording, self.board, tools
        )
        self.assertGreater(block["results"]["right"]["translation_rmse_mm"], 5.0)
        self.assertEqual(block["results"]["right"]["result"], "FAIL")
        self.assertEqual(block["result"], "FAIL")
        self.assertIn(False, [c.passed for c in checks])
        # With the offsets, the tool point is where it is measured.
        rig = Rig(self.tree, self.truth, self.stereo, self.offsets)
        _, block = arm_accuracy(limits, rig, self.offset_recording, self.board, tools)
        self.assertLess(block["results"]["right"]["translation_rmse_mm"], 0.05)
        self.assertEqual(block["result"], "PASS")


class JudgeTest(unittest.TestCase):
    def test_arm_accuracy_is_judged_at_10_mm_and_5_deg_by_default(self) -> None:
        from almond_axol.camera_calibration.checks import ProcedureLimits

        limits = ProcedureLimits()
        self.assertEqual(limits.arm_translation_rmse_mm, 10.0)
        self.assertEqual(limits.arm_rotation_rmse_deg, 5.0)

    def test_arm_accuracy_without_limits_is_reported(self) -> None:
        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            arm_accuracy_report,
            arm_stats,
        )

        unjudged = ProcedureLimits(
            arm_translation_rmse_mm=None, arm_rotation_rmse_deg=None
        )
        checks, block = arm_accuracy_report(
            unjudged,
            {
                "left": arm_stats("left_tcp", [2.0] * 12, [0.4] * 12),
                "right": arm_stats("right_tcp", [40.0] * 3, [9.0] * 3),
            },
        )
        self.assertEqual(len(checks), 4)
        self.assertTrue(all(c.passed is None and c.limit == "report" for c in checks))
        self.assertEqual(block["results"]["right"]["result"], "MEASURED")
        self.assertEqual(block["result"], "MEASURED")
        self.assertIsNone(block["limits"]["translation_rmse_mm"])
        self.assertAlmostEqual(block["results"]["right"]["translation_rmse_mm"], 40.0)
        # Nothing measured and nothing to judge: no result.
        self.assertEqual(arm_accuracy_report(unjudged, {})[1]["result"], "")
        # A set limit with no arm measured fails.
        self.assertEqual(
            arm_accuracy_report(ProcedureLimits(), {})[1]["result"], "FAIL"
        )

    def test_the_arm_accuracy_limits(self) -> None:
        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            arm_accuracy_report,
            arm_stats,
        )

        limits = ProcedureLimits(
            arm_translation_rmse_mm=10.0, arm_rotation_rmse_deg=5.0
        )
        good = arm_stats("left_tcp", [2.0, 3.0] * 6, [0.4, 0.5] * 6)
        self.assertAlmostEqual(good["translation_rmse_mm"], np.sqrt(6.5))
        checks, block = arm_accuracy_report(
            limits,
            {
                "left": good,
                "right": arm_stats("right_tcp", [12.0] * 12, [1.0] * 12),
            },
        )
        self.assertEqual(block["results"]["left"]["result"], "PASS")
        self.assertEqual(block["results"]["right"]["result"], "FAIL")
        self.assertEqual(block["result"], "FAIL")
        self.assertEqual(block["limits"]["translation_rmse_mm"], 10.0)
        self.assertEqual(block["limits"]["rotation_rmse_deg"], 5.0)
        # Too few views fails even with small errors.
        _, block = arm_accuracy_report(
            limits, {"left": arm_stats("left_tcp", [1.0] * 3, [0.1] * 3)}
        )
        self.assertEqual(block["result"], "FAIL")
        self.assertEqual(len(checks), 4)
        # A limit on one error judges that one only.
        checks, block = arm_accuracy_report(
            ProcedureLimits(arm_translation_rmse_mm=10.0, arm_rotation_rmse_deg=None),
            {"left": arm_stats("left_tcp", [2.0] * 12, [9.0] * 12)},
        )
        self.assertEqual([c.passed for c in checks], [True, None])
        self.assertEqual(block["result"], "PASS")

    def test_every_limit_is_judged(self) -> None:
        from almond_axol.camera_calibration.checks import ProcedureLimits, judge

        good = {
            "median_px": 0.2,
            "p95_px": 0.8,
            "within_3px": 1.0,
            "edge_p95_px": 1.0,
            "edge_corners": 50,
            "rms_px": 0.3,
        }
        views = {
            "distinct_poses": 22,
            "tilted_views": 6,
            "coverage_cells": 14,
            "quadrants": 4,
        }
        cameras = ["head_left", "left_wrist"]
        pair = {"simultaneous_views": 12, "cross_median_px": 0.4, "cross_p95_px": 1.2}
        mounts = {"head": np.eye(4)}
        outcome = judge(
            ProcedureLimits(),
            errors_b={c: good for c in cameras},
            counts_a={c: views for c in cameras},
            counts_b={c: views for c in cameras},
            cross_a=pair,
            cross_b=pair,
            mounts_a=mounts,
            mounts_b=mounts,
            cad=mounts,
            cameras=cameras,
        )
        self.assertTrue(
            outcome.passed, [c for c in outcome.checks if c.passed is False]
        )
        bad = judge(
            ProcedureLimits(),
            errors_b={c: {**good, "median_px": 0.7} for c in cameras},
            counts_a={c: views for c in cameras},
            counts_b={c: {**views, "distinct_poses": 9} for c in cameras},
            cross_a=pair,
            cross_b=pair,
            mounts_a=mounts,
            mounts_b={"head": _pose(np.eye(3), [0.004, 0, 0])},
            cad=mounts,
            cameras=cameras,
        )
        failed = {(c.name, c.camera) for c in bad.checks if c.passed is False}
        self.assertIn(("reprojection median", "head_left"), failed)
        # The wrist cameras, seen through the arm joints, are reported.
        self.assertNotIn(("reprojection median", "left_wrist"), failed)
        wrist_checks = {c.name: c for c in bad.checks if c.camera == "left_wrist"}
        self.assertIsNone(wrist_checks["reprojection median"].passed)
        self.assertIsNone(wrist_checks["reprojection p95"].passed)
        # So is each mount's repeatability, unless its limits are set.
        self.assertNotIn(("repeatability: translation", "head camera"), failed)
        strict = judge(
            ProcedureLimits(repeat_deg=0.5, repeat_mm=2.5),
            errors_b={c: good for c in cameras},
            counts_a={c: views for c in cameras},
            counts_b={c: views for c in cameras},
            cross_a=pair,
            cross_b=pair,
            mounts_a=mounts,
            mounts_b={"head": _pose(np.eye(3), [0.004, 0, 0])},
            cad=mounts,
            cameras=cameras,
        )
        self.assertIn(
            ("repeatability: translation", "head camera"),
            {(c.name, c.camera) for c in strict.checks if c.passed is False},
        )
        wrist = judge(
            ProcedureLimits(wrist_median_px=2.0, wrist_p95_px=6.0),
            errors_b={
                "left_wrist": {
                    **good,
                    "median_px": 1.8,
                    "p95_px": 6.5,
                    "within_3px": 0.7,
                    "edge_p95_px": 9.0,
                }
            },
            counts_a={"left_wrist": views},
            counts_b={"left_wrist": views},
            cross_a=pair,
            cross_b=pair,
            mounts_a=mounts,
            mounts_b=mounts,
            cad=mounts,
            cameras=["left_wrist"],
        )
        by_name = {c.name: c for c in wrist.checks if c.camera == "left_wrist"}
        self.assertTrue(by_name["reprojection median"].passed)
        self.assertEqual(by_name["reprojection median"].limit, "<= 2.0 px")
        self.assertFalse(by_name["reprojection p95"].passed)
        self.assertIsNone(by_name["corners within 3 px"].passed)
        self.assertIsNone(by_name["edge-region p95"].passed)
        offsets = judge(
            ProcedureLimits(),
            errors_b={c: good for c in cameras},
            counts_a={c: views for c in cameras},
            counts_b={c: views for c in cameras},
            cross_a=pair,
            cross_b=pair,
            mounts_a=mounts,
            mounts_b=mounts,
            cad=mounts,
            cameras=cameras,
            offsets_a={"left_s2_0": np.radians(0.8), "left_e1_0": np.radians(6.0)},
            offsets_b={"left_s2_0": np.radians(0.7)},
            joint_labels={
                "left_s2_0": ("left", "shoulder 2"),
                "left_e1_0": ("left", "elbow"),
            },
        )
        checks = {c.name: c for c in offsets.checks if c.camera == "left arm"}
        self.assertTrue(checks["joint offset: shoulder 2"].passed)
        self.assertEqual(
            checks["joint offset: shoulder 2"].value,
            "+0.80 deg, +0.70 deg from B alone",
        )
        self.assertFalse(checks["joint offset: elbow"].passed)
        self.assertEqual(checks["joint offset: elbow"].value, "+6.00 deg")
        self.assertIn(("distinct poses A / B", "left_wrist"), failed)
        self.assertFalse(bad.passed)

    def test_the_head_pair_repeatability(self) -> None:
        from almond_axol.camera_calibration.checks import ProcedureLimits, judge

        pair = {"simultaneous_views": 12, "cross_median_px": 0.4, "cross_p95_px": 1.2}
        mounts = {"head": np.eye(4)}
        factory = _pose(np.eye(3), [0.05, 0, 0])

        def head_pair(stereo: dict) -> dict:
            outcome = judge(
                ProcedureLimits(),
                errors_b={},
                counts_a={},
                counts_b={},
                cross_a=pair,
                cross_b=pair,
                mounts_a=mounts,
                mounts_b=mounts,
                cad=mounts,
                cameras=[],
                stereo=stereo,
            )
            return {c.name: c for c in outcome.checks if c.camera == "head pair"}

        close = head_pair(
            {
                "factory": factory,
                "A": _pose(np.eye(3), [0.0499, 0, 0]),
                "B": _pose(np.eye(3), [0.0500, 0, 0]),
            }
        )
        for name in ("rotation", "translation", "baseline"):
            self.assertTrue(close[f"repeatability: {name}"].passed, name)
        self.assertEqual(
            close["repeatability: baseline"].value,
            "0.20% (49.90 mm in A, 50.00 mm in B)",
        )
        self.assertIsNone(close["fitted on A against the factory value"].passed)
        apart = head_pair(
            {
                "factory": factory,
                "A": _pose(np.eye(3), [0.050, 0, 0]),
                "B": _pose(np.eye(3), [0.053, 0, 0]),
            }
        )
        self.assertFalse(apart["repeatability: translation"].passed)
        self.assertFalse(apart["repeatability: baseline"].passed)
        unfitted = head_pair({"factory": factory, "A": factory, "B": None})
        self.assertFalse(unfitted["repeatability"].passed)
        self.assertIn("on B", unfitted["repeatability"].value)

    def test_the_head_is_judged_on_its_hand_held_views(self) -> None:
        from almond_axol.camera_calibration.checks import ProcedureLimits, judge

        def stats(median: float, p95: float, views: int) -> dict:
            return {
                "median_px": median,
                "p95_px": p95,
                "within_3px": 1.0,
                "edge_p95_px": 1.0,
                "edge_corners": 50,
                "rms_px": median,
                "views": views,
            }

        # Clean hand-held views, and table views that carry the arms' error.
        errors = {
            "head_left": {
                **stats(0.4, 2.4, 200),
                "by_phase": {
                    "head": stats(0.3, 0.7, 160),
                    "table": stats(1.2, 3.5, 40),
                },
            }
        }
        views = {
            "distinct_poses": 22,
            "tilted_views": 6,
            "coverage_cells": 14,
            "quadrants": 4,
        }
        pair = {"simultaneous_views": 12, "cross_median_px": 0.4, "cross_p95_px": 1.2}
        mounts = {"head": np.eye(4)}

        def head_checks(limits: ProcedureLimits) -> dict:
            outcome = judge(
                limits,
                errors_b=errors,
                counts_a={"head_left": views},
                counts_b={"head_left": views},
                cross_a=pair,
                cross_b=pair,
                mounts_a=mounts,
                mounts_b=mounts,
                cad=mounts,
                cameras=["head_left"],
            )
            return {c.name: c for c in outcome.checks if c.camera == "head_left"}

        checks = head_checks(ProcedureLimits())
        self.assertTrue(checks["reprojection p95"].passed)
        self.assertEqual(
            checks["reprojection p95"].value, "0.700 px (160 hand-held views)"
        )
        table = checks["reprojection on the table, through the arms"]
        self.assertIsNone(table.passed)
        self.assertEqual(table.value, "median 1.200 px, p95 3.500 px (40 views)")
        # head_table_views judges every view, the table views included.
        checks = head_checks(ProcedureLimits(head_table_views=True))
        self.assertFalse(checks["reprojection p95"].passed)
        self.assertNotIn("reprojection on the table, through the arms", checks)

    def test_the_factory_intrinsics_check(self) -> None:
        import json

        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            intrinsics_validation,
        )

        lens = {
            "median_px": 0.2,
            "p95_px": 0.8,
            "within_3px": 1.0,
            "edge_p95_px": 1.0,
            "edge_corners": 50,
            "rms_px": 0.3,
            "corners": 900,
            "views": 14,
        }
        views = {
            "distinct_poses": 12,
            "tilted_views": 5,
            "coverage_cells": 12,
            "quadrants": 4,
        }
        pair = {"simultaneous_views": 12, "cross_median_px": 0.4, "cross_p95_px": 1.2}
        cameras = ["head_left", "head_right", "left_wrist"]
        checks, block = intrinsics_validation(
            ProcedureLimits(),
            lens_b={c: lens for c in cameras},
            counts_b={c: views for c in cameras},
            cross_b=pair,
            cameras=cameras,
        )
        self.assertTrue(all(c.passed for c in checks))
        self.assertEqual(block["result"], "PASS")
        self.assertEqual(block["recording"], "B")
        self.assertEqual(block["cameras"]["left_wrist"]["median_px"], 0.2)
        self.assertEqual(block["head_pair"]["result"], "PASS")
        self.assertEqual(block["limits"]["edge_p95_px"], 5.0)
        json.dumps(block, allow_nan=False)  # saved as plain JSON

        # Each limit fails on its own.
        for change, name in (
            ({"median_px": 0.6}, "factory intrinsics: reprojection median"),
            ({"p95_px": 2.5}, "factory intrinsics: reprojection p95"),
            ({"within_3px": 0.9}, "factory intrinsics: corners within 3 px"),
            ({"edge_p95_px": 6.0}, "factory intrinsics: edge-region p95"),
            ({"edge_corners": 0}, "factory intrinsics: edge-region p95"),
        ):
            checks, block = intrinsics_validation(
                ProcedureLimits(),
                lens_b={"left_wrist": {**lens, **change}},
                counts_b={"left_wrist": views},
                cross_b={},
                cameras=["left_wrist"],
            )
            failed = [c.name for c in checks if c.passed is False]
            self.assertEqual(failed, [name], change)
            self.assertEqual(block["result"], "FAIL")
            self.assertNotIn("head_pair", block)
        for change, name in (
            ({"distinct_poses": 9}, "factory intrinsics: distinct poses (B)"),
            ({"tilted_views": 3}, "factory intrinsics: tilted views (B)"),
            ({"coverage_cells": 11}, "factory intrinsics: image coverage (B)"),
            ({"quadrants": 3}, "factory intrinsics: image coverage (B)"),
        ):
            checks, _block = intrinsics_validation(
                ProcedureLimits(),
                lens_b={"left_wrist": lens},
                counts_b={"left_wrist": {**views, **change}},
                cross_b={},
                cameras=["left_wrist"],
            )
            self.assertEqual([c.name for c in checks if c.passed is False], [name])
        _checks, block = intrinsics_validation(
            ProcedureLimits(),
            lens_b={"head_left": lens},
            counts_b={"head_left": views},
            cross_b={**pair, "cross_p95_px": 5.5},
            cameras=["head_left"],
        )
        self.assertEqual(block["cameras"]["head_left"]["result"], "PASS")
        self.assertEqual(block["head_pair"]["result"], "FAIL")
        self.assertEqual(block["result"], "FAIL")
        # A camera with no views fails, with no numbers rather than NaN.
        _checks, block = intrinsics_validation(
            ProcedureLimits(), lens_b={}, counts_b={}, cross_b={}, cameras=["head_left"]
        )
        self.assertIsNone(block["cameras"]["head_left"]["median_px"])
        self.assertEqual(block["result"], "FAIL")
        json.dumps(block, allow_nan=False)


if __name__ == "__main__":
    unittest.main()


class RobotSessionTest(unittest.TestCase):
    """The robot session's flow, with stand-ins for the hardware."""

    def test_a_recording_moves_through_its_phases(self) -> None:
        import asyncio
        import json
        from unittest import mock

        from almond_axol.camera_calibration import robot as robot_mod
        from almond_axol.camera_calibration.checks import ProcedureLimits
        from almond_axol.camera_calibration.poses import WristPose
        from almond_axol.constants import AxolModel, urdf_path
        from almond_axol.recording.mcap.urdf_tree import UrdfTree
        from almond_axol.synthetic.episode import READY
        from almond_axol.synthetic.motion import ArmKinematics

        tree = UrdfTree.load(urdf_path(AxolModel.MOBILE))
        kin = ArmKinematics(tree)
        board = Board()
        sent: list[tuple[np.ndarray, np.ndarray]] = []

        class Arm:
            def __init__(self, q) -> None:
                self.positions = np.append(np.asarray(q, np.float32), 1.0)

        class Robot:
            left = Arm(READY["left"])
            right = Arm(READY["right"])

            async def motion_control(self, left=None, right=None) -> None:
                sent.append((left, right))

            def torque_residuals(self):
                return np.zeros(7), np.zeros(7)

        solver = SimpleNamespace(
            num_joints=14, left_indices=np.arange(7), right_indices=np.arange(7, 14)
        )
        calls: list[str] = []
        recorder = SimpleNamespace(
            start_episode=lambda task: calls.append("start"),
            stop_capture=lambda: (calls.append("stop") or (40, None)),
            save_episode=lambda info: calls.append(("save", info)),
        )
        relay = SimpleNamespace(set_raw_enabled=lambda on: calls.append(("raw", on)))
        head_in_root = tree.fk("root", "head_camera_left_optical", {})
        on_table = _pose(np.diag([1.0, -1.0, -1.0]), [0.4, -0.1, 0.42])
        held = [
            _pose(
                Rotation.from_euler(
                    "XZ", [20 if i % 2 else 0, a], degrees=True
                ).as_matrix(),
                [0.02 * i, 0.01 * i, 0.5],
            )
            # The last two only matter while the right eye is short.
            for i, a in enumerate([*range(0, 360, 45), 0, 90])
        ]

        class Head:
            lens = _lens(False)
            last_pixels = np.array(
                [
                    [x, y]
                    for x in np.linspace(10, 1900, 8)
                    for y in np.linspace(10, 1190, 8)
                ]
            )
            calls = 0
            table = False

            def board_pose(self):
                if self.table:
                    return np.linalg.inv(head_in_root) @ on_table
                Head.calls += 1
                return held[min(Head.calls // 6, len(held) - 1)]

        head = Head()

        class Wrist:
            """Sees the board in the image's centre at the first pose, then
            everywhere; each view from a new place, tilted a new way."""

            def __init__(self) -> None:
                self.views = 0

            def view(self):
                self.views += 1
                pose = _pose(
                    Rotation.from_euler(
                        "ZX", [45 * self.views, 20], degrees=True
                    ).as_matrix(),
                    [0.1 * self.views, 0.0, 0.3],
                )
                if self.views == 1:
                    return np.array(
                        [[x, y] for x in (700.0, 1200.0) for y in (450.0, 750.0)]
                    ), pose
                return Head.last_pixels, pose

        class HeadRight:
            """The right eye: sees only the left half of its image for its
            first 8 views, then all of it."""

            lens = _lens(False)
            views = 0

            def board_pixels(self):
                HeadRight.views += 1
                if HeadRight.views <= 8:
                    return Head.last_pixels[Head.last_pixels[:, 0] < 900]
                return Head.last_pixels

        said: list[str] = []
        session = robot_mod.RobotSession(
            robot=Robot(),
            solver=solver,
            kin=kin,
            tree=tree,
            board=board,
            relay=relay,
            recorder=recorder,
            head=head,
            wrist_lens={"left": _lens(True), "right": _lens(True)},
            plan=robot_mod.RobotPlan(head_a=4, rate_hz=50.0, hold_s=0.02),
            work=Path("."),
            say=said.append,
            wrist={"left": Wrist(), "right": Wrist()},
            head_right=HeadRight(),
            # Wants 5 distinct views, 1 tilted and 14 cells; needs 3, 0, 12.
            limits=ProcedureLimits(distinct_a=3, tilted=0, coverage_cells=12),
        )

        def linear(_solver, a, b, **_kw):
            return [a + s * (b - a) for s in np.linspace(0, 1, 5)]

        planned: list[dict] = []

        def poses(_kin, side, **kw):
            planned.append({"side": side, **kw})
            q = dict(zip(kin.joints[side], READY[side], strict=True))
            return [WristPose(q, np.eye(4), np.eye(4), np.zeros((0, 2)))]

        async def answer(_prompt: str) -> str:
            head.table = True
            return ""

        with (
            mock.patch(
                "almond_axol.teleop.trajectory.plan_collision_aware_trajectory", linear
            ),
            mock.patch.object(robot_mod, "wrist_poses", poses),
            mock.patch.object(robot_mod, "_ask", answer),
        ):
            head.table = False

            async def run() -> None:
                # The head phase asks first (Enter), then sees held poses.
                head.table = False
                original = robot_mod._ask

                async def first(prompt: str) -> str:
                    robot_mod._ask = answer
                    return ""

                robot_mod._ask = first
                # As after the lift by hand: the table measured, the arms
                # above it with their raised pose found.
                session.table_z = float(on_table[2, 3])
                for side in ("left", "right"):
                    session.raised[side] = session._raise(side, READY[side])
                try:
                    await session.record("A", 4, 1, 1)
                finally:
                    robot_mod._ask = original

            asyncio.run(run())
        self.assertEqual(calls[:2], ["start", ("raw", True)])
        self.assertIn("stop", calls)
        save = next(c for c in calls if isinstance(c, tuple) and c[0] == "save")
        phases = json.loads(save[1]["calibration_phases"])
        self.assertEqual([p["kind"] for p in phases], ["head", "table", "table"])
        self.assertEqual({p["arm"] for p in phases[1:]}, {"left", "right"})
        self.assertTrue(all(p["end_ns"] >= p["start_ns"] for p in phases))
        self.assertGreater(len(sent), 10)
        # The arms end raised, out of the head camera's way.
        last_left = sent[-1][0][:7]
        np.testing.assert_allclose(last_left, session.raised["left"], atol=1e-5)
        # The tour was planned with a spare view. Each wrist camera saw 4
        # image cells at its planned pose, so views aimed at the other cells
        # were added (planned against the views it had); they filled the
        # image. Then one view at a time while short of distinct views, for
        # the three rounds a placement gets.
        tours = [c for c in planned if c.get("seen") == []]
        self.assertEqual(
            [(c["side"], c["count"]) for c in tours], [("left", 2), ("right", 2)]
        )
        fills = [c for c in planned if c.get("seen")]
        self.assertEqual([c["side"] for c in fills], ["left"] * 3 + ["right"] * 3)
        self.assertEqual(len(fills[0]["covered"]), 4)
        self.assertEqual([len(c["seen"]) for c in fills[:3]], [1, 2, 3])
        self.assertEqual({len(c.cells) for c in session.wrist_cov.values()}, {16})
        self.assertEqual({len(v) for v in session.wrist_seen.values()}, {4})
        self.assertEqual(sum("Planning more views" in m for m in said), 6)
        # Four views, short of the 5 wanted but over the checks' 3: the
        # recording carries on with them.
        self.assertIn("  left wrist camera: 4 of 5 different views here", said)
        # The head phase went on until the right eye's image was covered too,
        # at its 9th view.
        self.assertEqual(HeadRight.views, 9)
        self.assertIn("Enough head camera views.", said)
        # Its progress lines said where to hold the board next.
        self.assertTrue(
            any(m.startswith("Head camera:") and "Hold it" in m for m in said)
        )


class FailedCalibrationSaveTest(unittest.TestCase):
    """A failed run always saves its file, and says when it replaced a pass."""

    def _write(
        self, path: Path, status: str, serial: str, at: datetime, due: str = ""
    ) -> None:
        from almond_axol.camera_calibration.file import (
            document,
            transform_entry,
            utc_text,
            write,
        )

        write(
            document(
                robot_serial=serial,
                calibration_id=f"{serial}-old",
                calibrated_at=utc_text(at),
                status=status,
                due_at=due,
                transforms=[
                    transform_entry("root", "head_camera_left_optical", np.eye(4))
                ],
            ),
            path,
        )

    def test_saved_pass(self) -> None:
        from almond_axol.camera_calibration.procedure import _saved_pass

        now = datetime.now(UTC)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_calibration.json"
            # No file, or a broken one: nothing passing is replaced.
            self.assertIsNone(_saved_pass(path, "AB"))
            path.write_text("not json")
            self.assertIsNone(_saved_pass(path, "AB"))
            # A usable pass for this robot is named.
            self._write(path, "pass", "AB", now)
            self.assertEqual(_saved_pass(path, "AB"), "AB-old")
            # A pass for another robot, or an expired one, isn't.
            self.assertIsNone(_saved_pass(path, "CD"))
            self._write(
                path,
                "pass",
                "AB",
                datetime(2020, 1, 1, tzinfo=UTC),
                due="2020-02-01T00:00:00Z",
            )
            self.assertIsNone(_saved_pass(path, "AB"))
            # Nor is a saved failure.
            self._write(path, "fail", "AB", now)
            self.assertIsNone(_saved_pass(path, "AB"))

    def test_report_says_what_was_saved(self) -> None:
        from almond_axol.camera_calibration.checks import Outcome
        from almond_axol.camera_calibration.procedure import SessionResult, report

        def text(**kw) -> str:
            base = dict(
                passed=False,
                calibration_id="AB-1",
                package=Path("/pkg"),
                outcome=Outcome(),
                mounts={},
                file=None,
            )
            return "\n".join(report(SessionResult(**{**base, **kw})))

        failed = text(file=Path("/c.json"))
        self.assertIn("Saved the failed calibration", failed)
        self.assertIn("Allow failed camera calibration", failed)
        self.assertNotIn("replaces", failed)
        replaced = text(file=Path("/c.json"), replaced="AB-old")
        self.assertIn("It replaces the passing calibration AB-old", replaced)
        self.assertIn("Saved the calibration", text(passed=True, file=Path("/c.json")))


class WristViewStillnessTest(unittest.TestCase):
    """A view counts only when the board holds still in the frames around it,
    and a pose over the top of the shoulder is never planned."""

    def test_steady(self) -> None:
        from almond_axol.camera_calibration.recording import _steady

        ids = np.arange(20)
        px = np.stack([np.arange(20.0) * 10, np.arange(20.0) * 5], axis=1)
        here = Detection(ids, px)
        same = Detection(ids, px + 0.2)
        moved = Detection(ids, px + 2.0)
        self.assertTrue(_steady(here, [same, same]))
        self.assertTrue(_steady(here, [None, same]))
        self.assertFalse(_steady(here, [same, moved]))
        self.assertFalse(_steady(here, [None, None]))

    def test_over_the_top_poses_left_out(self) -> None:
        from almond_axol.camera_calibration.poses import wrist_poses

        names = [f"right_{j}" for j in ("s1_0", "s2_0", "s3_0", "e1_0", "e2_0")]
        names += ["right_w1_0", "right_w2_0"]

        class Kin:
            joints = {"right": names}
            limits = {"right": np.array([[-np.pi, np.pi]] * 7)}
            tool = np.eye(4)
            solved = 0

            def solve(self, side, target, seed, iterations):
                self.solved += 1
                return {n: (2.8 if n.endswith("s2_0") else 0.1) for n in names}, 0.0

            def tcp(self, side, q):
                raise AssertionError("an over-the-top pose got past the check")

        kin = Kin()
        board = np.eye(4)
        found = wrist_poses(
            kin,
            "right",
            board_in_root=board,
            board_size=Board().size_m,
            points=Board().points,
            lens=_lens(True),
            camera_in_gripper=np.eye(4),
            table_z=0.0,
            seed={n: 0.0 for n in names},
            count=3,
            rng=np.random.default_rng(1),
            tries=6,
            limit_pad=0.0,
        )
        self.assertEqual(found, [])
        self.assertEqual(kin.solved, 6)


class RecordedJointOffsetsTest(unittest.TestCase):
    """A recording made while a camera calibration file was in use carries
    that file's joint offsets in its joint positions. The reader takes them
    back out, so a second calibration fits the arms' own readings."""

    NAMES = ("left_s1_0", "left_s2_0", "left_w2_0", "right_s1_0")
    RAW = (0.10, 0.20, 0.30, 0.40)

    def _recording(self, folder: Path, added: dict[str, float] | None):
        """A recording of the board in the left wrist camera while the left
        arm holds still, written as the recorder writes one."""
        import json
        from fractions import Fraction

        import av

        from almond_axol.camera_calibration.recording import Phase, phases_json, read
        from almond_axol.recording.mcap import messages
        from almond_axol.recording.mcap.writer import EpisodeFile

        board = Board()
        image = board.image(60)
        height, width = (n - n % 2 for n in image.shape)
        image = np.ascontiguousarray(image[:height, :width])
        ctx = av.CodecContext.create("libx264", "w")
        ctx.width, ctx.height, ctx.pix_fmt = width, height, "yuv420p"
        ctx.time_base = Fraction(1, 10)
        ctx.options = {"preset": "ultrafast", "x264-params": "keyint=1:annexb=1"}
        frame = av.VideoFrame.from_ndarray(image, format="gray")
        frame = frame.reformat(format="yuv420p")
        frame.pts = 0
        video = b"".join(bytes(p) for p in ctx.encode(frame) + ctx.encode(None))

        start = 1_000_000_000
        written = [
            raw + (added or {}).get(name, 0.0)
            for name, raw in zip(self.NAMES, self.RAW, strict=True)
        ]
        file = EpisodeFile(folder / "A.mcap", clock_offset_ns=0)
        file.write(
            "/wrist/left/camera_info",
            "sensor_msgs/CameraInfo",
            messages.camera_info(
                start,
                "left_wrist_camera_optical",
                width=width,
                height=height,
                distortion_model="plumb_bob",
                d=[0.0] * 5,
                k=[800.0, 0.0, width / 2, 0.0, 800.0, height / 2, 0.0, 0.0, 1.0],
                r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                p=[800.0, 0.0, width / 2, 0.0, 0.0, 800.0, height / 2, 0.0]
                + [0.0, 0.0, 1.0, 0.0],
            ),
            start,
        )
        for i in range(500):
            stamp = start + i * 4_000_000
            file.write(
                "/joint_states",
                "sensor_msgs/JointState",
                messages.joint_state(stamp, self.NAMES, written),
                stamp,
            )
        for i in range(20):
            stamp = start + i * 100_000_000
            file.write(
                "/wrist/left/video",
                "foxglove_msgs/CompressedVideo",
                messages.compressed_video(
                    stamp, "left_wrist_camera_optical", video, "h264"
                ),
                stamp,
            )
        phase = Phase("table", start, start + 2_000_000_000, 1, "left")
        file.metadata(
            "episode", {"uuid": "u", "calibration_phases": phases_json([phase])}
        )
        file.metadata("calibration", {"joint_offsets_rad": json.dumps(added or {})})
        said: list[str] = []
        recording = read(
            file.finish(),
            board,
            arm_joints={"left": list(self.NAMES[:3]), "right": list(self.NAMES[3:])},
            progress=said.append,
        )
        return recording, said

    def test_the_views_carry_the_arms_own_readings(self) -> None:
        added = {"left_s2_0": 0.02, "right_s1_0": -0.03}
        for offsets in (added, None):
            with tempfile.TemporaryDirectory() as tmp:
                recording, said = self._recording(Path(tmp), offsets)
            frames = recording.frames["left_wrist"]
            self.assertEqual(len(frames), 1)
            for name, raw in zip(self.NAMES, self.RAW, strict=True):
                self.assertAlmostEqual(frames[0].joints[name], raw, places=9)
            self.assertEqual(recording.removed_offsets, offsets or {})
            self.assertEqual(
                any("joint offsets" in line for line in said), offsets is not None
            )

    def test_added_offsets_reads_the_recorders_metadata(self) -> None:
        from almond_axol.camera_calibration.recording import added_offsets

        def meta(text: str) -> dict[str, dict[str, str]]:
            return {"calibration": {"joint_offsets_rad": text}}

        self.assertEqual(
            added_offsets(meta('{"left_s2_0": 0.02, "right_e1_0": 0}')),
            {"left_s2_0": 0.02},
        )
        for text in ("{}", "", "not json", "[1]", '{"left_s2_0": "x"}'):
            self.assertEqual(added_offsets(meta(text)), {}, text)
        self.assertEqual(added_offsets({}), {})
