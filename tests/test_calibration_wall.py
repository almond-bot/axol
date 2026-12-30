"""The camera calibration's wall step: the board taped flat on a wall in front
of the robot, the wrist camera poses that face it with the arms reaching
forward, the clearance to the wall, how wall views enter the fit and the
checks, and the robot session's wall phase."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.board import Board, Detection
from almond_axol.camera_calibration.clearance import Clearance, TableClearance
from almond_axol.camera_calibration.optics import Lens
from almond_axol.camera_calibration.poses import (
    upright_deg,
    upright_hint,
    wrist_poses,
)
from almond_axol.camera_calibration.recording import Frame, Recording
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.recording.mcap.urdf_tree import UrdfTree
from almond_axol.synthetic.episode import READY
from almond_axol.synthetic.motion import ArmKinematics

_TREE = UrdfTree.load(urdf_path(AxolModel.MOBILE))
_KIN = ArmKinematics(_TREE)
_BOARD = Board()
# The table top in root, as in the procedure's tests.
_TABLE = 0.417


def _lens(fisheye: bool) -> Lens:
    if fisheye:
        return Lens(
            width=1920,
            height=1200,
            k=np.array([[740.0, 0, 960], [0, 740.0, 600], [0, 0, 1]]),
            d=np.array([0.02, -0.01, 0.003, -0.0005]),
            fisheye=True,
        )
    return Lens(
        width=1920,
        height=1200,
        k=np.array([[1100.0, 0, 955], [0, 1100.0, 605], [0, 0, 1]]),
        d=np.array([0.01, -0.02, 0.0, 0.0, 0.003]),
        fisheye=False,
    )


def _table_board(x: float, y: float, yaw_deg: float) -> np.ndarray:
    """The board lying on the table, centred at (x, y)."""
    w, h = _BOARD.size_m
    base = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    r = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ base
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = np.array([x, y, _TABLE]) - r @ np.array([w / 2, h / 2, 0.0])
    return out


def _wall_board(x: float, y: float, z: float, roll_deg: float = 0.0) -> np.ndarray:
    """The board taped on a wall square to the robot, its printed side to
    the robot, centred at (x, y, z) and turned ``roll_deg`` on the wall."""
    w, h = _BOARD.size_m
    r = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    r = (
        Rotation.from_rotvec(np.radians(roll_deg) * np.array([1.0, 0, 0])).as_matrix()
        @ r
    )
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = np.array([x, y, z]) - r @ np.array([w / 2, h / 2, 0.0])
    return out


def _camera_in_gripper(side: str) -> np.ndarray:
    return _TREE.fk(f"{side}_gripper", f"{side}_wrist_camera_optical", {})


def _poses(
    board: np.ndarray,
    side: str,
    count: int,
    rng: np.random.Generator,
    *,
    on_wall: bool,
    clearance: Any = None,
    tries: int = 80,
) -> list[Any]:
    if on_wall and clearance is None:
        clearance = TableClearance(_KIN, _TABLE, walls=[board])
    return wrist_poses(
        _KIN,
        side,
        board_in_root=board,
        board_size=_BOARD.size_m,
        points=_BOARD.points,
        lens=_lens(True),
        camera_in_gripper=_camera_in_gripper(side),
        table_z=_TABLE,
        seed=dict(zip(_KIN.joints[side], READY[side], strict=True)),
        count=count,
        rng=rng,
        tries=tries,
        clearance=clearance,
        x_hint=upright_hint(board) if on_wall else None,
    )


class WallPosesTest(unittest.TestCase):
    def test_upright_measures(self) -> None:
        wall, table = _wall_board(0.8, 0.0, 0.6), _table_board(0.55, 0.0, 10.0)
        self.assertLess(upright_deg(wall), 0.01)
        self.assertAlmostEqual(upright_deg(table), 90.0, places=6)
        # A camera facing the wall keeps its image level: its right is the
        # robot's right.
        np.testing.assert_allclose(upright_hint(wall), [0.0, -1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(upright_hint(table), table[:3, 0])

    def test_wrist_poses_face_the_wall_from_a_forward_reach(self) -> None:
        # The board's lower edge 15 cm above the table top: the robot's
        # clearance keeps every part 10 cm above the table, the wall and the
        # body.
        board = _wall_board(0.78, 0.0, 0.70)
        clear = Clearance(_KIN, _TABLE, walls=[board])
        for side in ("left", "right"):
            found = _poses(
                board,
                side,
                8,
                np.random.default_rng(4),
                on_wall=True,
                clearance=clear,
                tries=320,
            )
            self.assertGreaterEqual(len(found), 8, side)
            for pose in found:
                camera = pose.camera
                # The camera is on the robot's side of the board and looks
                # forward (a view aimed at an image corner turns well off the
                # board's centre), with the image upright give or take the
                # turn about the lens.
                self.assertLess(pose.camera_in_board[2, 3], -0.1, side)
                self.assertGreater(camera[0, 2], 0.0, side)
                self.assertGreater(-camera[2, 1], 0.0, side)
                # The arm reaches forward, and keeps clear of the wall, the
                # table and the body.
                self.assertGreater(_KIN.tcp(side, pose.joints)[0, 3], 0.35, side)
                self.assertGreaterEqual(clear.margin(side, pose.joints), 0.0, side)
                self.assertGreaterEqual(clear.wall_gap(side, pose.joints), 0.0, side)
            # Between them the poses tilt from several sides.
            from almond_axol.camera_calibration.poses import tilted_views

            self.assertGreaterEqual(
                tilted_views([p.camera_in_board for p in found]), 4, side
            )

    def test_the_arms_keep_off_the_wall(self) -> None:
        side = "left"
        q = dict(zip(_KIN.joints[side], READY[side], strict=True))
        tool_x = float(_KIN.tcp(side, q)[0, 3])
        far = _wall_board(tool_x + 0.5, 0.0, 0.6)
        near = _wall_board(tool_x + 0.03, 0.0, 0.6)
        table = Clearance(_KIN, -1.0)
        self.assertEqual(table.wall_gap(side, q), np.inf)
        self.assertGreater(Clearance(_KIN, -1.0, walls=[far]).wall_gap(side, q), 0.0)
        close = Clearance(_KIN, -1.0, walls=[far, near])
        self.assertLess(close.wall_gap(side, q), 0.0)
        self.assertLess(close.margin(side, q), 0.0)
        # The sim's clearance keeps off the wall the same way.
        self.assertGreater(TableClearance(_KIN, -1.0, walls=[far]).margin(side, q), 0)
        self.assertLess(TableClearance(_KIN, -1.0, walls=[near]).margin(side, q), 0)

    def test_a_board_that_is_not_on_a_wall_is_refused(self) -> None:
        size = _BOARD.size_m
        self.assertIsNone(robot_mod.wall_problem(_wall_board(0.8, 0.0, 0.6), size))
        flat = robot_mod.wall_problem(_table_board(0.55, 0.0, 0.0), size)
        self.assertIn("isn't upright", flat or "")
        close = robot_mod.wall_problem(_wall_board(0.3, 0.0, 0.6), size)
        self.assertIn("too close to the robot", close or "")


def _sag(side: str, q: dict[str, float], per_m: float) -> dict[str, float]:
    """How far each joint but wrist 3 gives under a weight at the tool point
    (rad): ``per_m`` for each metre of the weight's lever about the joint.
    The arm's own model has nothing like it, as a real arm's sag."""
    names = _KIN.joints[side]
    tool = _KIN.tcp(side, q)[:3, 3]
    out = {}
    for name in names[:6]:
        joint = _TREE.joints[name]
        frame = _TREE.fk("root", joint.child, q)
        axis = frame[:3, :3] @ np.asarray(joint.axis, float)
        out[name] = per_m * float(axis @ np.cross(tool - frame[:3, 3], [0, 0, -1.0]))
    return out


class WallFitTest(unittest.TestCase):
    """Recordings made from exact projections of an arm that sags: the fit
    with views of the board on the wall places the wrist cameras far better
    where the arms reach forward than the fit with table views alone."""

    # One degree per metre of lever: about half a degree with the arm
    # stretched out, as a real arm sags.
    SAG = np.radians(1.0)

    @classmethod
    def setUpClass(cls) -> None:
        cls.lenses = {
            "head_left": _lens(False),
            "head_right": _lens(False),
            "left_wrist": _lens(True),
            "right_wrist": _lens(True),
        }
        cls.truth = {
            "head": _TREE.fk("root", "head_camera_left_optical", {}),
            "left_wrist": _TREE.fk("left_w2", "left_wrist_camera_optical", {}),
            "right_wrist": _TREE.fk("right_w2", "right_wrist_camera_optical", {}),
        }
        cls.stereo = np.eye(4)
        cls.stereo[0, 3] = 0.05
        cls.arm_joints = {s: list(_KIN.joints[s]) for s in ("left", "right")}
        tables = [
            ("table", _table_board(0.56, 0.06, 8.0)),
            ("table", _table_board(0.54, -0.07, -14.0)),
        ]
        wall = [("wall", _wall_board(0.78, 0.04, 0.58))]
        cls.table_only = cls._recording(tables, np.random.default_rng(3))
        cls.with_wall = cls._recording([*tables, *wall], np.random.default_rng(3))
        from almond_axol.camera_calibration.procedure import fit

        cls.fit_table = fit(cls.table_only, _BOARD, _TREE, cls.arm_joints)
        cls.fit_wall = fit(cls.with_wall, _BOARD, _TREE, cls.arm_joints)

    @classmethod
    def _true(cls, side: str, q: dict[str, float]) -> dict[str, float]:
        sag = _sag(side, q, cls.SAG)
        return {n: v + sag.get(n, 0.0) for n, v in q.items()}

    @classmethod
    def _detect(cls, lens: Lens, camera: np.ndarray, board: np.ndarray) -> Any:
        in_camera = np.linalg.inv(camera) @ board
        pts = _BOARD.points @ in_camera[:3, :3].T + in_camera[:3, 3]
        px = lens.project(pts)
        ok = (
            (pts[:, 2] > 0.05)
            & (px[:, 0] >= 0)
            & (px[:, 0] < lens.width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < lens.height)
        )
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
        cls, places: list[tuple[str, np.ndarray]], rng: np.random.Generator
    ) -> Recording:
        """Each placement (table or wall, numbered in order) seen by both
        wrist cameras through the sagging arms, and by the head camera, with
        each camera's IMU reading."""
        frames: dict[str, list[Frame]] = {k: [] for k in cls.lenses}
        up = np.array([0.0, 0.0, 1.0])
        stamp = 0
        for number, (kind, board) in enumerate(places, start=1):
            for side in ("left", "right"):
                key = f"{side}_wrist"
                for pose in _poses(board, side, 6, rng, on_wall=kind == "wall"):
                    stamp += 1
                    camera = (
                        _TREE.fk("root", f"{side}_w2", cls._true(side, pose.joints))
                        @ cls.truth[key]
                    )
                    det = cls._detect(cls.lenses[key], camera, board)
                    if det is not None:
                        frames[key].append(
                            Frame(
                                key,
                                stamp,
                                det,
                                dict(pose.joints),
                                kind,
                                number,
                                camera[:3, :3].T @ up,
                            )
                        )
            for _ in range(3):
                stamp += 1
                for eye, camera in (
                    ("head_left", cls.truth["head"]),
                    ("head_right", cls.truth["head"] @ cls.stereo),
                ):
                    det = cls._detect(cls.lenses[eye], camera, board)
                    if det is None:
                        continue
                    level = camera[:3, :3].T @ up if eye == "head_left" else None
                    frames[eye].append(Frame(eye, stamp, det, {}, kind, number, level))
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

    def _error_mm(self, fitted: Any, poses: list[tuple[str, dict]]) -> float:
        """RMS distance (mm) between where the fit and the true arm put the
        point 30 cm in front of the wrist camera, over ``poses``."""
        from almond_axol.camera_calibration.checks import Rig

        mounts, solution = fitted
        rig = Rig(
            _TREE,
            mounts,
            self.stereo,
            solution.joint_offsets,
            solution.arm_mounts,
            solution.joint_axes,
        )
        ahead = np.array([0.0, 0.0, 0.3, 1.0])
        errors = []
        for side, q in poses:
            key = f"{side}_wrist"
            true = _TREE.fk("root", f"{side}_w2", self._true(side, q)) @ self.truth[key]
            errors.append(
                1000.0 * np.linalg.norm((rig.camera(key, q) @ ahead - true @ ahead)[:3])
            )
        return float(np.sqrt(np.mean(np.square(errors))))

    def test_wall_views_enter_the_fit_as_their_own_placement(self) -> None:
        from almond_axol.camera_calibration.procedure import board_places

        self.assertEqual(board_places(self.table_only), {"table": 2})
        self.assertEqual(board_places(self.with_wall), {"table": 2, "wall": 1})
        _mounts, solution = self.fit_wall
        self.assertEqual(set(solution.placements), {1, 2, 3})
        # The fitted wall placement is upright, where the board hangs.
        wall = solution.placements[3]
        self.assertLess(upright_deg(wall), 0.5)
        np.testing.assert_allclose(
            wall[:3, 3], _wall_board(0.78, 0.04, 0.58)[:3, 3], atol=0.01
        )
        # Leveled on the head camera's IMU, with every view of a still board.
        self.assertTrue(solution.arm_mounts)
        wall_views = sum(
            1 for f in self.with_wall.frames["left_wrist"] if f.phase == "wall"
        )
        self.assertGreaterEqual(wall_views, 5)
        self.assertGreater(
            solution.cameras["left_wrist"].views,
            len(self.table_only.frames["left_wrist"]),
        )

    def test_wall_views_place_the_wrist_cameras_where_the_arms_reach_forward(
        self,
    ) -> None:
        # Forward reaches the fits never saw: two other spots on the wall.
        rng = np.random.default_rng(9)
        reaches = [
            (side, pose.joints)
            for board in (
                _wall_board(0.74, -0.05, 0.62, 8.0),
                _wall_board(0.82, 0.08, 0.55, -5.0),
            )
            for side in ("left", "right")
            for pose in _poses(board, side, 8, rng, on_wall=True)
        ]
        self.assertGreaterEqual(len(reaches), 24)
        table_only = self._error_mm(self.fit_table, reaches)
        with_wall = self._error_mm(self.fit_wall, reaches)
        # Fitted on the table alone, the sag shows as about a centimetre at a
        # forward reach; with the wall views, a few millimetres.
        self.assertGreater(table_only, 8.0)
        self.assertLess(with_wall, 6.0)
        self.assertLess(with_wall, 0.5 * table_only)
        # Over the table the wall views cost nothing.
        looking_down = [
            (side, pose.joints)
            for side in ("left", "right")
            for pose in _poses(
                _table_board(0.57, 0.0, 3.0), side, 6, rng, on_wall=False
            )
        ]
        self.assertLess(
            self._error_mm(self.fit_wall, looking_down),
            self._error_mm(self.fit_table, looking_down) + 0.5,
        )

    def test_the_checks_take_the_wall_views(self) -> None:
        from almond_axol.camera_calibration.checks import (
            ProcedureLimits,
            Rig,
            arm_accuracy,
            camera_errors,
            judge,
            level_and_reach,
            placements,
            reach_poses,
        )
        from almond_axol.camera_calibration.procedure import tool_points

        mounts, solution = self.fit_wall
        rig = Rig(
            _TREE,
            mounts,
            self.stereo,
            solution.joint_offsets,
            solution.arm_mounts,
            solution.joint_axes,
        )
        recording = self.with_wall
        # The wall placement is placed through the arms, and by the head
        # camera's two eyes, which see it.
        self.assertEqual(set(placements(rig, recording, _BOARD)), {1, 2, 3})
        by_head = placements(
            rig, recording, _BOARD, cameras=("head_left", "head_right")
        )
        self.assertIn(3, by_head)
        errors = camera_errors(
            rig, recording, _BOARD, placements(rig, recording, _BOARD)
        )
        for key in ("left_wrist", "right_wrist", "head_left"):
            self.assertGreater(errors[key]["by_phase"]["wall"]["views"], 0, key)
            self.assertEqual(
                errors[key]["wall_views"], errors[key]["by_phase"]["wall"]["views"]
            )
        # Without the wall step the errors read as before: no wall entries.
        plain = camera_errors(
            rig, self.table_only, _BOARD, placements(rig, self.table_only, _BOARD)
        )
        self.assertEqual(set(plain["left_wrist"]["by_phase"]), {"head", "table"})
        self.assertNotIn("wall_views", plain["left_wrist"])
        # The head camera's wall views are reported beside its table views.
        outcome = judge(
            ProcedureLimits(),
            errors_b=errors,
            counts_a={},
            counts_b={},
            cross_a={},
            cross_b={},
            mounts_a=mounts,
            mounts_b=mounts,
            cad=mounts,
            cameras=["head_left"],
        )
        names = [c.name for c in outcome.checks if c.camera == "head_left"]
        self.assertIn("reprojection on the wall, through the arms", names)
        self.assertIn("reprojection on the table, through the arms", names)
        # Arm accuracy counts the wall views, and gives them on their own.
        limits = ProcedureLimits(arm_samples=1)
        checks, block = arm_accuracy(
            limits, rig, recording, _BOARD, tool_points(_TREE, "parallel")
        )
        for side in ("left", "right"):
            result = block["results"][side]
            wall = result["wall"]
            self.assertEqual(
                wall["sample_count"],
                sum(1 for f in recording.frames[f"{side}_wrist"] if f.phase == "wall"),
            )
            self.assertEqual(
                result["sample_count"], len(recording.frames[f"{side}_wrist"])
            )
            self.assertIn("on the wall", result["reference"])
        wall_checks = [c for c in checks if "on the wall" in c.name]
        self.assertEqual(len(wall_checks), 2)
        self.assertTrue(all(c.passed is None for c in wall_checks))
        # The level check reads the head camera's IMU at the wall too.
        _checks, level = level_and_reach(
            limits, rig, recording, rig, reach_poses(_TREE, ("left", "right"))
        )
        self.assertEqual(
            level["head"]["views"],
            sum(1 for f in recording.frames["head_left"] if f.up is not None),
        )


class WallRecordingTest(unittest.TestCase):
    """A wall phase in a recording gives views with phase ``wall``."""

    def test_a_wall_phase_is_read_like_a_table_phase(self) -> None:
        from fractions import Fraction

        import av

        from almond_axol.camera_calibration.recording import Phase, phases_json, read
        from almond_axol.recording.mcap import messages
        from almond_axol.recording.mcap.writer import EpisodeFile

        names = ("left_s1_0", "left_s2_0", "left_w2_0", "right_s1_0")
        image = _BOARD.image(60)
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
        with tempfile.TemporaryDirectory() as tmp:
            file = EpisodeFile(Path(tmp) / "A.mcap", clock_offset_ns=0)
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
                    messages.joint_state(stamp, names, (0.1, 0.2, 0.3, 0.4)),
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
            phase = Phase("wall", start, start + 2_000_000_000, 3, "left")
            file.metadata(
                "episode", {"uuid": "u", "calibration_phases": phases_json([phase])}
            )
            recording = read(
                file.finish(),
                _BOARD,
                arm_joints={"left": list(names[:3]), "right": list(names[3:])},
            )
        frames = recording.frames["left_wrist"]
        self.assertEqual(len(frames), 1)
        self.assertEqual((frames[0].phase, frames[0].placement), ("wall", 3))


class WallSessionTest(unittest.TestCase):
    """The robot session's wall phase, with stand-ins for the hardware."""

    def _session(self, found: list[np.ndarray], reach: dict[str, list[int]]):
        session = object.__new__(robot_mod.RobotSession)
        session.plan = robot_mod.RobotPlan()
        session.wrist_seen = {}
        session.first_place = None
        session.places = []
        session.web_prompts = False
        session.asked = []
        session.said = []
        session.planned = []
        session.visited = {}

        async def ask(text: str, button: str = "Continue") -> None:
            session.asked.append(text)

        async def find_wall():
            return found.pop(0)

        async def plan_wrist(side, board, q_now, **kw):
            session.planned.append(
                {
                    "side": side,
                    "walls": list(session.walls),
                    "floor": session.floor_z,
                    **kw,
                }
            )
            return [None] * reach[side].pop(0)

        def plan_tour(side, poses, current):
            return [[np.zeros(7)] for _ in poses], 0

        async def visit(side, poses, current, routes=None, skipped=0):
            session.visited[side] = len(routes)
            return np.zeros(7)

        async def go_raised(side, hold=None):
            return None

        session.ask = ask
        session.say = session.said.append
        session._find_wall = find_wall
        session._sides = lambda: ["left", "right"]
        session.arms = SimpleNamespace(
            current=lambda: np.zeros(14), side_q=lambda q, side: np.zeros(7)
        )
        session._plan_wrist = plan_wrist
        session._plan_tour = plan_tour
        session._commanded = lambda side: np.zeros(7)
        session._visit = visit
        session._go_raised = go_raised
        session.raised = {"left": np.zeros(7), "right": np.zeros(7)}
        session.board = _BOARD
        session.table_z = _TABLE
        session.walls = []
        session.floor_z = None
        session._table_away = False
        return session

    def test_the_arms_move_in_front_of_the_board_on_the_wall(self) -> None:
        wall = _wall_board(0.8, 0.0, 0.75)
        flat = _table_board(0.55, 0.0, 0.0)
        session = self._session([flat, wall], {"left": [10], "right": [10]})
        phases: list = []
        asyncio.run(session._wall_phase(3, 10, phases, first=True))
        # Asked to tape the board on the wall, then to stand it upright.
        self.assertEqual(len(session.asked), 2)
        self.assertIn("Tape the board flat on a wall", session.asked[0])
        self.assertIn("isn't upright", session.asked[1])
        self.assertEqual(
            [(p.kind, p.placement, p.arm) for p in phases],
            [
                ("wall", 3, "left"),
                ("wall", 3, "right"),
            ],
        )
        self.assertEqual(session.visited, {"left": 10, "right": 10})
        # Each arm planned in front of the board, with the image upright and
        # the wall in the clearance; the wall stays in it afterwards.
        for planned in session.planned:
            np.testing.assert_allclose(planned["x_hint"], upright_hint(wall))
            self.assertEqual(len(planned["walls"]), 1)
            self.assertIsNone(planned["floor"])
        self.assertEqual(len(session.walls), 1)
        np.testing.assert_allclose(session.walls[0], wall)

    def test_a_board_an_arm_reaches_badly_is_moved(self) -> None:
        first, second = _wall_board(0.95, 0.0, 0.75), _wall_board(0.8, 0.0, 0.75)
        session = self._session([first, second], {"left": [2, 10], "right": [10, 10]})
        phases: list = []
        asyncio.run(session._wall_phase(4, 10, phases, first=False))
        self.assertIn("a different spot from Recording A", session.asked[0])
        self.assertIn(
            "The left arm can reach only 2 of the 10 views in front of the board",
            session.asked[1],
        )
        # The wall found again replaces the first in the clearance.
        self.assertEqual(len(session.walls), 1)
        np.testing.assert_allclose(session.walls[0], second)
        self.assertEqual(session.visited, {"left": 10, "right": 10})

    def test_a_board_below_the_table_top_needs_the_table_away(self) -> None:
        low = _wall_board(0.8, 0.0, _TABLE - 0.1)
        session = self._session([low, low], {"left": [10, 10], "right": [10, 10]})
        phases: list = []
        asyncio.run(session._wall_phase(3, 10, phases, first=True))
        # Asked once to tape it higher or move the table. Found again where
        # it was, the table is taken to be away.
        self.assertEqual(len(session.asked), 2)
        self.assertIn("move the table away", session.asked[1])
        # While the arms move in front of it they may go below the table's
        # height, down to 10 cm above the board's lowest corner.
        lowest = _TABLE - 0.1 - _BOARD.size_m[1] / 2
        for planned in session.planned:
            self.assertAlmostEqual(planned["floor"], lowest - 0.10)
        self.assertIsNone(session.floor_z)
        self.assertTrue(session._table_away)

        # The next table phase asks for the table back first.
        async def locate():
            return _table_board(0.55, 0.0, 0.0)

        session._locate = locate
        session.asked.clear()
        asyncio.run(session._table_phase(1, 10, [], last=False))
        self.assertTrue(session.asked[0].startswith("Put the table back where it was"))
        self.assertFalse(session._table_away)

    def test_a_board_low_over_the_table_can_be_taped_higher(self) -> None:
        low = _wall_board(0.8, 0.0, _TABLE + 0.2)
        high = _wall_board(0.8, 0.0, _TABLE + 0.32)
        session = self._session([low, high], {"left": [10], "right": [10]})
        asyncio.run(session._wall_phase(3, 10, [], first=True))
        self.assertIn("Tape the board higher", session.asked[1])
        # Taped higher: the table stays where it is, and so does the floor.
        self.assertEqual(len(session.asked), 2)
        self.assertFalse(session._table_away)
        for planned in session.planned:
            self.assertIsNone(planned["floor"])
        # Moved but still low: asked again.
        lower = _wall_board(0.7, 0.1, _TABLE + 0.2)
        session = self._session([low, lower, high], {"left": [10], "right": [10]})
        asyncio.run(session._wall_phase(3, 10, [], first=True))
        self.assertEqual(len(session.asked), 3)
        self.assertFalse(session._table_away)

    def test_a_run_with_the_wall_step_records_it_in_both_recordings(self) -> None:
        for wall, want in ((True, [12, 10]), (False, [0, 0])):
            session = object.__new__(robot_mod.RobotSession)
            session.plan = robot_mod.RobotPlan(wall=wall)
            session.saved = set()
            calls: list = []

            async def nothing(*_a, **_kw) -> None:
                return None

            async def record(label, head, wrist, places, wall=0, calls=calls):
                calls.append((label, places, wall))

            session._find_table = nothing
            session._lift_by_hand = nothing
            session.float_arms = nothing
            session.record = record
            asyncio.run(session.run())
            self.assertEqual([c[0] for c in calls], ["A", "B"])
            self.assertEqual([c[2] for c in calls], want)

    def test_a_wrist_camera_can_look_ahead_for_the_board(self) -> None:
        robot = SimpleNamespace(left=None, right=None)
        session = robot_mod.RobotSession(
            robot=robot,
            solver=SimpleNamespace(
                num_joints=14, left_indices=np.arange(7), right_indices=np.arange(7, 14)
            ),
            kin=_KIN,
            tree=_TREE,
            board=_BOARD,
            relay=SimpleNamespace(),
            recorder=SimpleNamespace(),
            head=SimpleNamespace(),
            wrist_lens={},
            plan=robot_mod.RobotPlan(),
            work=Path("."),
            say=lambda _m: None,
        )
        session.table_z = _TABLE
        for side in ("left", "right"):
            # Lifted by hand above the table, then raised.
            names = _KIN.joints[side]
            ready = dict(zip(names, READY[side], strict=True))
            lifted = _KIN.tcp(side, ready)
            lifted[:3, 3] += (-0.14, 0.12 if side == "left" else -0.12, 0.16)
            q_lifted, _err = _KIN.solve(side, lifted, ready, iterations=120)
            session.raised[side] = session._raise(
                side, np.array([q_lifted[n] for n in names])
            )
            q = session._looking_ahead(side)
            self.assertIsNotNone(q, side)
            assert q is not None
            camera = _TREE.fk(
                "root", f"{side}_wrist_camera_optical", session._q(side, q)
            )
            # It looks ahead and a little down, from where the raised pose
            # held it, clear of the table and the body.
            self.assertGreater(camera[0, 2], 0.8, side)
            self.assertLessEqual(camera[2, 2], 0.01, side)
            held = _TREE.fk(
                "root",
                f"{side}_wrist_camera_optical",
                session._q(side, session.raised[side]),
            )
            np.testing.assert_allclose(camera[:3, 3], held[:3, 3], atol=0.005)
            self.assertTrue(session._clear(side, q))


if __name__ == "__main__":
    unittest.main()
