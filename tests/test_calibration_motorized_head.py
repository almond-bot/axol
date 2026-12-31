"""The camera calibration on a robot with the motorized head."""

from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import tests.test_calibration_procedure as procedure_tests
from almond_axol.camera_calibration import head as head_mod
from almond_axol.camera_calibration.checks import (
    ProcedureLimits,
    Rig,
    change,
    level_and_reach,
    reach_poses,
)
from almond_axol.camera_calibration.clearance import HEAD_M, Clearance
from almond_axol.camera_calibration.file import FrameTransform
from almond_axol.camera_calibration.procedure import (
    WrongHeadError,
    _check_head,
    fit,
    mounts_for,
)
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.kinematics import calibrated
from almond_axol.recording.mcap.urdf_tree import UrdfTree, quaternion_xyzw
from almond_axol.robot import head_presence
from almond_axol.robot.head import HeadConfig, HeadError, SimHead
from almond_axol.synthetic.episode import READY
from almond_axol.synthetic.motion import ArmKinematics

LENS = "head_camera_left_optical"
PAN, TILT = calibrated.HEAD_JOINTS
DOWN = math.radians(head_mod.LOOK_DOWN_DEG)
FIXED = UrdfTree.load(urdf_path(AxolModel.MOBILE, head=False))
TURNS = UrdfTree.load(urdf_path(AxolModel.MOBILE, head=True))


def _nudged(pose: np.ndarray, mm, deg) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("xyz", deg, degrees=True).as_matrix()
    out[:3, 3] = np.asarray(mm) / 1000.0
    return pose @ out


class FitTest(unittest.TestCase):
    """Exact views from a head held looking down, whose camera sits off the
    model's place and whose tilt motor reads off."""

    # What the motors read, and how far the tilt motor's zero is off.
    READS = {PAN: math.radians(0.4), TILT: DOWN + math.radians(0.7)}
    TILT_ZERO = math.radians(1.5)

    @classmethod
    def setUpClass(cls) -> None:
        base = procedure_tests.ProcedureTest
        cls.board = procedure_tests.Board()
        cls.tree = TURNS
        cls.kin = ArmKinematics(cls.tree)
        cls.ready = READY
        lens = procedure_tests._lens
        cls.lenses = {
            "head_left": lens(False),
            "head_right": lens(False),
            "left_wrist": lens(True),
            "right_wrist": lens(True),
        }
        cls.arm_joints = {s: list(cls.kin.joints[s]) for s in ("left", "right")}
        # Further from the model than a fixed head's camera may be.
        cls.camera = _nudged(
            cls.tree.fk("head_tilt", LENS, {}), (30, -8, 12), (4, 3, 2)
        )
        cls.truth = {
            "head": cls.true_camera(cls.READS),
            "left_wrist": _nudged(
                cls.tree.fk("left_w2", "left_wrist_camera_optical", {}),
                (1.2, 0.8, -1.4),
                (-0.5, 0.3, 0.2),
            ),
            "right_wrist": _nudged(
                cls.tree.fk("right_w2", "right_wrist_camera_optical", {}),
                (-1.0, 1.2, 0.7),
                (0.4, 0.3, -0.4),
            ),
        }
        cls.stereo = np.eye(4)
        cls.stereo[0, 3] = 0.05
        cls.rng = np.random.default_rng(3)
        cls._detect = classmethod(base._detect.__func__)
        cls.recording = base._recording.__func__(cls, up=True, head_up=True)
        for frames in cls.recording.frames.values():
            for frame in frames:
                frame.joints = {**frame.joints, **cls.READS}
        cls.mounts, cls.solution = fit(
            cls.recording, cls.board, cls.tree, cls.arm_joints
        )

    @classmethod
    def true_camera(cls, reads) -> np.ndarray:
        """Where the camera really is when the motors read ``reads``."""
        true = {PAN: reads[PAN], TILT: reads[TILT] + cls.TILT_ZERO}
        return cls.tree.fk("root", "head_tilt", true) @ cls.camera

    def test_the_fit_places_the_camera_on_the_turning_head(self) -> None:
        self.assertEqual(mounts_for(self.tree)["head"], "head_tilt")
        found = self.tree.fk("root", "head_tilt", self.READS) @ self.mounts["head"]
        mm, deg = change(self.truth["head"], found)
        self.assertLess(mm, 1.0)
        self.assertLess(deg, 0.1)
        for key in ("left_wrist", "right_wrist"):
            mm, deg = change(self.truth[key], self.mounts[key])
            self.assertLess(mm, 1.0, key)
            self.assertLess(deg, 0.1, key)

    def test_the_live_model_holds_at_every_head_angle(self) -> None:
        """The tilt motor's wrong zero went into the mount, so the camera is
        right wherever the head turns, not only where it was calibrated."""
        pose = self.mounts["head"]
        entry = FrameTransform(
            "head_tilt", LENS, tuple(pose[:3, 3]), tuple(quaternion_xyzw(pose[:3, :3]))
        )
        edge, reason, _ = calibrated.measured_edge(self.tree, {}, entry)
        self.assertIsNotNone(edge, reason)
        for pan, tilt in ((0, 0), (60, 0), (-60, -30), (30, 30), (0, -55)):
            reads = {PAN: math.radians(pan), TILT: math.radians(tilt)}
            live = self.tree.fk("root", "head_tilt", reads) @ edge
            mm, deg = change(self.true_camera(reads), live)
            self.assertLess(mm, 1.5, (pan, tilt))
            self.assertLess(deg, 0.15, (pan, tilt))

    def test_the_checks_pose_the_camera_with_the_head(self) -> None:
        cad = {
            "head": self.tree.fk("head_tilt", LENS, {}),
            "left_wrist": self.tree.fk("left_w2", "left_wrist_camera_optical", {}),
            "right_wrist": self.tree.fk("right_w2", "right_wrist_camera_optical", {}),
        }
        rig = Rig(
            self.tree,
            self.mounts,
            self.stereo,
            self.solution.joint_offsets,
            self.solution.arm_mounts,
            self.solution.joint_axes,
        )
        checks, block = level_and_reach(
            ProcedureLimits(),
            rig,
            self.recording,
            Rig(self.tree, cad, self.stereo),
            reach_poses(self.tree, ("left", "right")),
        )
        level = next(c for c in checks if c.name == "head camera level")
        self.assertTrue(level.passed, level.value)
        self.assertEqual(block["head"]["views"], 6)

    def test_a_recording_from_another_head_is_refused(self) -> None:
        _check_head(self.recording, TURNS, "A")
        with self.assertRaisesRegex(WrongHeadError, "doesn't answer"):
            _check_head(self.recording, FIXED, "A")
        bare = SimpleNamespace(frames={"head_left": [SimpleNamespace(joints={})]})
        _check_head(bare, FIXED, "B")
        with self.assertRaisesRegex(WrongHeadError, "Recording B doesn't say"):
            _check_head(bare, TURNS, "B")


# -- the calibration file ------------------------------------------------------


def _select(tmp_path: Path, mm: float):
    from almond_axol.camera_calibration.file import document, transform_entry, write

    pose = _nudged(TURNS.fk("head_tilt", LENS, {}), (mm, 0, 0), (0, 0, 0))
    doc = document(
        robot_serial="AXOL-1",
        calibration_id="AXOL-1-20261201-01",
        calibrated_at="2026-12-01T18:15:00Z",
        status="pass",
        transforms=[transform_entry("head_tilt", LENS, pose)],
    )
    path = tmp_path / "calibration.json"
    write(doc, path)
    file, problem = calibrated.read_calibration(path, "AXOL-1")
    assert file is not None, problem
    return file


@pytest.mark.parametrize(("mm", "used"), [(40.0, True), (80.0, False)])
def test_the_live_model_gives_this_camera_more_room(tmp_path, mm, used) -> None:
    file = _select(tmp_path, mm)
    selection = calibrated.select(TURNS, file)
    assert (calibrated.HEAD_CAMERA in selection.applied) is used
    # The fixed head has no such mount.
    assert not calibrated.select(FIXED, file).applied


# -- the arms' clearance --------------------------------------------------------


def test_the_arms_keep_clear_of_the_motorized_head() -> None:
    kin = ArmKinematics(TURNS)
    clearance = Clearance(kin, 0.4)
    assert [m for _, _, m in clearance.body].count(HEAD_M) == 2
    inside = np.array([TURNS.fk("root", "head", {})[:3, 3] + (0.0, 0.0, 0.07)])
    parts = len(clearance.parts["left"])
    gaps = clearance._body_gaps("left", np.repeat(inside, parts, axis=0))
    heads = [i for i, (_, _, m) in enumerate(clearance.body) if m == HEAD_M]
    assert gaps[~clearance._mounted["left"]][:, heads].max() < -0.13


def test_the_arms_still_reach_their_views() -> None:
    """The head takes more room than the fixed one: enough views stay."""
    from almond_axol.camera_calibration.poses import wrist_poses

    board = procedure_tests.Board()
    w, h = board.size_m
    kin = ArmKinematics(TURNS)
    r = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    place = np.eye(4)
    place[:3, :3] = r
    place[:3, 3] = np.array([0.5, 0.0, 0.417]) - r @ np.array([w / 2, h / 2, 0.0])
    for side in ("left", "right"):
        found = wrist_poses(
            kin,
            side,
            board_in_root=place,
            board_size=board.size_m,
            points=board.points,
            lens=procedure_tests._lens(True),
            camera_in_gripper=TURNS.fk(
                f"{side}_gripper", f"{side}_wrist_camera_optical", {}
            ),
            table_z=0.417,
            seed=dict(zip(kin.joints[side], READY[side], strict=True)),
            count=11,
            rng=np.random.default_rng(1),
            clearance=Clearance(kin, 0.417),
        )
        assert len(found) >= 8, side


# -- holding the head ----------------------------------------------------------


@pytest.fixture
def with_head():
    held = head_presence.hold(True)
    yield
    head_presence.release(held)


def _sim_head(cfg: HeadConfig) -> SimHead:
    head = SimHead(HeadConfig(follow=False))
    head.start()
    return head


def test_the_head_is_held_looking_down(with_head) -> None:
    with mock.patch("almond_axol.robot.head.hold_straight_ahead", _sim_head):
        with head_mod.looking_down() as head:
            assert head.running
            assert head.position.tilt == pytest.approx(DOWN, abs=math.radians(0.5))
            assert head.position.pan == pytest.approx(0.0, abs=math.radians(0.5))
        assert not head.running


def test_a_head_that_cannot_be_held_stops_the_run(with_head) -> None:
    with (
        mock.patch("almond_axol.robot.head.hold_straight_ahead", return_value=None),
        pytest.raises(HeadError, match="can't be held still"),
        head_mod.looking_down(),
    ):
        raise AssertionError("must not measure")


def test_a_fixed_head_is_left_alone() -> None:
    held = head_presence.hold(False)
    try:
        with (
            mock.patch("almond_axol.robot.head.hold_straight_ahead") as start,
            head_mod.looking_down() as head,
        ):
            assert head is None
        start.assert_not_called()
    finally:
        head_presence.release(held)


# -- the run -------------------------------------------------------------------


def _session(motor_head) -> object:
    from almond_axol.camera_calibration.robot import RobotSession

    session = RobotSession.__new__(RobotSession)
    session.tree, session.motor_head = TURNS, motor_head
    session.recorder, session._recording = SimpleNamespace(), None
    return session


def test_the_run_finds_the_board_from_where_the_head_looks() -> None:
    head = SimpleNamespace(joints=lambda: {PAN: 0.0, TILT: DOWN}, running=True)
    session = _session(head)
    np.testing.assert_allclose(
        session.head_in_root, TURNS.fk("root", LENS, {PAN: 0.0, TILT: DOWN})
    )
    session._check_recording()


def test_the_run_stops_when_the_head_lets_go() -> None:
    from almond_axol.camera_calibration.robot import StopRun

    head = SimpleNamespace(running=False, fault="A head motor stopped answering.")
    with pytest.raises(StopRun, match="stopped answering"):
        _session(head)._check_recording()


def test_the_heads_angles_reach_the_recorder() -> None:
    import asyncio

    from almond_axol.camera_calibration.robot import _publish_head
    from almond_axol.recording.mcap.rings import tick_ring_keys

    rows: list[dict] = []
    recorder = SimpleNamespace(publish=lambda row, _action, _ts: rows.append(row))

    async def run() -> None:
        task = asyncio.create_task(_publish_head(recorder, head))
        await asyncio.sleep(0.1)
        task.cancel()

    with _sim_head(HeadConfig()) as head:
        head.set_target(0.2, -0.3)
        head_mod._settle(head)
        asyncio.run(run())
    assert len(rows) >= 2
    assert set(rows[-1]) == set(tick_ring_keys())
    assert rows[-1]["head.pan"] == pytest.approx(0.2, abs=0.01)
    assert rows[-1]["head.tilt"] == pytest.approx(-0.3, abs=0.01)
    # No arm command goes with them.
    assert math.isnan(rows[-1]["cmd.id"])


def test_the_gripper_step_is_refused(with_head, tmp_path) -> None:
    import asyncio

    from almond_axol.camera_calibration import robot as robot_mod

    cfg = SimpleNamespace(
        packages=str(tmp_path),
        gripper=True,
        axol=SimpleNamespace(has_gripper=True, gripper="parallel"),
    )
    with (
        mock.patch.object(robot_mod, "collect_config", SimpleNamespace),
        mock.patch("almond_axol.camera_calibration.resume.identity", return_value={}),
        mock.patch("almond_axol.settings.resolve_gripper", return_value="parallel"),
        mock.patch.object(head_mod, "looking_down") as down,
        pytest.raises(robot_mod.StopRun, match="motorized head"),
    ):
        asyncio.run(robot_mod.run_robot_session(cfg, None, say=lambda _m: None))
    down.assert_not_called()


def test_a_run_cannot_continue_with_another_head() -> None:
    from almond_axol.camera_calibration import resume

    def said(before, now) -> str:
        return " ".join(resume.problems(before, now, max_age_h=1e9))

    turns = {"motorized_head": True}
    assert "doesn't answer now" in said(turns, {})
    assert "was added" in said({}, turns)
    for same in ({}, turns):
        assert "head" not in said(same, same)


def test_a_view_by_hand_is_placed_with_the_head() -> None:
    import threading

    from almond_axol.camera_calibration.session import LiveSession

    reads = {PAN: 0.02, TILT: DOWN}
    session = LiveSession.__new__(LiveSession)
    session.motor_head = SimpleNamespace(running=True, joints=lambda: reads)
    session.tree, session.specs = TURNS, {"head": object()}
    session.feeds = {
        "head": SimpleNamespace(
            lock=threading.Lock(), frame=object(), perf=1.0, detection=object()
        )
    }
    session.views, session.placement, session.captures = [], 1, 1
    session._head_used, session.images = set(), {}
    session._save_image = lambda *_a: ""
    session._add_head_view()
    np.testing.assert_allclose(
        session.views[0].mount_pose, TURNS.fk("root", "head_tilt", reads)
    )


def test_a_check_by_hand_ends_when_the_head_lets_go() -> None:
    from almond_axol.camera_calibration.session import LiveSession

    session = LiveSession.__new__(LiveSession)
    session.motor_head = SimpleNamespace(running=False, fault="No answer.")
    session.specs = session.feeds = {"head": object()}
    with pytest.raises(HeadError, match="No answer"):
        session._add_head_view()
