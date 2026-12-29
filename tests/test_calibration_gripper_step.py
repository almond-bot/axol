"""The camera calibration's gripper step: the board held in each gripper in
front of the head camera. Where the arms hold it, what it keeps clear of, how
the step runs, how its views are read, and what they say of a calibration."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.camera_calibration import held
from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.board import Board, BoardConfig, Detection
from almond_axol.camera_calibration.checks import Rig
from almond_axol.camera_calibration.clearance import Clearance
from almond_axol.camera_calibration.optics import Lens
from almond_axol.camera_calibration.recording import Frame, Phase, phases_json, read
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.recording.mcap.urdf_tree import UrdfTree
from almond_axol.synthetic.episode import READY
from almond_axol.synthetic.motion import ArmKinematics

_TREE = UrdfTree.load(urdf_path(AxolModel.MOBILE))
_KIN = robot_mod.kept_from_stops(ArmKinematics(_TREE))
_BOARD = Board(BoardConfig(size="8 x 6 squares, 30 mm", id="T"))
_TABLE = 0.30
_HEAD = _TREE.fk("root", "head_camera_left_optical", {})
_LENS = Lens(
    width=1920,
    height=1200,
    k=np.array([[740.0, 0, 960], [0, 740.0, 600], [0, 0, 1]]),
    d=np.array([0.02, -0.01, 0.003, -0.0005]),
    fisheye=True,
)


def _raised(side: str) -> np.ndarray:
    return robot_mod.RobotSession._raise(
        SimpleNamespace(kin=_KIN), side, np.array(READY[side])
    )


def _named(side: str, q: np.ndarray) -> dict[str, float]:
    return dict(zip(_KIN.joints[side], np.asarray(q, float), strict=True))


class _Robot:
    """Arms that go where they are sent, with the board's weight on the arm
    whose gripper is closed."""

    def __init__(self, weight: float = 1.5) -> None:
        self.q = {side: _raised(side) for side in ("left", "right")}
        self.grip = {"left": 1.0, "right": 1.0}
        self.weight = weight

    def _arm(self, side: str) -> Any:
        return SimpleNamespace(positions=np.append(self.q[side], self.grip[side]))

    left = property(lambda self: self._arm("left"))
    right = property(lambda self: self._arm("right"))

    async def motion_control(self, left: np.ndarray, right: np.ndarray) -> None:
        for side, q in (("left", left), ("right", right)):
            self.q[side], self.grip[side] = np.array(q[:7], float), float(q[7])

    def torque_residuals(self) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for side in ("left", "right"):
            r = np.zeros(7)
            r[1] = self.weight if self.grip[side] < 0.5 else 0.0
            out.append(r)
        return out[0], out[1]


class _Head:
    """The head camera: sees the board in whichever gripper is closed. The
    board slips by ``slips`` (m, one per clamping) on the way."""

    lens = _LENS

    def __init__(self, robot: _Robot, slips: list[float]) -> None:
        self.robot = robot
        self.slips = slips
        self.looks = 0

    def board_pose(self) -> np.ndarray | None:
        side = next((s for s, g in self.robot.grip.items() if g < 0.5), None)
        if side is None:
            self.looks = 0
            return None
        self.looks += 1
        q = _named(side, self.robot.q[side])
        grip = _TREE.fk("root", f"{side}_gripper", q)
        gap = _HEAD[:3, 3] - grip[:3, 3]
        if self.looks == 1:
            self.flipped = bool(grip[:3, 0] @ gap < 0)
        place = held.expected_grip(_BOARD, _KIN.tool, self.flipped)
        if self.looks > 5 and self.slips:
            place[:3, 3] += (0.0, self.slips[0], 0.0)
        return np.linalg.inv(_HEAD) @ grip @ place

    def view(self) -> Any:
        self.looks += 1
        return np.zeros((1, 2)), np.eye(4)


async def _no_sleep(_seconds: float) -> None:
    return None


class GripperStepTest(unittest.TestCase):
    def _session(self, robot: _Robot, slips: list[float] | None = None) -> Any:
        session = robot_mod.RobotSession(
            robot=robot,
            solver=SimpleNamespace(
                num_joints=14, left_indices=np.arange(7), right_indices=np.arange(7, 14)
            ),
            kin=ArmKinematics(_TREE),
            tree=_TREE,
            board=_BOARD,
            relay=SimpleNamespace(),
            recorder=SimpleNamespace(),
            head=_Head(robot, slips or []),
            wrist_lens={},
            plan=robot_mod.RobotPlan(
                held=True,
                held_views=6 + 2,
                held_hold_s=0.1,
                hold_s=0.1,
                grip_s=0.2,
                rate_hz=20.0,
            ),
            work=Path("."),
            say=lambda m: session.said.append(m),
        )
        session.said, session.asked = [], []
        session.table_z = _TABLE
        session.raised = {side: _raised(side) for side in ("left", "right")}
        session.rng = np.random.default_rng(2)

        async def ask(text: str, button: str = "Continue") -> None:
            session.asked.append((button, text, dict(robot.grip)))

        session.ask = ask
        return session

    def _run(self, coroutine: Any) -> Any:
        with mock.patch.object(robot_mod.asyncio, "sleep", _no_sleep):
            return asyncio.run(coroutine)

    def test_each_gripper_holds_the_board_in_turn(self) -> None:
        robot = _Robot()
        session = self._session(robot)
        phases: list[Phase] = []
        self._run(session._held_phase(phases))
        self.assertEqual(
            [(p.kind, p.placement, p.arm) for p in phases],
            [("held_left", 1, "left"), ("held_right", 1, "right")],
        )
        self.assertTrue(session.held_ok)
        # The jaws close and open only when the operator presses the button.
        self.assertEqual(
            [b for b, _t, _g in session.asked],
            ["Close gripper", "Continue", "Open gripper", "Continue"] * 2,
        )
        self.assertEqual(
            [g["left"] for _b, _t, g in session.asked[:4]], [1.0, 0.0, 0.0, 1.0]
        )
        # Everything is as it was: grippers open, arms raised, no board in the
        # clearance or taken off the torques.
        self.assertEqual(robot.grip, {"left": 1.0, "right": 1.0})
        for side in ("left", "right"):
            np.testing.assert_allclose(robot.q[side], _raised(side), atol=1e-5)
        self.assertIsNone(session._held)
        self.assertIsNone(session.holding)
        self.assertEqual(session.arms.load, {})

    def test_a_board_that_slipped_is_clamped_again(self) -> None:
        session = self._session(_Robot(), slips=[0.02])
        phases: list[Phase] = []

        def clamped(side: str, opening: float, real=session.arms.move_gripper) -> Any:
            if opening == 0.0 and any("moved in the jaws" in t for _, t, _ in asked):
                session.head.slips.clear()
            return real(side, opening)

        asked = session.asked
        session.arms.move_gripper = clamped
        self.assertIs(self._run(session._held_arm("right", 1, phases)), False)
        self.assertEqual(phases, [])
        self.assertIs(self._run(session._held_arm("right", 2, phases)), True)
        self.assertEqual([(p.kind, p.placement) for p in phases], [("held_right", 2)])

    def test_a_heavy_pull_on_the_arm_stops_the_step(self) -> None:
        session = self._session(_Robot(weight=4.0))
        self.assertIs(self._run(session._held_arm("left", 1, [])), False)
        self.assertTrue(any("too much load" in t for _, t, _ in session.asked))

    def test_no_room_leaves_the_step_out_of_a_and_stops_b(self) -> None:
        session = self._session(_Robot())

        async def no_room(side: str, number: int, phases: list) -> None:
            return None

        session._held_arm = no_room
        session._recording = "A"
        self._run(session._held_phase([]))
        self.assertFalse(session.held_ok)
        self.assertIn("goes on without the gripper step", session.said[-1])
        session._recording = "B"
        with self.assertRaises(robot_mod.StopRun):
            self._run(session._held_phase([]))

    def test_the_boards_weight_is_not_a_contact(self) -> None:
        arms = robot_mod._Arms(_Robot(), SimpleNamespace(), robot_mod.RobotPlan())
        arms.robot.grip["left"] = 0.0
        self.assertEqual(arms.residuals()[0][1], 1.5)
        arms.load["left"] = np.array([0, 1.5, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(arms.residuals()[0], 0.0)
        np.testing.assert_allclose(arms.residuals()[1], 0.0)


class HeldPosesTest(unittest.TestCase):
    def test_the_board_keeps_clear_in_every_view(self) -> None:
        clearance = Clearance(_KIN, _TABLE)
        for side, other in (("left", "right"), ("right", "left")):
            at_other = _named(other, _raised(other))
            offer = held.handover(
                _KIN,
                side,
                seed=_raised(side),
                board=_BOARD,
                lens=_LENS,
                head_in_root=_HEAD,
                clearance=clearance,
                other=at_other,
            )
            self.assertIsNotNone(offer, side)
            tcp = _KIN.tcp(side, _named(side, offer))
            flipped = bool(tcp[:3, 0] @ (_HEAD[:3, 3] - tcp[:3, 3]) < 0)
            in_grip = held.expected_grip(_BOARD, _KIN.tool, flipped)
            check = held.HeldClearance(clearance, side, _BOARD, in_grip, at_other)
            found = held.held_poses(
                _KIN,
                side,
                start=offer,
                in_grip=in_grip,
                board=_BOARD,
                lens=_LENS,
                head_in_root=_HEAD,
                clearance=check,
                count=8,
                rng=np.random.default_rng(0),
            )
            self.assertEqual(len(found), 8, side)
            for q in found:
                self.assertGreaterEqual(check.margin(side, _named(side, q)), 0.0)
            # Every joint moves: that tells its offset from the arm's turn.
            spread = np.degrees(np.ptp(np.array([offer, *found]), axis=0))
            self.assertGreater(spread.min(), 20.0, side)

    def test_the_board_counts_against_the_table_and_the_head(self) -> None:
        q = _named("left", _raised("left"))
        inner = Clearance(_KIN, _TABLE)
        gripper = _KIN.tcp("left", q) @ np.linalg.inv(_KIN.tool)
        for at in (np.array([0.5, 0.0, _TABLE + 0.01]), _HEAD[:3, 3]):
            there = np.eye(4)
            there[:3, 3] = at
            check = held.HeldClearance(
                inner, "left", _BOARD, np.linalg.inv(gripper) @ there, None
            )
            self.assertGreaterEqual(inner.margin("left", q), 0.0)
            self.assertLess(check.margin("left", q), 0.0)

    def test_agreement_is_what_the_calibration_is_off_by(self) -> None:
        rng = np.random.default_rng(4)
        names = _KIN.joints["left"]
        offsets = {names[1]: np.radians(1.0), names[3]: np.radians(-1.5)}
        place = held.expected_grip(_BOARD, _KIN.tool, False)
        base = np.array(READY["left"])
        frames = []
        for i in range(30):
            q = _named("left", base + rng.normal(0, 0.2, 7))
            true = {n: v + offsets.get(n, 0.0) for n, v in q.items()}
            pose = np.linalg.inv(_HEAD) @ _TREE.fk("root", "left_gripper", true) @ place
            pts = _BOARD.points @ pose[:3, :3].T + pose[:3, 3]
            if pts[:, 2].min() < 0.1:
                continue
            seen = Detection(np.arange(len(pts)), _LENS.project(pts), markers=20)
            frames.append(Frame("head_left", i, seen, q, "held_left", 1))
        self.assertGreater(len(frames), 5)
        recording = SimpleNamespace(
            lenses={"head_left": _LENS}, frames={"head_left": frames}
        )
        mounts = {"head": _HEAD}
        right = held.agreement(
            Rig(_TREE, mounts, np.eye(4), offsets), recording, _BOARD, frames
        )
        wrong = held.agreement(Rig(_TREE, mounts, np.eye(4)), recording, _BOARD, frames)
        self.assertLess(right["left"]["rms_mm"], 0.1)
        self.assertGreater(wrong["left"]["rms_mm"], 1.0)
        # One arm alone isn't used: the head camera would be held for both.
        self.assertEqual(held.held_views(recording), [])

    def test_the_head_level_limit_is_wider_with_the_step(self) -> None:
        from almond_axol.camera_calibration.checks import ProcedureLimits
        from almond_axol.camera_calibration.procedure import (
            HELD_HEAD_LEVEL_DEG,
            _level_limits,
        )

        standard = ProcedureLimits()
        self.assertEqual(
            _level_limits(standard, True).head_level_deg, HELD_HEAD_LEVEL_DEG
        )
        self.assertIs(_level_limits(standard, False), standard)
        for own in (0.3, None):
            limits = ProcedureLimits(head_level_deg=own)
            self.assertEqual(_level_limits(limits, True).head_level_deg, own)

    def test_only_the_head_cameras_views_are_read(self) -> None:
        import av

        from almond_axol.recording.mcap import messages
        from almond_axol.recording.mcap.writer import EpisodeFile

        gray = _BOARD.image(60, 0.5)
        height, width = (d // 2 * 2 for d in gray.shape[:2])
        ctx = av.CodecContext.create("libx264", "w")
        ctx.width, ctx.height, ctx.pix_fmt = width, height, "yuv420p"
        ctx.time_base = Fraction(1, 10)
        ctx.options = {"preset": "ultrafast", "x264-params": "keyint=1:annexb=1"}
        frame = av.VideoFrame.from_ndarray(
            np.ascontiguousarray(gray[:height, :width]), format="gray"
        ).reformat(format="yuv420p")
        frame.pts = 0
        video = b"".join(bytes(p) for p in ctx.encode(frame) + ctx.encode(None))
        names = [*_KIN.joints["left"][:2], *_KIN.joints["right"][:2]]
        start = 1_000_000_000
        cameras = {
            "/head/left": "head_camera_left_optical",
            "/wrist/left": "left_wrist_camera_optical",
        }
        with tempfile.TemporaryDirectory() as tmp:
            file = EpisodeFile(Path(tmp) / "A.mcap", clock_offset_ns=0)
            for topic, optical in cameras.items():
                file.write(
                    f"{topic}/camera_info",
                    "sensor_msgs/CameraInfo",
                    messages.camera_info(
                        start,
                        optical,
                        width=width,
                        height=height,
                        distortion_model="plumb_bob",
                        d=[0.0] * 5,
                        k=[800.0, 0, width / 2, 0, 800.0, height / 2, 0, 0, 1.0],
                        r=[1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0],
                        p=[800.0, 0, width / 2, 0, 0, 800.0, height / 2, 0, 0, 0, 1.0]
                        + [0.0],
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
                for topic, optical in cameras.items():
                    file.write(
                        f"{topic}/video",
                        "foxglove_msgs/CompressedVideo",
                        messages.compressed_video(stamp, optical, video, "h264"),
                        stamp,
                    )
            phase = Phase("held_left", start, start + 2_000_000_000, 2, "left")
            file.metadata(
                "episode", {"uuid": "u", "calibration_phases": phases_json([phase])}
            )
            recording = read(
                file.finish(),
                _BOARD,
                arm_joints={"left": names[:2], "right": names[2:]},
                workers=0,
            )
        views = recording.frames["head_left"]
        self.assertEqual([(f.phase, f.placement) for f in views], [("held_left", 2)])
        self.assertAlmostEqual(views[0].joints[names[0]], 0.1)
        self.assertEqual(recording.frames.get("left_wrist", []), [])


if __name__ == "__main__":
    unittest.main()
