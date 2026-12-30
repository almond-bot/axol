"""The camera calibration's arm safety: every move straight in joint space,
checked against the table and the robot's body and watched for contact, and
the arms floating (gravity comp) whenever the run stops early, instead of
turning off where they are."""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.board import Board
from almond_axol.camera_calibration.clearance import Clearance
from almond_axol.constants import AxolModel, camera_urdf_path, urdf_path
from almond_axol.recording.mcap.urdf_tree import UrdfTree
from almond_axol.robot.control import CONTACT_DEBOUNCE_S
from almond_axol.settings import resolve_robot_model
from almond_axol.synthetic.episode import READY
from almond_axol.synthetic.motion import ArmKinematics
from almond_axol.teleop.config import VRTeleopConfig

_TREE = UrdfTree.load(urdf_path(AxolModel.MOBILE))
_KIN = ArmKinematics(_TREE)


class _Arm:
    def __init__(self, q: Any) -> None:
        self.positions = np.append(np.asarray(q, np.float32), 1.0)


class _Robot:
    """Joint feedback, sent targets, gravity-comp cycles; ``residual(n)``
    gives the ``n``-th torque residual sample."""

    def __init__(self, residual: Any = None) -> None:
        self.left = _Arm(READY["left"])
        self.right = _Arm(READY["right"])
        self.sent: list[tuple[np.ndarray, np.ndarray]] = []
        self.gravity = 0
        self.grips: list[Any] = []
        self.resets = 0
        self.samples = 0
        self.residual = residual or (lambda n: (np.zeros(7), np.zeros(7)))

    async def motion_control(self, left=None, right=None) -> None:
        self.sent.append((left, right))

    def torque_residuals(self):
        self.samples += 1
        return self.residual(self.samples)

    async def gravity_compensate(self, kd: float = 0.5, gripper_targets=None) -> None:
        self.gravity += 1
        self.grips.append(gripper_targets)

    def reset_command_state(self) -> None:
        self.resets += 1


def _session(robot: _Robot, table_z: float | None = -1.0) -> tuple[Any, list[str]]:
    said: list[str] = []
    session = robot_mod.RobotSession(
        robot=robot,
        solver=SimpleNamespace(
            num_joints=14, left_indices=np.arange(7), right_indices=np.arange(7, 14)
        ),
        kin=_KIN,
        tree=_TREE,
        board=Board(),
        relay=SimpleNamespace(),
        recorder=SimpleNamespace(),
        head=SimpleNamespace(),
        wrist_lens={},
        plan=robot_mod.RobotPlan(
            rate_hz=50.0, hold_s=0.02, float_hz=200.0, stop_float_s=0.3
        ),
        work=Path("."),
        say=said.append,
    )
    session.table_z = table_z
    return session, said


def _raised() -> dict[str, np.ndarray]:
    return {side: np.asarray(READY[side], float) + 0.05 for side in ("left", "right")}


class GripTest(unittest.TestCase):
    def test_a_gripper_with_the_board_keeps_its_grip_while_the_arms_float(self) -> None:
        for holding, grip in (("right", (None, 0.0)), (None, (None, None))):
            robot = _Robot()
            session, _said = _session(robot)
            session.holding = holding
            asyncio.run(session.float_after_stop())
            self.assertGreater(len(robot.grips), 1)
            self.assertEqual(set(robot.grips), {grip})


class MoveTest(unittest.TestCase):
    def test_the_plan_floats_like_teleop_and_stops_sooner(self) -> None:
        plan, teleop = robot_mod.RobotPlan(), VRTeleopConfig()
        # A brush that only passes teleop's return-to-rest limit briefly
        # still stops a calibration move.
        self.assertLess(plan.contact_threshold, teleop.reset_torque_threshold)
        self.assertLess(plan.contact_s, CONTACT_DEBOUNCE_S)
        self.assertEqual(plan.float_kd, teleop.reset_gravity_comp_kd)
        self.assertEqual(plan.float_hz, teleop.frequency)
        # A Stop's float and the teardown fit in the panel's 15 s.
        self.assertLess(plan.stop_float_s, 12.0)

    def test_a_contact_stops_the_move(self) -> None:
        def residual(n: int):
            push = np.zeros(7)
            if n > 3:
                push[3] = 20.0  # the left elbow pushes on something
            return push, np.zeros(7)

        robot = _Robot(residual)
        session, _ = _session(robot)
        with self.assertRaises(robot_mod.ArmContact) as stop:
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertIn("left arm (elbow)", stop.exception.prompt)
        self.assertIn("Nothing was saved", str(stop.exception))
        # It stopped partway through its 41-step path.
        self.assertLess(len(robot.sent), 20)

    def test_a_contact_logs_where_the_joint_was(self) -> None:
        def residual(n: int):
            push = np.zeros(7)
            if n > 3:
                push[6] = -6.3  # the right wrist 3 presses on its stop
            return np.zeros(7), push

        robot = _Robot(residual)
        session, _ = _session(robot)
        goal = _raised()["right"]
        with (
            self.assertLogs(robot_mod._logger, "WARNING") as logs,
            self.assertRaises(robot_mod.ArmContact),
        ):
            asyncio.run(session.move({"right": goal}))
        line = logs.output[-1]
        self.assertIn("contact: right WRIST_3", line)
        measured = np.degrees(robot.right.positions[6])
        self.assertIn(f"at {measured:+.1f} deg", line)
        self.assertIn(f"(move to {np.degrees(goal[6]):+.1f} deg)", line)
        self.assertIn("residual -6.3", line)

    def test_friction_below_the_threshold_doesnt_stop_a_move(self) -> None:
        robot = _Robot(lambda n: (np.full(7, 4.0), np.full(7, -4.0)))
        session, _ = _session(robot)
        asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertGreaterEqual(len(robot.sent), 30)

    def test_no_move_before_the_table_is_measured(self) -> None:
        robot = _Robot()
        session, _ = _session(robot, table_z=None)
        with self.assertRaises(robot_mod.UnsafeMove):
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertEqual(robot.sent, [])

    def test_a_path_too_close_to_the_table_never_starts(self) -> None:
        robot = _Robot()
        # A table above the arms: every pose is too close to it.
        session, _ = _session(robot, table_z=2.0)
        with self.assertRaises(robot_mod.UnsafeMove) as stop:
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertEqual(robot.sent, [])
        self.assertIn(
            "too close to the table or the robot's body", stop.exception.prompt
        )

    def test_a_move_is_a_smooth_straight_line_no_faster_than_its_speed(self) -> None:
        a = np.zeros(14)
        b = np.zeros(14)
        b[3] = 1.2
        path = robot_mod.smooth_path(a, b, speed=0.4, rate_hz=250.0)
        np.testing.assert_allclose(path[0], a)
        np.testing.assert_allclose(path[-1], b, atol=1e-6)
        steps = np.diff(np.array(path), axis=0) * 250.0
        self.assertLessEqual(float(np.max(np.abs(steps))), 0.4 + 1e-3)
        # Only the moving joint moves: the path is the straight line.
        self.assertEqual(float(np.max(np.abs(np.array(path)[:, :3]))), 0.0)
        self.assertEqual(len(robot_mod.smooth_path(a, a, 0.4, 250.0)), 201)


def _answer_after(seconds: float):
    async def answer(_prompt: str = "") -> str:
        await asyncio.sleep(seconds)
        return "\n"

    return answer


async def _never(_prompt: str = "") -> str:
    await asyncio.Event().wait()
    return ""


class FloatTest(unittest.TestCase):
    def test_the_arms_float_until_the_button_then_hold_where_they_are(self) -> None:
        robot = _Robot()
        session, _ = _session(robot)
        with mock.patch.object(robot_mod, "_ask", _answer_after(0.1)):
            asyncio.run(session.float_arms("Lift both arms.", button="Continue"))
        self.assertGreater(robot.gravity, 5)
        self.assertEqual(robot.resets, 1)
        # Held at the measured pose: no jump after floating.
        np.testing.assert_allclose(robot.sent[-1][0][:7], READY["left"], atol=1e-6)

    def test_turning_off_doesnt_stiffen_the_arms_first(self) -> None:
        robot = _Robot()
        session, _ = _session(robot)
        with mock.patch.object(robot_mod, "_ask", _answer_after(0.05)):
            asyncio.run(session.float_until_off("The run stopped."))
        self.assertGreater(robot.gravity, 0)
        self.assertEqual(robot.sent, [])

    def test_guided_arms_float_then_hold_where_they_are_left(self) -> None:
        robot = _Robot()
        session, _said = _session(robot)

        async def go() -> None:
            done = asyncio.Event()
            guided = robot_mod._HandGuided(robot, session.arms, session.plan)
            run = asyncio.create_task(guided.run(done))
            await asyncio.sleep(0.1)
            self.assertGreater(robot.gravity, 3)
            self.assertEqual(robot.sent, [])
            guided.hold = True
            robot.left.positions[0] += 0.3  # where the operator left it
            await asyncio.sleep(0.1)
            floated = robot.gravity
            robot.left.positions[0] += 0.01  # pushed: the target stays
            await asyncio.sleep(0.1)
            self.assertEqual(robot.gravity, floated)
            self.assertEqual(robot.resets, 1)
            for left, _right in robot.sent:
                np.testing.assert_allclose(left, robot.sent[0][0])
            self.assertAlmostEqual(
                float(robot.sent[0][0][0]), READY["left"][0] + 0.3, places=5
            )
            guided.hold = False
            await asyncio.sleep(0.1)
            self.assertGreater(robot.gravity, floated)
            done.set()
            await run

        asyncio.run(go())

    def test_a_hold_asked_for_mid_float_holds_where_the_arms_are(self) -> None:
        # Asked for while a float command is still on its way: the arms hold
        # where they are now, not at the last move's target.
        robot = _Robot()
        session, _said = _session(robot)

        async def go() -> None:
            await session.arms.hold_here()  # an earlier target
            robot.sent.clear()
            robot.left.positions[0] += 0.3  # where the operator left it
            done = asyncio.Event()
            guided = robot_mod._HandGuided(robot, session.arms, session.plan)
            float_once = robot.gravity_compensate

            async def floating(**kw: Any) -> None:
                await float_once(**kw)
                guided.hold = True

            robot.gravity_compensate = floating
            run = asyncio.create_task(guided.run(done))
            await asyncio.sleep(0.1)
            done.set()
            await run
            self.assertGreater(len(robot.sent), 1)
            for left, _right in robot.sent:
                self.assertAlmostEqual(float(left[0]), READY["left"][0] + 0.3, places=5)

        asyncio.run(go())

    def test_a_stop_while_floating_floats_a_while_longer_then_ends(self) -> None:
        robot = _Robot()
        session, said = _session(robot)

        async def scenario() -> None:
            task = asyncio.create_task(session.float_arms("Lift.", button="Continue"))
            await asyncio.sleep(0.05)
            before = robot.gravity
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            # Gravity comp kept running through the countdown.
            self.assertGreater(robot.gravity, before + 20)
            # The outer Stop handler doesn't float them a second time.
            calls = robot.gravity
            await session.float_after_stop()
            self.assertEqual(robot.gravity, calls)

        with mock.patch.object(robot_mod, "_ask", _never):
            asyncio.run(scenario())
        self.assertTrue(any(m.startswith("Stopped. The arms float") for m in said))


class RunSafelyTest(unittest.TestCase):
    def test_an_error_floats_the_arms_until_they_are_turned_off(self) -> None:
        robot = _Robot()
        session, _ = _session(robot)
        asked: list[str] = []

        async def run() -> None:
            raise RuntimeError("encoded-AU reader did not drain")

        async def answer(prompt: str = "") -> str:
            asked.append(prompt)
            await asyncio.sleep(0.05)
            return "\n"

        session.run = run
        with (
            mock.patch.object(robot_mod, "_ask", answer),
            self.assertRaises(RuntimeError),
        ):
            asyncio.run(robot_mod.run_safely(session))
        self.assertEqual(len(asked), 1)
        self.assertIn("The run stopped on an error: encoded-AU", asked[0])
        self.assertIn("Press Enter to turn off arms", asked[0])
        self.assertGreater(robot.gravity, 0)

    def test_a_contact_shows_its_own_prompt(self) -> None:
        robot = _Robot()
        session, _ = _session(robot)
        asked: list[str] = []

        async def run() -> None:
            raise robot_mod.ArmContact("Stopped.", prompt="The left arm (elbow) hit.")

        async def answer(prompt: str = "") -> str:
            asked.append(prompt)
            return "\n"

        session.run = run
        with (
            mock.patch.object(robot_mod, "_ask", answer),
            self.assertRaises(robot_mod.ArmContact),
        ):
            asyncio.run(robot_mod.run_safely(session))
        self.assertTrue(asked[0].startswith("The left arm (elbow) hit. The arms float"))

    def test_an_error_after_a_stop_floats_the_arms_without_asking(self) -> None:
        robot = _Robot()
        session, said = _session(robot)
        asked: list[str] = []

        async def run() -> None:
            # The Stop also ended the recorder: its connection broke.
            session.stopping = True
            raise ConnectionResetError(104, "Connection reset by peer")

        async def answer(prompt: str = "") -> str:
            asked.append(prompt)
            return "\n"

        session.run = run
        with (
            mock.patch.object(robot_mod, "_ask", answer),
            self.assertRaises(ConnectionResetError),
        ):
            asyncio.run(robot_mod.run_safely(session))
        self.assertEqual(asked, [])
        self.assertGreater(robot.gravity, 20)
        self.assertTrue(any(m.startswith("Stopped. The arms float") for m in said))

    def test_a_recording_stopped_keeps_its_stop_when_closing_fails(self) -> None:
        robot = _Robot()
        session, _ = _session(robot)
        session.raised = {"left": np.zeros(7), "right": np.zeros(7)}

        def gone() -> None:
            raise ConnectionResetError(104, "Connection reset by peer")

        session.recorder = SimpleNamespace(
            start_episode=lambda task: None, stop_capture=gone
        )
        session.relay = SimpleNamespace(set_raw_enabled=lambda on: None)

        async def nothing(*_a, **_k) -> None:
            return None

        async def stopped(*_a, **_k) -> None:
            raise asyncio.CancelledError

        session._go_raised = nothing
        session._head_phase = stopped
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(session.record("A", 4, 1, 1))

    def test_a_recorder_failure_stops_the_recording_at_once(self) -> None:
        robot = _Robot()
        session, _ = _session(robot)
        polls: list[int] = []
        closed: list[str] = []

        def poll() -> str | None:
            polls.append(1)
            # The recorder fell behind a few passes into the head step.
            return (
                "recorder capture failed: encoded-AU backlog"
                if len(polls) > 3
                else None
            )

        session.recorder = SimpleNamespace(
            start_episode=lambda task: None,
            poll_capture_error=poll,
            stop_capture=lambda: closed.append("capture") or (0, None),
        )
        session.relay = SimpleNamespace(set_raw_enabled=lambda on: None)
        session.head = SimpleNamespace(
            lens=SimpleNamespace(width=1920, height=1200), board_pose=lambda: None
        )

        async def nothing(*_a, **_k) -> None:
            return None

        async def answer(prompt: str = "") -> str:
            return "\n"

        session._go_raised = nothing
        with (
            mock.patch.object(robot_mod, "_ask", answer),
            self.assertRaises(robot_mod.RecordingFailed) as caught,
        ):
            asyncio.run(session.record("A", 4, 1, 1))
        self.assertEqual(len(polls), 4)
        self.assertEqual(closed, ["capture"])
        self.assertIn(
            "Recording A failed: recorder capture failed", str(caught.exception)
        )
        self.assertIn("couldn't save the camera video", caught.exception.prompt)
        # Outside a recording there is nothing to check.
        session._check_recording()
        self.assertEqual(len(polls), 4)

    def test_a_stop_mid_move_floats_the_arms_before_the_run_ends(self) -> None:
        robot = _Robot()
        session, said = _session(robot)

        async def run() -> None:
            await asyncio.Event().wait()  # a move in progress

        session.run = run

        async def scenario() -> None:
            task = asyncio.create_task(robot_mod.run_safely(session))
            await asyncio.sleep(0.02)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        self.assertGreater(robot.gravity, 20)
        self.assertTrue(any(m.startswith("Stopped. The arms float") for m in said))


class LiftTest(unittest.TestCase):
    def test_the_operator_lifts_the_arms_until_they_clear_the_table(self) -> None:
        robot = _Robot()
        rest = {side: np.zeros(7) for side in ("left", "right")}
        robot.left, robot.right = _Arm(rest["left"]), _Arm(rest["right"])
        session, _ = _session(robot)
        # A table between the hanging arms and READY, 5 cm under what READY
        # keeps clear.
        q_ready = dict(zip(_KIN.joints["left"], READY["left"], strict=True))
        gaps = Clearance(_KIN, 0.0).gaps("left", q_ready)
        session.table_z = float(min(gaps[0], gaps[1])) - 0.05
        self.assertFalse(session._clear("left", rest["left"]))
        self.assertTrue(session._clear("left", np.asarray(READY["left"])))
        asked: list[str] = []

        async def answer(prompt: str = "") -> str:
            asked.append(prompt)
            if len(asked) == 2:  # the operator lifts the arms the second time
                robot.left, robot.right = _Arm(READY["left"]), _Arm(READY["right"])
            return "\n"

        with mock.patch.object(robot_mod, "_ask", answer):
            asyncio.run(session._lift_by_hand())
        self.assertEqual(len(asked), 2)
        self.assertIn(
            "left arm and right arm are still too close to the table", asked[1]
        )
        self.assertEqual(set(session.raised), {"left", "right"})
        # Nothing moved on its own: only holds at the hand-placed poses.
        for left, _right in robot.sent:
            self.assertTrue(
                np.allclose(left[:7], 0.0) or np.allclose(left[:7], READY["left"])
            )


class _Stopped(Exception):
    """The operator pressed Stop: the head step has no time limit, so a
    test ends it this way."""


class _HeadEye:
    """A head camera that sees the board, moving it a little each frame,
    for ``frames_left`` frames; then the operator presses Stop."""

    def __init__(self, frames_left: int = 6) -> None:
        self.frames_left = frames_left
        self.lens = SimpleNamespace(width=1920, height=1200)
        u, v = np.meshgrid(np.linspace(480, 960, 9), np.linspace(300, 600, 6))
        self.last_pixels = np.stack([u.ravel(), v.ravel()], axis=1)
        self.frames = 0

    def board_pose(self) -> np.ndarray:
        if self.frames >= self.frames_left:
            raise _Stopped
        self.frames += 1
        pose = np.eye(4)
        pose[:3, 3] = [0.01 * self.frames, 0.0, 0.6]
        return pose


class HeadGuideTest(unittest.TestCase):
    def _run(self, web_prompts: bool) -> list[Any]:
        import contextlib
        import io
        import json

        session, _ = _session(_Robot())
        session.web_prompts = web_prompts
        session.head = _HeadEye()

        async def ask(text: str, button: str = "Continue") -> None:
            pass

        session.ask = ask
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(_Stopped):
            asyncio.run(session._head_phase(14, []))
        return [
            json.loads(line[len("@@live ") :])["guide"]
            for line in out.getvalue().splitlines()
            if line.startswith("@@live ")
        ]

    def test_the_panel_gets_the_guide_then_it_clears(self) -> None:
        guides = self._run(web_prompts=True)
        self.assertGreaterEqual(len(guides), 3)
        # The empty grid while the step is asked for, then where the board is.
        self.assertIsNone(guides[0]["board"])
        self.assertEqual(
            sorted(map(tuple, guides[1]["board"])),
            [(0.25, 0.25), (0.25, 0.5), (0.5, 0.25), (0.5, 0.5)],
        )
        self.assertEqual(guides[1]["spots"], [0, 14])
        # Cleared when the step ends.
        self.assertIsNone(guides[-1])

    def test_a_terminal_run_gets_no_guide(self) -> None:
        self.assertEqual(self._run(web_prompts=False), [])

    def test_the_guide_says_how_the_hold_goes(self) -> None:
        import contextlib
        import io
        import json

        session, _ = _session(_Robot())
        session.web_prompts = True
        eye = _HeadEye()
        # Moves twice, then stays still: a spot is kept, then the board stays
        # there. Then it goes back to the first place, then stays there.
        spots = [0.0, 0.02, 0.04, *[0.04] * 12, 0.3, *[0.3] * 10, 0.04, *[0.04] * 12]

        def board_pose() -> np.ndarray:
            if eye.frames >= len(spots):
                raise _Stopped
            pose = np.eye(4)
            pose[:3, 3] = [spots[eye.frames], 0.0, 0.6]
            eye.frames += 1
            return pose

        eye.board_pose = board_pose
        session.head = eye

        async def ask(text: str, button: str = "Continue") -> None:
            pass

        session.ask = ask
        clock = [0.0]

        async def sleep(_s: float) -> None:
            clock[0] += 0.1

        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            mock.patch.object(robot_mod.time, "monotonic", lambda: clock[0]),
            mock.patch.object(robot_mod.asyncio, "sleep", sleep),
            self.assertRaises(_Stopped),
        ):
            asyncio.run(session._head_phase(14, []))
        guides = [
            json.loads(line[len("@@live ") :])["guide"]
            for line in out.getvalue().splitlines()
            if line.startswith("@@live ")
        ]
        states = [g["hold"]["state"] for g in guides if g]
        # The order the states come in, each run of one state shown once.
        order = [s for i, s in enumerate(states) if i == 0 or states[i - 1] != s]
        self.assertEqual(
            order[:7],
            ["none", "moving", "holding", "captured", "moving", "holding", "captured"],
        )
        self.assertIn("same", order[7:])
        holding = [
            g["hold"]["progress"]
            for g in guides
            if g and g["hold"]["state"] == "holding"
        ]
        self.assertTrue(all(0.0 < p <= 1.0 for p in holding), holding)
        self.assertEqual(max(g["spots"][0] for g in guides if g), 2)
        self.assertTrue(all("time_left" not in g for g in guides if g))


class FindTableTest(unittest.TestCase):
    def test_the_head_camera_measures_the_table_with_the_stream_open(self) -> None:
        robot = _Robot()
        session, said = _session(robot, table_z=None)
        stream: list[bool] = []
        session.relay = SimpleNamespace(set_raw_enabled=stream.append)
        head_in_root = _TREE.fk("root", "head_camera_left_optical", {})
        board_in_root = np.eye(4)
        board_in_root[:3, :3] = np.diag([1.0, -1.0, -1.0])
        board_in_root[:3, 3] = (0.4, 0.0, 0.47)

        def board_pose():
            # Frames arrive only while the recording stream is open.
            if not stream or not stream[-1]:
                return None
            return np.linalg.inv(head_in_root) @ board_in_root

        session.head = SimpleNamespace(board_pose=board_pose)
        with mock.patch.object(robot_mod, "_ask", _answer_after(0.0)):
            asyncio.run(session._find_table())
        self.assertAlmostEqual(session.table_z, 0.47, places=6)
        # Opened for the measurement, closed again before any recording.
        self.assertEqual(stream, [True, False])
        self.assertTrue(any("Found the table" in m for m in said))
        self.assertEqual(robot.sent, [])


class _DipKin:
    """A two-joint arm whose tool height is ``a`` less a dip as ``b`` turns
    through 0.5: turning the gripper at a low height swings it down."""

    base = "root"
    joints = {"left": ["a", "b"]}

    @staticmethod
    def _dip(b: float) -> float:
        return 0.3 * (1.0 - (2.0 * b - 1.0) ** 2)

    def tcp(self, side: str, q: dict) -> np.ndarray:
        t = np.eye(4)
        t[0, 3], t[2, 3] = q["b"], q["a"] - self._dip(q["b"])
        return t

    def solve(self, side, target, seed, iterations=100):
        b = seed["b"]
        return {"a": target[2, 3] + self._dip(b), "b": b}, 0.0

    @property
    def tree(self):
        kin = self

        class Tree:
            def has_link(self, link):
                return True

            def fk(self, base, link, q):
                t = kin.tcp("left", q)
                t[2, 3] += 0.1  # the wrist sits above the tool
                return t

        return Tree()


class _DipClearance:
    """The tool point 3 cm above a table at 0."""

    def __init__(self) -> None:
        self.kin = _DipKin()

    def margin(self, side: str, q: dict) -> float:
        return float(self.kin.tcp(side, q)[2, 3]) - 0.03


class StopMarginTest(unittest.TestCase):
    """Every pose a session solves keeps clear of the joints' end stops: a
    wrist driven to its nominal limit presses into a stop that sits a few
    degrees short of it."""

    def test_the_session_narrows_its_own_copy_of_the_limits(self) -> None:
        before = {side: limits.copy() for side, limits in _KIN.limits.items()}
        session, _ = _session(_Robot())
        for side, limits in before.items():
            np.testing.assert_array_equal(_KIN.limits[side], limits)
        deg = {
            side: np.degrees(session.kin.limits[side]).round(1)
            for side in ("left", "right")
        }
        # Wrist 2 and wrist 3: 15 degrees inside +-90, so a stop that sits
        # up to 15 degrees short of its nominal place is never reached.
        np.testing.assert_allclose(deg["left"][5:], [[-75, 75], [-75, 75]])
        np.testing.assert_allclose(deg["right"][5:], [[-75, 75], [-75, 75]])
        # The elbow: the robot's 0 to 150, not the URDF's -24, 2 degrees in.
        np.testing.assert_allclose(deg["left"][3], [2, 148])
        np.testing.assert_allclose(deg["right"][3], [-148, -2])

    def test_a_pose_at_the_wrist_limit_is_solved_short_of_it(self) -> None:
        session, _ = _session(_Robot())
        names = _KIN.joints["left"]
        seed = dict(zip(names, np.asarray(READY["left"], float)))
        # Where the tool is with the last wrist joint at its URDF limit.
        target = _KIN.tcp("left", {**seed, names[6]: _KIN.limits["left"][6, 1]})
        q, _err = session.kin.solve("left", target, seed, iterations=150)
        self.assertLessEqual(q[names[6]], np.radians(75.0) + 1e-9)


class RouteTest(unittest.TestCase):
    def setUp(self) -> None:
        from almond_axol.camera_calibration.poses import route

        self.route = lambda a, b, via: route(
            "left",
            np.array(a),
            np.array(b),
            clearance=_DipClearance(),
            via=np.array(via),
        )

    def test_a_move_well_clear_goes_straight(self) -> None:
        steps = self.route([0.6, 0.0], [0.6, 1.0], via=[0.8, 0.0])
        self.assertEqual(len(steps), 1)

    def test_a_move_that_dips_goes_up_across_and_down(self) -> None:
        # Straight, the turn dips the tool to 5 cm under the table. Lifted
        # 12 cm first, the turn stays 4 cm above what it needs.
        steps = self.route([0.25, 0.0], [0.25, 1.0], via=[0.8, 0.0])
        self.assertEqual(len(steps), 3)
        np.testing.assert_allclose(steps[0], [0.37, 0.0])
        np.testing.assert_allclose(steps[1], [0.37, 1.0])

    def test_a_move_too_low_to_lift_goes_through_the_raised_pose(self) -> None:
        # Even lifted 20 cm the turn dips: the arm goes to the raised pose,
        # turns there, and comes down onto the target from above.
        steps = self.route([0.05, 0.0], [0.05, 1.0], via=[0.8, 0.0])
        self.assertEqual(len(steps), 3)
        np.testing.assert_allclose(steps[0], [0.8, 0.0])
        np.testing.assert_allclose(steps[-1], [0.05, 1.0])

    def test_no_clear_route_is_none(self) -> None:
        # The raised pose itself is too low.
        self.assertIsNone(self.route([0.05, 0.0], [0.05, 1.0], via=[0.2, 0.5]))


_OX = ArmKinematics(
    UrdfTree.load(
        camera_urdf_path(
            resolve_robot_model(None, jelly_enabled=False, mount="ox_cart"),
            gripper=None,
        )
    )
)


class ClearanceTest(unittest.TestCase):
    """Axol on Ox Cart, a table at 0.47 m in root (where the head camera
    found it on a robot)."""

    def setUp(self) -> None:
        from almond_axol.camera_calibration.poses import lifted

        self.clear = Clearance(_OX, 0.47)
        self.up = {
            side: lifted(_OX, side, np.asarray(READY[side], float), 0.15)
            for side in ("left", "right")
        }

    def q(self, side: str, values: Any) -> dict:
        return dict(zip(_OX.joints[side], np.asarray(values, float), strict=True))

    def test_an_arm_lifted_above_the_table_is_clear(self) -> None:
        for side in ("left", "right"):
            self.assertGreater(
                self.clear.margin(side, self.q(side, self.up[side])), 0.0
            )

    def test_the_hand_near_the_table_is_not(self) -> None:
        # READY holds the tool 8 cm over this table: the gripper's surface
        # comes within the 10 cm the parts keep.
        parts, tool, _ = self.clear.gaps("left", self.q("left", READY["left"]))
        self.assertLess(parts, 0.0)
        self.assertGreater(tool, 0.0)

    def test_the_hand_at_the_head_camera_is_not(self) -> None:
        head = _OX.tree.fk(_OX.base, "head_camera_left_optical", {})
        seed = self.q("left", self.up["left"])
        target = _OX.tcp("left", seed)
        target[:3, 3] = head[:3, 3] + np.array([0.12, 0.02, 0.0])
        q, err = _OX.solve("left", target, seed, iterations=200)
        self.assertLess(err, 0.02)
        *_, body = self.clear.gaps("left", q)
        self.assertLess(body, 0.0)

    def test_the_rest_pose_keeps_its_own_gaps_to_the_body(self) -> None:
        # The upper arm hangs next to the column at rest: that's allowed.
        for side in ("left", "right"):
            *_, body = self.clear.gaps(side, self.q(side, np.zeros(7)))
            self.assertGreaterEqual(body, 0.0)


if __name__ == "__main__":
    unittest.main()


class ParkedJellyTest(unittest.TestCase):
    """Calibration holds Jelly's wheels in place for the run."""

    def _run(self, cfg, jelly) -> list[str]:
        import asyncio
        from unittest import mock

        from almond_axol.camera_calibration import robot as calib_robot

        said: list[str] = []

        async def body() -> None:
            async with calib_robot._parked_jelly(said.append):
                said.append("inside")

        with (
            mock.patch.object(calib_robot, "_jelly_wheels", return_value=cfg),
            mock.patch("almond_axol.robot.jelly.Jelly", return_value=jelly),
        ):
            asyncio.run(body())
        return said

    def test_no_jelly_runs_without_it(self) -> None:
        self.assertEqual(self._run(None, None), ["inside"])

    def test_wheels_held_for_the_run(self) -> None:
        from unittest import mock

        jelly = mock.MagicMock()
        jelly.enable = mock.AsyncMock()
        jelly.disable = mock.AsyncMock()
        said = self._run(object(), jelly)
        self.assertIn("held in place", said[0])
        self.assertEqual(said[1], "inside")
        jelly.enable.assert_awaited_once()
        jelly.disable.assert_awaited_once()

    def test_wheels_that_dont_start_stop_the_run(self) -> None:
        from unittest import mock

        from almond_axol.camera_calibration.robot import StopRun

        jelly = mock.MagicMock()
        jelly.enable = mock.AsyncMock(side_effect=RuntimeError("no bus"))
        with self.assertRaises(StopRun) as stop:
            self._run(object(), jelly)
        self.assertIn("Nothing was saved", str(stop.exception))


class BoardPlacementTest(unittest.TestCase):
    """A board where an arm reaches too few views is moved before the arms go."""

    def _run(self, reach: dict[str, list[int]], count: int = 8):
        session = object.__new__(robot_mod.RobotSession)
        asked: list[str] = []
        said: list[str] = []
        visited: dict[str, int] = {}

        async def ask(text: str, button: str = "Continue") -> None:
            asked.append(text)

        async def locate():
            return np.diag([1.0, -1.0, -1.0, 1.0])  # flat, printed side up

        async def plan_wrist(side, board, q_now, **kw):
            return [None] * reach[side].pop(0)

        def plan_tour(side, found, current):
            return [[np.zeros(7)] for _ in found], 0

        async def visit(side, poses, current, routes=None, skipped=0):
            visited[side] = len(routes)
            return np.zeros(7)

        async def go_raised(side, hold=None):
            return None

        session.ask = ask
        session.say = said.append
        session._locate = locate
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
        session.plan = robot_mod.RobotPlan()
        session.board = Board()
        session.web_prompts = False
        session.table_z = None
        session.first_place = None
        session.places = []
        session.height_kept = True  # the height isn't offered (see HeightTest)
        session.wrist_seen = {}
        phases: list = []
        asyncio.run(session._table_phase(1, count, phases, last=False))
        return asked, said, visited, phases

    def test_moved_board_is_planned_again(self) -> None:
        asked, said, visited, phases = self._run({"left": [2, 8], "right": [8, 8]})
        self.assertEqual(len(asked), 2)  # lay the board, then move it once
        self.assertIn("The left arm can reach only 2 of the 8 views", asked[1])
        self.assertNotIn("right arm", asked[1])
        self.assertEqual(visited, {"left": 8, "right": 8})
        self.assertEqual([p.arm for p in phases], ["left", "right"])

    def test_goes_on_after_two_moves(self) -> None:
        asked, said, visited, _ = self._run({"left": [2, 3, 1], "right": [2, 8, 2]})
        self.assertEqual(len(asked), 3)
        self.assertIn("and the right arm only 2", asked[1])
        self.assertIn("The left arm can reach only 3 of the 8", asked[2])
        self.assertEqual(visited, {"left": 1, "right": 2})
        self.assertTrue(any("The left arm reaches only 1 of 8" in m for m in said))
        self.assertTrue(any("The right arm reaches only 2 of 8" in m for m in said))
