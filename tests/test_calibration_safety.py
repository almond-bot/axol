"""The camera calibration's arm safety: every move checked against the table
and watched for contact, and the arms floating (gravity comp) whenever the
run stops early, instead of turning off where they are."""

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
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.recording.mcap.urdf_tree import UrdfTree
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
        self.resets = 0
        self.samples = 0
        self.residual = residual or (lambda n: (np.zeros(7), np.zeros(7)))

    async def motion_control(self, left=None, right=None) -> None:
        self.sent.append((left, right))

    def torque_residuals(self):
        self.samples += 1
        return self.residual(self.samples)

    async def gravity_compensate(self, kd: float = 0.5) -> None:
        self.gravity += 1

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


def _linear(_solver, a, b, **_kw):
    return [a + s * (b - a) for s in np.linspace(0, 1, 30)]


def _patched():
    return mock.patch(
        "almond_axol.teleop.trajectory.plan_collision_aware_trajectory", _linear
    )


def _raised() -> dict[str, np.ndarray]:
    return {side: np.asarray(READY[side], float) + 0.05 for side in ("left", "right")}


class MoveTest(unittest.TestCase):
    def test_the_plan_uses_teleops_contact_and_float_values(self) -> None:
        plan, teleop = robot_mod.RobotPlan(), VRTeleopConfig()
        self.assertEqual(plan.contact_threshold, teleop.reset_torque_threshold)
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
        with _patched(), self.assertRaises(robot_mod.ArmContact) as stop:
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertIn("left arm (elbow)", stop.exception.prompt)
        self.assertIn("Nothing was saved", str(stop.exception))
        # It stopped partway: a 30-step path and its hold were not all sent.
        self.assertLess(len(robot.sent), 20)

    def test_friction_below_the_threshold_doesnt_stop_a_move(self) -> None:
        robot = _Robot(lambda n: (np.full(7, 3.0), np.full(7, -3.0)))
        session, _ = _session(robot)
        with _patched():
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertGreaterEqual(len(robot.sent), 30)

    def test_no_move_before_the_table_is_measured(self) -> None:
        robot = _Robot()
        session, _ = _session(robot, table_z=None)
        with _patched(), self.assertRaises(robot_mod.UnsafeMove):
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertEqual(robot.sent, [])

    def test_a_path_too_close_to_the_table_never_starts(self) -> None:
        robot = _Robot()
        # A table above the arms: every pose is too close to it.
        session, _ = _session(robot, table_z=2.0)
        with _patched(), self.assertRaises(robot_mod.UnsafeMove) as stop:
            asyncio.run(session.move({"left": _raised()["left"]}))
        self.assertEqual(robot.sent, [])
        self.assertIn("too close to the table", stop.exception.prompt)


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
        # A table between the hanging arms and READY: 5 cm under READY's
        # clearance (6 cm for the wrist links, 3 cm for the tool point).
        q_ready = dict(zip(_KIN.joints["left"], READY["left"], strict=True))
        lowest = min(
            _TREE.fk(_KIN.base, link, q_ready)[2, 3]
            for link in ("left_w0", "left_w1", "left_w2", "left_gripper")
        )
        tool = _KIN.tcp("left", q_ready)[2, 3]
        session.table_z = float(min(lowest - 0.06, tool - 0.03)) - 0.05
        self.assertFalse(session._clear_of_table("left", rest["left"]))
        self.assertTrue(session._clear_of_table("left", np.asarray(READY["left"])))
        asked: list[str] = []

        async def answer(prompt: str = "") -> str:
            asked.append(prompt)
            if len(asked) == 2:  # the operator lifts the arms the second time
                robot.left, robot.right = _Arm(READY["left"]), _Arm(READY["right"])
            return "\n"

        with mock.patch.object(robot_mod, "_ask", answer):
            asyncio.run(session._lift_by_hand())
        self.assertEqual(len(asked), 2)
        self.assertIn("left arm and right arm are still too close", asked[1])
        self.assertEqual(set(session.raised), {"left", "right"})
        # Nothing moved on its own: only holds at the hand-placed poses.
        for left, _right in robot.sent:
            self.assertTrue(
                np.allclose(left[:7], 0.0) or np.allclose(left[:7], READY["left"])
            )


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


class RouteTest(unittest.TestCase):
    def setUp(self) -> None:
        from almond_axol.camera_calibration.poses import route

        self.kin = _DipKin()
        self.route = lambda a, b, via: route(
            self.kin, "left", np.array(a), np.array(b), table_z=0.0, via=np.array(via)
        )

    def test_a_clear_straight_move_goes_straight(self) -> None:
        steps = self.route([0.6, 0.0], [0.6, 1.0], via=[0.8, 0.0])
        self.assertEqual(len(steps), 1)

    def test_a_dipping_move_goes_through_the_raised_pose(self) -> None:
        steps = self.route([0.25, 0.0], [0.25, 1.0], via=[0.8, 0.0])
        np.testing.assert_allclose(steps[0], [0.8, 0.0])
        self.assertEqual(len(steps), 2)

    def test_a_turn_too_low_even_from_the_raised_pose_comes_down_from_above(
        self,
    ) -> None:
        # From the raised pose, turning straight onto the target still dips
        # to 2.5 cm, so the arm turns 15 cm higher, then comes straight down.
        steps = self.route([0.25, 0.0], [0.25, 1.0], via=[0.4, 0.0])
        self.assertEqual(len(steps), 3)
        np.testing.assert_allclose(steps[1], [0.4, 1.0])

    def test_no_clear_route_is_none(self) -> None:
        # The raised pose itself is too low.
        self.assertIsNone(self.route([0.25, 0.0], [0.25, 1.0], via=[0.2, 0.5]))


if __name__ == "__main__":
    unittest.main()
