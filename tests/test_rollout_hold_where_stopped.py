"""A teardown park that did not finish holds the arms with the motors on."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from almond_axol.constants import ARM_JOINTS
from almond_axol.lerobot.rollout import IKResetController


class _Robot:
    """The AxolRobot surface :meth:`IKResetController.hold_where_stopped` uses."""

    def __init__(
        self,
        *,
        grasp_error: BaseException | None = None,
        feedback_error: BaseException | None = None,
    ) -> None:
        left = np.linspace(0.1, 0.7, 8).astype(np.float32)
        right = -left
        left[7], right[7] = 0.9, 0.8  # measured grippers
        self.positions = (left, right)
        self.actions: list[dict[str, float]] = []
        self.held = False
        self.resets = 0
        self._grasp_error = grasp_error
        self._feedback_error = feedback_error

    def parking_positions(self) -> tuple[np.ndarray, np.ndarray]:
        if self._feedback_error is not None:
            raise self._feedback_error
        left, right = self.positions
        return left.copy(), right.copy()

    def hold_on_disconnect(self) -> None:
        self.held = True

    def reset_command_state(self) -> None:
        self.resets += 1

    def parking_gripper_hold(self) -> tuple[float, float]:
        if self._grasp_error is not None:
            raise self._grasp_error
        return 0.3, 0.6  # commanded grasp

    def send_action(self, action: dict[str, float]) -> None:
        self.actions.append(dict(action))


class HoldWhereStoppedTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("almond_axol.lerobot.rollout.time.sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_holds_the_measured_pose_and_grasp_with_the_motors_on(self) -> None:
        robot = _Robot()

        with self.assertLogs("almond_axol.lerobot.rollout", level="WARNING") as logs:
            IKResetController().hold_where_stopped(robot)

        self.assertTrue(robot.held, "the next disconnect would turn the motors off")
        self.assertEqual(robot.resets, 1)
        self.assertGreater(len(robot.actions), 0)
        left, right = robot.positions
        last = robot.actions[-1]
        for i, joint in enumerate(ARM_JOINTS):
            self.assertAlmostEqual(last[f"left_{joint.value}.pos"], float(left[i]), 6)
            self.assertAlmostEqual(last[f"right_{joint.value}.pos"], float(right[i]), 6)
        self.assertAlmostEqual(last["left_gripper.pos"], 0.3)
        self.assertAlmostEqual(last["right_gripper.pos"], 0.6)
        self.assertTrue(any("motors on" in line for line in logs.output), logs.output)

    def test_a_failed_hold_command_still_keeps_the_motors_on(self) -> None:
        robot = _Robot()
        robot.send_action = mock.Mock(side_effect=RuntimeError("bus gone"))

        with self.assertLogs("almond_axol.lerobot.rollout", level="WARNING"):
            IKResetController().hold_where_stopped(robot)

        self.assertTrue(robot.held)

    def test_an_unreadable_grasp_falls_back_to_the_measured_grippers(self) -> None:
        robot = _Robot(grasp_error=RuntimeError("invalid gripper hold"))

        with self.assertLogs("almond_axol.lerobot.rollout", level="WARNING"):
            IKResetController().hold_where_stopped(robot)

        self.assertAlmostEqual(robot.actions[-1]["left_gripper.pos"], 0.9, 6)
        self.assertAlmostEqual(robot.actions[-1]["right_gripper.pos"], 0.8, 6)

    def test_stale_feedback_keeps_the_last_command(self) -> None:
        # An untrusted reading must not become the held pose.
        robot = _Robot(feedback_error=RuntimeError("stale motor feedback"))

        with self.assertLogs("almond_axol.lerobot.rollout", level="WARNING"):
            IKResetController().hold_where_stopped(robot)

        self.assertTrue(robot.held)
        self.assertEqual(robot.actions, [])
        self.assertEqual(robot.resets, 0)


if __name__ == "__main__":
    unittest.main()
