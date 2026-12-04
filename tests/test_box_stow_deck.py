"""Box mode's stow keeps the arms off Jelly's deck with the lift low.

With the lift near the bottom, a box held ``box_stow_height`` below the
shoulders leaves the elbows hanging into the deck. The planner then stows
the box at shoulder height, where the arms clear it.
"""

from __future__ import annotations

import unittest

import numpy as np

from almond_axol.kinematics.config import KinematicsConfig
from almond_axol.teleop.box import snap_box
from almond_axol.teleop.config import VRTeleopConfig
from almond_axol.teleop.worker import _STOW_DECK_CLEAR_M, IKWorker


class StowClearsTheDeckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config = VRTeleopConfig(
            box_mode=True, gripper="parcel_v1", box_grasp="straight"
        )
        kin = KinematicsConfig(
            robot_model="mobile", gripper="parcel_v1", jelly_design="parcel"
        )
        cls.worker = IKWorker(config, kin)
        cls.solver = cls.worker._solver
        left, right = cls.solver.fk(cls.worker.get_rest_q())
        cls.box = snap_box(
            left,
            right,
            0.0,
            0.0,
            0.0,
            1.0,
            tool=cls.worker._box_tool(),
            faces=cls.worker._box_faces(),
        )
        cls.box.width = 0.13

    def tearDown(self) -> None:
        self.worker.set_lift(1.0)

    def _plan(self) -> tuple[np.ndarray, np.ndarray]:
        center, q = self.worker._plan_stow(self.box, self.worker.get_rest_q())
        self.assertIsNotNone(q)
        return center, q

    def test_lift_raised_stows_at_the_set_height(self) -> None:
        mid = self.worker._shoulder_mid()
        with self.assertNoLogs("almond_axol.teleop.worker", "WARNING"):
            center, q = self._plan()
        self.assertAlmostEqual(
            float(center[2]),
            float(mid[2]) - self.worker._config.box_stow_height,
            places=5,
        )
        self.assertGreaterEqual(self.solver.lift_clearance(q), _STOW_DECK_CLEAR_M)

    def test_lift_down_stows_at_shoulder_height_clear_of_the_deck(self) -> None:
        self.worker.set_lift(0.0)
        mid = self.worker._shoulder_mid()
        with self.assertLogs("almond_axol.teleop.worker", "INFO") as logs:
            center, q = self._plan()
        self.assertTrue(any("shoulder height" in m for m in logs.output))
        self.assertFalse(any("Raise the lift" in m for m in logs.output))
        self.assertAlmostEqual(float(center[2]), float(mid[2]), places=5)
        self.assertGreaterEqual(self.solver.lift_clearance(q), _STOW_DECK_CLEAR_M)


if __name__ == "__main__":
    unittest.main()
