"""The arm driver's elbow limits match the URDF of each Axol version, and
teleop keeps the elbows on their bent side.

The IK solves against the version's URDF. If the driver's limits are
narrower, an elbow the IK bends past straight is clipped back to straight
and the hand ends up far from its target (a collect-data episode on the
mobile Axol had the right elbow commanded to +24° for the whole recording
while the driver sent 0°). With the limits matched, the IK must not pick
that backwards branch in the first place.
"""

from __future__ import annotations

import math
import types
import unittest
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree

import numpy as np

from almond_axol.constants import AxolModel, Joint, urdf_path
from almond_axol.robot.axol import (
    AxolArm,
    arm_limits,
    closer_end_stop,
    fixed_stop_wrap_correction,
)
from almond_axol.robot.config import AxolConfig
from almond_axol.robot.gravity import GravityCompensator
from almond_axol.teleop import worker as worker_module
from almond_axol.teleop.worker import (
    _ELBOW_BENT_RAD,
    _ELBOW_RECOVER_RAD,
    IKWorker,
)
from almond_axol.vr.models import VRFrame, VRPose, VRPosition, VRQuaternion

_ELBOW = list(Joint).index(Joint.ELBOW)


def _urdf_limits(model: AxolModel, joint: str, gripper: str = "parallel"):
    root = ElementTree.parse(urdf_path(model, gripper=gripper)).getroot()
    for node in root.iter("joint"):
        if node.get("name") == joint:
            limit = node.find("limit")
            return float(limit.get("lower")), float(limit.get("upper"))
    raise AssertionError(f"{joint} not in the {model.value} URDF")


_gravity: GravityCompensator | None = None


def _arm(model: str | None, is_left: bool) -> AxolArm:
    global _gravity
    if _gravity is None:
        _gravity = GravityCompensator()
    return AxolArm(
        MagicMock(), AxolConfig(robot_model=model), _gravity, is_left=is_left
    )


class ElbowLimitsTest(unittest.TestCase):
    def test_elbow_limits_match_every_versions_urdf(self) -> None:
        cases = [(model, "parallel") for model in AxolModel]
        cases.append((AxolModel.MOBILE, "parcel_v2"))
        for model, gripper in cases:
            for side, is_left in (("left", True), ("right", False)):
                with self.subTest(model=model.value, gripper=gripper, side=side):
                    lo, hi = _urdf_limits(model, f"{side}_e1_0", gripper)
                    got = arm_limits(Joint.ELBOW, is_left, model)
                    self.assertAlmostEqual(got[0], lo, places=4)
                    self.assertAlmostEqual(got[1], hi, places=4)

    def test_no_model_is_the_legacy_range(self) -> None:
        self.assertEqual(
            arm_limits(Joint.ELBOW, False), arm_limits(Joint.ELBOW, False, "classic")
        )
        self.assertEqual(arm_limits(Joint.ELBOW, False)[1], 0.0)
        self.assertEqual(arm_limits(Joint.ELBOW, True)[0], 0.0)

    def test_zero_reference_stays_at_the_bent_stop(self) -> None:
        # The elbow is zeroed at its fully bent stop on every version. If the
        # past-straight travel moved it, every elbow would read 174° off.
        self.assertEqual(closer_end_stop(Joint.ELBOW, True), (math.radians(150), +1))
        self.assertEqual(closer_end_stop(Joint.ELBOW, False), (math.radians(-150), -1))

    def test_bring_up_accepts_an_elbow_past_straight(self) -> None:
        # Motor frame = joint - offset, with the offset at the bent stop.
        for is_left, joint_angle in (
            (True, math.radians(-20)),
            (False, math.radians(20)),
        ):
            offset, _ = closer_end_stop(Joint.ELBOW, is_left)
            motor = joint_angle - offset
            with self.subTest(is_left=is_left):
                self.assertEqual(
                    fixed_stop_wrap_correction(Joint.ELBOW, is_left, motor), 0.0
                )


class ArmClipTest(unittest.TestCase):
    def test_arm_clips_to_its_versions_limits(self) -> None:
        for model in ("mobile", "owl", "classic"):
            for is_left in (True, False):
                with self.subTest(model=model, is_left=is_left):
                    arm = _arm(model, is_left)
                    lo, hi = arm_limits(Joint.ELBOW, is_left, model)
                    self.assertEqual(arm._limits_lo[_ELBOW], lo)
                    self.assertEqual(arm._limits_hi[_ELBOW], hi)

    def test_arm_infers_the_version_when_not_given(self) -> None:
        with patch(
            "almond_axol.settings.resolve_robot_model", return_value=AxolModel.MOBILE
        ):
            arm = _arm(None, False)
        self.assertEqual(
            arm._limits_hi[_ELBOW], arm_limits(Joint.ELBOW, False, "mobile")[1]
        )

    def test_unreadable_settings_fall_back_to_the_legacy_range(self) -> None:
        with patch(
            "almond_axol.settings.resolve_robot_model",
            side_effect=OSError("no settings"),
        ):
            arm = _arm(None, False)
        self.assertEqual(arm._limits_hi[_ELBOW], 0.0)


class ConfigTest(unittest.TestCase):
    def test_robot_model_is_normalised_and_validated(self) -> None:
        self.assertEqual(AxolConfig(robot_model=" Mobile ").robot_model, "mobile")
        self.assertIsNone(AxolConfig().robot_model)
        with self.assertRaises(ValueError):
            AxolConfig(robot_model="jelly robot")

    def test_resolved_keeps_the_robot_model(self) -> None:
        self.assertEqual(AxolConfig(robot_model="owl").resolved().robot_model, "owl")


_L_ELBOW, _R_ELBOW = 3, 10  # left/right elbow in the 14-joint teleop vector


def _guard_worker(mink: bool = False) -> IKWorker:
    worker = object.__new__(IKWorker)
    worker._solver = types.SimpleNamespace(
        left_indices=list(range(7)), right_indices=list(range(7, 14))
    )
    worker._mink_backend = mink
    return worker


def _q(left_elbow: float, right_elbow: float) -> np.ndarray:
    q = np.zeros(14, np.float32)
    q[_L_ELBOW], q[_R_ELBOW] = left_elbow, right_elbow
    return q


class ElbowGuardTest(unittest.TestCase):
    """IKWorker._keep_elbows_bent; bent forward is +q left, -q right."""

    def test_a_bent_elbow_stops_short_of_straight(self) -> None:
        q_new = _q(-0.3, 0.3)  # the solve flips both elbows backwards
        _guard_worker()._keep_elbows_bent(q_new, _q(0.5, -0.5))
        self.assertAlmostEqual(q_new[_L_ELBOW], _ELBOW_BENT_RAD, places=6)
        self.assertAlmostEqual(q_new[_R_ELBOW], -_ELBOW_BENT_RAD, places=6)

    def test_bending_further_is_untouched(self) -> None:
        q_new = _q(0.9, -0.9)
        _guard_worker()._keep_elbows_bent(q_new, _q(0.5, -0.5), recover=0.004)
        np.testing.assert_array_equal(q_new, _q(0.9, -0.9))

    def test_box_mode_holds_a_backwards_elbow(self) -> None:
        q_new = _q(-0.3, 0.3)
        _guard_worker()._keep_elbows_bent(q_new, _q(-0.2, 0.2))
        np.testing.assert_allclose(q_new, _q(-0.2, 0.2))

    def test_teleop_walks_a_backwards_elbow_back(self) -> None:
        q_new = _q(-0.3, 0.3)
        _guard_worker()._keep_elbows_bent(
            q_new, _q(-0.2, 0.2), recover=_ELBOW_RECOVER_RAD
        )
        step = _ELBOW_RECOVER_RAD
        np.testing.assert_allclose(q_new, _q(-0.2 + step, 0.2 - step), atol=1e-7)

    def test_recovery_stops_at_the_line(self) -> None:
        q_new = _q(0.0, 0.0)
        _guard_worker()._keep_elbows_bent(q_new, _q(0.049, -0.049), recover=0.004)
        np.testing.assert_allclose(q_new, _q(0.05, -0.05), atol=1e-7)

    def test_a_frozen_arm_is_left_alone(self) -> None:
        q_new = _q(-0.2, 0.3)
        _guard_worker()._keep_elbows_bent(
            q_new,
            _q(-0.2, -0.5),
            recover=0.004,
            active={"left": False, "right": True},
        )
        self.assertAlmostEqual(q_new[_L_ELBOW], -0.2, places=6)
        self.assertAlmostEqual(q_new[_R_ELBOW], -_ELBOW_BENT_RAD, places=6)

    def test_mink_is_left_alone(self) -> None:
        # The Mink model stops the elbow at straight on its own.
        q_new = _q(-0.3, 0.3)
        _guard_worker(mink=True)._keep_elbows_bent(q_new, _q(0.5, -0.5))
        np.testing.assert_array_equal(q_new, _q(-0.3, 0.3))


class TeleopElbowBranchTest(unittest.TestCase):
    """The real teleop IK on the mobile Axol, seeded with the right elbow
    nearly straight (as the robot measured it), led to where the backwards
    branch is closer. Without the guard the elbow flips to +24° and stays
    there after the controller comes back."""

    @classmethod
    def setUpClass(cls) -> None:
        from almond_axol.kinematics.config import KinematicsConfig
        from almond_axol.teleop.config import VRTeleopConfig

        cls.clock = [100.0]
        with patch.object(worker_module.time, "perf_counter", cls._now):
            cls.worker = IKWorker(
                VRTeleopConfig(), KinematicsConfig(robot_model="mobile")
            )

    @classmethod
    def _now(cls) -> float:
        return cls.clock[0]

    def test_the_right_elbow_stays_bent(self) -> None:
        worker = self.worker
        right_elbow = worker._solver.right_indices[3]
        q = worker.get_rest_q().astype(np.float32)
        q[right_elbow] = math.radians(-1.0)
        ident = VRQuaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        zero = VRPosition(x=0.0, y=0.0, z=0.0)
        # Out 0.3 m left and 0.3 m forward over 1.5 s, and back.
        n = 180
        path = [k / n for k in range(n)] + [1 - k / n for k in range(n + 1)]
        elbows = []
        with (
            patch.object(worker_module.time, "perf_counter", self._now),
            patch.object(worker_module.time, "monotonic", self._now),
        ):
            for i, s in enumerate(path):
                self.clock[0] += 1 / 120
                frame = VRFrame(
                    l_ee=VRPose(position=zero, quaternion=ident),
                    r_ee=VRPose(
                        position=VRPosition(x=0.0, y=-0.3 * s, z=0.3 * s),
                        quaternion=ident,
                    ),
                    l_elbow=zero,
                    r_elbow=zero,
                    l_lock=True,
                    r_lock=True,
                    t=i * 1000 / 120,
                )
                q = np.asarray(worker.step(frame, q), np.float32)
                elbows.append(float(q[right_elbow]))
        # Right arm: bent is negative. It never goes past where it started,
        # and it bends properly once led in.
        self.assertLessEqual(max(elbows), math.radians(-1.0) + 1e-6)
        self.assertLess(min(elbows), math.radians(-45))


if __name__ == "__main__":
    unittest.main()
