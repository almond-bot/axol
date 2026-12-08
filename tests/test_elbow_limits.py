"""The arm driver's elbow limits match the URDF of each Axol version.

The IK solves against the version's URDF. If the driver's limits are
narrower, an elbow the IK bends past straight is clipped back to straight
and the hand ends up far from its target (a collect-data episode on the
mobile Axol had the right elbow commanded to +24° for the whole recording
while the driver sent 0°).
"""

from __future__ import annotations

import math
import unittest
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree

from almond_axol.constants import AxolModel, Joint, urdf_path
from almond_axol.robot.axol import (
    AxolArm,
    arm_limits,
    closer_end_stop,
    fixed_stop_wrap_correction,
)
from almond_axol.robot.config import AxolConfig
from almond_axol.robot.gravity import GravityCompensator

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


if __name__ == "__main__":
    unittest.main()
