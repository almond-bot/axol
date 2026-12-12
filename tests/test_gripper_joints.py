"""Gripper openings to URDF joint values, for both gripper types."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from almond_axol.constants import URDF_DIR, AxolModel, urdf_path
from almond_axol.jog.controller import JogController, _model_gripper_joints
from almond_axol.kinematics.gripper_joints import gripper_joints
from almond_axol.scene.posing import RobotPoser

PI = 3.14159


@pytest.mark.parametrize(
    ("urdf", "closed", "opened"),
    [
        # Jelly's fingers meet at the lower limit, the others' at the upper.
        ("axol_jelly.urdf", 0.0, 0.0475),
        ("axol_owl.urdf", 0.0109572, -0.0365428),
        ("axol_ox_cart.urdf", 0.0, -0.0475),
        ("axol_standalone.urdf", 0.0, -0.0475),
    ],
)
def test_parallel_fingers_open_from_where_they_meet(
    urdf: str, closed: float, opened: float
) -> None:
    joints = gripper_joints(URDF_DIR / urdf)
    for side in ("left", "right"):
        shut = joints.values(0.0, 0.0)[f"{side}_finger_1_joint"]
        wide = joints.values(1.0, 1.0)[f"{side}_finger_1_joint"]
        assert shut == pytest.approx(closed, abs=1e-6)
        assert wide == pytest.approx(opened, abs=1e-6)
    half = joints.values(0.5, None)
    assert half["left_finger_1_joint"] == pytest.approx((closed + opened) / 2)
    # The second finger mimics the first; a side with no opening is left out.
    assert half["left_finger_2_joint"] == pytest.approx(half["left_finger_1_joint"])
    assert "right_finger_1_joint" not in half


@pytest.mark.parametrize(
    "urdf", ["axol_jelly_v2_parcel.urdf", "axol_jelly_parcel.urdf"]
)
def test_the_parcel_plate_folds_back_as_it_opens(urdf: str) -> None:
    joints = gripper_joints(URDF_DIR / urdf)
    # Closed: alongside the jaw. Open: half a turn, each side its own way.
    assert joints.values(0.0, 0.0) == {
        "left_plate_joint": 0.0,
        "right_plate_joint": 0.0,
    }
    wide = joints.values(1.0, 1.0)
    assert wide["left_plate_joint"] == pytest.approx(-PI)
    assert wide["right_plate_joint"] == pytest.approx(PI)
    # Openings past either end stay on the joint's travel.
    assert joints.values(1.5, -0.5) == joints.values(1.0, 0.0)
    assert joints.values(float("nan"), 0.25)["right_plate_joint"] == pytest.approx(
        PI / 4
    )
    assert "left_plate_joint" not in joints.values(float("nan"), 0.25)


def test_the_classic_model_has_no_gripper_joints() -> None:
    assert gripper_joints(URDF_DIR / "axol.urdf").values(1.0, 1.0) == {}


def test_the_scene_mask_poses_the_open_plate() -> None:
    poser = RobotPoser.from_urdf(
        urdf_path(AxolModel.MOBILE, gripper="parcel", jelly="v2")
    )
    arm = np.zeros(8)
    closed = poser.base_from("left_plate", arm, arm)
    arm[7] = 1.0
    opened = poser.base_from("left_plate", arm, arm)
    # The plate swings when the gripper opens; 7 joints alone leave it shut.
    assert not np.allclose(closed[:3, :3], opened[:3, :3], atol=1e-3)
    np.testing.assert_allclose(poser.base_from("left_plate", arm[:7], arm[:7]), closed)
    q = poser.q(arm, arm, None)
    assert q["left_plate_joint"] == pytest.approx(-PI)
    assert q["right_plate_joint"] == pytest.approx(PI)


def test_jog_state_carries_the_gripper_joints() -> None:
    kinematics = SimpleNamespace(robot_model="mobile", gripper="parcel_v1", jelly="v2")
    joints = _model_gripper_joints(kinematics)
    assert joints is not None
    robot = SimpleNamespace(
        mode="sim",
        has_arms=True,
        lift_state=lambda: None,
        base_state=lambda: None,
    )
    controller = JogController(robot, lambda: None)  # type: ignore[arg-type]
    assert controller.state()["gripJoints"] == {}
    controller._gripper_joints = joints
    controller.seed_arms(np.append(np.zeros(7), 1.0), np.append(np.zeros(7), 0.0))
    state = controller.state()
    assert state["grip"] == [1.0, 0.0]
    assert state["gripJoints"]["left_plate_joint"] == pytest.approx(-PI)
    assert state["gripJoints"]["right_plate_joint"] == 0.0
    # A stand-in planner without a model has none.
    assert _model_gripper_joints(object()) is None
