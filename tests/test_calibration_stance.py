"""The robot's stance for the camera calibration's level (camera_calibration/stance.py)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from almond_axol.camera_calibration import stance
from almond_axol.constants import urdf_path
from almond_axol.recording.mcap.urdf_tree import UrdfTree


@pytest.fixture(scope="module")
def tree() -> UrdfTree:
    return UrdfTree.load(
        urdf_path("mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano")
    )


def _samples(up_in_lidar: np.ndarray, n: int = 400, noise: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(0)
    return stance.GRAVITY * up_in_lidar + rng.normal(0.0, noise, (n, 3))


def test_the_lidar_imu_gives_up_in_root(tree: UrdfTree) -> None:
    root_lidar = stance.root_lidar(tree)
    # The lidar is mounted turned (the drawing's roll and yaw).
    assert not np.allclose(root_lidar[:3, :3], np.eye(3), atol=1e-3)
    # A robot leaning 1 degree forward: up in root points 1 degree back.
    lean = Rotation.from_rotvec(np.radians([0.0, -1.0, 0.0])).as_matrix()[:, 2]
    up = stance.up_from_accel(_samples(root_lidar[:3, :3].T @ lean), root_lidar)
    assert up is not None
    np.testing.assert_allclose(up, lean, atol=5e-4)
    assert stance.lean_deg(up) == pytest.approx(1.0, abs=0.01)
    assert stance.describe(up) == "1.0 degrees forward"
    assert stance.describe(np.array([0.0, 0.0, 1.0])) == "less than 0.1 degrees"


def test_a_reading_it_cant_trust_gives_no_stance(tree: UrdfTree) -> None:
    root_lidar = stance.root_lidar(tree)
    straight = root_lidar[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    assert stance.up_from_accel(_samples(straight), root_lidar) is not None
    # Too few samples: the IMU isn't streaming.
    assert stance.up_from_accel(_samples(straight, n=20), root_lidar) is None
    # Shaking: the robot is moving.
    assert stance.up_from_accel(_samples(straight, noise=0.5), root_lidar) is None
    # Not gravity.
    assert stance.up_from_accel(_samples(straight) * 0.5, root_lidar) is None
    # Leaning 8 degrees: a lidar mounted unlike the drawing.
    far = Rotation.from_rotvec(np.radians([8.0, 0.0, 0.0])).as_matrix()[:, 2]
    assert (
        stance.up_from_accel(_samples(root_lidar[:3, :3].T @ far), root_lidar) is None
    )


def test_the_stance_is_saved_with_the_recording() -> None:
    up = np.array([0.01, 0.0073, 0.99993])
    metadata = {"episode": {stance.STANCE_KEY: stance.to_metadata(up)}}
    np.testing.assert_allclose(
        stance.from_metadata(metadata), up / np.linalg.norm(up), atol=1e-6
    )
    assert stance.describe(up) == "0.6 degrees back and 0.4 degrees to the right"
    assert stance.from_metadata({}) is None
    assert stance.from_metadata({"episode": {stance.STANCE_KEY: "nope"}}) is None
    assert stance.from_metadata({"episode": {stance.STANCE_KEY: "[0, 0]"}}) is None


def test_a_robot_without_a_lidar_has_no_stance() -> None:
    plain = UrdfTree.load(urdf_path("mobile", gripper="parallel", jelly="v1"))
    assert not plain.has_link(stance.LIDAR_LINK)
    assert stance.read_lidar(plain) is None
