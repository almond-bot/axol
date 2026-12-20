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


def test_a_lidar_another_program_holds_is_told_to_stream(
    tree: UrdfTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server holds the lidar and may have left it idle: the reading
    tells it to stream and waits for its first IMU sample."""
    import time
    from types import SimpleNamespace

    from almond_axol.lidar import config as lidar_config
    from almond_axol.lidar import livox
    from almond_axol.lidar import stream as lidar_stream

    root_lidar = stance.root_lidar(tree)
    reading = stance.GRAVITY * (root_lidar[:3, :3].T @ np.array([0.0, 0.0, 1.0]))
    told: list[str] = []

    class FakeStream:
        shared = True

        def __init__(self, _config) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            pass

        def imu_between(self, t0: float, t1: float) -> list:
            if not told:
                return []
            n = int((t1 - t0) * 500)
            return [SimpleNamespace(accel=reading) for _ in range(n)]

    class FakeClient:
        def __init__(self, *_args) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            pass

        def configure_streams(self, host_ip: str, **_ports) -> None:
            told.append(host_ip)

        def status(self):
            return SimpleNamespace(faults=())

    monkeypatch.setattr(
        lidar_config.LidarConfig,
        "load",
        classmethod(
            lambda cls: SimpleNamespace(
                lidar_ip="192.168.1.157",
                host_ip="192.168.1.5",
                point_port=56301,
                imu_port=56401,
            )
        ),
    )
    monkeypatch.setattr(lidar_stream, "LidarStream", FakeStream)
    monkeypatch.setattr(livox, "LivoxClient", FakeClient)
    began = time.monotonic()
    up = stance.read_lidar(tree, seconds=0.3, wake_s=1.0)
    assert told == ["192.168.1.5"]
    assert up is not None
    np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-6)
    assert time.monotonic() - began < 1.0
