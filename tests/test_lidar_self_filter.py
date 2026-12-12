"""The lidar drops its points on the robot: the fixed box around Jelly and
Axol at rest, and the arms wherever they are now."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.lidar.self_filter import SelfFilter
from almond_axol.nav.odometry import OdometryConfig
from almond_axol.scene.posing import RobotPoser

BOX = OdometryConfig().self_box


@pytest.fixture(scope="module")
def poser() -> RobotPoser:
    return RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE, jelly="parcel"))


def _outside_box(p: np.ndarray) -> bool:
    x0, x1, y0, y1, z0, z1 = BOX
    return not (x0 < p[0] < x1 and y0 < p[1] < y1 and z0 < p[2] < z1)


def _reached_out(poser: RobotPoser) -> tuple[np.ndarray, np.ndarray]:
    """A left arm pose whose gripper is outside the fixed box, and the
    gripper shape's centre there (base frame)."""
    shape = next(s for s in poser.shapes if s.link == "left_gripper")
    for q in (
        [0.0, -1.2, 0.0, -1.0, 0.0, 0.0, 0.0],
        [-1.2, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0],
        [1.2, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 1.2, 0.0, -1.0, 0.0, 0.0, 0.0],
    ):
        ql = np.array([*q, 1.0])
        c = (poser.base_from("left_gripper", ql, None, 1.0) @ shape.T_link_shape)[:3, 3]
        if _outside_box(c):
            return ql, c
    raise AssertionError("no tried pose takes the gripper out of the box")


def test_points_on_a_reached_out_arm_are_on_the_robot(poser: RobotPoser) -> None:
    ql, gripper = _reached_out(poser)
    wall = np.array([2.5, 0.0, 1.0])
    on = poser.points_on_robot(np.array([gripper, wall]), ql, None, 1.0)
    assert on.tolist() == [True, False]
    # The same point, with the arm back at rest, is free.
    rest = poser.points_on_robot(gripper[None], np.zeros(8), None, 1.0)
    assert not rest[0]


def test_the_filter_drops_the_box_and_the_arm_where_it_is(poser: RobotPoser) -> None:
    ql, gripper = _reached_out(poser)
    points = np.array([gripper, [2.5, 0.0, 1.0], [0.0, 0.0, 1.0]], np.float32)
    joints = SimpleNamespace(q_left=ql, q_right=None, lift_raised=1.0)
    f = SelfFilter(poser=lambda: poser, joints=lambda: joints)
    assert f.keep(points).tolist() == [False, True, False]
    # No joints yet (no Teleop): only the box goes.
    f = SelfFilter(poser=lambda: poser, joints=lambda: None)
    assert f.keep(points).tolist() == [True, True, False]

    # A robot model that won't load: the box alone, asked for only once.
    calls = []

    def broken() -> RobotPoser:
        calls.append(1)
        raise OSError("no URDF")

    f = SelfFilter(poser=broken, joints=lambda: joints)
    assert f.keep(points).tolist() == [True, True, False]
    f.keep(points)
    assert len(calls) == 1


def test_the_live_scan_leaves_the_robot_out(poser: RobotPoser) -> None:
    from almond_axol.lidar.stream import LidarFrame
    from almond_axol.serve.lidar_link import LidarHub

    ql, gripper = _reached_out(poser)
    joints = SimpleNamespace(q_left=ql, q_right=None, lift_raised=1.0)
    hub = LidarHub()
    hub._self_filter = SelfFilter(poser=lambda: poser, joints=lambda: joints)  # noqa: SLF001
    sub = hub.subscribe_internal(map=False)
    try:
        # The mount is the identity until a config loads: lidar = base frame.
        xyz = np.array([gripper, [2.5, 0.0, 1.0], [0.1, 0.0, 1.0]], np.float32)
        n = len(xyz)
        frame = LidarFrame(
            stamp=0.0,
            sensor_ns=0,
            xyz=xyz,
            reflectivity=np.full(n, 7, np.uint8),
            tag=np.zeros(n, np.uint8),
            times=np.zeros(n, np.float32),
            duration=0.1,
            seq=1,
        )
        hub._on_frame(frame)  # noqa: SLF001
        _t, shown = hub._last_scan  # noqa: SLF001
        assert np.allclose(shown, [[2.5, 0.0, 1.0]])
    finally:
        hub.unsubscribe(sub)
