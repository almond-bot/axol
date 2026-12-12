"""Forward kinematics of the robot's URDF (``scene/urdf_chain``)."""

from __future__ import annotations

import numpy as np
import pytest

from almond_axol.constants import URDF_DIR, AxolModel, urdf_path
from almond_axol.scene.urdf_chain import UrdfChain, lift_travel

_LIFT_URDF = """
<robot name="t">
  <link name="world"/><link name="floor"/><link name="base"/>
  <link name="stage"/><link name="top"/><link name="cam"/>
  <joint name="floor_0" type="fixed"><parent link="world"/><child link="floor"/>
    <origin xyz="0 0 0.01"/></joint>
  <joint name="base_0" type="fixed"><parent link="world"/><child link="base"/></joint>
  <joint name="lift" type="prismatic"><parent link="base"/><child link="stage"/>
    <axis xyz="0 0 -1"/><limit lower="0" upper="0.3"/></joint>
  <joint name="lift_2" type="prismatic"><parent link="stage"/><child link="top"/>
    <origin xyz="0.1 0 1.0"/><axis xyz="0 0 -1"/><mimic joint="lift"/></joint>
  <joint name="cam_0" type="fixed"><parent link="top"/><child link="cam"/>
    <origin xyz="0 0 0.2" rpy="0 0 1.5707963"/></joint>
</robot>
"""


def test_urdf_chain_follows_the_lift_and_its_mimic() -> None:
    chain = UrdfChain(_LIFT_URDF)
    top = chain.relative("cam", "floor")
    np.testing.assert_allclose(top[:3, 3], [0.1, 0, 1.19], atol=1e-9)
    np.testing.assert_allclose(top[:3, 0], [0, 1, 0], atol=1e-6)
    low = chain.relative("cam", "floor", {"lift": 0.3})
    np.testing.assert_allclose(low[:3, 3], [0.1, 0, 0.59], atol=1e-9)


def test_parcel_jelly_overhead_camera_looks_ahead_and_down() -> None:
    path = urdf_path(AxolModel.MOBILE, jelly="parcel")
    chain = UrdfChain.load(path)
    travel = lift_travel(path)
    up = chain.relative("head_camera_left_optical", "floor", {"lift": 0.0})
    down = chain.relative("head_camera_left_optical", "floor", {"lift": travel})
    # Optical z (the view direction) points forward and down; x points right.
    assert up[0, 2] > 0.3 and up[2, 2] < -0.5
    assert up[1, 0] < -0.9
    # Lowering the lift all the way (both stages) lowers the camera 0.667 m.
    assert up[2, 3] - down[2, 3] == pytest.approx(0.667, abs=1e-6)
    assert 1.0 < up[2, 3] < 1.6


@pytest.mark.parametrize("jelly", ["standard", "parcel"])
def test_the_head_camera_sits_where_the_tape_put_it(jelly: str) -> None:
    """Floor to the head camera's lenses on a parcel Jelly, by tape: 1385 mm
    at 100 % and 885 mm at 25 %. Both Jellys share the lift; Jelly's model
    (export 18, its stroke measured at the mount plate) puts the camera
    within about 1 cm of that."""
    name = "axol_parcel_jelly.urdf" if jelly == "parcel" else "axol_jelly.urdf"
    chain = UrdfChain.load(URDF_DIR / name)
    travel = lift_travel(URDF_DIR / name)

    def camera(raised: float) -> float:
        q = {"lift": (1.0 - raised) * travel}
        return float(chain.relative("head_camera_left_optical", "floor", q)[2, 3])

    if jelly == "parcel":
        assert camera(1.0) == pytest.approx(1.385, abs=0.002)
        assert camera(0.25) == pytest.approx(0.885, abs=0.002)
    assert camera(1.0) == pytest.approx(1.385, abs=0.012)
    # From 0 to 100 %: 667 mm measured on the parcel Jelly, 672 mm on Jelly.
    full = {"parcel": 0.667, "standard": 0.672}[jelly]
    assert camera(1.0) - camera(0.25) == pytest.approx(0.75 * full, abs=1e-6)
    # The torso root stays the world origin with every body joint at zero.
    np.testing.assert_allclose(chain.world("root")[:3, 3], 0.0, atol=1e-9)
