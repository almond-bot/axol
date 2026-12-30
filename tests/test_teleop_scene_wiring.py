"""How a Teleop run hands the 3D scene its cameras, routes and sim world."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from almond_axol.cli import teleop as teleop_cli
from almond_axol.cli.config import TeleopCmdConfig
from almond_axol.scene import feed
from almond_axol.serve import lidar_link


class _Relay:
    instances: list[_Relay] = []

    def __init__(self, specs: dict[str, dict[str, Any]]) -> None:
        self.specs = specs
        self.has_sources = True
        _Relay.instances.append(self)


def _relay_specs(depth: bool | None) -> dict[str, dict[str, Any]]:
    cfg = TeleopCmdConfig(cameras={"overhead": 41, "left_arm": 5})
    _Relay.instances = []
    kwargs = {} if depth is None else {"depth": depth}
    with (
        patch("almond_axol.video.video.webrtc_available", return_value=True),
        patch("almond_axol.video.video_proc.VideoRelayProcess", _Relay),
    ):
        relay = teleop_cli._start_video_relay(cfg, {41}, **kwargs)  # noqa: SLF001
    assert relay is _Relay.instances[0]
    return relay.specs


def test_teleop_asks_the_relay_for_depth_from_stereo_cameras_only() -> None:
    specs = _relay_specs(True)
    assert specs["overhead"]["depth"]["fps"] > 0
    # Off a Thor the head camera runs the fastest model.
    assert specs["overhead"]["depth"]["modes"][0] == "NEURAL_LIGHT"
    assert "depth" not in specs["left_arm"]  # a mono wrist adds nothing


@pytest.mark.parametrize("depth", [None, False])
def test_other_relays_get_no_depth(depth: bool | None) -> None:
    # Sensors and data collection build no scene.
    specs = _relay_specs(depth)
    assert all("depth" not in spec for spec in specs.values())


def test_cameras_that_fail_with_depth_start_without_it() -> None:
    class NoDepth(_Relay):
        def __init__(self, specs: dict[str, dict[str, Any]]) -> None:
            if any("depth" in spec for spec in specs.values()):
                raise RuntimeError("video relay did not become ready in time")
            super().__init__(specs)

    _Relay.instances = []
    cfg = TeleopCmdConfig(cameras={"overhead": 41, "left_arm": 5})
    with (
        patch("almond_axol.video.video.webrtc_available", return_value=True),
        patch("almond_axol.video.video_proc.VideoRelayProcess", NoDepth),
    ):
        relay = teleop_cli._start_video_relay(cfg, {41}, depth=True)  # noqa: SLF001
    assert set(relay.specs) == {"overhead", "left_arm"}
    assert relay.specs["overhead"]["stereo"] and "depth" not in relay.specs["overhead"]


def _cfg(design: str, camera: str = "zed_x_one_s") -> TeleopCmdConfig:
    cfg = TeleopCmdConfig(sim=True)
    cfg.kinematics.robot_model = "mobile"
    cfg.kinematics.jelly_design = design
    cfg.kinematics.gripper = "parallel"
    cfg.kinematics.wrist_camera = camera
    return cfg


class _Arbiter:
    sim_jelly = object()

    def __init__(self) -> None:
        self.touch: Any = None
        self.controller: Any = None
        self.raised = 1.0

    def base_pose(self) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def lift_raised(self) -> float:
        return self.raised

    def set_sim_touch(self, touch: Any) -> None:
        self.touch = touch


@pytest.mark.parametrize(
    ("design", "camera", "lidar", "nano"),
    [
        ("v2", "zed_x_nano", True, True),
        ("v2", "zed_x_one_s", True, False),
        ("v1", "zed_x_nano", False, True),
        ("v1", "zed_x_one_s", False, False),
    ],
)
def test_sim_scene_has_depth_everywhere_and_a_lidar_on_jelly_v2(
    design: str, camera: str, lidar: bool, nano: bool
) -> None:
    owner = object()
    arbiter = _Arbiter()
    try:
        teleop_cli._start_sim_scene(_cfg(design, camera), arbiter, owner)  # noqa: SLF001
        assert arbiter.touch is not None
        sources = {spec.slot: spec for spec in feed.current_sources()}
        # ZED X Nano wrist cameras see depth too.
        wrists = {"left_arm", "right_arm"} if nano else set()
        assert set(sources) == {"overhead"} | wrists
        assert all(spec.kind == "sim" for spec in sources.values())
        meta = sources["overhead"].shm_meta or {}
        assert meta["world"] == "teleop"
        assert design in meta["urdf"] or (design == "v1" and meta["urdf"])
        assert (lidar_link.sim_lidar() is not None) == lidar
    finally:
        teleop_cli._stop_sim_scene(owner, arbiter)  # noqa: SLF001
        feed.clear(owner)
    assert lidar_link.sim_lidar() is None and feed.current_sources() == []
    assert arbiter.touch is None


def test_the_sim_arms_feel_the_table() -> None:
    """In sim, fingers pushed into the teleop room's table read as a push,
    the way an agent move's guard reads contact on the robot."""
    import numpy as np

    from almond_axol.nav.geometry import planar_matrix
    from almond_axol.nav.sim import TABLE_HEIGHT, TELEOP_START
    from almond_axol.scene.posing import RobotPoser

    cfg = _cfg("v2")
    arbiter = _Arbiter()
    tips: list[Any] = [None]

    class _Kinematics:
        """An arm whose joint 2 alone carries a push up at its tip."""

        tip = (np.zeros(3), np.eye(3))

        def indices(self, side: str) -> slice:
            return slice(0, 7)

        def frames(self, q: Any, side: str) -> Any:
            return self

        def jacobian(self, point: Any) -> Any:
            J = np.zeros((6, 7))
            J[2, 1] = -0.4
            return J

    class _Planner:
        kinematics = _Kinematics()

        def tips(self, q: Any) -> Any:
            return tips[0]

    arbiter.controller = type("C", (), {"planner": _Planner()})()
    touch = teleop_cli._sim_touch(cfg, arbiter)  # noqa: SLF001
    q = np.zeros(8)
    assert touch(q, q) == (None, None)
    poser = RobotPoser.from_urdf(teleop_cli._session_urdf(cfg))  # noqa: SLF001
    T_world_torso = planar_matrix(*TELEOP_START) @ poser.base_from(
        "root", lift_raised=1.0
    )
    T = np.linalg.inv(T_world_torso)
    # The table's top, 70 cm ahead of the start, in the torso frame.
    top = T[:3, :3] @ [TELEOP_START[0] + 0.7, TELEOP_START[1], TABLE_HEIGHT] + T[:3, 3]
    down = np.eye(3)  # the tip's +Z up: pointing down
    away = (top + [0.0, 0.0, 0.3], down)
    for depth, pushed in ((-0.02, False), (0.01, True)):
        # The fingers end 5 mm past the tip.
        tips[0] = ((top + [0.0, 0.0, 0.005 - depth], down), away)
        left, right = touch(q, q)
        assert (float(left.max()) > 6.0) is pushed, (depth, left)
        assert float(right.max()) == 0.0


def test_vr_server_serves_the_lidar_but_no_scene() -> None:
    from almond_axol.vr.config import VRServerConfig
    from almond_axol.vr.server import VRServer

    server = VRServer(VRServerConfig(port=0))
    teleop_cli._install_vr_routes(server)  # noqa: SLF001
    paths = {p for p, _ in server._routes}  # noqa: SLF001
    assert "/lidar/ws" in paths and "/scene/ws" not in paths
    assert "scene" in server._announce  # noqa: SLF001


def test_the_scene_follows_the_relay_through_a_reconnect_and_a_restart() -> None:
    from almond_axol.scene.types import DepthSourceSpec

    owner = object()
    first = DepthSourceSpec("overhead", 41, "ZED X Mini", "depth-shm", {}, "HD1200")
    feed.set_depth_sources(owner, [first])
    relay: Any = _Relay({})
    try:
        teleop_cli._follow_relay(relay, owner, "/robot.urdf")  # noqa: SLF001
        down = {"overhead": {"state": "reconnecting", "message": "Reconnecting."}}
        relay.on_camera_states(down)
        assert feed.camera_health() == down
        # A restarted relay has new depth blocks: the scene reads those.
        again = DepthSourceSpec(
            "overhead", 41, "ZED X Mini", "depth-shm", {"shm_name": "b"}, "HD1200"
        )
        relay.on_depth_sources([again])
        (spec,) = feed.current_sources()
        assert spec.shm_meta == {"shm_name": "b", "urdf": "/robot.urdf"}
        relay.on_camera_states({})
        assert feed.camera_health() == {}
    finally:
        feed.clear(owner)
