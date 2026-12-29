"""The models with the motorized pan/tilt head: which robot gets one
(``almond_axol/robot/head_presence.py``), what they say about the head, and
where they put its camera as it turns."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from almond_axol.camera_calibration.file import FrameTransform
from almond_axol.constants import AxolModel, camera_urdf_path, urdf_path, with_head
from almond_axol.kinematics import calibrated
from almond_axol.recording.mcap.urdf_tree import UrdfTree, quaternion_xyzw
from almond_axol.robot import head_presence
from almond_axol.robot.head import JOINT_NAMES, STOPS_DEG, measured_angles
from almond_axol.scene.feed import JointSample
from almond_axol.scene.history import RobotHistory
from almond_axol.scene.posing import HEAD_JOINTS, RobotPoser, pose_at

LENS = "head_camera_left_optical"
V2 = {"gripper": "parcel_v2", "jelly": "v2", "wrist_camera": "zed_x_nano"}
FIXED = urdf_path(AxolModel.MOBILE, head=False, **V2)
TURNS = urdf_path(AxolModel.MOBILE, head=True, **V2)
MODELS = sorted(FIXED.parent.glob("*_head.urdf"))


@pytest.fixture
def presence(monkeypatch, tmp_path):
    """A host whose head bus can be plugged in, with countable queries."""
    monkeypatch.delenv(head_presence.ENV)
    monkeypatch.setattr(head_presence, "_SYS_NET", tmp_path)
    monkeypatch.setattr(head_presence, "_seen", False)
    monkeypatch.setattr(head_presence, "_asked_at", None)
    monkeypatch.setattr(head_presence, "_held", [])
    state = SimpleNamespace(bus=tmp_path / "can_alm_axol_h", motors={}, asked=0)

    def query(_channel: str) -> dict:
        state.asked += 1
        return state.motors

    with patch("almond_axol.robot.head.query_motors", query):
        yield state


# -- which robot has one ------------------------------------------------------


def test_without_a_head_bus_nothing_is_asked(presence) -> None:
    presence.motors = {"pan": {}, "tilt": {}}
    assert not head_presence.attached()
    assert presence.asked == 0
    assert urdf_path(AxolModel.MOBILE, **V2) == FIXED


def test_both_motors_must_answer(presence) -> None:
    presence.bus.mkdir()
    presence.motors = {"pan": {}}
    assert not head_presence.attached()
    presence.motors = {"pan": {}, "tilt": {}}
    # A no stands for a while, then is asked again.
    assert not head_presence.attached()
    assert presence.asked == 1
    with patch.object(head_presence, "RETRY_S", 0.0):
        assert head_presence.attached()
    assert urdf_path(AxolModel.MOBILE, **V2) == TURNS
    assert camera_urdf_path(AxolModel.CLASSIC).name == "axol_standalone_head.urdf"


def test_a_head_that_loses_power_stays_in_the_model(presence) -> None:
    presence.bus.mkdir()
    presence.motors = {"pan": {}, "tilt": {}}
    assert head_presence.attached()
    presence.motors = {}
    with patch.object(head_presence, "RETRY_S", 0.0):
        assert head_presence.attached()
    presence.bus.rmdir()
    assert not head_presence.attached()


def test_a_session_keeps_its_answer(presence) -> None:
    held = head_presence.hold(True)
    assert head_presence.attached()
    inner = head_presence.hold(False)
    assert not head_presence.attached()
    head_presence.release(inner)
    assert head_presence.attached()
    head_presence.release(held)
    assert not head_presence.attached()


# -- the models ---------------------------------------------------------------


def test_the_classic_model_has_no_head() -> None:
    classic = urdf_path(AxolModel.CLASSIC, head=True)
    assert classic.name == "axol.urdf" and with_head(classic) == classic
    assert with_head(FIXED) == TURNS == with_head(TURNS)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_only_the_head_differs(path: Path) -> None:
    head = UrdfTree.load(path)
    base = UrdfTree.load(path.with_name(path.name.replace("_head", "")))
    assert HEAD_JOINTS == tuple(JOINT_NAMES.values())
    for axis, name in JOINT_NAMES.items():
        joint = head.joints[name]
        stops = [math.radians(v) for v in STOPS_DEG[axis]]
        np.testing.assert_allclose([joint.lower, joint.upper], stops, atol=1e-4)
    for name, joint in base.joints.items():
        if name.startswith("head"):
            continue
        same = head.joints[name]
        assert (same.type, same.parent, same.child) == (
            joint.type,
            joint.parent,
            joint.child,
        )
        np.testing.assert_array_equal(same.origin, joint.origin)


def test_the_camera_turns_left_and_up_and_the_arms_do_not() -> None:
    poser = RobotPoser.from_urdf(TURNS)
    assert not poser.is_static(LENS)

    def look(pan: float, tilt: float) -> np.ndarray:
        return poser.base_from(LENS, head=(pan, tilt))[:3, 2]

    np.testing.assert_allclose(look(0.0, 0.0), (1, 0, 0), atol=1e-4)
    np.testing.assert_allclose(
        look(math.pi / 3, 0.0)[1], math.sin(math.pi / 3), atol=1e-4
    )
    np.testing.assert_allclose(look(0.0, 0.5)[2], math.sin(0.5), atol=1e-4)
    np.testing.assert_allclose(
        poser.base_from("left_gripper", head=(1.0, 0.3)),
        poser.base_from("left_gripper"),
    )
    # A model without the head ignores its angles.
    fixed = RobotPoser.from_urdf(FIXED)
    np.testing.assert_array_equal(
        fixed.base_from(LENS, head=(1.0, 0.3)), fixed.base_from(LENS)
    )


def test_arms_are_kept_clear_of_everywhere_the_head_reaches() -> None:
    """IK freezes the head, so its one shape must hold the head at any angle."""
    import trimesh

    poser = RobotPoser.from_urdf(TURNS)
    (shape,) = [s for s in poser.shapes if s.link.startswith("head")]
    assert shape.kind == "capsule"
    mesh = trimesh.load(TURNS.parent / "meshes/head/shell.stl")
    T_shape = np.linalg.inv(poser.base_from(shape.link) @ shape.T_link_shape)
    radius, half = shape.half[:2]
    pan_low, pan_high = (math.radians(v) for v in STOPS_DEG["pan"])
    tilt_low, tilt_high = (math.radians(v) for v in STOPS_DEG["tilt"])
    for pan in np.linspace(pan_low, pan_high, 5):
        for tilt in np.linspace(tilt_low, tilt_high, 7):
            T = T_shape @ poser.base_from("head_tilt", head=(pan, tilt))
            points = mesh.vertices @ T[:3, :3].T + T[:3, 3]
            points[:, 2] -= np.clip(points[:, 2], -half, half)
            assert np.linalg.norm(points, axis=1).max() <= radius + 1e-6


# -- the scene ----------------------------------------------------------------


def test_the_scene_poses_the_camera_where_the_head_was() -> None:
    poser, history = RobotPoser.from_urdf(TURNS), RobotHistory()
    q = np.zeros(8)
    history.add_joint(JointSample(1, 1.00, q, q, 1.0, (0.0, 0.0)))
    history.add_joint(JointSample(2, 1.02, q, q, 1.0, (0.4, -0.2)))
    status, T, _source = pose_at(poser, history, LENS, 1.01)
    assert status == "ok"
    np.testing.assert_allclose(
        T, poser.base_from(LENS, q, q, 1.0, head=(0.2, -0.1)), atol=1e-9
    )


def test_angles_are_read_with_the_motors_off_but_never_made_up() -> None:
    position = SimpleNamespace(pan=0.1, tilt=-0.2)
    head = SimpleNamespace(running=False, watching=True, position=position)
    assert measured_angles(head) == (0.1, -0.2)
    head.watching = False
    assert measured_angles(head) is None and measured_angles(None) is None


# -- the camera calibration ---------------------------------------------------


def _edge(model: Path, pose: np.ndarray):
    tree = UrdfTree.load(model)
    entry = FrameTransform(
        "root", LENS, tuple(pose[:3, 3]), tuple(quaternion_xyzw(pose[:3, :3]))
    )
    edge, reason, _ = calibrated.measured_edge(tree, {}, entry)
    return tree, edge, reason


def test_a_calibration_places_the_camera_on_the_turning_head() -> None:
    moved = UrdfTree.load(TURNS).fk("root", LENS, {}).copy()
    moved[:3, 3] += (0.03, 0.0, -0.02)
    tree, edge, reason = _edge(TURNS, moved)
    assert edge is not None, reason
    np.testing.assert_allclose(
        tree.fk("root", "head_tilt", {}) @ edge, moved, atol=1e-6
    )


def test_a_calibration_of_the_fixed_head_is_refused() -> None:
    pose = UrdfTree.load(FIXED).fk("root", LENS, {})
    _tree, edge, reason = _edge(TURNS, pose)
    assert edge is None and "another head" in reason


# -- who loads it ---------------------------------------------------------------


def test_the_page_gets_the_head_without_asking_for_it(presence) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.serve import app as app_module

    held = head_presence.hold(True)
    try:
        with (
            patch.object(calibrated, "live_urdf", lambda path: path),
            TestClient(app_module.create_app()) as client,
        ):
            assert client.get(f"/api/urdf/{FIXED.name}").text == TURNS.read_text()
            head_presence.release(held)
            assert client.get(f"/api/urdf/{FIXED.name}").text == FIXED.read_text()
    finally:
        head_presence.release(held)


@pytest.mark.parametrize("has_head", [True, False])
def test_a_teleop_session_models_the_head_it_found(presence, has_head) -> None:
    import asyncio

    from almond_axol.cli import teleop as cli
    from almond_axol.cli.config import TeleopCmdConfig

    cfg = TeleopCmdConfig()
    cfg.sim = True
    cfg.kinematics.robot_model = "mobile"
    cfg.kinematics.jelly_design = "v2"
    cfg.axol.gripper = "parcel_v2"
    head = object() if has_head else None
    ran = []

    async def run(cfg, _jelly, given) -> None:
        # Everything the session starts picks the same model.
        ran.append((given, cli._session_urdf(cfg), urdf_path("mobile", **V2)))

    with (
        patch.object(cli, "select_hardware", return_value=(True, None)),
        patch("almond_axol.robot.head.head_for_session", return_value=head),
        patch.object(cli, "_run_arms", run),
    ):
        asyncio.run(cli._run_session(cfg))
    want = TURNS if has_head else FIXED
    assert ran == [(head, str(want), want)]
    assert not head_presence.attached()


def test_an_episode_says_where_the_head_was(tmp_path: Path) -> None:
    from almond_axol.recording.mcap.scene import Scene

    def scene(path: Path, head: bool) -> Scene:
        return Scene.build(
            path,
            has_gripper=True,
            jelly_wheels=False,
            jelly_lift=False,
            cameras={},
            calibration_dir=tmp_path,
            gripper="parcel_v2",
            head=head,
        )

    recorded = scene(TURNS, True)
    assert set(HEAD_JOINTS) <= recorded.dynamic_joints()
    assert not set(HEAD_JOINTS) & set(recorded.assumed_joints())
    # Attached but not driven: straight ahead, as an assumed joint.
    assert set(HEAD_JOINTS) <= set(scene(TURNS, False).assumed_joints())
    assert not scene(FIXED, True).head


def test_head_readings_go_out_on_tf() -> None:
    from almond_axol.recording.mcap.episode import EpisodeRecording

    tree = UrdfTree.load(TURNS)
    written = []
    episode = EpisodeRecording.__new__(EpisodeRecording)
    episode.scene = SimpleNamespace(tree=tree, head=True)
    episode.file = SimpleNamespace(
        write=lambda topic, _kind, msg, _stamp: written.append((topic, msg))
    )
    episode._head_t = episode._head_command_id = None
    row = {"head.t": 1.0, "head.pan": 0.5, "head.tilt": -0.2}
    with (
        patch.object(EpisodeRecording, "_col", lambda _s, r, k: r.get(k, math.nan)),
        patch.object(EpisodeRecording, "stamp", lambda _s, t: int(t * 1e9)),
        patch.object(EpisodeRecording, "frame", lambda _s, name: name),
        patch(
            "almond_axol.recording.mcap.episode.messages",
            SimpleNamespace(joint_state=lambda *a: a, tf_message=lambda rows: rows),
        ),
    ):
        episode._head(row, 1.0)
    topics = dict(written)
    assert list(topics) == ["/head/joint_states", "/tf"]
    assert [r[1:3] for r in topics["/tf"]] == [
        (tree.joints["head_pan_0"].parent, "head"),
        ("head", "head_tilt"),
    ]
    np.testing.assert_allclose(
        topics["/tf"][1][4],
        quaternion_xyzw(tree.joints["head_tilt_0"].transform(-0.2)[:3, :3]),
    )


def test_the_check_by_hand_holds_the_head_or_does_not_start(presence) -> None:
    from almond_axol.cli.calibration_cameras import _head_held_straight

    with (
        patch("almond_axol.robot.head.hold_straight_ahead") as start,
        patch("almond_axol.robot.head.release") as stop,
    ):
        with _head_held_straight():
            pass
        start.assert_not_called()
        held = head_presence.hold(True)
        with _head_held_straight():
            stop.reset_mock()
        stop.assert_called_once_with(start.return_value)
        start.return_value = None
        with pytest.raises(SystemExit), _head_held_straight():
            raise AssertionError("must not measure")
        head_presence.release(held)


def test_the_full_calibration_refuses_the_motorized_head(presence) -> None:
    from almond_axol.cli import calibration_cameras as cli

    held = head_presence.hold(True)
    try:
        with (
            patch.object(cli, "_run_procedure") as run,
            pytest.raises(SystemExit, match="motorized head"),
        ):
            cli.main([])
        run.assert_not_called()
    finally:
        head_presence.release(held)
