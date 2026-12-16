"""Posing depth frames: URDF revolute joints, robot history, frame verdicts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from almond_axol.constants import URDF_PATH, AxolModel, urdf_path
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.history import (
    PREDICT_MAX_S,
    RobotHistory,
    autosave_path,
    interpolate_pose,
    load_scene,
    pose_distance,
    save_scene,
)
from almond_axol.scene.posing import (
    MAX_SPEED_MPS,
    NO_WRIST_LINK,
    SIM_WRIST_LINKS,
    RobotPoser,
    camera_link,
    pose_frame,
)
from almond_axol.scene.urdf_chain import UrdfChain
from almond_axol.scene.voxels import ChunkedScene

_ARM_URDF = """
<robot name="t">
  <link name="root"/><link name="upper"/><link name="lower"/><link name="tip"/>
  <link name="twin"/>
  <joint name="shoulder" type="revolute"><parent link="root"/><child link="upper"/>
    <origin xyz="0 0 1"/><axis xyz="0 0 1"/></joint>
  <joint name="elbow" type="continuous"><parent link="upper"/><child link="lower"/>
    <origin xyz="1 0 0"/><axis xyz="0 1 0"/></joint>
  <joint name="tip_0" type="fixed"><parent link="lower"/><child link="tip"/>
    <origin xyz="0.5 0 0"/></joint>
  <joint name="twin" type="revolute"><parent link="root"/><child link="twin"/>
    <axis xyz="0 0 1"/><mimic joint="shoulder" multiplier="-1"/></joint>
</robot>
"""


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# -- UrdfChain revolute joints ---------------------------------------------------


def test_revolute_joints_turn_about_their_axis() -> None:
    chain = UrdfChain(_ARM_URDF)
    np.testing.assert_allclose(chain.world("tip")[:3, 3], [1.5, 0, 1], atol=1e-12)
    turned = chain.world("tip", {"shoulder": math.pi / 2})
    np.testing.assert_allclose(turned[:3, 3], [0, 1.5, 1], atol=1e-12)
    np.testing.assert_allclose(turned[:3, :3], _rot_z(math.pi / 2), atol=1e-12)
    # The elbow pitches about y: +90 degrees points the forearm down.
    bent = chain.world("tip", {"elbow": math.pi / 2})
    np.testing.assert_allclose(bent[:3, 3], [1, 0, 0.5], atol=1e-12)
    # A mimic joint follows its source with the multiplier.
    twin = chain.world("twin", {"shoulder": 0.3})
    np.testing.assert_allclose(twin[:3, :3], _rot_z(-0.3), atol=1e-12)


def test_urdf_chain_matches_mujoco_on_the_arms() -> None:
    from almond_axol.constants import urdf_arm_joint_names
    from almond_axol.kinematics.mujoco_fk import AxolForwardKinematics, pose6_to_pos_rot

    fk = AxolForwardKinematics()
    chain = UrdfChain.load(URDF_PATH)
    rng = np.random.default_rng(4)
    for _ in range(5):
        ql, qr = rng.uniform(-1.2, 1.2, 7), rng.uniform(-1.2, 1.2, 7)
        q = dict(zip(urdf_arm_joint_names(is_left=True), ql, strict=True))
        q.update(zip(urdf_arm_joint_names(is_left=False), qr, strict=True))
        left6, right6 = fk.ee_poses(ql, qr)
        for link, pose6 in (("left_gripper", left6), ("right_gripper", right6)):
            pos, rot = pose6_to_pos_rot(pose6)
            T = chain.world(link, q)
            np.testing.assert_allclose(T[:3, 3], pos, atol=1e-5)
            np.testing.assert_allclose(T[:3, :3], rot, atol=1e-5)


# -- RobotPoser ----------------------------------------------------------------------


def test_poser_uses_the_floor_and_follows_lift_and_arms() -> None:
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE))
    assert poser.base == "floor"
    assert poser.travel == pytest.approx(0.336)
    up = poser.base_from("head_camera_left_optical", lift_raised=1.0)
    down = poser.base_from("head_camera_left_optical", lift_raised=0.0)
    assert up[2, 3] - down[2, 3] == pytest.approx(0.672, abs=1e-6)
    np.testing.assert_allclose(poser.base_from("head_camera_left_optical"), up)
    assert not poser.is_static("head_camera_left_optical")  # rides the lift
    wrist0 = poser.base_from("left_wrist_camera_optical")
    q = np.zeros(8)
    q[3] = 1.0  # elbow
    wrist1 = poser.base_from("left_wrist_camera_optical", q, None, None)
    assert np.linalg.norm(wrist1[:3, 3] - wrist0[:3, 3]) > 0.1
    # The right arm's joints don't move the left wrist.
    np.testing.assert_allclose(
        poser.base_from("left_wrist_camera_optical", None, q, None), wrist0
    )


def test_a_fixed_mount_head_camera_never_moves() -> None:
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.OWL))
    assert poser.base == "root"
    assert poser.is_static("head_camera_left_optical")
    assert not poser.is_static("left_wrist_camera_optical")


def test_camera_links_by_slot() -> None:
    jelly = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE))
    assert camera_link(jelly, "overhead") == ("head_camera_left_optical", None)
    # Wrist depth needs a ZED X Nano frame: the One S has none.
    assert camera_link(jelly, "left_arm") == (None, NO_WRIST_LINK)
    assert camera_link(jelly, "left_arm", SIM_WRIST_LINKS["left_arm"]) == (
        "left_wrist_camera_optical",
        None,
    )
    nano = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE, wrist_camera="zed_x_nano"))
    assert camera_link(nano, "left_arm") == ("left_wrist_nano_left_optical", None)
    parcel = RobotPoser.from_urdf(
        urdf_path(AxolModel.MOBILE, gripper="parcel", jelly="v2")
    )
    assert camera_link(parcel, "left_arm") == ("left_wrist_nano_left_optical", None)
    assert camera_link(parcel, "right_arm") == (
        "right_wrist_nano_left_optical",
        None,
    )
    assert camera_link(parcel, "right_arm", "right_wrist_camera_optical")[0] is None
    assert camera_link(parcel, "garage")[0] is None


def test_the_parcel_jelly_wrist_nanos_look_down_past_their_jaws() -> None:
    # Measured frames (scripts/build_urdfs.py NANO_WRIST_FRAMES): at joint
    # zero the arms hang down, so each Nano looks down at the deck, and the
    # two mounts are mirror images across the robot's midplane.
    poser = RobotPoser.from_urdf(
        urdf_path(AxolModel.MOBILE, gripper="parcel", jelly="v2")
    )
    zero = np.zeros(8)
    left = poser.base_from("left_wrist_nano_left_optical", zero, zero, 1.0)
    right = poser.base_from("right_wrist_nano_left_optical", zero, zero, 1.0)
    for pose in (left, right):
        assert pose[2, 2] < -0.85  # optical axis within ~30 deg of straight down
    gripper = poser.base_from("left_gripper", zero, zero, 1.0)
    assert np.linalg.norm(left[:3, 3] - gripper[:3, 3]) < 0.08
    mirror = np.diag([1.0, -1.0, 1.0])
    assert np.allclose(mirror @ left[:3, 3], right[:3, 3], atol=0.03)
    assert np.allclose(mirror @ left[:3, 2], right[:3, 2], atol=0.05)


# -- RobotHistory ----------------------------------------------------------------------


def _joints(seq: int, t: float, v: float, lift: float | None = 1.0) -> JointSample:
    return JointSample(seq, t, np.full(8, v), np.full(8, -v), lift)


def _base(
    seq: int,
    t: float,
    x: float,
    yaw: float = 0.0,
    source: str = "lidar",
    epoch: int = 1,
) -> BaseSample:
    T = np.eye(4)
    T[:3, :3] = _rot_z(yaw)
    T[0, 3] = x
    return BaseSample(seq, t, T, source, epoch)  # type: ignore[arg-type]


def test_joints_interpolate_and_report_gaps() -> None:
    h = RobotHistory()
    assert h.joints_at(1.0)[0] == "none"
    h.add(FeedBatch(tuple(_joints(i, 1.0 + 0.01 * i, i) for i in range(5)), ()))
    status, js = h.joints_at(1.015)
    assert status == "ok" and js is not None
    np.testing.assert_allclose(js.q_left, 1.5)
    np.testing.assert_allclose(js.q_right, -1.5)
    assert h.joints_at(1.05)[0] == "pending"
    assert h.joints_at(0.5)[0] == "old"
    h.add_joint(_joints(9, 1.2, 9))  # a 160 ms stall in the control loop
    assert h.joints_at(1.1)[0] == "gap"
    # A late sample slots into place.
    h.add_joint(_joints(10, 1.035, 3.5))
    assert h.joints_at(1.035)[1].q_left[0] == pytest.approx(3.5)


def test_base_poses_interpolate_out_of_order_and_hold_when_still() -> None:
    h = RobotHistory()
    status, b = h.base_at(5.0)
    assert status == "ok" and b.source == "fixed"  # no samples: fixed origin
    # Odometry poses are used as they come (lidar poses are steadied first,
    # see test_scene_base_filter.py).
    h.add(
        FeedBatch(
            (),
            (
                _base(2, 1.1, 1.0, 0.2, source="odometry"),
                _base(1, 1.0, 0.0, 0.0, source="odometry"),
            ),
        )
    )
    status, b = h.base_at(1.05)
    assert status == "ok"
    assert b.T_world_base[0, 3] == pytest.approx(0.5)
    assert pose_distance(np.eye(4), b.T_world_base)[1] == pytest.approx(0.1)
    # Moving fast: no holding past the newest pose.
    assert h.base_at(1.15)[0] == "pending"
    h.add_base(_base(3, 1.2, 1.0, 0.2, source="odometry"))  # still from 1.1
    assert h.base_at(1.3)[0] == "ok"
    assert h.base_at(1.6)[0] == "pending"


def test_base_predict_carries_the_newest_pose_forward() -> None:
    h = RobotHistory()
    assert h.base_predict(1.0).source == "fixed"
    # Driving straight at 1 m/s while turning at 0.5 rad/s.
    odom = "odometry"
    h.add(
        FeedBatch((), (_base(1, 1.0, 0.0, 0.0, odom), _base(2, 1.1, 0.1, 0.05, odom)))
    )
    # Known times: the same pose as base_at.
    assert h.base_predict(1.05).T_world_base[0, 3] == pytest.approx(0.05)
    newest = h.base_at(1.1)[1].T_world_base
    lin, ang = pose_distance(newest, h.base_predict(1.2).T_world_base)
    assert lin == pytest.approx(0.1, abs=1e-3) and ang == pytest.approx(0.05, abs=1e-6)
    # Never more than PREDICT_MAX_S ahead.
    lin, _ang = pose_distance(newest, h.base_predict(9.0).T_world_base)
    assert lin == pytest.approx(PREDICT_MAX_S, abs=1e-2)
    # Parked: the newest pose.
    h.add_base(_base(3, 1.2, 0.2, 0.1, odom))
    h.add_base(_base(4, 1.3, 0.2, 0.1, odom))
    T = h.base_predict(1.45).T_world_base
    assert pose_distance(h.base_at(1.3)[1].T_world_base, T)[0] < 1e-9


def test_a_new_map_epoch_drops_old_poses_once() -> None:
    h = RobotHistory()
    h.add_base(_base(1, 1.0, 0.0, epoch=1))
    assert not h.take_epoch_change()
    h.add_base(_base(2, 1.1, 3.0, epoch=2))
    assert h.take_epoch_change() and not h.take_epoch_change()
    h.add_base(_base(3, 1.2, 9.0, epoch=1))  # stale epoch: ignored
    assert h.base_at(1.1)[1].T_world_base[0, 3] == pytest.approx(3.0)
    assert h.epoch == 2


def test_a_fixed_base_holds_forever() -> None:
    h = RobotHistory()
    T = np.eye(4)
    T[2, 3] = 0.1
    h.add_base(BaseSample(1, 0.0, T, "fixed", 0))
    status, b = h.base_at(1e6)
    assert status == "ok" and b.T_world_base[2, 3] == 0.1


def test_interpolate_pose_halfway() -> None:
    a = np.eye(4)
    b = np.eye(4)
    b[:3, :3] = _rot_z(1.0)
    b[:3, 3] = [2, 0, 0]
    m = interpolate_pose(a, b, 0.5)
    np.testing.assert_allclose(m[:3, :3], _rot_z(0.5), atol=1e-12)
    np.testing.assert_allclose(m[:3, 3], [1, 0, 0])


# -- frame verdicts ------------------------------------------------------------------


def _jelly_history(rate: float = 0.0, t_end: float = 2.0) -> RobotHistory:
    """Joint samples every 10 ms; the lift moves at ``rate`` fraction/s."""
    h = RobotHistory()
    n = int(t_end / 0.01)
    h.add(
        FeedBatch(
            tuple(
                JointSample(
                    i, i * 0.01, np.zeros(8), np.zeros(8), 0.5 + rate * i * 0.01
                )
                for i in range(n + 1)
            ),
            (BaseSample(n + 5, 0.0, np.eye(4), "fixed", 0),),
        )
    )
    return h


def test_frame_verdicts() -> None:
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE))
    link = "head_camera_left_optical"
    still = _jelly_history()
    fp = pose_frame(poser, still, link, 1.0, now=1.1)
    assert fp.verdict == "ok"
    np.testing.assert_allclose(
        fp.T_world_cam, poser.base_from(link, lift_raised=0.5), atol=1e-12
    )
    # Too old by the time it is processed.
    assert pose_frame(poser, still, link, 1.0, now=1.6).verdict == "stale"
    # The samples after the frame haven't arrived yet.
    assert pose_frame(poser, still, link, 1.97, now=2.0).verdict == "wait"
    # The lift moving 2x its travel per second moves the camera 1.2 m/s.
    # (At 0.1 s, while the lift is still inside its travel.)
    moving = _jelly_history(rate=2.0)
    fast = pose_frame(poser, moving, link, 0.1, now=0.2)
    assert fast.verdict == "moving" and fast.speed[0] > MAX_SPEED_MPS
    # 0.5 of the travel per second (0.3 m/s) is fused, and says how fast.
    driving = pose_frame(poser, _jelly_history(rate=0.5), link, 0.5, now=0.6)
    assert driving.verdict == "ok"
    assert driving.speed[0] == pytest.approx(0.3, abs=0.05)
    # A slow lift is fine.
    slow = _jelly_history(rate=0.1)
    assert pose_frame(poser, slow, link, 1.0, now=1.1).verdict == "ok"
    # A gap in the joint samples around the frame.
    gappy = RobotHistory()
    gappy.add(
        FeedBatch(
            tuple(
                JointSample(i, t, np.zeros(8), np.zeros(8), 0.5)
                for i, t in enumerate([0.9, 0.94, 1.0, 1.1, 1.2])
            ),
            (),
        )
    )
    assert pose_frame(poser, gappy, link, 1.0, now=1.1).verdict == "gap"


def test_a_static_camera_needs_no_joint_samples() -> None:
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.OWL))
    fp = pose_frame(poser, RobotHistory(), "head_camera_left_optical", 1.0, now=1.05)
    assert fp.verdict == "ok"


# -- autosave -------------------------------------------------------------------------


def test_autosave_round_trip(tmp_path: Path) -> None:
    path = autosave_path("bench_room", tmp_path)
    assert path == tmp_path / "bench_room" / "scene.npz"
    with pytest.raises(ValueError):
        autosave_path("../escape")
    scene = ChunkedScene()
    depth = np.full((100, 160), 2.0, np.float32)
    rgb = np.full((100, 160, 3), 90, np.uint8)
    look_x = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    for _ in range(3):  # confirmed cells are saved
        scene.integrate(depth, rgb, (80.0, 80.0, 79.5, 49.5), look_x, 3.0)
    save_scene(scene, path)
    loaded = ChunkedScene()
    assert load_scene(path, loaded)
    assert loaded.voxel_count == scene.voxel_count
    assert not load_scene(tmp_path / "missing.npz", loaded)
    (tmp_path / "bad.npz").write_bytes(b"nope")
    assert not load_scene(tmp_path / "bad.npz", loaded)
    assert loaded.voxel_count == scene.voxel_count


# -- masking the robot out of depth ----------------------------------------------


def test_robot_mask_cuts_the_arms_out_of_head_depth() -> None:
    """The head camera sees the arms: those pixels are cut, the room is kept."""
    path = urdf_path(AxolModel.MOBILE, jelly="v2")
    poser = RobotPoser.from_urdf(path)
    assert poser.shapes, "the parcel URDF has ik_collision shapes"
    T_base_cam = poser.base_from("head_camera_left_optical")
    w, h = 160, 120
    K = (50.0, 50.0, (w - 1) / 2, (h - 1) / 2)
    depth = np.full((h, w), 3.0, np.float32)  # a wall 3 m away
    # Put one pixel on each gripper at rest: project its shape's centre.
    T_cam_base = np.linalg.inv(T_base_cam)
    hits = []
    for shape in poser.shapes:
        if shape.link not in ("left_gripper", "right_gripper"):
            continue
        p_base = (poser.base_from(shape.link) @ shape.T_link_shape)[:3, 3]
        p = T_cam_base[:3, :3] @ p_base + T_cam_base[:3, 3]
        if p[2] <= 0.05:
            continue
        u = int(round(K[0] * p[0] / p[2] + K[2]))
        v = int(round(K[1] * p[1] / p[2] + K[3]))
        if 0 <= u < w and 0 <= v < h:
            depth[v, u] = p[2]
            hits.append((v, u))
    assert hits, "the grippers are in the head camera's view at rest"
    mask = poser.robot_mask(depth, K, T_base_cam, None, None, 1.0)
    for v, u in hits:
        assert mask[v, u]
    # The wall behind is not the robot.
    assert mask.sum() == len(hits)


def _lean(height: float, tilt_deg: float, pivot_xy: np.ndarray) -> np.ndarray:
    """A torso sitting ``height`` higher than the model and leaning forward
    by ``tilt_deg`` about the floor point at ``pivot_xy``."""
    a = math.radians(tilt_deg)
    T = np.eye(4)
    T[:3, :3] = [
        [math.cos(a), 0, math.sin(a)],
        [0, 1, 0],
        [-math.sin(a), 0, math.cos(a)],
    ]
    pivot = np.array([pivot_xy[0], pivot_xy[1], 0.0])
    T[:3, 3] = pivot - T[:3, :3] @ pivot + [0.0, 0.0, height]
    return T


def test_the_body_fix_moves_the_torso_and_everything_on_it() -> None:
    """The floor fit's correction goes to everything the lift carries: the
    lift's sections, the head camera, the arms and the wrist cameras move
    together, the base stays."""
    poser = RobotPoser.from_urdf(
        urdf_path(AxolModel.MOBILE, jelly="v2", wrist_camera="zed_x_nano")
    )
    head, wrist = "head_camera_left_optical", "right_wrist_nano_left_optical"
    on_torso = (
        "lift_stage",
        "root",
        "base",
        head,
        "right_gripper",
        "left_gripper",
        wrist,
    )
    on_base = ("jelly", "deck", "lidar")
    assert all(poser.on_body(link) for link in on_torso)
    assert not any(poser.on_body(link) for link in on_base)
    model = {link: poser.base_from(link) for link in on_torso + on_base}
    fix = _lean(0.05, 2.0, model[head][:2, 3])
    poser.body_fix = fix
    for link in on_torso:
        np.testing.assert_allclose(poser.base_from(link), fix @ model[link], atol=1e-12)
        np.testing.assert_allclose(poser.base_from(link, raw=True), model[link])
    for link in on_base:
        np.testing.assert_allclose(poser.base_from(link), model[link])
    # What the camera sees of the arm is what the URDF says: the table a
    # camera measures is at the same place for the gripper.
    for link in ("right_gripper", wrist):
        np.testing.assert_allclose(
            np.linalg.inv(poser.base_from(head)) @ poser.base_from(link),
            np.linalg.inv(model[head]) @ model[link],
            atol=1e-12,
        )
    # ... and the base is seen from where the camera really is.
    np.testing.assert_allclose(
        np.linalg.inv(poser.base_from(head)) @ poser.base_from("jelly"),
        np.linalg.inv(fix @ model[head]) @ model["jelly"],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("jelly", "top"), [("v2", 0.489), ("v1", 0.573)], ids=["jelly-v2", "jelly-v1"]
)
def test_the_lift_leans_about_the_top_of_the_base_column(
    jelly: str, top: float
) -> None:
    """The floor fit tilts the lifted part about where the column leaves
    the base: on the column's axis, at the top of the base's column."""
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE, jelly=jelly))
    assert poser.lean_link == "lift_stage"
    pivot = poser.lean_pivot
    assert pivot is not None
    column = poser.base_from("lift_stage", lift_raised=1.0)
    np.testing.assert_allclose(pivot[:2], column[:2, 3], atol=1e-4)
    assert pivot[2] == pytest.approx(top, abs=0.002)


def test_a_robot_without_a_lift_column_on_its_base_has_no_lean_pivot() -> None:
    cart = RobotPoser.from_urdf(urdf_path(AxolModel.OX_CART))
    assert cart.lean_link == "root" and cart.lean_pivot is None
    classic = RobotPoser.from_urdf(urdf_path(AxolModel.CLASSIC))
    assert classic.lean_link == "root" and classic.lean_pivot is None


def test_the_robot_mask_follows_the_body_fix() -> None:
    """With the torso corrected, the arms are still cut out of what the head
    camera sees: the mask moves with the camera."""
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE, jelly="v2"))
    head = "head_camera_left_optical"
    w, h = 160, 120
    K = (50.0, 50.0, (w - 1) / 2, (h - 1) / 2)

    def gripper_pixels() -> tuple[np.ndarray, list[tuple[int, int]]]:
        depth = np.full((h, w), 3.0, np.float32)
        T_cam_base = np.linalg.inv(poser.base_from(head))
        hits = []
        for shape in poser.shapes:
            if shape.link not in ("left_gripper", "right_gripper"):
                continue
            p = (T_cam_base @ poser.base_from(shape.link) @ shape.T_link_shape)[:3, 3]
            u = int(round(K[0] * p[0] / p[2] + K[2]))
            v = int(round(K[1] * p[1] / p[2] + K[3]))
            if p[2] > 0.05 and 0 <= u < w and 0 <= v < h:
                depth[v, u] = p[2]
                hits.append((v, u))
        return depth, hits

    depth, hits = gripper_pixels()
    assert hits
    poser.body_fix = _lean(0.09, 2.0, poser.base_from(head, raw=True)[:2, 3])
    # The same image: the camera moved with the arms.
    again, hits_again = gripper_pixels()
    assert hits_again == hits
    np.testing.assert_allclose(again, depth, atol=1e-5)
    mask = poser.robot_mask(depth, K, poser.base_from(head), None, None, 1.0)
    assert all(mask[v, u] for v, u in hits)
    assert mask.sum() == len(hits)


def test_a_strided_robot_mask_covers_the_full_one() -> None:
    """Testing every 4th pixel still cuts every robot pixel, outline included."""
    path = urdf_path(AxolModel.MOBILE, jelly="v2")
    poser = RobotPoser.from_urdf(path)
    T_base_cam = poser.base_from("head_camera_left_optical")
    w, h = 640, 400
    K = (200.0, 200.0, (w - 1) / 2, (h - 1) / 2)
    depth = np.full((h, w), 3.0, np.float32)
    T_cam_base = np.linalg.inv(T_base_cam)
    for shape in poser.shapes:
        if shape.link not in ("left_gripper", "right_gripper"):
            continue
        p = (T_cam_base @ poser.base_from(shape.link) @ shape.T_link_shape)[:3, 3]
        if p[2] <= 0.05:
            continue
        u = int(round(K[0] * p[0] / p[2] + K[2]))
        v = int(round(K[1] * p[1] / p[2] + K[3]))
        # A 13 x 13 patch on the gripper, at an odd offset from the grid.
        depth[max(v - 6, 0) : v + 7, max(u - 6, 0) : u + 7] = p[2]
    full = poser.robot_mask(depth, K, T_base_cam, None, None, 1.0)
    assert full.sum() > 100
    for step in (2, 4):
        strided = poser.robot_mask(depth, K, T_base_cam, None, None, 1.0, step=step)
        assert strided.shape == full.shape
        assert not (full & ~strided).any()
        # It only grows the cut by a thin ring around the robot.
        assert strided.sum() < 4 * full.sum()


def test_engine_drops_robot_pixels_before_fusing() -> None:
    from almond_axol.scene.types import DepthFrame
    from almond_axol.scene.worker import SceneEngine

    path = urdf_path(AxolModel.MOBILE, jelly="v2")
    poser = RobotPoser.from_urdf(path)
    engine = SceneEngine(poser, clock=lambda: 10.0)
    T_base_cam = poser.base_from("head_camera_left_optical")
    shape = next(s for s in poser.shapes if s.link == "left_gripper")
    p_base = (poser.base_from("left_gripper") @ shape.T_link_shape)[:3, 3]
    p = np.linalg.inv(T_base_cam) @ np.append(p_base, 1.0)
    w, h = 64, 48
    K = (20.0, 20.0, (w - 1) / 2, (h - 1) / 2)
    u = int(round(K[0] * p[0] / p[2] + K[2]))
    v = int(round(K[1] * p[1] / p[2] + K[3]))
    depth = np.zeros((h, w), np.float32)
    depth[v, u] = p[2]
    frame = DepthFrame("overhead", 10.0, depth, np.zeros((h, w, 3), np.uint8), K, w, h)
    out = engine._mask_robot_base(frame, T_base_cam, None)  # noqa: SLF001
    assert out[v, u] == 0.0
    assert engine.masked_px == 1
    # The same pixel with the torso corrected: the camera and the arm it
    # sees moved together.
    poser.body_fix = _lean(0.09, 2.0, T_base_cam[:2, 3])
    moved = poser.base_from("head_camera_left_optical")
    out = engine._mask_robot_base(frame, moved, None, poser.body_fix)  # noqa: SLF001
    assert out[v, u] == 0.0
    assert engine.masked_px == 2
