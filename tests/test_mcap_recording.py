"""MCAP episode recording (Collect data's Recording format = mcap)."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

from almond_axol.constants import GRIPPER_TIP_OFFSET, AxolModel, Joint, urdf_path
from almond_axol.recording.mcap import messages
from almond_axol.recording.mcap.episode import StreamGaps
from almond_axol.recording.mcap.odometry import (
    WHEEL_HALF_SPACING_M,
    WHEEL_RADIUS_M,
    XDriveOdometry,
    body_twist,
    wheel_rims,
)
from almond_axol.recording.mcap.recorder import (
    McapSession,
    episode_indices,
    jelly_metadata,
)
from almond_axol.recording.mcap.rings import (
    JOINT_RING_CAPACITY,
    TICK_RING_CAPACITY,
    joint_ring_keys,
    mode_name,
    pack_tick,
    tick_ring_keys,
)
from almond_axol.recording.mcap.scene import (
    CameraSource,
    Scene,
    camera_frame_id,
    camera_topic,
    finger_travel,
)
from almond_axol.recording.mcap.urdf_tree import (
    JointSet,
    UrdfTree,
    pose7,
    quaternion_xyzw,
    quaternions_xyzw,
)
from almond_axol.recording.mcap.writer import EpisodeFile
from almond_axol.recording.mcap.zed_conf import (
    camera_intrinsics,
    load_calibration,
    parse_conf_text,
    stereo_transform,
)
from almond_axol.robot.head import HeadCommand, HeadSample
from almond_axol.robot.jelly import WHEEL_SIGNS, JellyConfig, drive_settings, mix
from almond_axol.video.shm_frames import (
    SnapshotReader,
    SnapshotWriter,
    au_has_coded_slice,
    au_is_keyframe,
)


def read_ros2_messages(path: str) -> list[SimpleNamespace]:
    """Every message in an MCAP file, decoded, in log-time order."""
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        return [
            SimpleNamespace(
                channel=channel, log_time_ns=message.log_time, ros_msg=ros_msg
            )
            for _schema, channel, message, ros_msg in reader.iter_decoded_messages(
                log_time_order=True
            )
        ]


HEAD_SERIAL = 51617969
LEFT_WRIST_SERIAL = 302271563
RIGHT_WRIST_SERIAL = 302271564

HEAD_CONF = """\
[LEFT_CAM_FHD1200]
fx=733.5
fy=733.0
cx=969.25
cy=592.75
k1=-0.05
k2=0.02
p1=0.0003
p2=-0.0002
k3=-0.004

[RIGHT_CAM_FHD1200]
fx=734.0
fy=733.5
cx=960.0
cy=600.0
k1=-0.04
k2=0.01
p1=0.0001
p2=-0.0001
k3=-0.003

[LEFT_CAM_SVGA]
fx=366.0
fy=366.0
cx=480.0
cy=300.0
k1=-0.05
k2=0.02
p1=0.0003
p2=-0.0002
k3=-0.004

[STEREO]
Baseline=50.12
TY=0.08
TZ=-0.15
CV_FHD1200=0.002
RX_FHD1200=-0.001
RZ_FHD1200=0.0005

[MISC]
Sensor_ID=1
"""

FISHEYE_CONF = """\
[LEFT_CAM_FHD1200]
fx=560.0
fy=559.5
cx=955.0
cy=601.0
k1=0.12
k2=-0.03
k3=0.004
k4=-0.0007
"""


class _FakeReader:
    """Stands in for EncodedAuReader: hands out queued access units."""

    def __init__(self) -> None:
        self.queue: list[tuple[bytes, float, float]] = []
        self.lost_exposures = 0
        self.flushes = 0
        self.closed = False

    def begin_flush(self) -> None:
        self.flushes += 1
        self.queue.clear()

    def finish_flush(self, timeout_s: float = 2.0) -> None:
        pass

    def reset_lost_exposures(self) -> None:
        self.lost_exposures = 0

    def drain_aus(self) -> list[tuple[bytes, float, float]]:
        out, self.queue = self.queue, []
        return out

    def disconnect(self) -> None:
        self.closed = True


# An H.265 TRAIL_R (predictive) picture's start code and NAL header.
_TRAIL = b"\x00\x00\x00\x01\x02\x01"


def _au(i: int) -> bytes:
    # An H.265 IDR (type 19) access unit with a recognisable payload.
    return b"\x00\x00\x00\x01\x26\x01" + i.to_bytes(4, "little")


def _meta(camera: str, eye: str | None, serial: int, stereo: bool) -> dict:
    return {
        "transport": "gstshm-h265",
        "codec": "h265",
        "socket_path": "/unused",
        "width": 960,
        "height": 600,
        "fps": 60,
        "capture_fps": 60,
        "pts_perf_offset_s": 0.0,
        "camera": camera,
        "eye": eye,
        "serial": serial,
        "resolution": "HD1200",
        "stereo": stereo,
    }


class MessagesTest(unittest.TestCase):
    def test_every_message_type_decodes_with_the_reference_decoder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.mcap"
            f = EpisodeFile(path, clock_offset_ns=1_700_000_000_000_000_000)
            s = f.stamp(1.25)
            f.write(
                "/v",
                "foxglove_msgs/CompressedVideo",
                messages.compressed_video(s, "cam", b"\x00\x00\x01abcde", "h265"),
                s,
            )
            f.write(
                "/ci",
                "sensor_msgs/CameraInfo",
                messages.camera_info(
                    s,
                    "cam",
                    width=10,
                    height=5,
                    distortion_model="equidistant",
                    d=[1, 2, 3, 4],
                    k=list(range(9)),
                    r=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                    p=list(range(12)),
                ),
                s,
            )
            f.write(
                "/js",
                "sensor_msgs/JointState",
                messages.joint_state(s, ["a", "bb"], [1.0, 2.0], [3.0, 4.0], [5, 6]),
                s,
            )
            f.write(
                "/tf",
                "tf2_msgs/TFMessage",
                messages.tf_message([(s, "p", "c", (1, 2, 3), (0, 0, 0, 1))]),
                s,
            )
            f.write(
                "/odom",
                "nav_msgs/Odometry",
                messages.odometry(
                    s,
                    "world",
                    "jelly",
                    (1, 2, 3, 0, 0, 0, 1),
                    (0.1, 0.2, 0),
                    (0, 0, 0.3),
                ),
                s,
            )
            f.write(
                "/ps",
                "geometry_msgs/PoseStamped",
                messages.pose_stamped(s, "root", (1, 2, 3, 0, 0, 0, 1)),
                s,
            )
            f.write(
                "/tw",
                "geometry_msgs/TwistStamped",
                messages.twist_stamped(s, "jelly", (1, 2, 3), (4, 5, 6)),
                s,
            )
            f.write(
                "/joy",
                "sensor_msgs/Joy",
                messages.joy(s, "vr", [0.5, -1.0], [1, 0, 1]),
                s,
            )
            f.write("/rd", "std_msgs/String", messages.string_message("<robot/>"), s)
            f.write(
                "/cmd",
                "almond_msgs/CommandInfo",
                messages.command_info(
                    s,
                    2**40 + 7,
                    s - 1,
                    ["left_s1_0", "left_gripper"],
                    ["left_arm", "left_gripper"],
                    ["impedance", "position_force"],
                ),
                s,
            )
            f.write(
                "/base",
                "almond_msgs/BaseCommand",
                messages.base_command(
                    s, 3, s, "jelly", "velocity", 0.5, -0.25, 1.0, -1
                ),
                s,
            )
            f.finish()
            self.assertFalse(path.with_name(path.name + ".partial").exists())
            decoded = {m.channel.topic: m for m in read_ros2_messages(str(path))}

        self.assertEqual(decoded["/v"].ros_msg.data, b"\x00\x00\x01abcde")
        self.assertEqual(decoded["/v"].ros_msg.format, "h265")
        self.assertEqual(decoded["/v"].ros_msg.timestamp.sec, 1_700_000_001)
        self.assertEqual(decoded["/v"].ros_msg.timestamp.nanosec, 250_000_000)
        self.assertEqual(decoded["/v"].log_time_ns, 1_700_000_001_250_000_000)
        self.assertEqual(decoded["/ci"].ros_msg.d, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(decoded["/ci"].ros_msg.distortion_model, "equidistant")
        self.assertEqual(decoded["/js"].ros_msg.effort, [5.0, 6.0])
        tf = decoded["/tf"].ros_msg.transforms[0]
        self.assertEqual((tf.header.frame_id, tf.child_frame_id), ("p", "c"))
        self.assertEqual(decoded["/odom"].ros_msg.twist.twist.angular.z, 0.3)
        self.assertEqual(decoded["/ps"].ros_msg.pose.position.z, 3.0)
        self.assertEqual(decoded["/tw"].ros_msg.twist.linear.y, 2.0)
        self.assertEqual(decoded["/joy"].ros_msg.buttons, [1, 0, 1])
        self.assertEqual(decoded["/rd"].ros_msg.data, "<robot/>")
        cmd = decoded["/cmd"].ros_msg
        self.assertEqual(cmd.command_id, 2**40 + 7)
        self.assertEqual(cmd.issue_timestamp.nanosec, 249_999_999)
        self.assertEqual(cmd.target_device_id, ["left_arm", "left_gripper"])
        self.assertEqual(cmd.control_mode, ["impedance", "position_force"])
        self.assertEqual(cmd.name, ["left_s1_0", "left_gripper"])
        base = decoded["/base"].ros_msg
        self.assertEqual((base.command_id, base.target_device_id), (3, "jelly"))
        self.assertEqual((base.vx, base.vy, base.wz), (0.5, -0.25, 1.0))
        self.assertEqual(base.lift_direction, -1)

    def test_video_payload_alignment_holds_for_every_length(self) -> None:
        # The trailing format string must stay 4-aligned whatever the AU size.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.mcap"
            f = EpisodeFile(path, clock_offset_ns=0)
            for n in range(1, 9):
                data = bytes(range(n))
                f.write(
                    f"/v{n}",
                    "foxglove_msgs/CompressedVideo",
                    messages.compressed_video(n, "cam", data, "h265"),
                    n,
                )
            f.finish()
            for msg in read_ros2_messages(str(path)):
                n = int(msg.channel.topic[2:])
                self.assertEqual(msg.ros_msg.data, bytes(range(n)))
                self.assertEqual(msg.ros_msg.format, "h265")

    def test_discarded_file_leaves_nothing_behind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode_000000.mcap"
            f = EpisodeFile(path, clock_offset_ns=0)
            f.write("/rd", "std_msgs/String", messages.string_message("x"), 0)
            f.discard()
            self.assertEqual(list(Path(directory).iterdir()), [])


class ZedConfTest(unittest.TestCase):
    def test_pinhole_section_reads_as_plumb_bob_in_ros_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / f"SN{HEAD_SERIAL}.conf").write_text(HEAD_CONF)
            calib = load_calibration(HEAD_SERIAL, Path(directory))
        assert calib is not None
        info = camera_intrinsics(
            calib,
            eye="right",
            capture_resolution="HD1200",
            width=1920,
            height=1200,
            fisheye=False,
        )
        assert info is not None
        self.assertEqual(info.distortion_model, "plumb_bob")
        self.assertEqual(info.d, (-0.04, 0.01, 0.0001, -0.0001, -0.003))
        self.assertEqual(info.k, (734.0, 0.0, 960.0, 0.0, 733.5, 600.0, 0.0, 0.0, 1.0))

    def test_fisheye_section_reads_as_equidistant_k1_to_k4(self) -> None:
        calib = SimpleNamespace(
            section=lambda name: parse_conf_text(FISHEYE_CONF).get(name.upper())
        )
        info = camera_intrinsics(
            calib,  # type: ignore[arg-type]
            eye="left",
            capture_resolution="HD1200",
            width=1920,
            height=1200,
            fisheye=True,
        )
        assert info is not None
        self.assertEqual(info.distortion_model, "equidistant")
        self.assertEqual(info.d, (0.12, -0.03, 0.004, -0.0007))

    def test_downscaled_recording_scales_focal_length_and_centre(self) -> None:
        sections = parse_conf_text(HEAD_CONF)
        calib = SimpleNamespace(section=lambda name: sections.get(name.upper()))
        full = camera_intrinsics(
            calib,  # type: ignore[arg-type]
            eye="left",
            capture_resolution="HD1200",
            width=1920,
            height=1200,
            fisheye=False,
        )
        half = camera_intrinsics(
            calib,  # type: ignore[arg-type]
            eye="left",
            capture_resolution="HD1200",
            width=960,
            height=600,
            fisheye=False,
        )
        assert full is not None and half is not None
        self.assertAlmostEqual(half.fx, full.fx / 2)
        self.assertAlmostEqual(half.cx, (full.cx + 0.5) / 2 - 0.5)
        self.assertEqual(half.d, full.d)
        self.assertEqual((half.width, half.height), (960, 600))

    def test_missing_resolution_or_file_gives_no_intrinsics(self) -> None:
        sections = parse_conf_text(HEAD_CONF)
        calib = SimpleNamespace(section=lambda name: sections.get(name.upper()))
        self.assertIsNone(
            camera_intrinsics(
                calib,  # type: ignore[arg-type]
                eye="right",
                capture_resolution="HD1080",
                width=1920,
                height=1080,
                fisheye=False,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(load_calibration(123, Path(directory)))

    def test_stereo_transform_places_the_right_eye_from_the_factory_file(self) -> None:
        sections = parse_conf_text(HEAD_CONF)
        calib = SimpleNamespace(section=lambda name: sections.get(name.upper()))
        transform = stereo_transform(calib, "HD1200")  # type: ignore[arg-type]
        assert transform is not None
        np.testing.assert_allclose(transform[:3, 3], [0.05012, 0.00008, -0.00015])
        # The file's rotation takes the left eye's coordinates into the
        # right eye's: the right eye's orientation is its inverse.
        expected = Rotation.from_rotvec([-0.001, 0.002, 0.0005]).as_matrix().T
        np.testing.assert_allclose(transform[:3, :3], expected, atol=1e-12)


# The layout of real factory files: distortion in its own sections.
REAL_HEAD_CONF = """\
[LEFT_CAM_FHD1200]
fx=734.95
fy=734.77
cx=947.03
cy=607.01

[RIGHT_CAM_FHD1200]
fx=735.4
fy=735.2
cx=962.6
cy=598.3

[LEFT_DISTO]
k1=0.1094
k2=0.0632
k3=-0.0392
k4=0.1171
k5=0.1135
k6=-0.0526
p1=-0.00021
p2=-0.00016

[RIGHT_DISTO]
k1=0.1101
k2=0.0611
k3=-0.0388
k4=0.1162
k5=0.1129
k6=-0.0519
p1=0.00012
p2=-0.00009

[STEREO]
Baseline=49.80
TY=-0.088
TZ=0.142
CV_FHD1200=0.0086
RX_FHD1200=0.0022
RZ_FHD1200=0.0010
"""

REAL_MONO_CONF = """\
[CAM_FHD1200]
fx=455.98
fy=455.84
cx=978.60
cy=604.35

[DISTO]
k1=0.0684528
k2=0.00473935
k3=-0.00222603
k4=-4.37426e-05
k5=0
k6=0
p1=0
p2=0
"""


class RealConfLayoutTest(unittest.TestCase):
    def _load(self, text: str):
        from almond_axol.recording.mcap.zed_conf import load_calibration

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "SN1.conf").write_text(text)
            return load_calibration(1, Path(directory))

    def test_head_distortion_comes_from_each_eye_section(self) -> None:
        from almond_axol.recording.mcap.zed_conf import camera_intrinsics

        calib = self._load(REAL_HEAD_CONF)
        left = camera_intrinsics(
            calib,
            eye="left",
            capture_resolution="HD1200",
            width=1920,
            height=1200,
            fisheye=False,
        )
        right = camera_intrinsics(
            calib,
            eye="right",
            capture_resolution="HD1200",
            width=1920,
            height=1200,
            fisheye=False,
        )
        self.assertEqual(left.distortion_model, "rational_polynomial")
        self.assertEqual(
            left.d,
            (0.1094, 0.0632, -0.00021, -0.00016, -0.0392, 0.1171, 0.1135, -0.0526),
        )
        self.assertEqual(right.d[2], 0.00012)

    def test_mono_fisheye_distortion_comes_from_disto(self) -> None:
        from almond_axol.recording.mcap.zed_conf import camera_intrinsics

        calib = self._load(REAL_MONO_CONF)
        info = camera_intrinsics(
            calib,
            eye="left",
            capture_resolution="HD1200",
            width=1920,
            height=1200,
            fisheye=True,
        )
        self.assertEqual(info.distortion_model, "equidistant")
        self.assertEqual(info.d, (0.0684528, 0.00473935, -0.00222603, -4.37426e-05))
        self.assertAlmostEqual(info.fx, 455.98)


class UrdfTreeTest(unittest.TestCase):
    def test_forward_kinematics_matches_yourdfpy(self) -> None:
        import yourdfpy

        path = urdf_path(AxolModel.MOBILE)
        tree = UrdfTree.load(path)
        reference = yourdfpy.URDF.load(
            str(path), build_collision_scene_graph=False, load_meshes=False
        )
        rng = np.random.default_rng(3)
        q = {n: float(rng.uniform(-1, 1)) for n in reference.actuated_joint_names}
        q["lift"] = 0.2
        reference.update_cfg(q)
        for link in (
            "left_gripper",
            "right_wrist_camera_optical",
            "head_camera_right_optical",
            "left_finger_2",
            "jelly",
        ):
            with self.subTest(link=link):
                np.testing.assert_allclose(
                    tree.fk(tree.root, link, q),
                    reference.get_transform(link, tree.root),
                    atol=1e-12,
                )

    def test_quaternion_matches_scipy(self) -> None:
        for seed in range(20):
            rotation = Rotation.random(random_state=seed)
            x, y, z, w = quaternion_xyzw(rotation.as_matrix())
            np.testing.assert_allclose(
                Rotation.from_quat([x, y, z, w]).as_matrix(),
                rotation.as_matrix(),
                atol=1e-12,
            )
            self.assertGreaterEqual(w, 0.0)

    def test_quaternions_match_one_at_a_time(self) -> None:
        rotations = [Rotation.random(random_state=s).as_matrix() for s in range(40)]
        # One for each branch: a positive trace, then x, y or z the largest.
        rotations += [
            np.eye(3),
            np.diag([1.0, -1.0, -1.0]),
            np.diag([-1.0, 1.0, -1.0]),
            np.diag([-1.0, -1.0, 1.0]),
            np.full((3, 3), np.nan),
        ]
        batch = quaternions_xyzw(np.array(rotations))
        for rotation, quaternion in zip(rotations, batch, strict=True):
            np.testing.assert_allclose(
                quaternion, quaternion_xyzw(rotation), rtol=0, atol=1e-15
            )

    def test_joint_set_matches_one_joint_at_a_time(self) -> None:
        tree = UrdfTree.load(urdf_path(AxolModel.MOBILE))
        moving = tree.moving_joints()
        self.assertTrue(any(j.type == "prismatic" for j in moving))
        self.assertTrue(any(j.mimic for j in moving))
        joints = JointSet(moving)
        rng = np.random.default_rng(5)
        n = 7
        sources = sorted({j.mimic[0] if j.mimic else j.name for j in moving})
        q = {name: rng.uniform(-1, 1, n) for name in sources[1:]}  # one left out
        transforms = joints.transforms(joints.values(q, n))
        tool = np.eye(4)
        tool[:3, 3] = (0.0, 0.0, 0.1)
        steps = joints.chain(tree.path(tree.root, "left_gripper"), tool)
        poses = JointSet.pose(steps, transforms)
        for r in range(n):
            sample = {name: float(v[r]) for name, v in q.items()}
            for i, joint in enumerate(moving):
                np.testing.assert_allclose(
                    transforms[r, i],
                    joint.transform(tree.value(joint, sample)),
                    rtol=0,
                    atol=1e-12,
                )
            np.testing.assert_allclose(
                poses[r],
                pose7(tree.fk(tree.root, "left_gripper", sample) @ tool),
                rtol=0,
                atol=1e-12,
            )

    def test_finger_travel_matches_the_ik_model(self) -> None:
        from almond_axol.kinematics.model import _measure_finger_slide

        path = urdf_path(AxolModel.MOBILE)
        tree = UrdfTree.load(path)
        travel = finger_travel(path, tree)
        assert travel is not None
        _axis, _side, closed, stroke = _measure_finger_slide(path, sorted(tree.links))
        self.assertAlmostEqual(travel[0], closed)
        self.assertAlmostEqual(travel[1], stroke)

    def test_finger_metadata_turns_the_opening_into_metres(self) -> None:
        from almond_axol.recording.mcap.recorder import finger_metadata

        path = urdf_path(AxolModel.MOBILE)
        travel = finger_travel(path, UrdfTree.load(path))
        assert travel is not None
        meta = finger_metadata(travel)
        self.assertEqual(
            meta, {"finger_closed_m": "0.000000", "finger_open_m": "0.047500"}
        )
        self.assertEqual(
            finger_metadata(None), {"finger_closed_m": "", "finger_open_m": ""}
        )


class OdometryTest(unittest.TestCase):
    def test_full_stick_speeds_match_the_wheel_mix(self) -> None:
        # The jelly record's speeds turn any /base/command into the speed the
        # wheel mix asks for, including the scaling when a command is too big.
        cfg = JellyConfig(turn_scale=0.5)
        meta = jelly_metadata(drive_settings(cfg))
        full = float(meta["full_speed_m_s"])
        turn = float(meta["full_turn_rad_s"])
        self.assertAlmostEqual(
            float(jelly_metadata(drive_settings(JellyConfig()))["full_speed_m_s"]),
            1.796,
            places=3,
        )
        for vx, vy, wz in [
            (1, 0, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0.6, 0.6, 0),
            (0.7, 0.2, -0.9),
        ]:
            wheels = mix(vx, vy, wz, cfg.max_speed, cfg.turn_scale)
            rims = [
                WHEEL_RADIUS_M * WHEEL_SIGNS[i] * w for i, w in enumerate(wheels, 1)
            ]
            got = body_twist(rims)
            s = max(1.0, abs(vx) + abs(vy) + cfg.turn_scale * abs(wz))
            self.assertAlmostEqual(got[0], full * vx / s, delta=1e-3)
            self.assertAlmostEqual(got[1], full * vy / s, delta=1e-3)
            self.assertAlmostEqual(got[2], turn * wz / s, delta=1e-3)

    def test_lift_speed_in_metres_per_second(self) -> None:
        # Full jog speed (650 counts/s over ~11900 counts of 672 mm travel)
        # is ~37 mm/s at the arms; slower jogs scale with the counts, and the
        # firmware runs no faster than full speed.
        def lift(counts: int) -> str:
            cfg = JellyConfig(lift_speed=counts)
            return jelly_metadata(drive_settings(cfg))["lift_speed_m_s"]

        self.assertEqual(lift(650), "0.0367")
        self.assertEqual(lift(325), "0.0184")
        self.assertEqual(lift(2000), "0.0367")
        self.assertEqual(lift(0), "0.0000")
        self.assertEqual(
            jelly_metadata(drive_settings(JellyConfig()))["lift_speed_m_s"], "0.0367"
        )

    def _drive(
        self,
        odom: XDriveOdometry,
        angles: np.ndarray,
        t: float,
        vx: float,
        vy: float,
        wz: float,
        seconds: float,
    ) -> tuple[np.ndarray, float]:
        """Integrate a constant body velocity into motor angles at 50 Hz."""
        signs = np.array([WHEEL_SIGNS[i] for i in (1, 2, 3, 4)])
        motor_speed = np.array(wheel_rims(vx, vy, wz)) / WHEEL_RADIUS_M * signs
        for _ in range(round(seconds * 50)):
            t += 0.02
            angles = angles + motor_speed * 0.02
            odom.update(t, angles, motor_speed)
        return angles, t

    def test_forward_and_inverse_wheel_maps_agree(self) -> None:
        vx, vy, wz, slip = body_twist(wheel_rims(0.3, -0.2, 0.7))
        self.assertAlmostEqual(vx, 0.3)
        self.assertAlmostEqual(vy, -0.2)
        self.assertAlmostEqual(wz, 0.7)
        self.assertAlmostEqual(slip, 0.0)

    def test_matches_the_drive_mix_direction(self) -> None:
        # A forward command spins every motor in the direction mix() asks for.
        from almond_axol.robot.jelly import mix

        command = mix(1.0, 0.0, 0.0, max_speed=10.0, turn_scale=1.0)
        odom = XDriveOdometry(WHEEL_SIGNS)
        vx, vy, wz = odom.command_twist(command)
        self.assertGreater(vx, 0.0)
        self.assertAlmostEqual(vy, 0.0)
        self.assertAlmostEqual(wz, 0.0)
        vx, vy, wz = odom.command_twist(mix(0.0, 0.0, 1.0, 10.0, 1.0))
        self.assertGreater(wz, 0.0)  # +wz is counter-clockwise
        self.assertAlmostEqual(vx, 0.0)

    def test_drive_then_turn_differs_from_turn_then_drive(self) -> None:
        a = XDriveOdometry(WHEEL_SIGNS)
        angles, t = np.zeros(4), 0.0
        a.update(t, angles, np.zeros(4))
        angles, t = self._drive(a, angles, t, 0.5, 0.0, 0.0, 2.0)
        angles, t = self._drive(a, angles, t, 0.0, 0.0, math.pi / 4, 2.0)
        self.assertAlmostEqual(a.x, 1.0, places=6)
        self.assertAlmostEqual(a.y, 0.0, places=6)
        self.assertAlmostEqual(a.yaw, math.pi / 2, places=6)

        b = XDriveOdometry(WHEEL_SIGNS)
        angles, t = np.zeros(4), 0.0
        b.update(t, angles, np.zeros(4))
        angles, t = self._drive(b, angles, t, 0.0, 0.0, math.pi / 4, 2.0)
        angles, t = self._drive(b, angles, t, 0.5, 0.0, 0.0, 2.0)
        self.assertAlmostEqual(b.x, 0.0, places=6)
        self.assertAlmostEqual(b.y, 1.0, places=6)

    def test_driving_in_a_circle_tracks_the_arc(self) -> None:
        odom = XDriveOdometry(WHEEL_SIGNS)
        angles, t = np.zeros(4), 0.0
        odom.update(t, angles, np.zeros(4))
        # Turning at pi/8 rad/s with forward speed pi/8 m/s: a 1 m radius circle.
        angles, t = self._drive(odom, angles, t, math.pi / 8, 0.0, math.pi / 8, 8.0)
        # Half a circle: back on the y axis, 2 m to the left, facing back.
        self.assertAlmostEqual(odom.x, 0.0, places=3)
        self.assertAlmostEqual(odom.y, 2.0, places=3)
        self.assertAlmostEqual(abs(odom.yaw), math.pi, places=3)

    def test_rejects_an_impossible_jump(self) -> None:
        odom = XDriveOdometry(WHEEL_SIGNS)
        odom.update(0.0, np.zeros(4), np.zeros(4))
        odom.update(0.02, np.array([500.0, 0, 0, 0]), np.zeros(4))
        self.assertEqual((odom.x, odom.y, odom.yaw), (0.0, 0.0, 0.0))
        self.assertEqual(odom.rejected, 1)

    def test_geometry_comes_from_the_jelly_urdf(self) -> None:
        tree = UrdfTree.load(urdf_path(AxolModel.MOBILE))
        for i in (1, 2, 3, 4):
            x, y, z = tree.joints[f"wheel_{i}"].origin[:3, 3]
            self.assertAlmostEqual(abs(x), WHEEL_HALF_SPACING_M, places=3)
            self.assertAlmostEqual(abs(y), WHEEL_HALF_SPACING_M, places=3)
            self.assertAlmostEqual(z, WHEEL_RADIUS_M, places=3)


class RingTest(unittest.TestCase):
    def test_in_order_read_counts_overwritten_records(self) -> None:
        writer = SnapshotWriter(["a", "b"], ["c"], capacity=8)
        reader = SnapshotReader(writer.name, ["a", "b"], ["c"])
        try:
            rows, after, lost = reader.read_rows_since(0)
            self.assertEqual((len(rows), after, lost), (0, 0, 0))
            for i in range(5):
                writer.write({"a": i, "b": -i}, {"c": 10 * i}, float(i))
            rows, after, lost = reader.read_rows_since(0)
            self.assertEqual(rows[:, 0].tolist(), [0, 1, 2, 3, 4])
            self.assertEqual((after, lost), (5, 0))
            for i in range(5, 20):
                writer.write_values(float(i), [i, -i, 10 * i])
            rows, after, lost = reader.read_rows_since(after)
            self.assertEqual(rows[:, 0].tolist(), list(range(12, 20)))
            self.assertEqual(rows[-1, 1:4].tolist(), [19, -19, 190])
            self.assertEqual((after, lost), (20, 7))
        finally:
            reader.close()
            writer.close()

    def test_pack_tick_fills_every_column(self) -> None:
        pose = SimpleNamespace(
            position=SimpleNamespace(x=0.1, y=0.2, z=0.3),
            quaternion=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        frame = SimpleNamespace(
            seq=7,
            t_host=12.5,
            l_ee=pose,
            r_ee=pose,
            l_grip=0.25,
            r_grip=1.0,
            l_stick_x=0.0,
            l_stick_y=-1.0,
            r_stick_x=0.5,
            r_stick_y=0.0,
            l_lock=True,
            r_lock=False,
            l_stick_click=False,
            r_stick_click=True,
            reset=False,
            stow=False,
            l_tracked=True,
            r_tracked=True,
        )
        jelly = SimpleNamespace(
            wheel_sample=SimpleNamespace(
                positions=(1.0, 2.0, 3.0, 4.0), velocities=(0.1, 0.2, 0.3, 0.4), at=5.0
            ),
            wheel_speeds=[1.0, -1.0, 1.0, -1.0],
            has_wheels=True,
            lift_raised=0.5,
            parked=True,
            latest_command=(9, 4.0, 0.5, 0.0, -0.5, 1),
        )
        command = {f"left_{j.value}.pos": 0.1 for j in Joint}
        row = pack_tick(
            command,
            frame,
            jelly,
            perf_minus_monotonic=100.0,
            command_id=42,
            issue_t=12.25,
            arm_mode="gravity_compensation",
        )
        self.assertEqual(sorted(row), sorted(tick_ring_keys()))
        self.assertEqual(row["cmd.left_shoulder_1"], 0.1)
        self.assertTrue(math.isnan(row["cmd.right_shoulder_1"]))
        self.assertEqual(row["vr.seq"], 7.0)
        self.assertEqual(row["vr.l_lock"], 1.0)
        self.assertEqual(row["vr.r.pz"], 0.3)
        self.assertEqual(row["jelly.t"], 105.0)
        self.assertEqual(row["jelly.pos3"], 3.0)
        self.assertEqual(row["jelly.cmd2"], -1.0)
        self.assertEqual(row["jelly.lift"], 0.5)
        self.assertEqual((row["cmd.id"], row["cmd.issue_t"]), (42.0, 12.25))
        self.assertEqual(mode_name(row["cmd.arm_mode"]), "gravity_compensation")
        self.assertEqual(row["jelly.parked"], 1.0)
        self.assertEqual(row["jelly.cmd_id"], 9.0)
        self.assertEqual(row["jelly.cmd_t"], 104.0)
        self.assertEqual(row["jelly.cmd_lift"], 1.0)

        empty = pack_tick(None)
        self.assertEqual(mode_name(empty.pop("cmd.arm_mode")), "impedance")
        self.assertTrue(all(math.isnan(v) for v in empty.values()))

    def test_jelly_numbers_each_command(self) -> None:
        from almond_axol.robot.jelly import UP, Jelly, JellyConfig

        jelly = Jelly(JellyConfig())
        self.assertIsNone(jelly.latest_command)
        jelly.set_command(0.5, 0.0, -0.25, UP)
        self.assertEqual(jelly.latest_command[0], 1)
        self.assertEqual(jelly.latest_command[2:], (0.5, 0.0, -0.25, UP))
        with self.assertRaises(ValueError):
            jelly.set_command(float("nan"), 0.0, 0.0)
        # A rejected command still counts, as the stop it became.
        self.assertEqual(jelly.latest_command[0], 2)
        self.assertEqual(jelly.latest_command[2:], (0.0, 0.0, 0.0, 0))


class StreamGapsTest(unittest.TestCase):
    def test_a_pause_counts_once_with_the_time_it_added(self) -> None:
        gaps = StreamGaps(0.01)
        for t in [0.0, 0.01, 0.02, 0.03, 0.25, 0.26, 0.27]:
            gaps.add(t)
        self.assertEqual(gaps.stalls, 1)
        self.assertAlmostEqual(gaps.stalled_s, 0.21)
        self.assertAlmostEqual(gaps.longest_s, 0.22)

    def test_jitter_under_three_periods_is_not_a_pause(self) -> None:
        gaps = StreamGaps(0.01)
        for t in [0.0, 0.02, 0.025, 0.054, 0.06]:
            gaps.add(t)
        self.assertEqual(gaps.stalls, 0)
        self.assertAlmostEqual(gaps.longest_s, 0.029)

    def test_out_of_order_and_missing_times_are_ignored(self) -> None:
        gaps = StreamGaps(0.01)
        for t in [1.0, 0.5, float("nan"), 1.01]:
            gaps.add(t)
        self.assertEqual(gaps.stalls, 0)
        self.assertAlmostEqual(gaps.longest_s, 0.01)


class NalTest(unittest.TestCase):
    def test_h265_keyframes_and_coded_slices(self) -> None:
        vps = b"\x00\x00\x00\x01\x40\x01\x0c"  # VPS, type 32
        idr = b"\x00\x00\x01\x26\x01\xaa"  # IDR_W_RADL, type 19
        trail = b"\x00\x00\x01\x02\x01\xbb"  # TRAIL_R, type 1
        self.assertTrue(au_is_keyframe(vps + idr, "h265"))
        self.assertTrue(au_has_coded_slice(vps + idr, "h265"))
        self.assertFalse(au_is_keyframe(trail, "h265"))
        self.assertTrue(au_has_coded_slice(trail, "h265"))
        self.assertFalse(au_has_coded_slice(vps, "h265"))
        # The same bytes read as H.264 mean something else entirely.
        self.assertFalse(au_is_keyframe(vps + idr, "h264"))

    def test_relay_encodes_h265_for_mcap(self) -> None:
        from almond_axol.video.gst_zed import _dataset_enc_shmsink

        branch = _dataset_enc_shmsink("/tmp/c.sock", 1920, 1200, 60, "dsenc", "h265")
        self.assertIn("nvv4l2h265enc name=dsenc", branch)
        self.assertIn("video/x-h265,stream-format=byte-stream,alignment=au", branch)
        self.assertIn("iframeinterval=1", branch)
        self.assertIn("bitrate=40000000", branch)
        self.assertNotIn("h264", branch)

    def test_reader_parses_h265(self) -> None:
        from almond_axol.video.shm_frames import EncodedAuReader

        gst = mock.Mock()
        with mock.patch(
            "almond_axol.video.gst_zed._require_gst", return_value=(gst, None)
        ):
            EncodedAuReader(
                "/tmp/c.sock", 960, 600, 60, pts_perf_offset_s=0.0, codec="h265"
            )
        pipeline = gst.parse_launch.call_args.args[0]
        self.assertIn("video/x-h265", pipeline)
        self.assertIn("h265parse", pipeline)


class SceneTest(unittest.TestCase):
    def test_camera_names(self) -> None:
        self.assertEqual(camera_topic("overhead", "right"), "/head/right")
        self.assertEqual(camera_topic("left_arm", None), "/wrist/left")
        self.assertEqual(
            camera_frame_id("right_arm", None), "right_wrist_camera_optical"
        )
        self.assertEqual(
            camera_frame_id("overhead", "left"), "head_camera_left_optical"
        )
        self.assertEqual(camera_topic("side", None), "/side")

    def test_classic_robots_record_with_camera_frames(self) -> None:
        from almond_axol.constants import camera_urdf_path
        from almond_axol.recording.mcap.urdf_tree import UrdfTree

        # The classic model has no camera frames, so its episodes use the
        # standalone model: the same arms, with the head and wrist cameras.
        self.assertEqual(
            camera_urdf_path(AxolModel.CLASSIC), urdf_path(AxolModel.STANDALONE)
        )
        self.assertEqual(
            camera_urdf_path(AxolModel.MOBILE, gripper="parcel_v1"),
            urdf_path(AxolModel.MOBILE, gripper="parcel_v1"),
        )
        self.assertEqual(
            camera_urdf_path(AxolModel.OX_CART, gripper="parcel_v1"),
            urdf_path(AxolModel.OX_CART),
        )
        tree = UrdfTree.load(camera_urdf_path(AxolModel.CLASSIC))
        for link in (
            "head_camera_left_optical",
            "left_wrist_camera_optical",
            "right_wrist_camera_optical",
        ):
            self.assertTrue(tree.has_link(link), link)

    def test_factory_stereo_replaces_the_cad_right_eye(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / f"SN{HEAD_SERIAL}.conf").write_text(HEAD_CONF)
            cameras = {
                src: CameraSource.from_meta(
                    src, _meta("overhead", eye, HEAD_SERIAL, True)
                )
                for src, eye in (("overhead_left", "left"), ("overhead_right", "right"))
            }
            scene = Scene.build(
                urdf_path(AxolModel.MOBILE),
                has_gripper=True,
                jelly_wheels=True,
                jelly_lift=True,
                cameras=cameras,
                calibration_dir=Path(directory),
            )
        static = {child: (parent, t) for parent, child, t in scene.static_transforms()}
        left_parent, left = static["head_camera_left_optical"]
        right_parent, right = static["head_camera_right_optical"]
        self.assertEqual(left_parent, right_parent)
        baseline = np.linalg.inv(left) @ right
        np.testing.assert_allclose(
            baseline[:3, 3], [0.05012, 0.00008, -0.00015], atol=1e-9
        )
        self.assertIn("ZED factory", scene.stereo_source)
        # Measured joints are never also published as static.
        self.assertNotIn("lift", static.values())
        self.assertNotIn("lift_stage", static)
        self.assertNotIn("jelly", static)


class SessionTest(unittest.TestCase):
    """The recorder's capture and save path, with fake camera readers."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "episodes"
        calib = Path(self._tmp.name) / "calib"
        calib.mkdir()
        (calib / f"SN{HEAD_SERIAL}.conf").write_text(HEAD_CONF)
        (calib / f"SN{LEFT_WRIST_SERIAL}.conf").write_text(FISHEYE_CONF)
        raw_meta = {
            "overhead_left": _meta("overhead", "left", HEAD_SERIAL, True),
            "overhead_right": _meta("overhead", "right", HEAD_SERIAL, True),
            "left_arm": _meta("left_arm", None, LEFT_WRIST_SERIAL, False),
            "right_arm": _meta("right_arm", None, RIGHT_WRIST_SERIAL, False),
        }
        cameras = {src: CameraSource.from_meta(src, m) for src, m in raw_meta.items()}
        self.scene = Scene.build(
            urdf_path(AxolModel.MOBILE),
            has_gripper=True,
            jelly_wheels=True,
            jelly_lift=True,
            cameras=cameras,
            calibration_dir=calib,
        )
        self.tick_writer = SnapshotWriter(
            tick_ring_keys(), [], capacity=TICK_RING_CAPACITY
        )
        self.joint_writer = SnapshotWriter(
            joint_ring_keys(), [], capacity=JOINT_RING_CAPACITY
        )
        self.readers = {src: _FakeReader() for src in raw_meta}
        self.session = McapSession(
            {
                "dataset_root": str(self.root),
                "operator": "Sam",
                "robot_serial": "HUB123",
                "robot_model": "mobile",
                "software_version": "9.9.9",
                "arm_disengage_timeout_s": 0.5,
                "arm_holdover_s": 0.08,
                "wheel_signs": dict(WHEEL_SIGNS),
                "topic_names": getattr(self, "topic_names", {}),
                "camera_calibration_path": str(
                    Path(self._tmp.name) / "camera_calibration.json"
                ),
            },
            cameras=self.readers,
            scene=self.scene,
            tick_reader=SnapshotReader(self.tick_writer.name, tick_ring_keys(), []),
            joint_reader=SnapshotReader(self.joint_writer.name, joint_ring_keys(), []),
        )

    def tearDown(self) -> None:
        self.session.close()
        self.tick_writer.close()
        self.joint_writer.close()
        self._tmp.cleanup()

    def _record(self, start: float) -> None:
        """Feed 0.5 s of cameras (one dropped frame), joints, ticks and wheels."""
        n = 2 * len(Joint)
        for i in range(120):  # 240 Hz
            t = start + i / 240
            positions = np.full(n, 0.01 * i)
            # The core applies each 120 Hz command (seqs 2k+1 left, 2k+2
            # right, sent at start + k/120 + 0.5 ms) 2 ms after it is sent;
            # until the first, nothing has been applied.
            k = math.floor((t - start - 0.0025) * 120)
            applied = (
                [np.nan] * 4
                if k < 0
                else [
                    2 * k + 1,
                    start + k / 120 + 0.0025,
                    2 * k + 2,
                    start + k / 120 + 0.0025,
                ]
            )
            self.joint_writer.write_values(
                t,
                np.concatenate([positions, np.ones(n), np.full(n, 2.0), applied]),
            )
        frame = SimpleNamespace(
            seq=0,
            t_host=None,
            l_ee=SimpleNamespace(
                position=SimpleNamespace(x=0.1, y=0.2, z=0.3),
                quaternion=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
            r_ee=SimpleNamespace(
                position=SimpleNamespace(x=-0.1, y=0.2, z=0.3),
                quaternion=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
            l_grip=1.0,
            r_grip=0.5,
        )
        signs = np.array([WHEEL_SIGNS[i] for i in (1, 2, 3, 4)])
        speed = np.array(wheel_rims(0.2, 0.0, 0.0)) / WHEEL_RADIUS_M * signs
        command = {f"{s}_{j.value}.pos": 0.05 for s in ("left", "right") for j in Joint}
        for i in range(60):  # 120 Hz
            t = start + i / 120
            frame.seq = i // 2  # the headset sends at half the tick rate
            wheel_t = start + (i // 3) * 0.025
            jelly = SimpleNamespace(
                wheel_sample=SimpleNamespace(
                    positions=tuple(speed * (wheel_t - start) + 7.0),
                    velocities=tuple(speed),
                    at=wheel_t,
                ),
                wheel_speeds=list(speed),
                has_wheels=True,
                lift_raised=1.0,
                parked=False,
                # Jelly gets a new command every other tick.
                latest_command=(100 + i // 2, start + (i // 2) / 60, 0.2, 0.0, 0.0, 0),
            )
            self.tick_writer.write(
                pack_tick(
                    command,
                    frame,
                    jelly,
                    # Tens of ns of clock-offset wobble per tick, as two clock
                    # reads give: still one message per wheel sample.
                    perf_minus_monotonic=(i % 3) * 3e-8,
                    command_id=1000 + i,
                    issue_t=t + 0.0005,
                    arm_mode="impedance",
                    target_seqs=(2 * i + 1, 2 * i + 2),
                    # The head reads at 60 Hz here, so each reading and
                    # setpoint is seen by two ticks.
                    head=SimpleNamespace(
                        running=True,
                        sample=HeadSample(
                            pan=0.01 * (i // 2), tilt=-0.1, at=start + (i // 2) / 60
                        ),
                        latest_command=HeadCommand(
                            i // 2 + 1, start + (i // 2) / 60, 0.2, -0.1
                        ),
                    ),
                ),
                {},
                t,
            )
        for src, reader in self.readers.items():
            for i in range(30):
                if src == "left_arm" and i == 10:
                    continue  # a dropped exposure stays a gap
                reader.queue.append((_au(i), start + 0.002 + i / 60, 0.0))

    def _joint_row(self, t: float) -> None:
        n = 2 * len(Joint)
        self.joint_writer.write_values(
            t, np.concatenate([np.zeros(n), np.zeros(n), np.zeros(n), [np.nan] * 4])
        )

    def test_joint_rows_are_written_in_batches(self) -> None:
        with mock.patch.object(McapSession, "_capture_loop", lambda self: None):
            self.session.start("batches")
        episode = self.session.episode
        start = time.perf_counter()
        for i in range(10):
            self._joint_row(start + i / 240)
        self.session._pump()
        self.assertEqual(episode.joint_samples, 0)  # less than a batch
        for i in range(10, 30):
            self._joint_row(start + i / 240)
        self.session._pump()
        self.assertEqual(episode.joint_samples, 30)
        for i in range(30, 35):
            self._joint_row(start + i / 240)
        self.session._pump(final=True)
        self.assertEqual(episode.joint_samples, 35)

    def test_rows_taken_while_paused_are_dropped_by_their_time(self) -> None:
        with mock.patch.object(McapSession, "_capture_loop", lambda self: None):
            self.session.start("pause")
        self._joint_row(time.perf_counter())
        self.session.pause()
        self._joint_row(time.perf_counter())
        self.session.resume()
        self._joint_row(time.perf_counter())
        # Read after the resume: the paused row is still left out.
        self.session._pump(final=True)
        self.assertEqual(self.session.episode.joint_samples, 2)

    def test_episode_records_every_topic_once_per_sample(self) -> None:
        self.session.start("pick the cup")
        start = time.perf_counter()
        self._record(start)
        deadline = time.monotonic() + 5.0
        while self.session.frame_count() < 29 and time.monotonic() < deadline:
            time.sleep(0.01)
        frames, error = self.session.stop_capture(trim_after=start + 0.4)
        self.assertIsNone(error)
        self.assertEqual(frames, 29)
        self.assertEqual(self.session.save("failure", {}), 1)
        self.assertEqual(episode_indices(self.root), [0])
        path = self.root / "episode_000000.mcap"
        self.assertTrue(path.exists())
        self.assertEqual(list(self.root.glob("*.partial")), [])

        by_topic: dict[str, list] = {}
        for msg in read_ros2_messages(str(path)):
            by_topic.setdefault(msg.channel.topic, []).append(msg)

        for topic in (
            "/head/left/video",
            "/head/right/video",
            "/wrist/left/video",
            "/wrist/right/video",
        ):
            self.assertIn(topic, by_topic)
        self.assertEqual(len(by_topic["/head/left/video"]), 30)
        self.assertEqual(len(by_topic["/wrist/left/video"]), 29)
        # Each frame at its own exposure time, nothing repeated.
        stamps = [m.log_time_ns for m in by_topic["/wrist/left/video"]]
        self.assertEqual(len(set(stamps)), len(stamps))
        gaps = np.diff(stamps) / 1e9
        self.assertAlmostEqual(gaps.max(), 2 / 60, places=6)
        video = by_topic["/head/right/video"][0].ros_msg
        self.assertEqual(video.format, "h265")
        self.assertEqual(video.frame_id, "head_camera_right_optical")
        self.assertEqual(video.data, _au(0))

        info = by_topic["/head/left/camera_info"][0].ros_msg
        self.assertEqual((info.width, info.height), (960, 600))
        self.assertEqual(info.distortion_model, "plumb_bob")
        wrist = by_topic["/wrist/left/camera_info"][0].ros_msg
        self.assertEqual(wrist.distortion_model, "equidistant")
        self.assertEqual(len(wrist.d), 4)
        # No calibration file for the right wrist: no camera info, but video.
        self.assertNotIn("/wrist/right/camera_info", by_topic)
        self.assertEqual(
            len(by_topic["/head/left/camera_info"]), len(by_topic["/head/left/video"])
        )

        joints = by_topic["/joint_states"]
        self.assertEqual(len(joints), 120)
        self.assertEqual(joints[0].ros_msg.name[:2], ["left_s1_0", "left_s2_0"])
        self.assertIn("right_gripper", joints[0].ros_msg.name)
        self.assertEqual(len(joints[0].ros_msg.velocity), 16)
        commands = by_topic["/joint_command"]
        infos = [m.ros_msg for m in by_topic["/joint_command/info"]]
        self.assertEqual(len(commands), 60)
        self.assertEqual(commands[0].ros_msg.position[0], 0.05)
        self.assertEqual([c.command_id for c in infos], list(range(1000, 1060)))
        # Each info message shares its command's stamp: the issue time.
        self.assertEqual(
            [m.log_time_ns for m in commands],
            [m.log_time_ns for m in by_topic["/joint_command/info"]],
        )
        first = infos[0]
        self.assertEqual(
            commands[0].log_time_ns,
            first.issue_timestamp.sec * 10**9 + first.issue_timestamp.nanosec,
        )
        self.assertEqual(first.name, commands[0].ros_msg.name)
        self.assertEqual(first.name[7], "left_gripper")
        self.assertEqual(first.target_device_id[0], "left_arm")
        self.assertEqual(first.target_device_id[7], "left_gripper")
        self.assertEqual(first.control_mode[0], "impedance")
        self.assertEqual(first.control_mode[7], "position_force")

        # Applied 2 ms after it was sent (issue is 0.5 ms after the tick).
        def ns(t) -> int:
            return t.sec * 10**9 + t.nanosec

        for info in infos:
            delay = ns(info.application_timestamp[0]) - ns(info.issue_timestamp)
            self.assertAlmostEqual(delay / 1e6, 2.0, delta=0.01)
            self.assertEqual(
                info.application_timestamp[0], info.application_timestamp[7]
            )
        self.assertEqual(len(infos[0].application_timestamp), len(infos[0].name))
        base = [m.ros_msg for m in by_topic["/base/command"]]
        self.assertEqual([b.command_id for b in base], list(range(100, 130)))
        self.assertEqual((base[0].control_mode, base[0].vx), ("velocity", 0.2))
        self.assertEqual(len(by_topic["/ee_pose/left"]), 120)
        self.assertEqual(len(by_topic["/ee_target/right"]), 60)
        self.assertEqual(by_topic["/ee_pose/left"][0].ros_msg.header.frame_id, "root")
        # /ee_pose is the TCP: the gripper mount plus the SDK's tool offset.
        state = joints[-1].ros_msg
        q = dict(zip(state.name, state.position))
        expected = self.scene.tree.fk("root", "left_gripper", q)
        expected[:3, 3] += expected[:3, :3] @ np.asarray(GRIPPER_TIP_OFFSET)
        pose = by_topic["/ee_pose/left"][-1].ros_msg.pose
        np.testing.assert_allclose(
            [pose.position.x, pose.position.y, pose.position.z],
            expected[:3, 3],
            atol=1e-9,
        )
        # One message per headset frame, not per tick.
        self.assertEqual(len(by_topic["/teleop/left/pose"]), 30)
        self.assertEqual(len(by_topic["/teleop/joy"]), 30)

        head = by_topic["/head/joint_states"]
        self.assertEqual(len(head), 30)  # one per distinct reading
        self.assertEqual(head[0].ros_msg.name, ["head_pan_0", "head_tilt_0"])
        self.assertAlmostEqual(head[-1].ros_msg.position[0], 0.29)
        targets = by_topic["/head/joint_command"]
        self.assertEqual(len(targets), 30)
        self.assertEqual(list(targets[0].ros_msg.position), [0.2, -0.1])

        wheels = by_topic["/base/wheel_states"]
        self.assertEqual(len(wheels), 20)  # one per distinct wheel sample
        self.assertEqual(wheels[0].ros_msg.position, [0.0, 0.0, 0.0, 0.0])
        odom = by_topic["/base/odom"][-1].ros_msg
        self.assertEqual(
            (odom.header.frame_id, odom.child_frame_id), ("world", "jelly")
        )
        self.assertAlmostEqual(odom.twist.twist.linear.x, 0.2, places=6)
        first_pose = by_topic["/base/odom"][0].ros_msg.pose.pose.position
        self.assertAlmostEqual(
            odom.pose.pose.position.x - first_pose.x, 0.2 * 0.475, places=6
        )
        self.assertEqual(by_topic["/base/lift"][0].ros_msg.position, [0.0])
        self.assertEqual(len(by_topic["/base/cmd_vel"]), 1)

        tf_children = {
            t.child_frame_id for m in by_topic["/tf"] for t in m.ros_msg.transforms
        }
        self.assertTrue({"left_s2", "left_finger_1", "jelly", "root"} <= tf_children)
        static = by_topic["/tf_static"][0].ros_msg.transforms
        static_children = {t.child_frame_id for t in static}
        self.assertIn("left_wrist_camera_optical", static_children)
        self.assertIn("head_camera_right_optical", static_children)
        self.assertFalse(tf_children & static_children)
        self.assertIn("<robot", by_topic["/robot_description"][0].ros_msg.data)

        with path.open("rb") as f:
            metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(metadata["episode"]["task"], "pick the cup")
        self.assertEqual(metadata["episode"]["operator"], "Sam")
        self.assertEqual(metadata["episode"]["outcome"], "failure")
        self.assertNotEqual(metadata["episode"]["end_gesture_time"], "")
        self.assertEqual(metadata["robot"]["serial"], "HUB123")
        self.assertEqual(metadata["robot"]["software_version"], "9.9.9")
        # The finger travel that turns the 0-1 opening into metres.
        self.assertNotEqual(metadata["robot"]["finger_open_m"], "")
        self.assertNotIn("jelly", metadata)  # no drive settings passed
        self.assertEqual(metadata["recording"]["video_codec"], "h265")
        self.assertEqual(metadata["recording"]["wrist_left.frames"], "29")
        self.assertEqual(metadata["recording"]["wrist_left.gaps"], "1")
        self.assertEqual(metadata["recording"]["wrist_left.missing_frames"], "1")
        self.assertEqual(metadata["recording"]["joint_samples"], "120")
        self.assertEqual(metadata["recording"]["joint_stalls"], "0")
        self.assertEqual(metadata["recording"]["control_stalls"], "0")
        # What the arms do when commands stop.
        self.assertEqual(metadata["recording"]["arm_disengage_timeout_s"], "0.5")
        self.assertEqual(metadata["recording"]["arm_holdover_s"], "0.08")
        self.assertEqual(metadata["recording"]["ee_frames"], "left_tcp,right_tcp")
        self.assertEqual(metadata["recording"]["commands_applied"], "60")
        self.assertEqual(
            metadata["recording"]["commands_without_application_time"], "0"
        )
        self.assertNotIn("calibration_passed", metadata["calibration"])
        self.assertEqual(metadata["calibration"]["calibration_status"], "uncalibrated")
        self.assertEqual(metadata["calibration"]["calibration_id"], "")
        self.assertIn(
            "no camera calibration", metadata["calibration"]["calibration_problem"]
        )
        self.assertEqual(len(metadata["calibration"]["intrinsics_id"]), 16)
        self.assertNotEqual(metadata["calibration"]["intrinsics_date"], "")
        self.assertIn(
            "head_camera_right_optical=zed_factory",
            metadata["calibration"]["tf_sources"],
        )
        self.assertEqual(len(metadata["episode"]["uuid"]), 36)
        self.assertEqual(metadata["calibration"]["wrist_right.file"], "missing")

        from almond_axol.recording.mcap.check import check

        results = {r.item: r for r in check(path)}
        for item in (
            "/head/left/video codec",
            "/head/left/video keyframes",
            "/wrist/left/video timestamps",
            "/wrist/left/video repeats",
            "TF to left_wrist_camera_optical",
            "TF to head_camera_right_optical",
            "head stereo",
            "/base/odom",
            "/joint_command",
            "/joint_command/info",
            "/wrist/left/camera_info",
            "episode.operator",
        ):
            self.assertEqual(results[item].status, "PASS", (item, results[item]))
        # 120 samples over half a second is 240 Hz.
        self.assertEqual(results["/joint_states"].status, "PASS")
        self.assertEqual(results["/wrist/right/camera_info"].status, "WARN")
        # The left wrist dropped a frame; the others didn't.
        self.assertEqual(results["/head/left/video rate"].status, "PASS")
        rate = results["/wrist/left/video rate"]
        self.assertEqual(rate.status, "WARN")
        self.assertIn("1 missing frames", rate.detail)
        # Without a camera calibration file the mounts are CAD: a warning.
        self.assertEqual(results["calibration"].status, "WARN")
        for item in ("/tf_static", "/tf_static rotations", "TF children", "TF root"):
            self.assertEqual(results[item].status, "PASS", (item, results[item]))
        self.assertFalse([r for r in results.values() if r.status == "FAIL"])

    def _record_and_check(
        self,
        keep: set[str],
        extra: tuple[str, bytes] | None = None,
        keyframe_every: int = 1,
    ) -> dict:
        from almond_axol.recording.mcap.check import check

        self.session.start("task")
        start = time.perf_counter()
        self._record(start)
        for src, reader in self.readers.items():
            if src not in keep:
                reader.queue.clear()
            elif keyframe_every > 1:
                # Predictive frames between keyframes, as with a longer MCAP
                # keyframe interval.
                for k, (au, t, recv) in enumerate(list(reader.queue)):
                    if k % keyframe_every:
                        reader.queue[k] = (_TRAIL + au[6:], t, recv)
        if extra is not None:
            self.readers[extra[0]].queue.append((extra[1], start + 5.0, 0.0))
        time.sleep(0.05)
        self.session.stop_capture()
        self.session.save(None, {})
        return {r.item: r for r in check(self.root / "episode_000000.mcap")}

    def test_head_imu_samples_are_recorded_during_the_take(self) -> None:
        import socket as socketlib

        from almond_axol.recording.mcap.check import check
        from almond_axol.recording.mcap.imu import PACKET, ImuReceiver

        path = str(Path(self._tmp.name) / "imu.sock")
        self.session.imus = {
            "/head/imu": (ImuReceiver(path), "head_camera_left_optical")
        }
        sender = socketlib.socket(socketlib.AF_UNIX, socketlib.SOCK_DGRAM)
        wall_minus_perf = time.time() - time.perf_counter()

        def send(perf: float) -> None:
            ts = int((perf + wall_minus_perf) * 1e9)
            sender.sendto(PACKET.pack(b"AXIM", 1, ts, 0, -9.8, 0, 0, 0, 10, 30), path)

        send(time.perf_counter() - 0.5)  # before the take: not recorded
        time.sleep(0.05)
        self.session.start("task")
        start = time.perf_counter()
        self._record(start)
        for i in range(100):  # 0.5 s at 200 Hz
            send(start + 0.001 + i * 0.005)
        deadline = time.monotonic() + 3.0
        while (
            self.session.episode.imu_samples.get("/head/imu", 0) < 100
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        sender.close()
        self.session.stop_capture()
        self.session.save(None, {})
        episode = self.root / "episode_000000.mcap"
        imu = [
            m
            for m in read_ros2_messages(str(episode))
            if m.channel.topic == "/head/imu"
        ]
        self.assertEqual(len(imu), 100)
        self.assertAlmostEqual(imu[0].ros_msg.angular_velocity.z, math.radians(10), 6)
        with episode.open("rb") as f:
            metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(metadata["recording"]["head_imu.samples"], "100")
        results = {r.item: r for r in check(episode)}
        self.assertEqual(results["/head/imu"].status, "PASS")
        self.assertIn("200 Hz", results["/head/imu"].detail)

    def test_failures_number_like_saves(self) -> None:
        """A discard kept as a failure takes the next number; a deleted one doesn't."""

        def take(outcome: str | None, keep: bool = True) -> None:
            self.session.start("task")
            self._record(time.perf_counter())
            time.sleep(0.05)
            self.session.stop_capture()
            if keep:
                self.session.save(outcome, {})
            else:
                self.session.cancel()

        take(None)  # a save: the collector leaves the outcome unset
        take("failure")  # an operator discard, kept
        take(None, keep=False)  # an automatic rejection
        take("success")
        self.assertEqual(episode_indices(self.root), [0, 1, 2])
        self.assertEqual(self.session.episode_count, 3)
        self.assertEqual(list(self.root.glob("*.partial")), [])
        outcomes = []
        for index in range(3):
            with (self.root / f"episode_{index:06d}.mcap").open("rb") as f:
                metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
            self.assertEqual(metadata["episode"]["index"], str(index))
            outcomes.append(metadata["episode"]["outcome"])
        self.assertEqual(outcomes, ["success", "failure", "success"])

    def test_episode_metadata_adds_to_the_session_pairs(self) -> None:
        self.session.config["episode_metadata"] = {"site": "lab-2", "object": "cup"}
        self.session.start("task")
        self._record(time.perf_counter())
        time.sleep(0.05)
        self.session.stop_capture()
        self.session.save(None, {}, {"object": "mug", "note": "dropped once"})
        path = self.root / "episode_000000.mcap"
        with path.open("rb") as f:
            metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(
            metadata["custom"],
            {"site": "lab-2", "object": "mug", "note": "dropped once"},
        )

    def test_jelly_drive_settings_are_recorded(self) -> None:
        self.session.config["jelly_drive"] = drive_settings(
            JellyConfig(max_speed=10.0, imu=True)
        )
        self._record_and_check(set(self.readers))
        path = self.root / "episode_000000.mcap"
        with path.open("rb") as f:
            metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        jelly = metadata["jelly"]
        self.assertEqual(jelly["max_wheel_speed_rad_s"], "10.0")
        self.assertEqual(jelly["deadzone"], "0.15")
        self.assertEqual(jelly["stick_expo"], "0.6")
        self.assertEqual(jelly["slew_per_s"], "0.25")
        self.assertEqual(jelly["heading_hold"], "on")
        self.assertEqual(jelly["lift_stick_threshold"], "0.5")
        # What Jelly's wheel motors and lift do when commands stop.
        self.assertEqual(jelly["wheel_motor_timeout_s"], "0.2")
        self.assertEqual(jelly["lift_controller_timeout_s"], "0.3")
        self.assertEqual(jelly["full_speed_m_s"], "0.8980")
        self.assertEqual(jelly["full_turn_rad_s"], "2.0807")
        self.assertEqual(jelly["lift_speed_m_s"], "0.0367")

    def test_renamed_topics_are_written_and_checked(self) -> None:
        self.session.topic_names = {
            "/head/left/video": "/cameras/head_left/compressed",
            "/joint_states": "/robot/joints",
        }
        results = self._record_and_check(set(self.readers))
        path = self.root / "episode_000000.mcap"
        topics = {m.channel.topic for m in read_ros2_messages(str(path))}
        self.assertIn("/cameras/head_left/compressed", topics)
        self.assertIn("/robot/joints", topics)
        self.assertNotIn("/head/left/video", topics)
        self.assertNotIn("/joint_states", topics)
        self.assertIn("/head/right/video", topics)
        with path.open("rb") as f:
            metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(
            metadata["recording"]["topic_names"],
            "/head/left/video=/cameras/head_left/compressed, /joint_states=/robot/joints",
        )
        self.assertEqual(
            metadata["recording"]["head_left.topic"], "/cameras/head_left/compressed"
        )
        # The checker maps the names back and finds nothing wrong.
        self.assertEqual(results["/head/left/video keyframes"].status, "PASS")
        self.assertEqual(results["/joint_states"].status, "PASS")
        self.assertFalse(
            [r for r in results.values() if r.status == "FAIL"],
            [r for r in results.values() if r.status == "FAIL"],
        )

    def test_checker_accepts_any_camera_set(self) -> None:
        results = self._record_and_check({"left_arm"})
        self.assertEqual(results["cameras"].detail, "/wrist/left")
        self.assertFalse([r for r in results.values() if r.status == "FAIL"])
        self.assertNotIn("head stereo", results)

    def test_a_keyframe_interval_is_recorded_and_checked(self) -> None:
        for camera in self.scene.cameras.values():
            camera.keyframe_interval = 4
        results = self._record_and_check(set(self.readers), keyframe_every=4)
        self.assertEqual(results["/wrist/right/video keyframes"].status, "PASS")
        self.assertIn(
            "every 4 expected", results["/wrist/right/video keyframes"].detail
        )
        self.assertFalse([r for r in results.values() if r.status == "FAIL"])
        path = self.root / "episode_000000.mcap"
        with path.open("rb") as f:
            metadata = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(metadata["recording"]["keyframe_interval"], "4")
        self.assertEqual(metadata["recording"]["video_keyframes"], "every 4 frames")

    def test_keyframes_further_apart_than_the_interval_fail(self) -> None:
        for camera in self.scene.cameras.values():
            camera.keyframe_interval = 2
        results = self._record_and_check({"right_arm"}, keyframe_every=4)
        self.assertEqual(results["/wrist/right/video keyframes"].status, "FAIL")

    def test_checker_fails_a_predictive_frame(self) -> None:
        trail = b"\x00\x00\x01\x02\x01\xbb"  # an H.265 TRAIL_R picture
        results = self._record_and_check({"right_arm"}, ("right_arm", trail))
        self.assertEqual(results["/wrist/right/video keyframes"].status, "FAIL")

    def test_a_command_the_core_never_applies_is_written_as_unknown(self) -> None:
        self.session.start("task")
        start = time.perf_counter()
        command = {f"{s}_{j.value}.pos": 0.0 for s in ("left", "right") for j in Joint}
        for i in range(2):
            self.tick_writer.write(
                pack_tick(
                    command,
                    command_id=i + 1,
                    issue_t=start + i,
                    target_seqs=(10 + i, 20 + i),
                ),
                {},
                start + i,
            )
        # Only the first command's targets are applied; the second is
        # superseded (or rejected) and never reported.
        n = 2 * len(Joint)
        self.joint_writer.write_values(
            start + 0.01,
            np.concatenate([np.zeros(3 * n), [10, start + 0.002, 20, start + 0.003]]),
        )
        time.sleep(0.05)
        self.session.stop_capture()
        self.session.save(None, {})
        path = self.root / "episode_000000.mcap"
        infos = [
            m.ros_msg
            for m in read_ros2_messages(str(path))
            if m.channel.topic == "/joint_command/info"
        ]
        self.assertEqual([i.command_id for i in infos], [1, 2])
        left, right = (
            infos[0].application_timestamp[0],
            infos[0].application_timestamp[8],
        )
        self.assertGreater(left.sec, 0)
        self.assertGreater(right.sec, 0)
        self.assertNotEqual(left, right)
        self.assertTrue(
            all(t.sec == 0 and t.nanosec == 0 for t in infos[1].application_timestamp)
        )

    def test_samples_before_the_start_are_not_recorded(self) -> None:
        n = len(joint_ring_keys())
        self.joint_writer.write_values(0.5, np.zeros(n))
        self.readers["left_arm"].queue.append((_au(99), 0.5, 0.0))
        self.session.start("task")
        self.session.stop_capture()
        self.session.save(None, {})
        path = self.root / "episode_000000.mcap"
        topics = {m.channel.topic for m in read_ros2_messages(str(path))}
        self.assertNotIn("/joint_states", topics)
        self.assertNotIn("/wrist/left/video", topics)

    def test_cancel_leaves_no_file_and_numbering_continues(self) -> None:
        self.session.start("a")
        self.session.stop_capture()
        self.session.save(None, {})
        self.session.start("b")
        self.session.stop_capture()
        self.session.cancel()
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()), ["episode_000000.mcap"]
        )
        self.session.start("c")
        self.session.stop_capture()
        self.assertEqual(self.session.save(None, {}), 2)
        self.assertEqual(episode_indices(self.root), [0, 1])

    def test_capture_error_refuses_the_save(self) -> None:
        self.session.start("a")

        def boom() -> list:
            raise RuntimeError("camera pipeline failed")

        self.readers["left_arm"].drain_aus = boom  # type: ignore[method-assign]
        deadline = time.monotonic() + 5.0
        while self.session.capture_error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        _frames, error = self.session.stop_capture()
        self.assertIn("camera pipeline failed", error or "")
        with self.assertRaises(RuntimeError):
            self.session.save(None, {})
        self.assertEqual(list(self.root.iterdir()), [])


class TopicNamesTest(unittest.TestCase):
    def test_parses_pairs_and_ignores_blank_and_identity(self) -> None:
        from almond_axol.recording.mcap.topics import parse_topic_names

        self.assertEqual(parse_topic_names(""), {})
        self.assertEqual(
            parse_topic_names(
                " /head/left/video = /cameras/head_left/compressed ,\n"
                "/joint_states=/robot/joints,, /tf=/tf"
            ),
            {
                "/head/left/video": "/cameras/head_left/compressed",
                "/joint_states": "/robot/joints",
            },
        )

    def test_rejects_malformed_pairs(self) -> None:
        from almond_axol.recording.mcap.topics import parse_topic_names

        for text in (
            "/joint_states",
            "/joint_states=",
            "joint_states=/a",
            "/joint_states=/a b",
            "/joint_states=/a/",
            "/joint_states=/a,/joint_states=/b",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_topic_names(text)

    def test_rejects_unknown_topics_and_clashes(self) -> None:
        from almond_axol.recording.mcap.topics import (
            default_topics,
            topic_names_problem,
        )

        available = default_topics(["/head/left", "/wrist/left"])
        self.assertIn("/head/left/camera_info", available)
        self.assertIsNone(
            topic_names_problem({"/head/left/video": "/cam/left"}, available)
        )
        problem = topic_names_problem({"/head/right/video": "/x"}, available)
        self.assertIn("no /head/right/video topic", problem or "")
        problem = topic_names_problem({"/joint_states": "/tf"}, available)
        self.assertIn("would both be named /tf", problem or "")
        # Swapping two names is fine.
        self.assertIsNone(
            topic_names_problem(
                {"/ee_pose/left": "/ee_pose/right", "/ee_pose/right": "/ee_pose/left"},
                available,
            )
        )

    def test_both_head_eyes_share_one_imu_topic(self) -> None:
        from almond_axol.recording.mcap.topics import (
            default_topics,
            topic_names_problem,
        )

        available = default_topics(
            ["/head/left", "/head/right"], ["/head/imu", "/head/imu"]
        )
        self.assertEqual(available.count("/head/imu"), 1)
        self.assertIsNone(topic_names_problem({}, available))


class CollectDataSetupTest(unittest.TestCase):
    def _cfg(self, **overrides):
        from almond_axol.cli.collect_data import CollectDataConfig

        cfg = CollectDataConfig(repo_id="me/data", task="t", format="mcap")
        for key, value in overrides.items():
            setattr(cfg, key, value)
        return cfg

    def test_refuses_mantis_and_lerobot_folders(self) -> None:
        from almond_axol.cli.collect_data import mcap_setup_problem

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            problem = mcap_setup_problem(
                self._cfg(mantis=True), dataset_root=root, dataset_resolution="SVGA"
            )
            self.assertIn("Axol only", problem or "")
            (root / "meta").mkdir()
            (root / "meta" / "info.json").write_text("{}")
            problem = mcap_setup_problem(
                self._cfg(), dataset_root=root, dataset_resolution="SVGA"
            )
            self.assertIn("LeRobot dataset", problem or "")

    def test_refuses_malformed_topic_names_before_hardware(self) -> None:
        from almond_axol.cli.collect_data import mcap_setup_problem

        with tempfile.TemporaryDirectory() as directory:
            problem = mcap_setup_problem(
                self._cfg(mcap_topics="/joint_states"),
                dataset_root=Path(directory),
                dataset_resolution="SVGA",
            )
        self.assertIn("default=new", problem or "")

    def test_refuses_a_keyframe_interval_out_of_range(self) -> None:
        from almond_axol.cli.collect_data import mcap_setup_problem

        with tempfile.TemporaryDirectory() as directory:
            for bad in (0, 601):
                problem = mcap_setup_problem(
                    self._cfg(mcap_keyframe_interval=bad),
                    dataset_root=Path(directory),
                    dataset_resolution="SVGA",
                )
                self.assertIn("from 1 to 600", problem or "")
            self.assertIsNone(
                mcap_setup_problem(
                    self._cfg(
                        mcap_keyframe_interval=60,
                        robot_config=SimpleNamespace(cameras={}),
                    ),
                    dataset_root=Path(directory),
                    dataset_resolution="SVGA",
                )
            )

    def test_the_keyframe_interval_reaches_the_relay_for_mcap_only(self) -> None:
        from almond_axol.cli import collect_data

        camera = SimpleNamespace(
            serial=7, fps=60, record=True, stream=False, stereo=False
        )
        cfg = self._cfg(robot_config=SimpleNamespace(cameras={"left_arm": camera}))
        seen = []

        class _Relay:
            has_sources = True
            raw_cameras = ("left_arm",)

            def __init__(self, specs, want_raw):
                seen.append(specs)

        with (
            mock.patch("almond_axol.video.video.webrtc_available", return_value=True),
            mock.patch("almond_axol.video.video_proc.VideoRelayProcess", _Relay),
        ):
            collect_data._start_video_relay(
                cfg, "SVGA", dataset_codec="h265", dataset_keyframe_interval=60
            )
            collect_data._start_video_relay(cfg, "SVGA")
        self.assertEqual(seen[0]["left_arm"]["dataset_keyframe_interval"], 60)
        self.assertNotIn("dataset_keyframe_interval", seen[1]["left_arm"])

    def test_refuses_a_capture_smaller_than_the_recording(self) -> None:
        from almond_axol.cli.collect_data import mcap_setup_problem

        cfg = self._cfg()
        camera = SimpleNamespace(record=True, resolution_name=lambda: "SVGA")
        cfg.robot_config = SimpleNamespace(cameras={"left_arm": camera})
        with tempfile.TemporaryDirectory() as directory:
            problem = mcap_setup_problem(
                cfg, dataset_root=Path(directory), dataset_resolution="HD1200"
            )
            self.assertIn("smaller than the Recording resolution", problem or "")
            camera.resolution_name = lambda: "HD1200"
            self.assertIsNone(
                mcap_setup_problem(
                    cfg, dataset_root=Path(directory), dataset_resolution="HD1200"
                )
            )

    def test_recording_format_setting_reaches_collect_data(self) -> None:
        from almond_axol.serve.commands import COMMANDS, build_argv
        from almond_axol.serve.settings import SettingsStore, settings_schema

        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(
                values={
                    "recording.format": "mcap",
                    "recording.mcap_topics": "/joint_states=/robot/joints",
                    "recording.mcap_video_codec": "h265",
                    "recording.mcap_keyframe_interval": 60,
                }
            )
            args = store.merged_args("collect-data", {})
            self.assertEqual(args["mcap_keyframe_interval"], 60)
            self.assertEqual(args["format"], "mcap")
            self.assertEqual(args["mcap_video_codec"], "h265")
            self.assertEqual(args["mcap_topics"], "/joint_states=/robot/joints")
            argv = build_argv("collect-data", {**args, "repo_id": "a/b", "task": "t"})
            self.assertIn("--format", argv)
        (entry,) = [
            setting
            for category in settings_schema()
            for setting in category["settings"]
            if setting["key"] == "recording.format"
        ]
        self.assertEqual(entry["options"], ["lerobot", "mcap"])
        self.assertEqual(entry["default"], "lerobot")
        (codec,) = [
            setting
            for category in settings_schema()
            for setting in category["settings"]
            if setting["key"] == "recording.mcap_video_codec"
        ]
        self.assertEqual(codec["options"], ["h264", "h265"])
        self.assertEqual(codec["default"], "h264")
        self.assertIn("operator", COMMANDS["collect-data"].per_run_fields)
        from almond_axol.cli.collect_data import CollectDataConfig

        self.assertEqual(
            CollectDataConfig(repo_id="a/b", task="t").mcap_video_codec, "h264"
        )
        self.assertEqual(
            CollectDataConfig(repo_id="a/b", task="t").mcap_keyframe_interval, 1
        )

    def test_save_discarded_takes_is_an_off_by_default_robot_setting(self) -> None:
        from almond_axol.cli.collect_data import CollectDataConfig
        from almond_axol.serve.commands import COMMANDS, build_argv
        from almond_axol.serve.settings import SettingsStore, settings_schema

        # A robot-wide Recording setting, not a field of the Collect data form.
        self.assertNotIn(
            "save_discards_as_failure", COMMANDS["collect-data"].per_run_fields
        )
        (entry,) = [
            setting
            for category in settings_schema()
            if category["key"] == "recording"
            for setting in category["settings"]
            if setting["key"] == "recording.save_discards_as_failure"
        ]
        self.assertEqual(entry["label"], "Save discarded takes")
        self.assertEqual(entry["type"], "boolean")
        self.assertIs(entry["default"], False)
        self.assertIs(CollectDataConfig.save_discards_as_failure, False)

        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            self.assertNotIn(
                "save_discards_as_failure", store.merged_args("collect-data", {})
            )
            store.update(values={"recording.save_discards_as_failure": True})
            args = store.merged_args("collect-data", {})
            self.assertIs(args["save_discards_as_failure"], True)
            argv = build_argv("collect-data", {**args, "repo_id": "a/b", "task": "t"})
            flag = argv.index("--save_discards_as_failure")
            self.assertEqual(argv[flag + 1].lower(), "true")


class StateListenerTest(unittest.TestCase):
    def test_listener_gets_both_arms_and_a_failing_one_is_dropped(self) -> None:
        from almond_axol.rt.robot import Axol

        fake = SimpleNamespace(_state_listeners=[])
        fake.remove_state_listener = lambda fn: Axol.remove_state_listener(fake, fn)
        fake._applied_targets = lambda: (3.0, 1.25, 4.0, 1.5)
        seen: list[tuple] = []

        def good(ts, positions, velocities, torques, applied) -> None:
            seen.append((ts, positions, velocities, torques, applied))

        def bad(*_args) -> None:
            raise ValueError("boom")

        Axol.add_state_listener(fake, good)  # type: ignore[arg-type]
        Axol.add_state_listener(fake, bad)  # type: ignore[arg-type]
        left = SimpleNamespace(velocities=np.full(8, 2.0, dtype=np.float32))
        right = SimpleNamespace(velocities=np.full(8, 3.0, dtype=np.float32))
        snapshot = (1.5, np.zeros(8), np.ones(8), np.full(8, 4.0), np.full(8, 5.0))
        with self.assertLogs("almond_axol.rt.robot", level="ERROR"):
            Axol._notify_state_listeners(fake, snapshot, (left, right))  # type: ignore[arg-type]
        self.assertEqual(fake._state_listeners, [good])
        ts, positions, velocities, torques, applied = seen[0]
        self.assertEqual(ts, 1.5)
        self.assertEqual(applied, (3.0, 1.25, 4.0, 1.5))
        self.assertEqual(positions.tolist(), [0.0] * 8 + [1.0] * 8)
        self.assertEqual(velocities.tolist(), [2.0] * 8 + [3.0] * 8)
        self.assertEqual(torques.tolist(), [4.0] * 8 + [5.0] * 8)


class ImuTest(unittest.TestCase):
    def _packet(self, ts_ns: int, gyro_deg: tuple = (90.0, 0.0, -45.0)) -> bytes:
        from almond_axol.recording.mcap.imu import PACKET

        return PACKET.pack(b"AXIM", 1, ts_ns, 0.1, -9.8, 0.2, *gyro_deg, 31.5)

    def test_packet_layout_matches_the_plugin_patch(self) -> None:
        from almond_axol.cli.gst import build_zed
        from almond_axol.recording.mcap.imu import PACKET, parse_packet

        # The C struct AxolImuSample is packed: 4 + 4 + 8 + 3*4 + 3*4 + 4 bytes.
        self.assertEqual(PACKET.size, 44)
        (imu_patch,) = (
            p
            for p in build_zed._PATCHES  # noqa: SLF001
            if p.name == "zed-gstreamer-imu-socket.patch"
        )
        text = imu_patch.read_text(encoding="utf-8")
        self.assertIn('g_param_spec_string("imu-socket"', text)
        self.assertIn("getSensorsDataBatch", text)
        self.assertIn("ZED_SDK_MINOR_VERSION >= 1", text)
        self.assertIn("MSG_DONTWAIT", text)

        sample = parse_packet(self._packet(2_000_000_000), wall_minus_perf=1.5)
        assert sample is not None
        self.assertAlmostEqual(sample.perf, 0.5)
        self.assertAlmostEqual(sample.angular_velocity[0], math.pi / 2, places=6)
        self.assertAlmostEqual(sample.angular_velocity[2], -math.pi / 4, places=6)
        self.assertAlmostEqual(sample.acceleration[1], -9.8, places=5)
        self.assertIsNone(parse_packet(b"XXXX" + self._packet(1)[4:], 0.0))
        self.assertIsNone(parse_packet(self._packet(1)[:-1], 0.0))

    def test_receiver_collects_samples_sent_to_its_socket(self) -> None:
        import socket as socketlib

        from almond_axol.recording.mcap.imu import ImuReceiver

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "imu.sock")
            receiver = ImuReceiver(path)
            try:
                sender = socketlib.socket(socketlib.AF_UNIX, socketlib.SOCK_DGRAM)
                now_ns = time.time_ns()
                for i in range(5):
                    sender.sendto(self._packet(now_ns + i * 5_000_000), path)
                # A stale sample (an hour old) and a malformed one are rejected.
                sender.sendto(self._packet(now_ns - 3600 * 10**9), path)
                sender.sendto(b"junk", path)
                sender.close()
                deadline = time.monotonic() + 2.0
                samples: list = []
                while len(samples) < 5 and time.monotonic() < deadline:
                    samples += receiver.drain()
                    time.sleep(0.01)
                while receiver.rejected < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
            finally:
                receiver.close()
            self.assertFalse(Path(path).exists())
        self.assertEqual(len(samples), 5)
        self.assertEqual(receiver.rejected, 2)
        steps = np.diff([s.perf for s in samples])
        np.testing.assert_allclose(steps, 0.005, atol=1e-6)

    def test_stereo_pipeline_sends_imu_only_when_asked(self) -> None:
        from almond_axol.video.gst_zed import ZedGstStereoCamera

        with_imu = ZedGstStereoCamera(
            51617969, "HD1200", 60, imu_socket="/tmp/axol-imu-1-2.sock"
        )._pipeline_str()
        self.assertIn(
            "do-timestamp=false imu-socket=/tmp/axol-imu-1-2.sock !", with_imu
        )
        without = ZedGstStereoCamera(51617969, "HD1200", 60)._pipeline_str()
        self.assertNotIn("imu-socket", without)

    def test_scene_lists_one_imu_per_camera(self) -> None:
        cameras = {
            src: CameraSource.from_meta(
                src,
                {
                    **_meta("overhead", eye, HEAD_SERIAL, True),
                    "imu_socket": "/tmp/imu.sock",
                    "imu_requested": True,
                },
            )
            for src, eye in (("overhead_left", "left"), ("overhead_right", "right"))
        }
        scene = Scene.build(
            urdf_path(AxolModel.MOBILE),
            has_gripper=True,
            jelly_wheels=False,
            jelly_lift=False,
            cameras=cameras,
            calibration_dir=Path("/nonexistent"),
        )
        self.assertEqual(
            scene.imus(), {"/head/imu": ("/tmp/imu.sock", "head_camera_left_optical")}
        )

    def test_imu_message_decodes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.mcap"
            f = EpisodeFile(path, clock_offset_ns=0)
            f.write(
                "/head/imu",
                "sensor_msgs/Imu",
                messages.imu(
                    5, "head_camera_left_optical", (0.1, 0.2, 0.3), (0, -9.8, 0)
                ),
                5,
            )
            f.finish()
            (msg,) = read_ros2_messages(str(path))
        imu = msg.ros_msg
        self.assertEqual(imu.header.frame_id, "head_camera_left_optical")
        self.assertEqual(imu.orientation_covariance[0], -1.0)
        self.assertEqual(imu.angular_velocity.y, 0.2)
        self.assertEqual(imu.linear_acceleration.y, -9.8)


class AppliedTargetTest(unittest.TestCase):
    def test_link_parses_the_applied_trailer(self) -> None:
        import struct as structlib

        from almond_axol.rt.link import RtLink

        slots = b"".join(structlib.pack("<3dI", 0.0, 0.0, 0.0, 0) for _ in range(8))
        base = b"F" + bytes([0, 0b1]) + slots
        self.assertIsNone(RtLink._parse_applied(base))  # no trailer
        self.assertIsNone(RtLink._parse_applied(base + structlib.pack("<BII", 0, 9, 9)))
        before = time.time()
        seq, ts = RtLink._parse_applied(base + structlib.pack("<BII", 1, 77, 2500))
        self.assertEqual(seq, 77)
        self.assertLessEqual(before - 0.0025, ts)
        self.assertLessEqual(ts, time.time() - 0.0025)
        # The slot parse ignores the trailer.
        side, parsed = RtLink._parse_feedback(
            base + structlib.pack("<BII", 1, 77, 2500)
        )
        self.assertEqual((side, set(parsed)), (0, {0}))

    def test_robot_reports_applied_targets_on_the_perf_clock(self) -> None:
        from almond_axol.rt.robot import Axol

        wall = time.time()
        fake = SimpleNamespace(_link=SimpleNamespace(applied={1: (42, wall - 0.01)}))
        left_seq, left_t, right_seq, right_t = Axol._applied_targets(fake)  # type: ignore[arg-type]
        self.assertTrue(math.isnan(left_seq) and math.isnan(left_t))
        self.assertEqual(right_seq, 42.0)
        self.assertAlmostEqual(right_t, time.perf_counter() - 0.01, delta=0.005)

    def test_sent_seqs_are_tracked_per_arm(self) -> None:
        from almond_axol.rt.robot import Axol

        sent = []
        fake = SimpleNamespace(
            _seq=0,
            _sent_seq={},
            _link=SimpleNamespace(
                send_target=lambda side, seq, cmds: sent.append((side, seq))
            ),
        )
        left, right = Axol._make_sink(fake, 0), Axol._make_sink(fake, 1)  # type: ignore[arg-type]
        left([]), right([]), left([])
        self.assertEqual(sent, [(0, 1), (1, 2), (0, 3)])
        self.assertEqual(Axol.last_target_seqs.fget(fake), (3, 2))  # type: ignore[union-attr]


class StreamResolutionTest(unittest.TestCase):
    """Collect data and Collect DAgger capture at the larger resolution and
    scale the headset."""

    def _merge(self, scaled: bool) -> dict:
        from almond_axol.serve.runner import OperationRunner

        spec = {
            "serials": {"overhead": "101", "left_arm": "102", "right_arm": ""},
            "stream_resolution": "SVGA",
            "record_resolution": "HD1200",
        }
        with mock.patch("almond_axol.serve.runner.stereo_serials", return_value=set()):
            return OperationRunner()._merge_camera_args(
                {"repo_id": "a/b", "task": "t"},
                spec,
                streams_video=True,
                scaled_stream=scaled,
            )

    def test_collect_data_captures_at_the_recording_resolution(self) -> None:
        args = self._merge(scaled=True)
        self.assertEqual(args["robot_config.cameras.left_arm.width"], 1920)
        self.assertEqual(args["robot_config.cameras.left_arm.height"], 1200)
        self.assertEqual(args["stream_resolution"], "SVGA")
        self.assertEqual(args["dataset_resolution"], "HD1200")

    def test_other_ops_still_capture_at_the_streaming_resolution(self) -> None:
        args = self._merge(scaled=False)
        self.assertEqual(args["robot_config.cameras.left_arm.width"], 960)
        self.assertNotIn("stream_resolution", args)

    def test_the_recording_ops_take_a_separate_stream_resolution(self) -> None:
        from almond_axol.serve.runner import _takes_stream_resolution

        # Any recording format: a LeRobot dataset is saved at the Recording
        # resolution too, not the (smaller) streaming one.
        self.assertTrue(_takes_stream_resolution("collect-data"))
        self.assertTrue(_takes_stream_resolution("collect-dagger"))
        # Run policy never streams, so it captures at the Recording resolution.
        self.assertFalse(_takes_stream_resolution("run-policy"))
        self.assertFalse(_takes_stream_resolution("teleop"))

    def test_collect_dagger_passes_the_stream_resolution_to_the_relay(self) -> None:
        from almond_axol.cli import collect_data
        from almond_axol.cli.collect_dagger import DaggerConfig

        cfg = mock.Mock(spec=DaggerConfig)
        cfg.fps = 30
        cfg.stream_resolution = "SVGA"
        cam = mock.Mock(serial=101, fps=60, record=True, stream=True, stereo=False)
        cam.resolution_name.return_value = "HD1200"
        cfg.robot_config = mock.Mock(cameras={"left_arm": cam})
        relay = mock.Mock()
        with (
            mock.patch("almond_axol.video.video.webrtc_available", return_value=True),
            mock.patch(
                "almond_axol.video.video_proc.VideoRelayProcess", return_value=relay
            ) as process,
        ):
            collect_data._start_video_relay(
                cfg, "HD1200", raw_transport="gstshm+pyshm", policy_fps=20
            )
        spec = process.call_args.args[0]["left_arm"]
        self.assertEqual(spec["resolution"], "HD1200")
        self.assertEqual(spec["dataset_resolution"], "HD1200")
        self.assertEqual(spec["stream_resolution"], "SVGA")

    def test_headset_branches_scale_down_on_the_gpu(self) -> None:
        from almond_axol.video.gst_zed import ZedGstCamera, ZedGstStereoCamera

        mono = ZedGstCamera(302271563, "HD1200", 60, stream_dims=(960, 600))
        self.assertEqual((mono.stream_width, mono.stream_height), (960, 600))
        pipe = mono._pipeline_str()
        self.assertIn(
            "nvvidconv ! video/x-raw(memory:NVMM),format=NV12,width=960,height=600,"
            "pixel-aspect-ratio=1/1 ! nvv4l2h264enc name=venc",
            pipe,
        )
        stereo = ZedGstStereoCamera(
            51617969, "HD1200", 60, encoded_sbs=True, stream_dims=(960, 600)
        )
        sbs = stereo._pipeline_str()
        self.assertIn(
            "width=1920,height=600,pixel-aspect-ratio=1/1 ! nvv4l2h264enc name=venc_s",
            sbs,
        )
        eyes = ZedGstStereoCamera(
            51617969, "HD1200", 60, encoded_eyes=["left"], stream_dims=(960, 600)
        )._pipeline_str()
        self.assertIn(
            "width=960,height=600,pixel-aspect-ratio=1/1 ! nvv4l2h264enc name=venc_l",
            eyes,
        )

    def test_no_scaling_when_the_stream_is_not_smaller(self) -> None:
        from almond_axol.video.gst_zed import ZedGstCamera

        for dims in (None, (1920, 1200), (3840, 2400)):
            cam = ZedGstCamera(302271563, "HD1200", 60, stream_dims=dims)
            self.assertEqual((cam.stream_width, cam.stream_height), (1920, 1200))
            # An encoded-only camera has no GPU conversion at all.
            self.assertNotIn("nvvidconv", cam._pipeline_str())


def _jelly_scene(directory: Path, gripper: str | None = None) -> Scene:
    (directory / f"SN{HEAD_SERIAL}.conf").write_text(HEAD_CONF)
    (directory / f"SN{LEFT_WRIST_SERIAL}.conf").write_text(FISHEYE_CONF)
    raw_meta = {
        "overhead_left": _meta("overhead", "left", HEAD_SERIAL, True),
        "overhead_right": _meta("overhead", "right", HEAD_SERIAL, True),
        "left_arm": _meta("left_arm", None, LEFT_WRIST_SERIAL, False),
        "right_arm": _meta("right_arm", None, RIGHT_WRIST_SERIAL, False),
    }
    cameras = {src: CameraSource.from_meta(src, m) for src, m in raw_meta.items()}
    return Scene.build(
        urdf_path(AxolModel.MOBILE),
        has_gripper=True,
        jelly_wheels=True,
        jelly_lift=True,
        cameras=cameras,
        calibration_dir=directory,
        gripper=gripper,
    )


def _nudge(transform: np.ndarray, mm: float, deg: float) -> np.ndarray:
    out = transform.copy()
    out[:3, :3] = (
        out[:3, :3]
        @ Rotation.from_euler("xyz", [deg, -deg, deg / 2], degrees=True).as_matrix()
    )
    out[:3, 3] += np.array([mm, -mm, mm / 2]) / 1000.0
    return out


def _calibration_doc(scene: Scene, **overrides) -> dict:
    from almond_axol.camera_calibration.file import document, transform_entry

    tree = scene.tree
    entries = [
        transform_entry(
            "root",
            "head_camera_left_optical",
            _nudge(tree.fk("root", "head_camera_left_optical", {}), 4, 0.5),
            camera_serial=HEAD_SERIAL,
        ),
        transform_entry(
            "left_w2",
            "left_wrist_camera_optical",
            _nudge(tree.fk("left_w2", "left_wrist_camera_optical", {}), 3, 1.0),
            camera_serial=LEFT_WRIST_SERIAL,
        ),
        transform_entry(
            "right_w2",
            "right_wrist_camera_optical",
            _nudge(tree.fk("right_w2", "right_wrist_camera_optical", {}), -2, 0.7),
            camera_serial=RIGHT_WRIST_SERIAL,
        ),
    ]
    doc = document(
        robot_serial="HUB123",
        calibration_id="cam-test-1",
        calibrated_at="2026-11-24T18:15:00Z",
        due_at="",
        status="pass",
        transforms=entries,
    )
    doc.update(overrides)
    return doc


class CameraMountsTest(unittest.TestCase):
    """The calibration file placing the cameras in /tf_static."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.scene = _jelly_scene(self.dir)
        self.path = self.dir / "camera_calibration.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _frames(self, doc: dict | None, serial: str | None = "HUB123", imu=None):
        from almond_axol.camera_calibration.file import write
        from almond_axol.recording.mcap.mounts import episode_frames

        if doc is not None:
            write(doc, self.path)
        return episode_frames(self.scene, self.path, serial, imu)

    @staticmethod
    def _lookup(frames, parent: str, child: str) -> np.ndarray:
        """``child`` in ``parent`` through the static frames (shared ancestor)."""
        edges = {f.child: (f.parent, f.transform) for f in frames.frames}

        def up(frame: str) -> list[tuple[str, np.ndarray]]:
            chain = [(frame, np.eye(4))]
            while frame in edges:
                parent_, transform = edges[frame]
                chain.append((parent_, transform @ chain[-1][1]))
                frame = parent_
            return chain

        pc, cc = dict(up(parent)), up(child)
        for link, pose in cc:
            if link in pc:
                return np.linalg.inv(pc[link]) @ pose
        raise AssertionError(f"{parent} and {child} are not connected")

    def test_file_places_every_camera_and_keeps_the_tree_shape(self) -> None:
        from almond_axol.camera_calibration.file import load

        doc = _calibration_doc(self.scene)
        frames = self._frames(doc)
        self.assertEqual(frames.status, "calibrated")
        self.assertEqual(frames.problem, "")
        self.assertEqual(frames.calibration.calibration_id, "cam-test-1")
        sources = frames.sources()
        for frame in (
            "head_camera_left_optical",
            "left_wrist_camera_optical",
            "right_wrist_camera_optical",
        ):
            self.assertEqual(sources[frame], "calibration")
        self.assertEqual(sources["head_camera_right_optical"], "zed_factory")
        # Same parents as the URDF; each child once.
        parents = {f.child: f.parent for f in frames.frames}
        self.assertEqual(parents["head_camera_left_optical"], "head")
        children = [f.child for f in frames.frames]
        self.assertEqual(len(children), len(set(children)))
        for entry in load(self.path).transforms:
            np.testing.assert_allclose(
                self._lookup(frames, entry.parent, entry.child),
                entry.matrix(),
                atol=1e-9,
            )
        # The right eye follows the measured left eye by the factory baseline.
        baseline = np.linalg.inv(
            self._lookup(frames, "head", "head_camera_left_optical")
        ) @ self._lookup(frames, "head", "head_camera_right_optical")
        np.testing.assert_allclose(baseline, self.scene.stereo, atol=1e-12)

    def test_robot_description_matches_tf_static(self) -> None:
        frames = self._frames(_calibration_doc(self.scene))
        urdf = UrdfTree(self.scene.robot_description(frames.edges, frames.added))
        for parent, child in (
            ("root", "head_camera_left_optical"),
            ("left_w2", "left_wrist_camera_optical"),
            ("head", "head_camera_right_optical"),
            ("left_gripper", "left_tcp"),
        ):
            np.testing.assert_allclose(
                urdf.fk(parent, child, {}),
                self._lookup(frames, parent, child),
                atol=1e-9,
                err_msg=child,
            )

    def test_tool_centres_follow_the_gripper(self) -> None:
        from almond_axol.constants import GRIPPER_TIP_OFFSET

        frames = self._frames(None)
        tcp = {f.child: f for f in frames.frames if f.child.endswith("_tcp")}
        self.assertEqual(set(tcp), {"left_tcp", "right_tcp"})
        self.assertEqual(tcp["left_tcp"].parent, "left_gripper")
        self.assertEqual(tcp["left_tcp"].source, "gripper_model")
        np.testing.assert_allclose(tcp["left_tcp"].transform[:3, 3], GRIPPER_TIP_OFFSET)
        parcel = _jelly_scene(self.dir, gripper="parcel_v1")
        self.assertEqual(parcel.tool_frames(), [])

    def test_head_imu_frame_from_the_camera(self) -> None:
        pose = np.eye(4)
        pose[:3, 3] = (0.01, -0.005, 0.002)
        frames = self._frames(None, imu={"head_camera_imu": pose})
        imu = next(f for f in frames.frames if f.child == "head_camera_imu")
        self.assertEqual(imu.parent, "head_camera_left_optical")
        self.assertEqual(imu.source, "zed_factory")
        np.testing.assert_allclose(imu.transform, pose)

    def test_missing_or_wrong_files_record_cad(self) -> None:
        frames = self._frames(None)
        self.assertEqual(frames.status, "uncalibrated")
        self.assertIn("no camera calibration file", frames.problem)
        self.assertEqual(frames.sources()["head_camera_left_optical"], "urdf")

        frames = self._frames(_calibration_doc(self.scene), serial="OTHER")
        self.assertEqual(frames.status, "uncalibrated")
        self.assertIn("not this robot", frames.problem)

        frames = self._frames(_calibration_doc(self.scene, status="fail"))
        self.assertIn("failed calibration", frames.problem)

        self.path.write_text("{not json")
        frames = self._frames(None)
        self.assertIn("not valid JSON", frames.problem)
        self.assertIsNone(frames.calibration)

    def test_swapped_camera_and_impossible_frames_are_skipped(self) -> None:
        from almond_axol.camera_calibration.file import transform_entry

        doc = _calibration_doc(self.scene)
        doc["transforms"][1]["camera_serial"] = 999
        # A wrist camera can't be placed in root: the arm moves in between.
        doc["transforms"].append(transform_entry("root", "right_finger_1", np.eye(4)))
        frames = self._frames(doc)
        self.assertEqual(frames.status, "partial")
        self.assertEqual(frames.sources()["left_wrist_camera_optical"], "urdf")
        reasons = " ".join(frames.skipped)
        self.assertIn("SN999", reasons)
        self.assertIn("right_finger_1", reasons)


class CalibratedSessionTest(unittest.TestCase):
    """A recorded episode with a camera calibration file in use."""

    tearDown = SessionTest.tearDown
    _record = SessionTest._record
    _record_and_check = SessionTest._record_and_check

    def setUp(self) -> None:
        SessionTest.setUp(self)  # type: ignore[arg-type]
        from almond_axol.camera_calibration.file import write

        write(
            _calibration_doc(self.scene),
            Path(self._tmp.name) / "camera_calibration.json",
        )

    def test_checker_passes_the_measured_mounts(self) -> None:
        results = self._record_and_check(set(self.readers))
        self.assertEqual(results["calibration"].status, "PASS", results["calibration"])
        for frame in (
            "head_camera_left_optical",
            "left_wrist_camera_optical",
            "right_wrist_camera_optical",
        ):
            item = f"mount of {frame}"
            self.assertEqual(results[item].status, "PASS", results[item])
        self.assertEqual(results["calibration file"].status, "PASS")
        self.assertFalse([r for r in results.values() if r.status == "FAIL"])

    def test_metadata_and_attachment(self) -> None:
        self._record_and_check(set(self.readers))
        path = self.root / "episode_000000.mcap"
        with open(path, "rb") as f:
            reader = make_reader(f)
            meta = {m.name: dict(m.metadata) for m in reader.iter_metadata()}
            attachments = {a.name: bytes(a.data) for a in reader.iter_attachments()}
        calibration = meta["calibration"]
        self.assertEqual(calibration["calibration_status"], "calibrated")
        self.assertEqual(calibration["calibration_id"], "cam-test-1")
        self.assertEqual(calibration["calibrated_at"], "2026-11-24T18:15:00Z")
        self.assertEqual(calibration["head_left.extrinsics"], "calibration")
        self.assertEqual(calibration["head_right.extrinsics"], "zed_factory")
        import hashlib

        raw = attachments["camera_calibration.json"]
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(), calibration["calibration_file_sha256"]
        )


# Frame names a customer might set to match their own pipeline.
CUSTOM_FRAMES = {
    "jelly": "base_link",
    "root": "torso",
    "head_camera_left_optical": "head_left_cam",
    "head_camera_right_optical": "head_right_cam",
    "left_w2": "left_flange",
    "right_w2": "right_flange",
    "left_wrist_camera_optical": "left_wrist_cam",
    "right_wrist_camera_optical": "right_wrist_cam",
}


class MeshUrlTest(unittest.TestCase):
    """/robot_description points its meshes at the release on GitHub, so
    viewers load the robot model from the file alone."""

    def test_release_meshes_become_urls(self) -> None:
        import xml.etree.ElementTree as ElementTree

        from almond_axol.recording.mcap.scene import MESH_REPO_URL, mesh_base_url

        urdf = urdf_path(AxolModel.MOBILE)
        base = mesh_base_url(urdf, "0.2.48")
        self.assertEqual(base, f"{MESH_REPO_URL}/v0.2.48/almond_axol/kinematics/urdf/")
        scene = SimpleNamespace(tree=UrdfTree(urdf.read_text()), mesh_base=base)
        xml = Scene.robot_description(scene, {}, [])
        names = [m.get("filename") for m in ElementTree.fromstring(xml).iter("mesh")]
        self.assertTrue(names)
        for name in names:
            self.assertTrue(name.startswith(base), name)
            self.assertTrue((urdf.parent / name[len(base) :]).is_file(), name)

    def test_no_urls_without_a_release(self) -> None:
        from almond_axol.recording.mcap.scene import mesh_base_url

        urdf = urdf_path(AxolModel.MOBILE)
        for version in ("", "unknown", "0.2.48.dev3+g1234"):
            self.assertEqual(mesh_base_url(urdf, version), "", version)
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "robot.urdf"
            other.write_text(urdf.read_text())
            self.assertEqual(mesh_base_url(other, "0.2.48"), "")
        scene = SimpleNamespace(tree=UrdfTree(urdf.read_text()), mesh_base="")
        self.assertEqual(Scene.robot_description(scene, {}, []), scene.tree.xml)


class FrameNamesTest(unittest.TestCase):
    def test_parses_pairs(self) -> None:
        from almond_axol.recording.mcap.topics import parse_frame_names

        self.assertEqual(parse_frame_names(""), {})
        self.assertEqual(
            parse_frame_names("root=torso,\n jelly = base_link, world=world"),
            {"root": "torso", "jelly": "base_link"},
        )
        for text in ("root", "root=", "/root=lift", "root=a b", "root=a,root=b"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_frame_names(text)

    def test_rejects_unknown_frames_and_clashes(self) -> None:
        from almond_axol.recording.mcap.topics import frame_names_problem

        available = ["world", "jelly", "root", "left_tcp"]
        self.assertIsNone(frame_names_problem({"root": "torso"}, available))
        problem = frame_names_problem({"torso": "x"}, available)
        self.assertIn("no torso frame", problem or "")
        problem = frame_names_problem({"root": "jelly"}, available)
        self.assertIn("would both be named jelly", problem or "")

    def test_scene_lists_every_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            scene = Scene.build(
                urdf_path(AxolModel.MOBILE),
                has_gripper=True,
                jelly_wheels=True,
                jelly_lift=True,
                cameras={},
                calibration_dir=Path(directory),
                gripper="parallel",
            )
        frames = scene.frame_ids()
        for name in ("world", "jelly", "root", "left_w2", "left_tcp", "vr_world"):
            self.assertIn(name, frames)


class RenamedFramesTest(unittest.TestCase):
    """An episode written with a customer's frame names, calibrated."""

    tearDown = SessionTest.tearDown
    _record = SessionTest._record
    _record_and_check = SessionTest._record_and_check

    def setUp(self) -> None:
        SessionTest.setUp(self)  # type: ignore[arg-type]
        self.session.frame_names = dict(CUSTOM_FRAMES)

    def _write_calibration(self, renamed: bool) -> None:
        from almond_axol.camera_calibration.file import write

        doc = _calibration_doc(self.scene)
        if renamed:
            for entry in doc["transforms"]:
                entry["parent"] = CUSTOM_FRAMES.get(entry["parent"], entry["parent"])
                entry["child"] = CUSTOM_FRAMES.get(entry["child"], entry["child"])
        write(doc, Path(self._tmp.name) / "camera_calibration.json")

    def _messages(self) -> dict[str, list]:
        by_topic: dict[str, list] = {}
        path = self.root / "episode_000000.mcap"
        for msg in read_ros2_messages(str(path)):
            by_topic.setdefault(msg.channel.topic, []).append(msg.ros_msg)
        return by_topic

    def test_every_frame_is_renamed_and_the_checker_passes(self) -> None:
        self._write_calibration(renamed=False)
        results = self._record_and_check(set(self.readers))
        self.assertFalse([r for r in results.values() if r.status == "FAIL"], results)
        self.assertEqual(results["calibration"].status, "PASS")
        for frame in ("head_left_cam", "left_wrist_cam", "right_wrist_cam"):
            self.assertEqual(results[f"mount of {frame}"].status, "PASS")

        by_topic = self._messages()
        static = {
            t.child_frame_id: t.header.frame_id
            for t in by_topic["/tf_static"][0].transforms
        }
        self.assertEqual(static["head_right_cam"], "head")
        self.assertEqual(static["left_tcp"], "left_gripper")
        self.assertNotIn("head_camera_left_optical", static)
        dynamic = {
            t.child_frame_id: t.header.frame_id
            for m in by_topic["/tf"]
            for t in m.transforms
        }
        self.assertEqual(dynamic["left_flange"], "left_w1")
        self.assertEqual(dynamic["base_link"], "base_y_link")
        self.assertEqual(dynamic["torso"], "lift_stage")
        self.assertEqual(
            by_topic["/head/left/camera_info"][0].header.frame_id, "head_left_cam"
        )
        self.assertEqual(by_topic["/ee_pose/left"][0].header.frame_id, "torso")
        odom = by_topic["/base/odom"][0]
        self.assertEqual(
            (odom.header.frame_id, odom.child_frame_id), ("world", "base_link")
        )
        urdf = by_topic["/robot_description"][0].data
        self.assertIn('<link name="torso"', urdf)
        self.assertIn('<child link="left_wrist_cam"', urdf)
        self.assertNotIn('name="root"', urdf)

        with (self.root / "episode_000000.mcap").open("rb") as f:
            meta = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertIn("root=torso", meta["recording"]["frame_names"])
        self.assertEqual(meta["recording"]["head_left.frame_id"], "head_left_cam")
        self.assertIn("head_left_cam=calibration", meta["calibration"]["tf_sources"])

    def test_a_calibration_file_in_the_renamed_frames_applies(self) -> None:
        self._write_calibration(renamed=True)
        results = self._record_and_check(set(self.readers))
        self.assertEqual(results["calibration"].status, "PASS", results["calibration"])
        self.assertEqual(results["mount of left_wrist_cam"].status, "PASS")
        self.assertFalse([r for r in results.values() if r.status == "FAIL"])

    def test_unknown_frames_stop_the_recorder(self) -> None:
        config = dict(self.session.config, frame_names={"torso": "x"})
        with self.assertRaisesRegex(ValueError, "no torso frame"):
            McapSession(
                config,
                cameras={},
                scene=self.scene,
                tick_reader=self.session.tick_reader,
                joint_reader=self.session.joint_reader,
            )


class CalibrationExpiryTest(unittest.TestCase):
    """An expired calibration is not used: episodes record CAD mounts."""

    tearDown = SessionTest.tearDown
    _record = SessionTest._record
    _record_and_check = SessionTest._record_and_check

    def setUp(self) -> None:
        SessionTest.setUp(self)  # type: ignore[arg-type]

    def _write(self, due_at: str) -> None:
        from almond_axol.camera_calibration.file import write

        write(
            _calibration_doc(self.scene, due_at=due_at),
            Path(self._tmp.name) / "camera_calibration.json",
        )

    def test_an_expired_file_is_not_used(self) -> None:
        self._write("2020-01-01T00:00:00Z")
        results = self._record_and_check(set(self.readers))
        self.assertEqual(results["calibration"].status, "WARN")
        self.assertIn("expired on 2020-01-01T00:00:00Z", results["calibration"].detail)

    def test_a_current_file_records_its_due_date(self) -> None:
        self._write("2999-01-01T00:00:00Z")
        self._record_and_check(set(self.readers))
        with (self.root / "episode_000000.mcap").open("rb") as f:
            meta = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(meta["calibration"]["calibration_status"], "calibrated")
        self.assertEqual(meta["calibration"]["due_at"], "2999-01-01T00:00:00Z")


class JointOffsetEpisodeTest(unittest.TestCase):
    """The calibration file's joint offsets are added to every arm joint
    position an episode writes, and named in its metadata."""

    tearDown = SessionTest.tearDown
    _record = SessionTest._record
    _record_and_check = SessionTest._record_and_check

    def setUp(self) -> None:
        SessionTest.setUp(self)  # type: ignore[arg-type]

    def test_offsets_move_joint_states_tf_and_the_end_effector(self) -> None:
        import json

        from almond_axol.camera_calibration.file import write

        left = self.scene.arm_joints["left"]
        right = self.scene.arm_joints["right"]
        offsets = {left[1]: 0.02, right[4]: -0.03}
        write(
            _calibration_doc(self.scene, joint_offsets_rad=offsets),
            Path(self._tmp.name) / "camera_calibration.json",
        )
        self._record_and_check(set(self.readers))
        path = self.root / "episode_000000.mcap"
        states, tf, ee = [], {}, []
        for msg in read_ros2_messages(str(path)):
            topic = msg.channel.topic
            if topic == "/joint_states":
                states.append(msg.ros_msg)
            elif topic == "/tf":
                for t in msg.ros_msg.transforms:
                    tf.setdefault(t.child_frame_id, []).append(t)
            elif topic == "/ee_pose/left":
                ee.append(msg.ros_msg)
        # Every raw position in a row is the same (see SessionTest._record).
        for state in states[:5]:
            q = dict(zip(state.name, state.position, strict=True))
            raw = q[left[0]]
            self.assertAlmostEqual(q[left[1]], raw + 0.02, places=9)
            self.assertAlmostEqual(q[right[4]], raw - 0.03, places=9)
            self.assertAlmostEqual(q[right[0]], raw, places=9)
            self.assertAlmostEqual(q["left_gripper"], raw, places=9)
        # /tf turns the joint by its corrected position.
        joint = self.scene.tree.joints[left[1]]
        state = dict(zip(states[3].name, states[3].position, strict=True))
        expected = joint.transform(state[left[1]])
        sent = tf[joint.child][3].transform.rotation
        np.testing.assert_allclose(
            [sent.x, sent.y, sent.z, sent.w],
            quaternion_xyzw(expected[:3, :3]),
            atol=1e-6,
        )
        # The end effector follows the corrected joints.
        values = {n: state[n] for n in left}
        tool = self.scene.tree.fk(
            self.scene.ee_base(), self.scene.ee_links()["left"], values
        )
        position = ee[3].pose.position
        tools = {m: t for m, _, t in self.scene.tool_frames()}
        tip = tool @ tools.get(self.scene.ee_links()["left"], np.eye(4))
        np.testing.assert_allclose(
            [position.x, position.y, position.z], tip[:3, 3], atol=1e-6
        )
        with path.open("rb") as f:
            meta = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(json.loads(meta["calibration"]["joint_offsets_rad"]), offsets)

    def test_offsets_move_the_commands_and_the_target_too(self) -> None:
        from almond_axol.camera_calibration.file import write

        left = self.scene.arm_joints["left"]
        right = self.scene.arm_joints["right"]
        offsets = {left[1]: 0.02, right[4]: -0.03}
        write(
            _calibration_doc(self.scene, joint_offsets_rad=offsets),
            Path(self._tmp.name) / "camera_calibration.json",
        )
        self._record_and_check(set(self.readers))
        path = self.root / "episode_000000.mcap"
        commands, targets = [], []
        for msg in read_ros2_messages(str(path)):
            if msg.channel.topic == "/joint_command":
                commands.append(msg.ros_msg)
            elif msg.channel.topic == "/ee_target/left":
                targets.append(msg.ros_msg)
        self.assertTrue(commands)
        # Every command in SessionTest._record is 0.05: the arm joints with an
        # offset get it added, the rest and the grippers are as sent.
        for command in commands:
            q = dict(zip(command.name, command.position, strict=True))
            self.assertAlmostEqual(q[left[1]], 0.05 + 0.02, places=9)
            self.assertAlmostEqual(q[right[4]], 0.05 - 0.03, places=9)
            self.assertAlmostEqual(q[left[0]], 0.05, places=9)
            self.assertAlmostEqual(q["left_gripper"], 0.05, places=9)
        # The commanded end effector follows the corrected command.
        q = dict(zip(commands[0].name, commands[0].position, strict=True))
        tool = self.scene.tree.fk(
            self.scene.ee_base(),
            self.scene.ee_links()["left"],
            {n: q[n] for n in left},
        )
        tools = {m: t for m, _, t in self.scene.tool_frames()}
        tip = tool @ tools.get(self.scene.ee_links()["left"], np.eye(4))
        position = targets[0].pose.position
        np.testing.assert_allclose(
            [position.x, position.y, position.z], tip[:3, 3], atol=1e-6
        )
        with path.open("rb") as f:
            meta = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(meta["recording"]["format_version"], "2")

    def test_without_a_file_nothing_is_added(self) -> None:
        self._record_and_check(set(self.readers))
        with (self.root / "episode_000000.mcap").open("rb") as f:
            meta = {r.name: r.metadata for r in make_reader(f).iter_metadata()}
        self.assertEqual(meta["calibration"]["joint_offsets_rad"], "{}")
        self.assertEqual(meta["calibration"]["calibration_result"], "")

    def _write_failed(self) -> dict[str, float]:
        from almond_axol.camera_calibration.file import write

        offsets = {self.scene.arm_joints["left"][1]: 0.02}
        doc = _calibration_doc(self.scene, status="fail", joint_offsets_rad=offsets)
        write(doc, Path(self._tmp.name) / "camera_calibration.json")
        return offsets

    def _meta(self) -> dict:
        with (self.root / "episode_000000.mcap").open("rb") as f:
            return {r.name: r.metadata for r in make_reader(f).iter_metadata()}

    def test_a_failed_calibration_is_not_used(self) -> None:
        self._write_failed()
        results = self._record_and_check(set(self.readers))
        calibration = self._meta()["calibration"]
        self.assertEqual(calibration["calibration_status"], "uncalibrated")
        self.assertIn("failed calibration", calibration["calibration_problem"])
        self.assertEqual(calibration["calibration_result"], "")
        self.assertEqual(calibration["joint_offsets_rad"], "{}")
        self.assertEqual(results["calibration"].status, "WARN")

    def test_a_failed_calibration_is_used_when_allowed(self) -> None:
        import json

        offsets = self._write_failed()
        self.session.allow_failed_calibration = True
        results = self._record_and_check(set(self.readers))
        calibration = self._meta()["calibration"]
        self.assertEqual(calibration["calibration_status"], "calibrated")
        self.assertEqual(calibration["calibration_result"], "fail")
        self.assertEqual(calibration["calibration_problem"], "")
        self.assertEqual(json.loads(calibration["joint_offsets_rad"]), offsets)
        self.assertEqual(results["calibration"].status, "FAIL")
        self.assertIn("failed its checks", results["calibration"].detail)
        self.assertEqual(results["calibration file"].status, "PASS")


class JointZeroEpisodeTest(unittest.TestCase):
    """Episodes name the zeroing each arm is on, attach the zeroing record,
    and say when an arm was re-zeroed after the camera calibration."""

    tearDown = SessionTest.tearDown
    _record = SessionTest._record
    _record_and_check = SessionTest._record_and_check

    def setUp(self) -> None:
        from almond_axol.robot import joint_zero

        SessionTest.setUp(self)  # type: ignore[arg-type]
        self.zero_path = Path(self._tmp.name) / "joint_zero.json"
        self.session.joint_zero_path = self.zero_path
        all_joints = {j: {} for j in joint_zero.ARM_JOINT_NAMES}
        self.ids = {
            side: joint_zero.record(
                side,
                all_joints,
                joint_zero.METHOD_GUIDED,
                robot_serial="HUB123",
                path=self.zero_path,
            )["zero_id"]
            for side in joint_zero.SIDES
        }

    def _write_calibration(self) -> None:
        from almond_axol.camera_calibration.file import write

        doc = _calibration_doc(self.scene, due_at="2999-01-01T00:00:00Z")
        doc["joint_zero"] = dict(self.ids)
        write(doc, Path(self._tmp.name) / "camera_calibration.json")

    def _meta(self) -> dict:
        with (self.root / "episode_000000.mcap").open("rb") as f:
            return {r.name: r.metadata for r in make_reader(f).iter_metadata()}

    def test_the_zeroing_is_recorded(self) -> None:
        self._write_calibration()
        results = self._record_and_check(set(self.readers))
        zero = self._meta()["joint_zero"]
        self.assertEqual(zero["status"], "recorded")
        self.assertEqual(zero["left.zero_id"], self.ids["left"])
        self.assertEqual(zero["right.zero_id"], self.ids["right"])
        self.assertEqual(zero["camera_calibration"], "same")
        self.assertEqual(results["joint zero: left arm"].status, "PASS")
        self.assertEqual(results["joint zero record"].status, "PASS")
        self.assertEqual(results["joint zero since calibration"].status, "PASS")

    def test_a_re_zero_after_calibration_is_flagged(self) -> None:
        from almond_axol.robot import joint_zero

        self._write_calibration()
        again = joint_zero.record(
            "left",
            {"wrist_2": {}},
            joint_zero.METHOD_SINGLE,
            robot_serial="HUB123",
            path=self.zero_path,
        )
        results = self._record_and_check(set(self.readers))
        zero = self._meta()["joint_zero"]
        self.assertEqual(zero["left.zero_id"], again["zero_id"])
        self.assertTrue(zero["camera_calibration"].startswith("changed: left arm"))
        self.assertEqual(results["joint zero since calibration"].status, "WARN")

    def test_no_record(self) -> None:
        self.zero_path.unlink()
        results = self._record_and_check(set(self.readers))
        self.assertEqual(self._meta()["joint_zero"]["status"], "no record")
        self.assertEqual(results["joint zero"].status, "WARN")


class HardwareEpisodeTest(unittest.TestCase):
    """Episodes name each part's hardware ID and firmware, and attach the
    hardware record."""

    tearDown = SessionTest.tearDown
    _record = SessionTest._record
    _record_and_check = SessionTest._record_and_check
    _meta = JointZeroEpisodeTest._meta

    def setUp(self) -> None:
        from almond_axol.robot import hardware_ids
        from almond_axol.synthetic.episode import synthetic_hardware

        SessionTest.setUp(self)  # type: ignore[arg-type]
        self.session.config["gripper"] = "parallel"
        self.doc = synthetic_hardware("HUB123")
        self.session.hardware = self.doc
        self.session._hardware_raw = hardware_ids.to_json(self.doc)

    def test_the_ids_are_recorded(self) -> None:
        results = self._record_and_check(set(self.readers))
        hw = self._meta()["hardware"]
        self.assertEqual(hw["status"], "read")
        self.assertEqual(hw["robot.serial"], "HUB123")
        self.assertEqual(hw["left_gripper.id"], self.doc["left_gripper"]["id"])
        self.assertTrue(hw["right_gripper.id"].startswith("DM-"))
        self.assertTrue(hw["jelly_base.id"].startswith("JB-"))
        self.assertTrue(hw["left_arm.id"].startswith("ARM-"))
        self.assertIn("wrist_2=DM-", hw["left_arm.motors"])
        self.assertEqual(hw["lift.firmware"], "0.9")
        for name in (
            "hardware: left arm",
            "hardware: left gripper",
            "hardware: right gripper",
            "hardware: Jelly base",
            "hardware: lift",
            "hardware record",
        ):
            self.assertEqual(results[name].status, "PASS", name)

    def test_not_read(self) -> None:
        self.session.hardware = None
        self.session._hardware_raw = b""
        results = self._record_and_check(set(self.readers))
        self.assertEqual(self._meta()["hardware"]["status"], "not read")
        self.assertEqual(results["hardware IDs"].status, "WARN")


class SyntheticCalibrationTest(unittest.TestCase):
    """The synthetic calibration has a robot calibration file's fields."""

    def test_joint_offsets_and_intrinsics_check(self) -> None:
        import json

        from almond_axol.camera_calibration.file import parse
        from almond_axol.synthetic.episode import Rig, SyntheticOptions

        with tempfile.TemporaryDirectory() as work:
            rig = Rig(Path(work), SyntheticOptions(output=Path(work) / "out"))
        doc = rig.calibration_doc
        calibration = parse(json.dumps(doc).encode(), Path("camera_calibration.json"))
        self.assertEqual(calibration.intrinsics_validation, "PASS")
        self.assertEqual(
            set(doc["intrinsics_validation"]["cameras"]),
            {"head_left", "head_right", "left_wrist", "right_wrist"},
        )
        arm = {n for names in rig.scene.arm_joints.values() for n in names}
        self.assertTrue(calibration.joint_offsets)
        self.assertLessEqual(set(calibration.joint_offsets), arm)
        self.assertIn("board", doc)
        # The arm accuracy, per arm at its tool point, judged at the defaults.
        self.assertEqual(calibration.arm_accuracy, "PASS")
        results = calibration.arm_accuracy_block["results"]
        self.assertEqual(set(results), {"left", "right"})
        self.assertEqual(results["left"]["measurement_point"], "left_tcp")
        self.assertEqual(results["left"]["coordinate_frame"], "root")


class EpisodeMetadataTest(unittest.TestCase):
    def test_pairs(self) -> None:
        from almond_axol.recording.mcap.custom_metadata import parse_episode_metadata

        self.assertEqual(
            parse_episode_metadata("task_id=pick-12, site = lab 2\ndifficulty=3"),
            {"task_id": "pick-12", "site": "lab 2", "difficulty": "3"},
        )
        self.assertEqual(parse_episode_metadata("  "), {})
        self.assertEqual(parse_episode_metadata("note=a=b"), {"note": "a=b"})
        for bad, message in (
            ("site", "key=value"),
            ("bad key=1", "not a key"),
            ("a=1, a=2", "twice"),
        ):
            with self.assertRaises(ValueError) as ctx:
                parse_episode_metadata(bad)
            self.assertIn(message, str(ctx.exception))

    def test_episode_notes(self) -> None:
        from almond_axol.recording.mcap.custom_metadata import episode_notes

        self.assertEqual(episode_notes(""), {})
        self.assertEqual(
            episode_notes("object=mug, lighting=dim"),
            {"object": "mug", "lighting": "dim"},
        )
        # Anything that isn't pairs is kept whole as a note.
        self.assertEqual(
            episode_notes(" dropped the mug once, then=fine "),
            {"note": "dropped the mug once, then=fine"},
        )
        self.assertEqual(len(episode_notes("x" * 5000)["note"]), 1000)

    def test_setup_refuses_bad_pairs(self) -> None:
        from almond_axol.cli.collect_data import CollectDataConfig, mcap_setup_problem

        cfg = CollectDataConfig(repo_id="me/data", task="t", format="mcap")
        cfg.episode_metadata = "site"
        with tempfile.TemporaryDirectory() as directory:
            problem = mcap_setup_problem(
                cfg, dataset_root=Path(directory), dataset_resolution="SVGA"
            )
        self.assertIn("Episode metadata", problem or "")

    def test_per_run_field(self) -> None:
        from almond_axol.serve.commands import COMMANDS

        self.assertIn("episode_metadata", COMMANDS["collect-data"].per_run_fields)


class ImuPoseTest(unittest.TestCase):
    def test_pose_packet(self) -> None:
        from almond_axol.recording.mcap.imu import POSE_PACKET, parse_pose_packet

        pose = parse_pose_packet(
            POSE_PACKET.pack(b"AXIP", 1, 0.01, -0.005, 0.002, 0, 0, 0, 1)
        )
        np.testing.assert_allclose(pose[:3, 3], [0.01, -0.005, 0.002], atol=1e-7)
        np.testing.assert_allclose(pose[:3, :3], np.eye(3))
        # Not a pose: wrong magic, a non-unit quaternion, an implausible offset.
        self.assertIsNone(
            parse_pose_packet(POSE_PACKET.pack(b"AXIM", 1, 0, 0, 0, 0, 0, 0, 1))
        )
        self.assertIsNone(
            parse_pose_packet(POSE_PACKET.pack(b"AXIP", 1, 0, 0, 0, 0, 0, 0, 2))
        )
        self.assertIsNone(
            parse_pose_packet(POSE_PACKET.pack(b"AXIP", 1, 1, 0, 0, 0, 0, 0, 1))
        )

    def test_receiver_keeps_the_latest_pose(self) -> None:
        import socket as socketlib

        from almond_axol.recording.mcap.imu import POSE_PACKET, ImuReceiver

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "imu.sock")
            receiver = ImuReceiver(path)
            try:
                sender = socketlib.socket(socketlib.AF_UNIX, socketlib.SOCK_DGRAM)
                sender.sendto(
                    POSE_PACKET.pack(b"AXIP", 1, 0.0, 0.01, 0.0, 0, 0, 0, 1), path
                )
                deadline = time.time() + 2.0
                while receiver.pose is None and time.time() < deadline:
                    time.sleep(0.01)
                sender.close()
                self.assertIsNotNone(receiver.pose)
                self.assertAlmostEqual(float(receiver.pose[1, 3]), 0.01, places=6)
                self.assertEqual(receiver.drain(), [])
            finally:
                receiver.close()


class RpyTest(unittest.TestCase):
    def test_round_trip_including_gimbal_lock(self) -> None:
        from almond_axol.recording.mcap.urdf_tree import rpy_from_matrix, rpy_matrix

        rng = np.random.default_rng(3)
        cases = [tuple(rng.uniform(-3, 3, 3)) for _ in range(50)]
        cases += [(0.3, math.pi / 2, -0.4), (0.3, -math.pi / 2, 1.2)]
        for rpy in cases:
            m = rpy_matrix(*rpy)
            np.testing.assert_allclose(rpy_matrix(*rpy_from_matrix(m)), m, atol=1e-9)


class RecorderCoresTest(unittest.TestCase):
    """The recorder subprocess's CPU cores."""

    def _start(self, config: dict) -> list:
        from almond_axol.recording.mcap import recorder as rec

        calls: list = []
        conn = SimpleNamespace(send=calls.append)
        with (
            mock.patch.object(rec.logging, "basicConfig"),
            mock.patch.object(rec, "_logger"),
            mock.patch(
                "almond_axol.utils.affinity.pin_background_and_ik", return_value=True
            ),
            mock.patch(
                "almond_axol.utils.affinity.pin_recorder",
                side_effect=lambda: calls.append("narrowed"),
            ),
            mock.patch.object(
                rec.McapSession, "open", side_effect=RuntimeError("no session")
            ),
        ):
            rec._mcap_recorder_main(conn, None, config)
        return calls

    def test_narrows_to_the_recorder_cores(self) -> None:
        self.assertIn("narrowed", self._start({}))

    def test_keeps_the_ik_core_when_the_caller_shares_it(self) -> None:
        # Camera calibration: its relay also runs the policy ring.
        self.assertNotIn("narrowed", self._start({"share_ik_core": True}))


if __name__ == "__main__":
    unittest.main()
