"""The calibrated kinematic model live Teleop uses (``kinematics/calibrated.py``)."""

from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from almond_axol.camera_calibration.file import document, transform_entry, write
from almond_axol.constants import AxolModel, urdf_arm_joint_names, urdf_path
from almond_axol.kinematics import calibrated
from almond_axol.kinematics.config import KinematicsConfig
from almond_axol.recording.mcap.urdf_tree import UrdfTree
from almond_axol.robot import joint_zero

SERIAL = "E66138528F2B3F2A"
# Axol on Jelly v2 with ZED X Nano wrist cameras.
NANO = urdf_path(AxolModel.MOBILE, jelly="v2", wrist_camera="zed_x_nano")
MOUNTS = {
    "head_camera_left_optical": "root",
    "left_wrist_camera_optical": "left_w2",
    "right_wrist_camera_optical": "right_w2",
}
# Where the synthetic robot's cameras really are, against CAD (mm, degrees).
MOUNT_ERRORS = {
    "head_camera_left_optical": ((2.4, -1.1, 1.8), (0.35, -0.2, 0.15)),
    "left_wrist_camera_optical": ((1.3, 0.9, -1.6), (-0.6, 0.4, 0.3)),
    "right_wrist_camera_optical": ((-1.1, 1.4, 0.8), (0.5, 0.3, -0.45)),
}
# Its joints read the true angle minus these (rad).
OFFSETS = {
    "left_s2_0": 0.0140,
    "left_s3_0": 0.0040,
    "left_e1_0": 0.0150,
    "left_e2_0": -0.0200,
    "left_w1_0": -0.0090,
    "right_s2_0": 0.0155,
    "right_s3_0": 0.0440,
    "right_e1_0": 0.0105,
    "right_e2_0": -0.0235,
    "right_w1_0": -0.0095,
}
ARM_JOINTS = urdf_arm_joint_names(is_left=True) + urdf_arm_joint_names(is_left=False)


def _nudge(pose: np.ndarray, mm, deg) -> np.ndarray:
    step = np.eye(4)
    step[:3, :3] = Rotation.from_euler("xyz", deg, degrees=True).as_matrix()
    step[:3, 3] = np.asarray(mm) / 1000.0
    return pose @ step


def _truth(tree: UrdfTree, scale: float = 1.0) -> dict[str, np.ndarray]:
    """Each camera's true pose in its mount."""
    return {
        child: _nudge(
            tree.fk(parent, child, {}),
            np.asarray(MOUNT_ERRORS[child][0]) * scale,
            np.asarray(MOUNT_ERRORS[child][1]) * scale,
        )
        for child, parent in MOUNTS.items()
    }


def _doc(tree: UrdfTree, transforms: list | None = None, **overrides) -> dict:
    if transforms is None:
        transforms = [
            transform_entry(MOUNTS[child], child, pose)
            for child, pose in _truth(tree).items()
        ]
    doc = document(
        robot_serial=SERIAL,
        calibration_id=f"{SERIAL}-20261201-01",
        calibrated_at="2026-12-01T18:15:00Z",
        status="pass",
        transforms=transforms,
        joint_offsets_rad=dict(OFFSETS),
    )
    doc.update(overrides)
    return doc


def _random_q(rng: np.random.Generator) -> dict[str, float]:
    return {name: float(rng.uniform(-1.0, 1.0)) for name in ARM_JOINTS}


def _true_q(q: dict[str, float], offsets=None) -> dict[str, float]:
    offsets = OFFSETS if offsets is None else offsets
    return {name: value + offsets.get(name, 0.0) for name, value in q.items()}


def _mm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1000.0


def _deg(a: np.ndarray, b: np.ndarray) -> float:
    r = a[:3, :3].T @ b[:3, :3]
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0))))


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty ``~/.almond`` and no calibration file, whatever this host has."""
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path / "almond"))
    monkeypatch.setattr(calibrated, "CALIBRATION_PATH", tmp_path / "calibration.json")
    monkeypatch.setattr(calibrated, "robot_serial", lambda: SERIAL)
    monkeypatch.setattr(calibrated, "use_calibration_setting", lambda: True)
    monkeypatch.setattr(calibrated, "_preview", None)
    calibrated.end_session()
    yield tmp_path
    calibrated.end_session()


def _visual_meshes(path: Path) -> list[tuple[str, str]]:
    root = ElementTree.parse(path).getroot()
    return [
        (link.get("name", ""), mesh.get("filename", ""))
        for link in root.findall("link")
        for mesh in link.findall("visual/geometry/mesh")
    ]


def _resolve(home: Path, nominal: Path = NANO, **options):
    options.setdefault("calibration_path", home / "calibration.json")
    options.setdefault("robot_serial", SERIAL)
    options.setdefault("joint_zero_path", home / "joint_zero.json")
    options.setdefault("cache_dir", home / "cache")
    return calibrated.resolve(nominal, **options)


def _zero_everything(path: Path, side: str, when: str = "2026-11-30T10:00:00Z") -> str:
    from datetime import datetime

    event = joint_zero.record(
        side,
        {
            name: {"motor_id": i + 1}
            for i, name in enumerate(joint_zero.ARM_JOINT_NAMES)
        },
        joint_zero.METHOD_GUIDED,
        robot_serial=SERIAL,
        path=path,
        now=datetime.fromisoformat(when.replace("Z", "+00:00")),
    )
    return str(event["zero_id"])


# -- the sign convention ------------------------------------------------------


def test_fk_of_the_reported_joints_is_the_true_pose(home: Path) -> None:
    """The file's convention (true = reported + offset, mounts in ``root`` and
    ``<side>_w2``) baked into the URDF: FK at the reported joints is exact."""
    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    model = _resolve(home)
    assert model.in_use and set(model.applied) == set(calibrated.PARTS)
    assert model.skipped == ()
    assert model.joint_offsets == OFFSETS
    calibrated_tree = UrdfTree.load(model.path)
    truth = _truth(tree)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(40):
        q = _random_q(rng)
        for child, parent in MOUNTS.items():
            want = tree.fk("root", parent, _true_q(q)) @ truth[child]
            got = calibrated_tree.fk("root", child, q)
            worst = max(worst, float(np.abs(want - got).max()))
        for side in ("left", "right"):
            # Every link below a fitted joint moves with it.
            for link in (f"{side}_gripper", f"{side}_e2", f"{side}_wrist_camera"):
                want = tree.fk("root", link, _true_q(q))
                got = calibrated_tree.fk("root", link, q)
                worst = max(worst, float(np.abs(want - got).max()))
    # Only the file's rounding and the URDF's printed digits.
    assert worst < 1e-9


def test_frames_of_one_camera_move_together(home: Path) -> None:
    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    calibrated_tree = UrdfTree.load(_resolve(home).path)
    for lead, followers in calibrated.FOLLOWERS.items():
        for follower in followers:
            if not tree.has_link(follower):
                continue
            before = np.linalg.inv(tree.fk("root", lead, {})) @ tree.fk(
                "root", follower, {}
            )
            after = np.linalg.inv(calibrated_tree.fk("root", lead, {})) @ (
                calibrated_tree.fk("root", follower, {})
            )
            np.testing.assert_allclose(after, before, atol=1e-9)
    # The Nano's lens is the frame the scene poses, so it moved with the mount.
    moved = calibrated_tree.fk("left_w2", "left_wrist_nano_left_optical", {})
    assert _mm(moved, tree.fk("left_w2", "left_wrist_nano_left_optical", {})) > 1.0


def test_only_the_origins_change(home: Path) -> None:
    """Limits, collision shapes and meshes are the nominal model's."""
    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    model = _resolve(home)
    calibrated_tree = UrdfTree.load(model.path)
    changed = set()
    for name, joint in tree.joints.items():
        other = calibrated_tree.joints[name]
        assert (other.type, other.parent, other.child) == (
            joint.type,
            joint.parent,
            joint.child,
        )
        assert (other.lower, other.upper, other.mimic) == (
            joint.lower,
            joint.upper,
            joint.mimic,
        )
        np.testing.assert_array_equal(other.axis, joint.axis)
        if not np.array_equal(other.origin, joint.origin):
            changed.add(name)
    assert changed == set(OFFSETS) | {
        "head_camera_left_optical_0",
        "head_camera_right_optical_0",
        "left_wrist_camera_optical_0",
        "right_wrist_camera_optical_0",
        "left_wrist_nano_left_optical_0",
        "right_wrist_nano_left_optical_0",
    }
    nominal_lines = NANO.read_text().splitlines()
    lines = model.path.read_text().splitlines()
    different = [a for a in lines if a not in set(nominal_lines)]
    # One origin per changed joint and the header.
    assert len(different) == len(changed) + 1
    assert all("<origin" in a or calibrated._HEADER in a for a in different)  # noqa: SLF001
    # Meshes resolve beside the calibrated file.
    assert (model.path.parent / "meshes").resolve() == (
        NANO.parent / "meshes"
    ).resolve()


@pytest.mark.parametrize(
    "nominal",
    sorted(p for p in NANO.parent.glob("*.urdf") if p.name != "axol.urdf"),
    ids=lambda p: p.stem,
)
def test_every_model_takes_the_calibration(home: Path, nominal: Path) -> None:
    tree = UrdfTree.load(nominal)
    transforms = [
        transform_entry(
            parent,
            child,
            _nudge(tree.fk(parent, child, {}), (2, 1, -1), (0.4, 0.2, -0.3)),
        )
        for child, parent in MOUNTS.items()
        if tree.has_link(child)
    ]
    write(_doc(tree, transforms=transforms), home / "calibration.json")
    model = _resolve(home, nominal)
    assert model.in_use
    calibrated_tree = UrdfTree.load(model.path)
    q = _random_q(np.random.default_rng(1))
    for entry in transforms:
        want = tree.fk("root", entry["parent"], _true_q(q)) @ tree.fk(
            entry["parent"], entry["child"], {}
        )
        got = calibrated_tree.fk("root", entry["child"], q)
        assert _mm(_nudge(want, (2, 1, -1), (0.4, 0.2, -0.3)), got) < 1e-6
    wrist = tree.has_link("left_wrist_camera_optical")
    assert ("left_wrist_camera" in model.applied) == wrist
    assert "left_joint_offsets" in model.applied
    assert model.skipped == ()
    # It draws what the nominal model draws.
    assert _visual_meshes(model.path) == _visual_meshes(nominal)


def test_a_frame_the_model_lacks_is_left_out(home: Path) -> None:
    """The parcel gripper's model has no wrist camera frame the calibration
    measures: the rest of the file is still used."""
    nominal = urdf_path(AxolModel.MOBILE, gripper="parcel_v1", jelly="v2")
    write(_doc(UrdfTree.load(NANO)), home / "calibration.json")
    model = _resolve(home, nominal)
    assert set(model.applied) == {
        "head_camera",
        "left_joint_offsets",
        "right_joint_offsets",
    }
    assert {s.part: s.code for s in model.skipped} == {
        "left_wrist_camera": "no_frame",
        "right_wrist_camera": "no_frame",
    }


def test_round_trip_through_the_calibration_solver(home: Path) -> None:
    """A synthetic robot with known joint offsets and camera mounts, seen
    through the calibration solver, then built into the model: FK of every
    camera frame at the reported joints is where the camera really is."""
    import tests.test_calibration_procedure as procedure
    from almond_axol.camera_calibration.procedure import _FRAMES, fit, mounts_for

    rig = procedure.ProcedureTest
    rig.setUpClass()
    tree, truth, offsets = rig.tree, rig.truth, rig.offsets
    mounts, solution = fit(rig.offset_recording, rig.board, tree, rig.arm_joints)
    doc = document(
        robot_serial=SERIAL,
        calibration_id=f"{SERIAL}-20261201-01",
        calibrated_at="2026-12-01T18:15:00Z",
        status="pass",
        transforms=[
            transform_entry(mounts_for(tree)[key], _FRAMES[key], pose)
            for key, pose in mounts.items()
        ],
        joint_offsets_rad=dict(solution.joint_offsets),
    )
    write(doc, home / "calibration.json")
    nominal = urdf_path(AxolModel.MOBILE)
    model = _resolve(home, nominal)
    assert set(model.applied) == set(calibrated.PARTS)
    calibrated_tree = UrdfTree.load(model.path)
    rng = np.random.default_rng(5)
    worst_mm = worst_deg = 0.0
    # The poses the solver saw (each view has its own arm's readings).
    for key in ("left_wrist", "right_wrist"):
        for frame in rig.offset_recording.frames[key]:
            q = dict(frame.joints)
            true_q = {n: v + offsets.get(n, 0.0) for n, v in q.items()}
            want = tree.fk("root", mounts_for(tree)[key], true_q) @ truth[key]
            got = calibrated_tree.fk("root", _FRAMES[key], q)
            worst_mm = max(worst_mm, _mm(want, got))
            worst_deg = max(worst_deg, _deg(want, got))
    # And poses it never saw.
    for _ in range(20):
        q = {
            name: float(rng.uniform(-0.8, 0.8))
            for names in rig.arm_joints.values()
            for name in names
        }
        true_q = {n: v + offsets.get(n, 0.0) for n, v in q.items()}
        for key in ("left_wrist", "right_wrist"):
            want = tree.fk("root", mounts_for(tree)[key], true_q) @ truth[key]
            got = calibrated_tree.fk("root", _FRAMES[key], q)
            worst_mm = max(worst_mm, _mm(want, got))
            worst_deg = max(worst_deg, _deg(want, got))
    head = calibrated_tree.fk("root", _FRAMES["head"], {})
    worst_mm = max(worst_mm, _mm(truth["head"], head))
    worst_deg = max(worst_deg, _deg(truth["head"], head))
    print(f"round trip: {worst_mm:.3f} mm, {worst_deg:.4f} deg")
    assert worst_mm < 0.05
    assert worst_deg < 0.005
    # The same poses through the nominal model are centimetres off.
    q = dict(rig.offset_recording.frames["right_wrist"][0].joints)
    true_q = {n: v + offsets.get(n, 0.0) for n, v in q.items()}
    want = tree.fk("root", "right_w2", true_q) @ truth["right_wrist"]
    assert _mm(want, tree.fk("root", "right_wrist_camera_optical", q)) > 5.0


# -- the fallbacks ------------------------------------------------------------


def test_no_file_is_the_nominal_model(home: Path) -> None:
    model = _resolve(home)
    assert not model.in_use and model.urdf is None
    assert model.path == NANO
    assert model.path.read_bytes() == NANO.read_bytes()
    assert model.reason == calibrated.REASON_NO_FILE
    assert model.message() == "Not in use by Teleop: the cameras are not calibrated."
    assert not (home / "cache").exists()


def test_setting_off_is_the_nominal_model(home: Path) -> None:
    write(_doc(UrdfTree.load(NANO)), home / "calibration.json")
    model = _resolve(home, enabled=False)
    assert model.path == NANO and model.reason == calibrated.REASON_OFF
    assert model.message() == (
        "Not in use by Teleop: Use camera calibration is off in Settings."
    )
    assert _resolve(home, sim=True).reason == calibrated.REASON_SIM


@pytest.mark.parametrize(
    ("overrides", "serial", "reason"),
    [
        ({"status": "fail"}, SERIAL, calibrated.REASON_FAILED),
        ({"due_at": "2026-01-01T00:00:00Z"}, SERIAL, calibrated.REASON_EXPIRED),
        ({}, "ANOTHER", calibrated.REASON_OTHER_ROBOT),
        ({}, None, calibrated.REASON_NO_SERIAL),
        ({"version": 99}, SERIAL, calibrated.REASON_UNREADABLE),
    ],
)
def test_an_unusable_file_is_the_nominal_model(
    home: Path, overrides: dict, serial: str | None, reason: str
) -> None:
    doc = _doc(UrdfTree.load(NANO), **overrides)
    (home / "calibration.json").write_text(json.dumps(doc))
    model = _resolve(home, robot_serial=serial)
    assert model.path == NANO and model.reason == reason
    assert model.message().startswith("Not in use by Teleop: ")
    assert model.status()["in_use"] is False


def test_an_offset_over_the_limit_leaves_that_arm_out(home: Path) -> None:
    tree = UrdfTree.load(NANO)
    offsets = {**OFFSETS, "left_e1_0": math.radians(6.2)}
    write(_doc(tree, joint_offsets_rad=offsets), home / "calibration.json")
    model = _resolve(home)
    assert model.in_use
    assert set(model.applied) == {
        "head_camera",
        "right_joint_offsets",
        "right_wrist_camera",
    }
    assert not any(name.startswith("left_") for name in model.joint_offsets)
    assert {s.part: s.code for s in model.skipped} == {
        "left_joint_offsets": "offset",
        "left_wrist_camera": "offset",
    }
    assert "6.2 degrees" in model.skipped[0].detail
    # The left arm and its camera are the nominal model's.
    calibrated_tree = UrdfTree.load(model.path)
    q = _random_q(np.random.default_rng(2))
    np.testing.assert_allclose(
        calibrated_tree.fk("root", "left_wrist_camera_optical", q),
        tree.fk("root", "left_wrist_camera_optical", q),
        atol=1e-12,
    )
    assert (
        _mm(
            calibrated_tree.fk("root", "right_gripper", q),
            tree.fk("root", "right_gripper", q),
        )
        > 1.0
    )
    status = model.status()
    assert status["applied"]["left_joint_offsets"] is False
    assert status["applied"]["head_camera"] is True
    assert status["message"] == (
        "In use by Teleop, except the left arm, which has a joint offset over 5 degrees."
    )
    assert any("Zero this arm" in line for line in status["problems"])


@pytest.mark.parametrize(("days", "used"), [(-1, True), (1, False)])
def test_without_a_zero_id_the_times_say_whether_an_arm_was_zeroed_since(
    home: Path, days: int, used: bool
) -> None:
    """A calibration names no zero for an arm whose zeroing was only partly
    recorded. A zeroing after it still leaves the arm's offsets out."""
    doc = _doc(UrdfTree.load(NANO), joint_zero={"left": "", "right": ""})
    write(doc, home / "calibration.json")
    calibrated_at = calibrated.parse_time(doc["calibrated_at"])
    joint_zero.record(
        "right",
        {"elbow": {"motor_id": 4}},
        joint_zero.METHOD_SINGLE,
        robot_serial=SERIAL,
        path=home / "joint_zero.json",
        now=calibrated_at + timedelta(days=days),
    )
    model = _resolve(home)
    assert "left_joint_offsets" in model.applied
    assert ("right_joint_offsets" in model.applied) is used


def test_an_arm_zeroed_after_the_calibration_is_left_out(home: Path) -> None:
    tree = UrdfTree.load(NANO)
    zero_path = home / "joint_zero.json"
    then = {side: _zero_everything(zero_path, side) for side in ("left", "right")}
    write(_doc(tree, joint_zero=then), home / "calibration.json")
    assert set(_resolve(home).applied) == set(calibrated.PARTS)

    # The right arm is zeroed again, one joint of it.
    joint_zero.record(
        "right",
        {"elbow": {"motor_id": 4}},
        joint_zero.METHOD_SINGLE,
        robot_serial=SERIAL,
        path=zero_path,
    )
    model = _resolve(home)
    assert set(model.applied) == {
        "head_camera",
        "left_joint_offsets",
        "left_wrist_camera",
    }
    assert {s.part: s.code for s in model.skipped} == {
        "right_joint_offsets": "rezeroed",
        "right_wrist_camera": "rezeroed",
    }
    assert "after the calibration" in model.skipped[0].detail
    assert model.message() == (
        "In use by Teleop, except the right arm, which was zeroed after the calibration."
    )
    assert "right arm joint offsets" in model.log_line()

    # Both arms zeroed again: the head camera is still used.
    joint_zero.record(
        "left",
        {"wrist_1": {"motor_id": 5}},
        joint_zero.METHOD_SINGLE,
        robot_serial=SERIAL,
        path=zero_path,
    )
    model = _resolve(home)
    assert model.applied == ("head_camera",) and model.joint_offsets == {}
    assert model.message() == (
        "In use by Teleop, except the left arm and the right arm, which were "
        "zeroed after the calibration."
    )
    calibrated_tree = UrdfTree.load(model.path)
    np.testing.assert_allclose(
        calibrated_tree.fk("root", "head_camera_left_optical", {}),
        _truth(tree)["head_camera_left_optical"],
        atol=1e-9,
    )


def test_a_camera_far_from_cad_is_left_out(home: Path) -> None:
    tree = UrdfTree.load(NANO)
    doc = _doc(tree)
    far = _nudge(tree.fk("root", "head_camera_left_optical", {}), (30, 0, 0), (0, 0, 0))
    doc["transforms"][0] = transform_entry("root", "head_camera_left_optical", far)
    write(doc, home / "calibration.json")
    model = _resolve(home)
    assert "head_camera" not in model.applied
    assert [(s.part, s.code) for s in model.skipped] == [("head_camera", "far")]
    assert "30 mm" in model.skipped[0].detail
    assert model.message() == (
        "In use by Teleop, except the head camera, which is too far from CAD."
    )
    assert model.problems()[0].startswith("Head camera: it is 30 mm and 0.0 degrees")


def test_arm_accuracy_over_the_limit_leaves_that_arm_out(home: Path) -> None:
    tree = UrdfTree.load(NANO)
    accuracy = {
        "result": "PASS",
        "results": {
            "left": {"translation_rmse_mm": 14.0, "rotation_rmse_deg": 0.4},
            "right": {"translation_rmse_mm": 2.0, "rotation_rmse_deg": 0.4},
        },
    }
    write(_doc(tree, arm_accuracy=accuracy), home / "calibration.json")
    model = _resolve(home)
    assert {s.part: s.code for s in model.skipped} == {
        "left_joint_offsets": "accuracy",
        "left_wrist_camera": "accuracy",
    }


def test_a_swapped_camera_keeps_its_cad_place(home: Path) -> None:
    tree = UrdfTree.load(NANO)
    doc = _doc(tree)
    doc["transforms"][1]["camera_serial"] = 111
    write(doc, home / "calibration.json")
    assert calibrated.camera_frame_serials({"left_arm": 222, "overhead": "x"}) == {
        "left_wrist_camera_optical": 222
    }
    model = _resolve(home, camera_serials={"left_wrist_camera_optical": 222})
    assert "left_wrist_camera" not in model.applied
    assert "left_joint_offsets" in model.applied
    assert model.skipped[0].code == "swapped"
    # Two parts left out for different reasons: the details are in problems().
    doc["joint_offsets_rad"]["right_e1_0"] = math.radians(7.0)
    write(doc, home / "calibration.json")
    model = _resolve(home, camera_serials={"left_wrist_camera_optical": 222})
    assert model.message() == (
        "In use by Teleop, except the left wrist camera and the right arm."
    )
    assert len(model.problems()) == 3


# -- the consumers ------------------------------------------------------------


def test_the_scene_poses_the_cameras_where_they_are(home: Path) -> None:
    from almond_axol.scene.posing import SLOT_LINKS, RobotPoser

    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    model = _resolve(home)
    poser = RobotPoser.from_urdf(model.path)
    nominal = RobotPoser.from_urdf(NANO)
    # The mask's shapes and the gripper joints come with the model.
    assert len(poser.shapes) == len(nominal.shapes) > 0
    assert poser.grippers is not None and poser.travel == nominal.travel
    truth = _truth(tree)
    rng = np.random.default_rng(3)
    q = _random_q(rng)
    q_left = np.array([q[n] for n in urdf_arm_joint_names(is_left=True)] + [0.5])
    q_right = np.array([q[n] for n in urdf_arm_joint_names(is_left=False)] + [0.5])
    true_left = q_left.copy()
    true_right = q_right.copy()
    for i, name in enumerate(urdf_arm_joint_names(is_left=True)):
        true_left[i] += OFFSETS.get(name, 0.0)
    for i, name in enumerate(urdf_arm_joint_names(is_left=False)):
        true_right[i] += OFFSETS.get(name, 0.0)
    for slot, link in SLOT_LINKS.items():
        got = poser.base_from(link, q_left, q_right, 0.7)
        if slot == "overhead":
            want = nominal.base_from("root", q_left, q_right, 0.7) @ truth[link]
        else:
            side = slot.split("_")[0]
            want = (
                nominal.base_from(f"{side}_w2", true_left, true_right, 0.7)
                @ (truth[f"{side}_wrist_camera_optical"])
            )
        np.testing.assert_allclose(got, want, atol=1e-9)
        assert _mm(got, nominal.base_from(link, q_left, q_right, 0.7)) > 1.0
    # A point on the true forearm is on the robot for the calibrated mask.
    point = nominal.base_from("right_e2", true_left, true_right, 0.7)[:3, 3]
    assert poser.points_on_robot(point[None], q_left, q_right, 0.7, margin=0.0)[0]


def _arm_kinematics(urdf: str | None = None):
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return ArmKinematics(
        "mobile",
        gripper="parallel",
        jelly="v2",
        wrist_camera="zed_x_nano",
        urdf=urdf,
    )


def _q14(q: dict[str, float]) -> np.ndarray:
    return np.array([q[name] for name in ARM_JOINTS])


def test_the_planner_reaches_a_target_with_the_true_arm(home: Path) -> None:
    """IK through the calibrated model puts the real gripper on the target;
    through the nominal model it lands centimetres away."""
    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    model = _resolve(home)
    nominal = _arm_kinematics()
    planner = _arm_kinematics(model.urdf)
    assert planner.urdf == model.urdf and nominal.urdf is None
    offsets = np.array([OFFSETS.get(name, 0.0) for name in ARM_JOINTS])
    from almond_axol.synthetic.episode import READY

    q = np.array(READY["left"] + READY["right"])
    # The model's FK at the reported joints is the true arm's.
    for side in ("left", "right"):
        got, want = planner.tip(q, side), nominal.tip(q + offsets, side)
        assert np.linalg.norm(got[0] - want[0]) < 1e-6
        np.testing.assert_allclose(got[1], want[1], atol=1e-6)
    for side in ("left", "right"):
        position, rotation = nominal.tip(q + offsets, side)
        target = (position + np.array([0.04, 0.02, -0.03]), rotation)
        solved = planner.solve(q, side, target)
        true_tip = nominal.tip(solved.q.astype(np.float64) + offsets, side)
        assert np.linalg.norm(true_tip[0] - target[0]) < 1e-4
        # The same target through the nominal model.
        plain = nominal.solve(q, side, target)
        true_tip = nominal.tip(plain.q.astype(np.float64) + offsets, side)
        assert np.linalg.norm(true_tip[0] - target[0]) > 5e-3
    # Joint space is untouched: the limits are in reported angles.
    np.testing.assert_array_equal(planner.lower, nominal.lower)
    np.testing.assert_array_equal(planner.upper, nominal.upper)


def test_the_jax_robot_loads_the_session_model(home: Path) -> None:
    import jax.numpy as jnp

    from almond_axol.kinematics.model import model_path, shared_robot

    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    model = _resolve(home)
    variant = {"gripper": "parallel", "jelly": "v2", "wrist_camera": "zed_x_nano"}
    assert model_path("mobile", **variant) == NANO
    assert model_path("mobile", **variant, urdf=model.urdf) == model.path
    nominal = shared_robot("mobile", **variant)
    robot = shared_robot("mobile", **variant, urdf=model.urdf)
    assert robot is not nominal
    assert robot is shared_robot("mobile", **variant, urdf=model.urdf)
    names = list(robot.joints.actuated_names)
    rng = np.random.default_rng(6)
    q = rng.uniform(-0.8, 0.8, len(names))
    true_q = q + np.array([OFFSETS.get(name, 0.0) for name in names])
    link = list(robot.links.names).index("left_gripper")
    got = np.asarray(robot.forward_kinematics(jnp.asarray(q, jnp.float32)))[link]
    want = np.asarray(nominal.forward_kinematics(jnp.asarray(true_q, jnp.float32)))[
        list(nominal.links.names).index("left_gripper")
    ]
    np.testing.assert_allclose(got[4:], want[4:], atol=2e-5)
    # The limits are the nominal ones.
    np.testing.assert_array_equal(
        np.asarray(robot.joints.lower_limits), np.asarray(nominal.joints.lower_limits)
    )


def test_the_mink_solver_takes_the_same_offsets(home: Path) -> None:
    from almond_axol.kinematics.mink_backend import MinkKinematicsSolver
    from almond_axol.policy.mink_ik import PINNED_URDF

    tree = UrdfTree.load(NANO)
    write(_doc(tree), home / "calibration.json")
    model = _resolve(home)
    # No calibration: the bundled model itself, byte for byte.
    assert calibrated.derived_urdf(PINNED_URDF, None) == PINNED_URDF
    derived = calibrated.derived_urdf(PINNED_URDF, model.urdf)
    assert derived != PINNED_URDF and derived.parent.parent == model.path.parent.parent
    assert calibrated.read_header(derived)["joint_offsets_rad"] == OFFSETS
    nominal = MinkKinematicsSolver(KinematicsConfig(backend="mink"))
    solver = MinkKinematicsSolver(
        KinematicsConfig(backend="mink", model_urdf=model.urdf)
    )
    offsets = np.array([OFFSETS.get(name, 0.0) for name in solver.joint_names])
    rng = np.random.default_rng(7)
    q = rng.uniform(-0.5, 0.5, 14)
    for got, want in zip(solver.fk(q), nominal.fk(q + offsets), strict=True):
        np.testing.assert_allclose(got[0], want[0], atol=1e-6)
        np.testing.assert_allclose(got[1], want[1], atol=1e-6)
    # Joint ranges stay in reported angles.
    np.testing.assert_array_equal(
        solver._ik.model.jnt_range,  # noqa: SLF001
        nominal._ik.model.jnt_range,  # noqa: SLF001
    )


def test_the_recorder_places_frames_as_the_model_does(home: Path) -> None:
    """An MCAP episode's static frames and joint offsets are the live model's."""
    import tests.test_mcap_recording as recording
    from almond_axol.recording.mcap.mounts import episode_frames, joint_offsets

    scene = recording._jelly_scene(home)  # noqa: SLF001
    doc = recording._calibration_doc(  # noqa: SLF001
        scene, robot_serial=SERIAL, joint_offsets_rad=dict(OFFSETS)
    )
    for entry in doc["transforms"]:
        entry.pop("camera_serial", None)
    write(doc, home / "calibration.json")
    frames = episode_frames(scene, home / "calibration.json", SERIAL)
    nominal = urdf_path(AxolModel.MOBILE)
    model = _resolve(home, nominal)
    assert frames.calibration is not None and model.in_use
    assert joint_offsets(scene, frames) == model.joint_offsets
    for child in MOUNTS:
        np.testing.assert_allclose(model.edges[child], frames.edges[child], atol=1e-12)
    # The episode's robot model at the corrected joints is the live model at
    # the reported ones.
    episode_tree = UrdfTree(scene.robot_description(frames.edges, []))
    live_tree = UrdfTree.load(model.path)
    q = _random_q(np.random.default_rng(8))
    for child in MOUNTS:
        np.testing.assert_allclose(
            live_tree.fk("root", child, q),
            episode_tree.fk("root", child, _true_q(q)),
            atol=1e-9,
        )


# -- arm mounts ---------------------------------------------------------------

# How each arm sits turned on the shoulder bar (rotation vector, degrees, in
# its first joint's frame): mostly the common forward turn the head camera's
# floor showed, and a little each other way.
ARM_MOUNTS = {
    "left_s1_0": Rotation.from_rotvec(np.radians([1.6, -0.8, 1.4])).as_matrix(),
    "right_s1_0": Rotation.from_rotvec(np.radians([4.2, -0.8, 1.5])).as_matrix(),
}


def _joint_axes(tree: UrdfTree) -> dict[str, np.ndarray]:
    """Two joints that turn about an axis a little off the drawing's."""
    from almond_axol.camera_calibration.solve import tilted_axis

    return {
        "left_s2_0": tilted_axis(tree.joints["left_s2_0"].axis, np.radians([0, 0.8])),
        "right_e1_0": tilted_axis(
            tree.joints["right_e1_0"].axis, np.radians([0.5, -0.2])
        ),
    }


def _mount_doc(tree: UrdfTree, **overrides) -> dict:
    from almond_axol.camera_calibration.procedure import (
        arm_mount_entries,
        axis_entries,
    )

    return _doc(
        tree,
        arm_mounts=arm_mount_entries(ARM_MOUNTS),
        joint_axes=axis_entries(_joint_axes(tree)),
        **overrides,
    )


def test_arm_mounts_turn_the_whole_arm(home: Path) -> None:
    from almond_axol.camera_calibration.solve import fk_turned

    tree = UrdfTree.load(NANO)
    write(_mount_doc(tree), home / "calibration.json")
    model = _resolve(home)
    assert model.in_use and set(model.applied) == set(calibrated.PARTS)
    assert set(model.arm_mounts) == set(ARM_MOUNTS)
    status = model.status()
    np.testing.assert_allclose(
        status["arm_mounts_deg"]["left_s1_0"], [1.6, -0.8, 1.4], atol=1e-3
    )
    assert "Arm mounts: left_s1_0 turned" in model.log_line()
    axes = _joint_axes(tree)
    assert set(model.joint_axes) == set(axes)
    assert status["joint_axis_tilts_deg"]["left_s2_0"] == pytest.approx(0.8, abs=1e-3)
    live = UrdfTree.load(model.path)
    truth = _truth(tree)
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(20):
        q = _random_q(rng)
        true = _true_q(q)
        for side in ("left", "right"):
            for link in (f"{side}_s2", f"{side}_gripper", f"{side}_wrist_camera"):
                want = fk_turned(tree, "root", link, true, ARM_MOUNTS, axes)
                worst = max(worst, float(np.abs(want - live.fk("root", link, q)).max()))
            child = f"{side}_wrist_camera_optical"
            want = (
                fk_turned(tree, "root", f"{side}_w2", true, ARM_MOUNTS, axes)
                @ truth[child]
            )
            worst = max(worst, float(np.abs(want - live.fk("root", child, q)).max()))
        # The body and the head camera don't move.
        np.testing.assert_allclose(
            live.fk("root", "head_camera_left_optical", q),
            truth["head_camera_left_optical"],
            atol=1e-9,
        )
    assert worst < 1e-9
    # The Mink solver's model takes them too.
    from almond_axol.policy.mink_ik import PINNED_URDF

    derived = calibrated.derived_urdf(PINNED_URDF, model.urdf)
    pinned, turned = UrdfTree.load(PINNED_URDF), UrdfTree.load(derived)
    q = _random_q(np.random.default_rng(4))
    for side in ("left", "right"):
        np.testing.assert_allclose(
            turned.fk("root", f"{side}_w2", q),
            fk_turned(pinned, "root", f"{side}_w2", _true_q(q), ARM_MOUNTS, axes),
            atol=1e-9,
        )


def test_an_arm_mount_over_the_limit_leaves_that_arm_out(home: Path) -> None:
    from almond_axol.camera_calibration.procedure import arm_mount_entries

    tree = UrdfTree.load(NANO)
    mounts = dict(ARM_MOUNTS)
    mounts["right_s1_0"] = Rotation.from_rotvec(np.radians([9.0, 0, 0])).as_matrix()
    write(_doc(tree, arm_mounts=arm_mount_entries(mounts)), home / "calibration.json")
    model = _resolve(home)
    assert "right_joint_offsets" not in model.applied
    assert "right_wrist_camera" not in model.applied
    assert set(model.arm_mounts) == {"left_s1_0"}
    assert {s.code for s in model.skipped} == {"mount"}
    assert "shoulder bar" in model.message()
    assert "over 8 degrees" in model.message()


def test_an_arm_mount_over_a_joint_offsets_limit_is_used(home: Path) -> None:
    """A turn on the shoulder bar gets more room than a joint zero: 6
    degrees is a real mounting, not a joint zeroed in the wrong place."""
    from almond_axol.camera_calibration.procedure import arm_mount_entries

    tree = UrdfTree.load(NANO)
    mounts = dict(ARM_MOUNTS)
    mounts["right_s1_0"] = Rotation.from_rotvec(np.radians([6.0, 0, 0])).as_matrix()
    write(_doc(tree, arm_mounts=arm_mount_entries(mounts)), home / "calibration.json")
    model = _resolve(home)
    assert set(model.arm_mounts) == {"left_s1_0", "right_s1_0"}
    assert "right_wrist_camera" in model.applied
    assert not {s.code for s in model.skipped} & {"mount"}


def test_the_recorder_turns_the_arms_as_the_model_does(home: Path) -> None:
    import tests.test_mcap_recording as recording
    from almond_axol.camera_calibration.procedure import (
        arm_mount_entries,
        axis_entries,
    )
    from almond_axol.recording.mcap.mounts import episode_frames, mounted_joints

    scene = recording._jelly_scene(home)  # noqa: SLF001
    axes = _joint_axes(scene.tree)
    doc = recording._calibration_doc(  # noqa: SLF001
        scene,
        robot_serial=SERIAL,
        joint_offsets_rad=dict(OFFSETS),
        arm_mounts=arm_mount_entries(ARM_MOUNTS),
        joint_axes=axis_entries(axes),
    )
    for entry in doc["transforms"]:
        entry.pop("camera_serial", None)
    write(doc, home / "calibration.json")
    frames = episode_frames(scene, home / "calibration.json", SERIAL)
    model = _resolve(home, urdf_path(AxolModel.MOBILE))
    joints = mounted_joints(scene, frames)
    assert set(joints) == set(ARM_MOUNTS) | set(axes)
    live = UrdfTree.load(model.path)
    for name, joint in joints.items():
        if name in ARM_MOUNTS:
            np.testing.assert_allclose(
                joint.origin, live.joints[name].origin, atol=1e-9
            )
        np.testing.assert_allclose(joint.axis, live.joints[name].axis, atol=1e-9)


def test_an_axis_tilted_over_the_limit_leaves_that_arm_out(home: Path) -> None:
    from almond_axol.camera_calibration.procedure import axis_entries
    from almond_axol.camera_calibration.solve import tilted_axis

    tree = UrdfTree.load(NANO)
    axes = {"left_e2_0": tilted_axis(tree.joints["left_e2_0"].axis, np.radians([4, 0]))}
    write(_doc(tree, joint_axes=axis_entries(axes)), home / "calibration.json")
    model = _resolve(home)
    assert "left_joint_offsets" not in model.applied
    assert "right_joint_offsets" in model.applied
    assert {s.code for s in model.skipped} == {"axis"}
    assert model.joint_axes == {}


# -- the session and its status -----------------------------------------------


def test_teleop_resolves_the_model_once_and_passes_it_down(home: Path) -> None:
    from almond_axol.cli import teleop as teleop_cli
    from almond_axol.cli.config import TeleopCmdConfig

    write(_doc(UrdfTree.load(NANO)), home / "calibration.json")
    cfg = TeleopCmdConfig()
    cfg.kinematics.robot_model = "mobile"
    cfg.kinematics.jelly_design = "v2"
    cfg.kinematics.wrist_camera = "zed_x_nano"
    assert teleop_cli._session_urdf(cfg) == str(NANO)  # noqa: SLF001
    model = teleop_cli._resolve_calibrated_model(cfg)  # noqa: SLF001
    try:
        assert model.in_use and model.nominal == NANO
        assert cfg.kinematics.model_urdf == str(model.path)
        # The scene, the planner and the IK worker all get this one file.
        assert teleop_cli._session_urdf(cfg) == str(model.path)  # noqa: SLF001
        assert calibrated.session() is model
        status = calibrated.status()
        assert status["session"] is True and status["in_use"] is True
        assert status["message"] == "In use by Teleop."
        assert status["joint_offsets_deg"]["left_s2_0"] == pytest.approx(0.802)
        assert status["model"] == NANO.name and status["model_id"]
        assert calibrated.live_urdf(NANO) == model.path
        # Another robot model's drawing stays its own.
        other = urdf_path(AxolModel.STANDALONE)
        assert calibrated.live_urdf(other) == other
    finally:
        teleop_cli._release_calibrated_model(cfg, model)  # noqa: SLF001
    assert cfg.kinematics.model_urdf is None and calibrated.session() is None

    # Off, and in the simulator, the session uses the bundled model.
    cfg.kinematics.use_calibration = False
    model = teleop_cli._resolve_calibrated_model(cfg)  # noqa: SLF001
    assert not model.in_use and cfg.kinematics.model_urdf is None
    assert calibrated.status()["reason"] == calibrated.REASON_OFF
    teleop_cli._release_calibrated_model(cfg, model)  # noqa: SLF001
    cfg.kinematics.use_calibration = True
    cfg.sim = True
    model = teleop_cli._resolve_calibrated_model(cfg)  # noqa: SLF001
    assert model.reason == calibrated.REASON_SIM
    assert teleop_cli._session_urdf(cfg) == str(NANO)  # noqa: SLF001
    teleop_cli._release_calibrated_model(cfg, model)  # noqa: SLF001


def test_the_status_before_teleop_starts_is_what_it_will_use(home: Path) -> None:
    status = calibrated.status(NANO)
    assert status["session"] is False and status["in_use"] is False
    assert status["reason"] == calibrated.REASON_NO_FILE
    write(_doc(UrdfTree.load(NANO)), home / "calibration.json")
    calibrated._preview = None  # noqa: SLF001
    status = calibrated.status(NANO)
    assert status["in_use"] is True and status["session"] is False
    assert calibrated.live_urdf(NANO) != NANO


def test_the_server_reports_the_status_and_serves_the_model(home: Path) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.serve import app as app_module

    write(_doc(UrdfTree.load(NANO)), home / "calibration.json")
    model = calibrated.start_session(
        NANO,
        calibration_path=home / "calibration.json",
        robot_serial=SERIAL,
        joint_zero_path=home / "joint_zero.json",
    )
    with TestClient(app_module.create_app()) as client:
        status = client.get("/api/calibration/status").json()
        assert status["in_use"] is True and status["session"] is True
        assert status["applied"]["left_wrist_camera"] is True
        assert client.get("/api/scene/status").json()["calibration"] == status
        served = client.get(f"/api/urdf/{NANO.name}")
        assert served.status_code == 200
        assert served.text == model.path.read_text()
        assert calibrated._HEADER in served.text  # noqa: SLF001
        # Meshes and other models are the bundled files.
        other = urdf_path(AxolModel.STANDALONE)
        assert client.get(f"/api/urdf/{other.name}").text == other.read_text()
        calibrated.end_session(model)
        calibrated._preview = None  # noqa: SLF001
        (home / "calibration.json").unlink()
        assert client.get(f"/api/urdf/{NANO.name}").text == NANO.read_text()
        status = client.get("/api/calibration/status").json()
        assert status["in_use"] is False and status["session"] is False


def test_the_headset_server_serves_the_model_too(home: Path) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.vr.config import VRServerConfig
    from almond_axol.vr.server import VRServer

    write(_doc(UrdfTree.load(NANO)), home / "calibration.json")
    model = calibrated.start_session(
        NANO,
        calibration_path=home / "calibration.json",
        robot_serial=SERIAL,
        joint_zero_path=home / "joint_zero.json",
    )
    client = TestClient(VRServer(VRServerConfig(port=0))._build_app())  # noqa: SLF001
    assert client.get(f"/urdf/{NANO.name}").text == model.path.read_text()
    # Meshes and unknown names go to the bundled files.
    mesh = next((NANO.parent / "meshes").rglob("*.stl"))
    relative = mesh.relative_to(NANO.parent).as_posix()
    assert client.get(f"/urdf/{relative}").content == mesh.read_bytes()
    assert client.get("/urdf/nothing.urdf").status_code == 404
    calibrated.end_session(model)


def test_the_agents_kept_corrections_start_over_on_a_calibrated_model() -> None:
    """A line-up correction learned on the nominal model would correct a
    calibrated arm twice."""
    from types import SimpleNamespace

    from almond_axol.agent.robot import RobotTools

    kin = SimpleNamespace(
        robot_model=AxolModel.MOBILE,
        gripper="parallel",
        jelly="v2",
        wrist_camera="zed_x_nano",
        urdf=None,
    )
    session = SimpleNamespace(
        controller=SimpleNamespace(planner=SimpleNamespace(kinematics=kin))
    )
    tools = SimpleNamespace(_session_fn=lambda: session)
    nominal = RobotTools.camera_setup(tools)
    assert nominal.endswith("mobile/parallel/v2/zed_x_nano")
    kin.urdf = "/cache/axol_jelly_v2_nano.cal-9b1789904317addf.urdf"
    assert RobotTools.camera_setup(tools) == f"{nominal}/9b1789904317addf"


def test_collection_refuses_a_calibrated_teleop_model() -> None:
    from almond_axol.lerobot.robot.config_axol import require_bundled_ik_model

    require_bundled_ik_model(KinematicsConfig())
    with pytest.raises(ValueError, match="IK model mismatch"):
        require_bundled_ik_model(KinematicsConfig(model_urdf="/tmp/model.urdf"))


def test_the_setting_is_teleops_own(tmp_path: Path) -> None:
    from almond_axol.serve.settings import SettingsStore, settings_schema

    (entry,) = [
        setting
        for category in settings_schema()
        for setting in category["settings"]
        if setting["key"] == "kinematics.use_calibration"
    ]
    assert entry["label"] == "Use camera calibration" and entry["default"] is True
    store = SettingsStore(tmp_path / "settings.json")
    store.update(values={"kinematics.use_calibration": False})
    assert store.merged_args("teleop", {})["kinematics.use_calibration"] is False
    assert not any(
        "use_calibration" in key for key in store.merged_args("collect-data", {})
    )
