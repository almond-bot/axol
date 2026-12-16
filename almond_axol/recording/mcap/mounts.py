"""Every ``/tf_static`` transform of one episode, and where each came from.

The URDF places every fixed frame from CAD. Three sources replace or add to
it, per episode:

- **The camera calibration file** (``axol calibration.cameras``), when it
  exists, passed (or the recording allows a failed one), and names this
  robot. Each of its transforms gives a
  frame's pose in another frame rigidly attached to it (for example the head
  camera's left optical frame in ``root``). The tree keeps its shape: the
  measured pose becomes the frame's own fixed joint, solved through the CAD
  chain between the two frames, so a TF lookup between them returns the
  file's value. Reading the file and placing its frames are
  :mod:`almond_axol.kinematics.calibrated`'s, shared with live Teleop's
  model, so an episode's tree and the live scene agree.
- **The ZED factory stereo calibration** places the right head eye from the
  left one (after the left eye's own measured or CAD placement).
- **Frames the URDF lacks**: each gripper's tool centre (``<side>_tcp``) and
  each camera IMU (``head_camera_imu``, from the camera's factory
  camera-to-IMU transform).

Moving joints nothing measures are written once at zero, as before.

The calibration file can also give arm joint offsets (``joint_offsets_rad``);
:func:`joint_offsets` picks the ones an episode adds to every arm joint
position it writes (``/joint_states``, the arms on ``/tf``, ``/ee_pose``,
``/joint_command``, ``/ee_target``), and arm mounts (``arm_mounts``), which
:func:`mounted_joints` puts in the arms' first joints for ``/tf`` and the
end-effector poses.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ...camera_calibration.file import CameraCalibration, FrameTransform
from ...kinematics.calibrated import (
    measured_edge,
    mount_edges,
    offset_origin,
    read_calibration,
)
from .scene import Scene, camera_frame_id

_logger = logging.getLogger(__name__)

CALIBRATION = "calibration"
ZED_FACTORY = "zed_factory"
URDF = "urdf"
GRIPPER_MODEL = "gripper_model"
ASSUMED_ZERO = "urdf_at_zero"

RIGHT_EYE = "head_camera_right_optical"
LEFT_EYE = "head_camera_left_optical"


@dataclass
class StaticFrame:
    parent: str
    child: str
    transform: np.ndarray
    source: str


@dataclass
class EpisodeFrames:
    """The static frames of one episode."""

    frames: list[StaticFrame]
    # The calibration file used, or None.
    calibration: CameraCalibration | None = None
    # Why no file was used ("" when one was).
    problem: str = ""
    # File transforms left out, each with the reason.
    skipped: list[str] = field(default_factory=list)
    # calibrated, partial or uncalibrated (see :func:`resolve`).
    status: str = "uncalibrated"
    # Fixed joints whose transform differs from the URDF: child -> transform.
    edges: dict[str, np.ndarray] = field(default_factory=dict)
    # Frames that are not in the URDF: (parent, child, transform).
    added: list[tuple[str, str, np.ndarray]] = field(default_factory=list)

    def sources(self) -> dict[str, str]:
        return {f.child: f.source for f in self.frames}


def joint_offsets(scene: Scene, frames: EpisodeFrames) -> dict[str, float]:
    """The calibration file's joint offsets (rad) for this robot's arm joints.

    An episode adds them to every arm joint position it writes, measured and
    commanded, because the file's wrist camera mounts were fitted with them.
    Empty without a file in use.
    """
    calibration = frames.calibration
    if calibration is None:
        return {}
    names = {name for joints in scene.arm_joints.values() for name in joints}
    return {
        name: float(value)
        for name, value in sorted(calibration.joint_offsets.items())
        if name in names and value != 0.0
    }


def mounted_joints(scene: Scene, frames: EpisodeFrames) -> dict[str, Any]:
    """The arm joints the calibration file turns or tilts: the arms' first
    joints with its arm mounts in their origins, and the joints with a
    fitted axis turning about it, by joint name (see
    :mod:`almond_axol.kinematics.calibrated`). Empty without a file in use,
    or one without either."""
    calibration = frames.calibration
    if calibration is None:
        return {}
    names = {name for joints in scene.arm_joints.values() for name in joints}
    out: dict[str, Any] = {}
    for name, rotation in sorted(calibration.arm_mounts.items()):
        joint = scene.tree.joints.get(name)
        if name not in names or joint is None:
            continue
        out[name] = replace(joint, origin=offset_origin(joint, 0.0, rotation))
    for name, axis in sorted(calibration.joint_axes.items()):
        joint = out.get(name, scene.tree.joints.get(name))
        if name not in names or joint is None:
            continue
        out[name] = replace(joint, axis=np.asarray(axis, np.float64))
    return out


def _measured_edge(
    scene: Scene, edges: dict[str, np.ndarray], entry: FrameTransform
) -> tuple[np.ndarray | None, str, set[str]]:
    """The child's own joint transform that puts it where ``entry`` says
    (:func:`almond_axol.kinematics.calibrated.measured_edge`, which live
    Teleop's model uses too)."""
    return measured_edge(scene.tree, edges, entry)


def _camera_serials(scene: Scene) -> dict[str, int]:
    """The serial of the camera behind each recorded optical frame."""
    out: dict[str, int] = {}
    for camera in scene.cameras.values():
        if camera.serial is None:
            continue
        out[camera.frame_id] = camera.serial
        if camera.camera == "overhead" and camera.stereo:
            for eye in ("left", "right"):
                out[camera_frame_id(camera.camera, eye)] = camera.serial
    return out


def _apply_file(
    scene: Scene,
    calibration: CameraCalibration,
    edges: dict[str, np.ndarray],
    frame_names: dict[str, str] | None = None,
) -> tuple[set[str], list[str]]:
    """Put the file's frames into ``edges``. Returns (frames placed, skipped).

    The file may name frames by their defaults or by their ``frame_names``
    renames; renamed names are read back to the defaults.
    """
    serials = _camera_serials(scene)
    pending: list[FrameTransform] = []
    skipped: list[str] = []
    default = {new: old for old, new in (frame_names or {}).items()}
    for entry in calibration.transforms:
        if entry.parent in default or entry.child in default:
            entry = replace(
                entry,
                parent=default.get(entry.parent, entry.parent),
                child=default.get(entry.child, entry.child),
            )
        fitted = serials.get(entry.child)
        if (
            entry.camera_serial is not None
            and fitted is not None
            and fitted != entry.camera_serial
        ):
            skipped.append(
                f"{entry.child}: measured on camera SN{entry.camera_serial}, "
                f"but SN{fitted} is fitted now"
            )
            continue
        pending.append(entry)
    _edges, placed, unplaced = mount_edges(scene.tree, pending, edges)
    return placed, skipped + unplaced


def resolve(
    scene: Scene,
    calibration: CameraCalibration | None = None,
    problem: str = "",
    imu_poses: dict[str, np.ndarray] | None = None,
    frame_names: dict[str, str] | None = None,
) -> EpisodeFrames:
    """Every static frame of an episode.

    ``imu_poses`` maps a camera IMU's frame to its pose in the camera's left
    optical frame (the camera's factory value). ``frame_names`` are the
    episode's frame renames, which the calibration file may use.
    """
    tree = scene.tree
    edges: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}
    skipped: list[str] = []
    if calibration is not None:
        placed, skipped = _apply_file(scene, calibration, edges, frame_names)
        for child in placed:
            sources[child] = CALIBRATION
        if not placed:
            problem = (
                f"none of the transforms in {calibration.path.name} apply to this robot"
            )
            calibration = None
    left_eye = tree.parent_joint.get(LEFT_EYE)
    right_eye = tree.parent_joint.get(RIGHT_EYE)
    if (
        scene.stereo is not None
        and RIGHT_EYE not in edges
        and left_eye is not None
        and right_eye is not None
        and left_eye.parent == right_eye.parent
        and not left_eye.moving
        and not right_eye.moving
    ):
        edges[RIGHT_EYE] = edges.get(LEFT_EYE, left_eye.origin) @ scene.stereo
        sources[RIGHT_EYE] = ZED_FACTORY

    frames: list[StaticFrame] = []
    for joint in tree.joints.values():
        if joint.moving:
            continue
        frames.append(
            StaticFrame(
                joint.parent,
                joint.child,
                edges.get(joint.child, joint.origin),
                sources.get(joint.child, URDF),
            )
        )
    for name in scene.assumed_joints():
        joint = tree.joints[name]
        frames.append(
            StaticFrame(
                joint.parent,
                joint.child,
                joint.transform(tree.value(joint, {})),
                ASSUMED_ZERO,
            )
        )
    added: list[tuple[str, str, np.ndarray]] = []
    for parent, child, transform in scene.tool_frames():
        added.append((parent, child, transform))
        frames.append(StaticFrame(parent, child, transform, GRIPPER_MODEL))
    for child, transform in (imu_poses or {}).items():
        parent = scene.imu_parent(child)
        if parent is None or tree.has_link(child):
            continue
        added.append((parent, child, transform))
        frames.append(StaticFrame(parent, child, transform, ZED_FACTORY))

    out = EpisodeFrames(
        frames=frames,
        calibration=calibration,
        problem=problem,
        skipped=skipped,
        edges=edges,
        added=added,
    )
    out.status = _status(scene, out.sources())
    return out


def _status(scene: Scene, sources: dict[str, str]) -> str:
    """``calibrated`` when every recorded camera is placed from measurements,
    ``uncalibrated`` when none is, else ``partial``."""
    measured = []
    for camera in scene.cameras.values():
        source = sources.get(camera.frame_id)
        if camera.frame_id == RIGHT_EYE and source == ZED_FACTORY:
            source = sources.get(LEFT_EYE)
        measured.append(source == CALIBRATION)
    if measured and all(measured):
        return "calibrated"
    return "partial" if any(measured) else "uncalibrated"


def episode_frames(
    scene: Scene,
    calibration_path: Path,
    robot_serial: str | None,
    imu_poses: dict[str, np.ndarray] | None = None,
    frame_names: dict[str, str] | None = None,
    allow_failed: bool = False,
) -> EpisodeFrames:
    """Read the calibration file and resolve the episode's static frames."""
    calibration, problem = read_calibration(
        calibration_path, robot_serial, allow_failed
    )
    frames = resolve(scene, calibration, problem, imu_poses, frame_names)
    for reason in frames.skipped:
        _logger.warning("Camera calibration: %s", reason)
    return frames
