"""The robot's kinematic model with its camera calibration applied.

``axol calibration.cameras`` measures, per robot, where the head camera sits
in ``root``, where each wrist camera sits in its arm's last link
(``<side>_w2``), and a zero offset for six joints of each arm (see
:mod:`almond_axol.camera_calibration`). This module turns that file into one
URDF that every live consumer loads: the 3D scene, the robot mask, the arm
planner, the IK workers, the agent and the Teleop page's robot drawing. MCAP
recording places its frames with the same functions (:func:`mount_edges`,
:func:`read_calibration`), so a recorded transform tree and the live model
agree.

Sign convention
───────────────
The calibration solver models a fitted joint as *corrected position =
reported position + offset* and poses the arm with the nominal URDF at the
corrected positions (``camera_calibration/solve.py``:
``tree.fk("root", mount, {n: v + offset})``). So the true pose at the reported
joints ``q`` is ``FK_nominal(q + offset)``.

A revolute joint's transform is ``origin @ R(axis, q)``. Rotations about one
axis commute, so ``origin @ R(axis, q + offset) = (origin @ R(axis, offset))
@ R(axis, q)``. The calibrated model therefore replaces each fitted joint's
origin with ``origin @ R(axis, offset)`` and leaves the joint itself alone:

* ``FK_calibrated(q_reported)`` is the true pose, for every link below the
  joint (the collision shapes move with their links);
* joint values stay reported angles, so the rest pose, park to zero, the
  joint limits, the start-pose check and saved joint poses are unchanged.

An arm mount (``arm_mounts``: how the whole arm sits turned on the shoulder
bar, fitted with the wrist cameras' IMUs as the level) is a rotation after
the arm's first joint's origin, so it goes into that origin the same way:
``origin @ mount @ R(axis, offset)``. It holds that joint's offset, so the
calibration fits no separate shoulder 1 offset with it. A fitted joint axis
(``joint_axes``) replaces that joint's ``<axis>``: the joint then turns
about the line it really turns about, and its child is where it was at
zero.

Each camera transform in the file is the child frame's pose in the parent
frame. It becomes the child's own fixed joint, solved through the fixed chain
between the two frames, exactly as the recorder does. Frames that belong to
the same camera follow rigidly (:data:`FOLLOWERS`): the head camera's right
eye keeps its place relative to the left eye, and a ZED X Nano's lens frame
keeps its place relative to ``<side>_wrist_camera_optical``.

What is applied
───────────────
A file is used only when it parses, passed its checks, names this robot and
has not expired (:meth:`CameraCalibration.problem_for`). Then each part is
judged on its own, against the limits the calibration guide documents:

* an arm (its joint offsets and its wrist camera, which were fitted
  together) is left out when the arm was zeroed after the calibration, when
  one of its offsets is over :data:`MAX_JOINT_OFFSET_RAD`, when it sits
  turned on the shoulder bar more than :data:`MAX_ARM_MOUNT_RAD`, or when the file's
  arm accuracy numbers are over :data:`MAX_ARM_MM` / :data:`MAX_ARM_DEG`;
* a camera is left out when it sits further from CAD than
  :data:`MAX_CAMERA_MM` / :data:`MAX_CAMERA_DEG`, or the model has no frame
  for it.

The head camera does not depend on the arms staying zeroed, so it is kept
when an arm is left out.

One model per session
─────────────────────
Teleop calls :func:`start_session` once, puts the result's path in
``KinematicsConfig.model_urdf`` and passes that down; nothing else decides.
:func:`status` reports the running session's model (or what the next session
will use).

No JAX here: the recorder process and the scene worker import this module.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..camera_calibration.file import DEFAULT_PATH as CALIBRATION_PATH
from ..camera_calibration.file import (
    CalibrationFileError,
    CameraCalibration,
    FrameTransform,
    parse_time,
)
from ..camera_calibration.file import load as load_calibration_file
from ..recording.mcap.urdf_tree import (
    UrdfJoint,
    UrdfTree,
    axis_angle_matrix,
    rpy_from_matrix,
)

_logger = logging.getLogger(__name__)

SIDES = ("left", "right")
# The limits the calibration guide documents (docs/operations/camera-calibration.mdx).
MAX_JOINT_OFFSET_RAD = math.radians(5.0)
MAX_ARM_MOUNT_RAD = math.radians(8.0)
MAX_CAMERA_MM = 25.0
MAX_CAMERA_DEG = 6.0
# The same for the camera in the motorized head, whose lens the CAD does not
# show (the model's is an estimate). The fixed head camera looks 30 degrees
# down, so a calibration made with that head stays outside.
MAX_HEAD_CAMERA_MM = 60.0
MAX_HEAD_CAMERA_DEG = 15.0
# The motorized head's joints. Its camera is measured in the link they turn
# (head_tilt); a camera measured in root is taken with both at zero.
HEAD_JOINTS = ("head_pan_0", "head_tilt_0")
MAX_ARM_MM = 10.0
MAX_ARM_DEG = 5.0
# A joint axis tilted further than this from the drawing's is a bent arm or a
# bad fit, not a measurement (degrees).
MAX_AXIS_TILT_DEG = 3.0

HEAD_FRAME = "head_camera_left_optical"
# Frames that ride with a measured camera frame: each keeps its nominal pose
# relative to it, unless the file places it too.
FOLLOWERS: dict[str, tuple[str, ...]] = {
    HEAD_FRAME: ("head_camera_right_optical",),
    "left_wrist_camera_optical": (
        "left_wrist_nano_left_optical",
        "left_wrist_nano_right_optical",
    ),
    "right_wrist_camera_optical": (
        "right_wrist_nano_left_optical",
        "right_wrist_nano_right_optical",
    ),
}

# The optical frames behind each camera slot (the camera settings' names).
SLOT_FRAMES: dict[str, tuple[str, ...]] = {
    "overhead": (HEAD_FRAME, "head_camera_right_optical"),
    "left_arm": ("left_wrist_camera_optical",),
    "right_arm": ("right_wrist_camera_optical",),
}

# The parts a status names.
HEAD_CAMERA = "head_camera"
PARTS = (
    HEAD_CAMERA,
    "left_joint_offsets",
    "left_wrist_camera",
    "right_joint_offsets",
    "right_wrist_camera",
)

# Why a whole file is not used (``CalibratedModel.reason``).
REASON_OFF = "off"
REASON_SIM = "sim"
REASON_NO_FILE = "no_file"
REASON_UNREADABLE = "unreadable"
REASON_FAILED = "failed"
REASON_EXPIRED = "expired"
REASON_OTHER_ROBOT = "other_robot"
REASON_NO_SERIAL = "no_serial"
REASON_NOTHING_APPLIES = "nothing_applies"
REASON_NO_CACHE = "no_cache"

_HEADER = "almond-calibrated-model"
_HEADER_RE = re.compile(r"<!--\s*" + _HEADER + r"\s+(\{.*?\})\s*-->", re.S)
_JOINT_RE = re.compile(
    r'(?P<open><joint\b[^>]*\bname="(?P<name>[^"]+)"[^>]*>)(?P<body>.*?)</joint>',
    re.S,
)
_ORIGIN_RE = re.compile(r"<origin\b[^>]*?/>|<origin\b[^>]*>\s*</origin>")
_AXIS_RE = re.compile(r"<axis\b[^>]*?/>|<axis\b[^>]*>\s*</axis>")
_ROBOT_RE = re.compile(r"<robot\b[^>]*>")


# -- frames -------------------------------------------------------------------


def read_calibration(
    path: Path, robot_serial: str | None, allow_failed: bool = False
) -> tuple[CameraCalibration | None, str]:
    """The usable calibration file at ``path`` and ``""``, or ``None`` and why not.

    ``allow_failed`` also uses a file whose calibration failed its checks (the
    recorder's test recordings).
    """
    try:
        calibration = load_calibration_file(path)
    except CalibrationFileError as exc:
        return None, str(exc)
    if calibration is None:
        return None, f"there is no camera calibration file ({path})"
    problem = calibration.problem_for(robot_serial, allow_failed=allow_failed)
    if problem is not None:
        return None, problem
    return calibration, ""


def _rigid_chain(tree: UrdfTree, frame: str) -> list[str]:
    """``frame`` and the links above it reached through fixed joints, or the
    motorized head's (at zero, as a calibration measures it)."""
    out = [frame]
    link = frame
    while True:
        joint = tree.parent_joint.get(link)
        if joint is None or (joint.moving and joint.name not in HEAD_JOINTS):
            return out
        link = joint.parent
        out.append(link)


def _pose_in(
    tree: UrdfTree, edges: Mapping[str, np.ndarray], frame: str, ancestor: str
) -> np.ndarray:
    """``frame``'s pose in ``ancestor`` along :func:`_rigid_chain` (``edges``
    first)."""
    chain = []
    link = frame
    while link != ancestor:
        joint = tree.parent_joint[link]
        chain.append(joint)
        link = joint.parent
    out = np.eye(4)
    for joint in reversed(chain):
        out = out @ edges.get(joint.child, joint.origin)
    return out


def _head_between(tree: UrdfTree, parent: str, child: str) -> bool:
    """Whether the motorized head turns ``child`` against ``parent``."""

    def above(link: str) -> set[str]:
        out = set()
        while (joint := tree.parent_joint.get(link)) is not None:
            out.add(joint.name)
            link = joint.parent
        return out

    return bool((above(parent) ^ above(child)) & set(HEAD_JOINTS))


def _on_head(tree: UrdfTree, link: str) -> bool:
    """Whether ``link`` rides on the motorized head."""
    return _head_between(tree, tree.root, link)


def measured_edge(
    tree: UrdfTree, edges: Mapping[str, np.ndarray], entry: FrameTransform
) -> tuple[np.ndarray | None, str, set[str]]:
    """The child's own joint transform that puts it where ``entry`` says.

    ``edges`` are joint transforms already replaced (by child link). Returns
    ``(transform, "", frames it depends on)``, or ``(None, reason, _)``.
    """
    parent, child = entry.parent, entry.child
    for name in (parent, child):
        if not tree.has_link(name):
            return None, f"{child}: there is no {name} frame on this robot", set()
    joint = tree.parent_joint.get(child)
    if joint is None or joint.moving:
        return None, f"{child}: not a fixed frame", set()
    child_chain = _rigid_chain(tree, joint.parent)
    parent_chain = _rigid_chain(tree, parent)
    if child in parent_chain:
        return (
            None,
            f"{child}: placed relative to {parent}, which hangs below it",
            set(),
        )
    common = next((link for link in parent_chain if link in child_chain), None)
    if common is None:
        return (
            None,
            f"{child}: {parent} moves relative to it (a moving joint is between them)",
            set(),
        )
    depends = set(parent_chain[: parent_chain.index(common)]) | set(
        child_chain[: child_chain.index(common)]
    )
    if _head_between(tree, parent, child):
        mm, deg = _difference(
            np.linalg.inv(_pose_in(tree, {}, parent, common))
            @ _pose_in(tree, {}, child, common),
            entry.matrix(),
        )
        if mm > MAX_HEAD_CAMERA_MM or deg > MAX_HEAD_CAMERA_DEG:
            return (
                None,
                f"{child}: it is {mm:.0f} mm and {deg:.0f} degrees from where the "
                "motorized head has the camera, so it was measured with another "
                "head. Calibrate the cameras again",
                set(),
            )
    to_parent = _pose_in(tree, edges, parent, common)
    to_mount = _pose_in(tree, edges, joint.parent, common)
    return np.linalg.inv(to_mount) @ to_parent @ entry.matrix(), "", depends


def mount_edges(
    tree: UrdfTree,
    transforms: list[FrameTransform] | tuple[FrameTransform, ...],
    edges: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], set[str], list[str]]:
    """Put measured frames into ``edges`` (fixed joint transforms by child).

    Returns ``(edges, frames placed, skipped)``, each skipped entry a reason.
    A frame placed relative to another measured frame waits for that one.
    """
    edges = {} if edges is None else edges
    pending = list(transforms)
    skipped: list[str] = []
    placed: set[str] = set()
    children = {e.child for e in pending}
    while pending:
        progress = False
        for entry in list(pending):
            transform, reason, depends = measured_edge(tree, edges, entry)
            if transform is None:
                skipped.append(reason)
                pending.remove(entry)
                children.discard(entry.child)
                progress = True
                continue
            if (depends & children) - placed - {entry.child}:
                continue
            edges[entry.child] = transform
            placed.add(entry.child)
            pending.remove(entry)
            progress = True
        if not progress:
            skipped += [
                f"{e.child}: placed in a loop of measured frames" for e in pending
            ]
            break
    return edges, placed, skipped


def follower_edges(
    tree: UrdfTree, edges: dict[str, np.ndarray], placed: set[str]
) -> list[str]:
    """Move each placed camera's :data:`FOLLOWERS` with it. Returns the
    frames moved."""
    moved: list[str] = []
    for lead, followers in FOLLOWERS.items():
        if lead not in placed:
            continue
        lead_joint = tree.parent_joint[lead]
        for name in followers:
            joint = tree.parent_joint.get(name)
            if joint is None or joint.moving or name in placed or name in edges:
                continue
            chain = _rigid_chain(tree, joint.parent)
            lead_chain = _rigid_chain(tree, lead_joint.parent)
            common = next((link for link in lead_chain if link in chain), None)
            if common is None:
                continue
            # The follower in the lead's frame, from the nominal model.
            nominal_lead = _pose_in(tree, {}, lead, common)
            nominal_self = _pose_in(tree, {}, name, common)
            in_lead = np.linalg.inv(nominal_lead) @ nominal_self
            to_mount = _pose_in(tree, edges, joint.parent, common)
            lead_now = _pose_in(tree, edges, lead, common)
            edges[name] = np.linalg.inv(to_mount) @ lead_now @ in_lead
            moved.append(name)
    return moved


def offset_origin(
    joint: UrdfJoint,
    offset: float,
    mount: np.ndarray | None = None,
    axis: np.ndarray | None = None,
) -> np.ndarray:
    """``joint``'s origin with a zero ``offset`` (rad) baked in: the joint
    then reads the reported angle and poses its child at the true one.
    ``mount`` (3x3) turns the whole arm first: ``origin @ mount``. ``axis``
    is the axis the joint really turns about, when it was fitted."""
    out = joint.origin.copy()
    turn = np.eye(3) if mount is None else np.asarray(mount, np.float64)
    about = joint.axis if axis is None else np.asarray(axis, np.float64)
    out[:3, :3] = joint.origin[:3, :3] @ turn @ axis_angle_matrix(about, offset)
    return out


def rotvec_deg(rotation: np.ndarray) -> list[float]:
    """A rotation as its rotation vector, in degrees."""
    r = np.asarray(rotation, np.float64)
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0)))
    if angle < 1e-12:
        return [0.0, 0.0, 0.0]
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    axis /= 2.0 * math.sin(angle)
    return [float(v) for v in np.degrees(axis * angle)]


def _difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation (mm) and rotation (degrees) between two poses."""
    mm = float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1000.0
    r = a[:3, :3].T @ b[:3, :3]
    angle = math.acos(min(1.0, max(-1.0, (float(np.trace(r)) - 1.0) / 2.0)))
    return mm, math.degrees(angle)


# -- the URDF text ------------------------------------------------------------


def _origin_tag(transform: np.ndarray) -> str:
    xyz = " ".join(repr(float(v)) for v in transform[:3, 3])
    rpy = " ".join(repr(float(v)) for v in rpy_from_matrix(transform[:3, :3]))
    return f'<origin xyz="{xyz}" rpy="{rpy}" />'


def patch_urdf(
    xml: str,
    origins: Mapping[str, np.ndarray],
    header: Mapping[str, Any] | None = None,
    axes: Mapping[str, np.ndarray] | None = None,
) -> str:
    """``xml`` with the named joints' origins replaced (4x4, by joint name)
    and the ``axes`` joints' ``<axis>`` (unit vectors).

    Only those tags change: every other byte of the model (its limits,
    collision shapes, meshes and comments) is the nominal file's. ``header``
    is written as a comment inside ``<robot>`` (:func:`read_header` reads it
    back).
    """
    done: set[str] = set()
    axes = dict(axes or {})

    def replace(match: re.Match[str]) -> str:
        name = match["name"]
        if name not in origins and name not in axes:
            return match[0]
        body = match["body"]
        if name in origins:
            tag = _origin_tag(np.asarray(origins[name], np.float64))
            body, count = _ORIGIN_RE.subn(tag, body, count=1)
            if not count:
                body = "\n        " + tag + body
        if name in axes:
            xyz = " ".join(repr(float(v)) for v in np.asarray(axes[name], np.float64))
            tag = f'<axis xyz="{xyz}" />'
            body, count = _AXIS_RE.subn(tag, body, count=1)
            if not count:
                body = "\n        " + tag + body
        done.add(name)
        return match["open"] + body + "</joint>"

    out = _JOINT_RE.sub(replace, xml)
    missing = sorted((set(origins) | set(axes)) - done)
    if missing:
        raise ValueError(f"the URDF has no joint named {', '.join(missing)}")
    if header is not None:
        text = json.dumps(dict(header), sort_keys=True)
        if "--" in text:
            raise ValueError("the model header can't be written as a comment")
        out, count = _ROBOT_RE.subn(
            lambda m: f"{m[0]}\n    <!-- {_HEADER} {text} -->", out, count=1
        )
        if not count:
            raise ValueError("the URDF has no <robot> element")
    # The text is edited in place, so check it against the transforms asked for.
    tree = UrdfTree(out)
    for name, origin in origins.items():
        if not np.allclose(tree.joints[name].origin, origin, atol=1e-9, rtol=0.0):
            raise ValueError(f"the calibrated URDF's {name} origin did not round-trip")
    for name, axis in axes.items():
        want = np.asarray(axis, np.float64) / np.linalg.norm(axis)
        if not np.allclose(tree.joints[name].axis, want, atol=1e-9, rtol=0.0):
            raise ValueError(f"the calibrated URDF's {name} axis did not round-trip")
    return out


def read_header(path: Path | str) -> dict[str, Any]:
    """The header :func:`patch_urdf` wrote into the URDF at ``path``; ``{}``
    for a nominal model."""
    try:
        text = Path(path).read_text()
    except OSError:
        return {}
    match = _HEADER_RE.search(text)
    if match is None:
        return {}
    try:
        doc = json.loads(match[1])
    except json.JSONDecodeError:
        return {}
    return doc if isinstance(doc, dict) else {}


# -- what a model carries -----------------------------------------------------


@dataclass(frozen=True)
class Skipped:
    """One part of the calibration that is not applied, and why."""

    part: str  # one of PARTS, or a frame name
    code: str  # "rezeroed", "offset", "mount", "axis", "accuracy", "far",
    # "no_frame", "frame"
    detail: str  # a sentence for the operator, without the part's name


@dataclass(frozen=True)
class CalibratedModel:
    """The model a session uses: the calibrated URDF, or the nominal one."""

    nominal: Path
    """The bundled URDF the model was made from."""
    path: Path
    """The URDF to load: the calibrated copy, or ``nominal`` itself."""
    reason: str = ""
    """Why no part of a calibration is used (a ``REASON_*`` code), else ``""``."""
    detail: str = ""
    """More about ``reason``, for the log (a date, a serial, an error)."""
    calibration_id: str = ""
    calibrated_at: str = ""
    joint_offsets: Mapping[str, float] = field(default_factory=dict)
    """Applied zero offsets (rad) by URDF joint name."""
    arm_mounts: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Applied arm mount rotations (3x3) by the arm's first joint."""
    joint_axes: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Applied joint axes (unit, in each joint's frame) by joint name."""
    axis_tilts_deg: Mapping[str, float] = field(default_factory=dict)
    """How far each applied axis is from the drawing's (degrees)."""
    applied: tuple[str, ...] = ()
    """The :data:`PARTS` in use."""
    skipped: tuple[Skipped, ...] = ()
    edges: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Replaced fixed joint transforms, by child link."""
    sha256: str = ""
    """Digest of the URDF text at ``path``."""
    body_on_jelly: tuple[float, float] = (0.0, 0.0)
    """Where the upper body sits on Jelly against the bundled model (m,
    forward and left), from ``axol calibration.lidar``."""

    @property
    def in_use(self) -> bool:
        """Whether a camera calibration is applied."""
        return self.path != self.nominal and not self.reason

    @property
    def urdf(self) -> str | None:
        """``KinematicsConfig.model_urdf`` for this model (None: nominal)."""
        return str(self.path) if self.path != self.nominal else None

    def message(self) -> str:
        """One sentence for the Teleop page's Calibration tab."""
        return _message(self)

    def problems(self) -> list[str]:
        """One sentence per part that is not applied."""
        return [f"{_part_label(s.part).capitalize()}: {s.detail}" for s in self.skipped]

    def status(self) -> dict[str, Any]:
        """JSON for ``/api/calibration/status``."""
        return {
            "in_use": self.in_use,
            "message": self.message(),
            "reason": self.reason,
            "calibration_id": self.calibration_id,
            "calibrated_at": self.calibrated_at,
            "applied": {part: part in self.applied for part in PARTS},
            "joint_offsets_deg": {
                name: round(math.degrees(value), 3)
                for name, value in sorted(self.joint_offsets.items())
            },
            "arm_mounts_deg": {
                name: [round(v, 3) for v in rotvec_deg(value)]
                for name, value in sorted(self.arm_mounts.items())
            },
            "joint_axis_tilts_deg": {
                name: round(value, 3)
                for name, value in sorted(self.axis_tilts_deg.items())
            },
            "not_applied": [
                {"part": s.part, "code": s.code, "reason": s.detail}
                for s in self.skipped
            ],
            "problems": self.problems(),
            "body_on_jelly_m": list(self.body_on_jelly),
            "model": self.nominal.name,
            # A page loads the model again when this changes.
            "model_id": self.sha256[:16]
            if self.path != self.nominal
            else "head"
            if self.nominal.stem.endswith("_head")
            else "",
        }

    def log_line(self) -> str:
        """The startup log line."""
        x, y = (v * 1000.0 for v in self.body_on_jelly)
        body = f" Upper body on Jelly: {x:+.0f}, {y:+.0f} mm." if x or y else ""
        if not self.in_use:
            return f"Camera calibration not in use: {_reason_text(self)}{body}"
        parts = ", ".join(_part_label(p) for p in self.applied)
        offsets = ", ".join(
            f"{name} {math.degrees(value):+.2f} deg"
            for name, value in sorted(self.joint_offsets.items())
        )
        line = f"Camera calibration {self.calibration_id} in use: {parts}."
        if offsets:
            line += f" Joint offsets: {offsets}."
        mounts = ", ".join(
            f"{name} turned {math.hypot(*rotvec_deg(value)):.2f} deg"
            for name, value in sorted(self.arm_mounts.items())
        )
        if mounts:
            line += f" Arm mounts: {mounts}."
        tilts = ", ".join(
            f"{name} {value:.2f} deg"
            for name, value in sorted(self.axis_tilts_deg.items())
        )
        if tilts:
            line += f" Joint axes tilted: {tilts}."
        for item in self.skipped:
            line += f" Not applied, {_part_label(item.part)}: {item.detail}"
        return line + body


_PART_LABELS = {
    HEAD_CAMERA: "head camera",
    "left_joint_offsets": "left arm joint offsets",
    "left_wrist_camera": "left wrist camera",
    "right_joint_offsets": "right arm joint offsets",
    "right_wrist_camera": "right wrist camera",
}


def _part_label(part: str) -> str:
    return _PART_LABELS.get(part, part)


def _reason_text(model: CalibratedModel) -> str:
    """The sentence after "Not in use by Teleop: "."""
    reason, detail = model.reason, model.detail
    if reason == REASON_OFF:
        return "Use camera calibration is off in Settings."
    if reason == REASON_SIM:
        return "the simulator uses the robot model as designed."
    if reason == REASON_NO_FILE:
        return "the cameras are not calibrated."
    if reason == REASON_FAILED:
        return "the last calibration failed its checks."
    if reason == REASON_EXPIRED:
        return f"the calibration expired on {detail}."
    if reason == REASON_OTHER_ROBOT:
        return f"the calibration is for another robot ({detail})."
    if reason == REASON_NO_SERIAL:
        return "the arm hub is not connected, so the robot can't be identified."
    if reason == REASON_UNREADABLE:
        return f"the calibration file can't be read ({detail})."
    if reason == REASON_NO_CACHE:
        return f"the calibrated model can't be saved ({detail})."
    if model.skipped:
        first = model.skipped[0]
        return f"{_part_label(first.part)}: {first.detail}"
    return "none of its measurements fit this robot model."


def _names(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _groups(parts: tuple[str, ...] | list[str]) -> list[str]:
    """Parts as the operator names them: an arm for its offsets and camera."""
    out: list[str] = []
    have = set(parts)
    if HEAD_CAMERA in have:
        out.append("the head camera")
    for side in SIDES:
        offsets, camera = f"{side}_joint_offsets", f"{side}_wrist_camera"
        if offsets in have and camera in have:
            out.append(f"the {side} arm")
        elif offsets in have:
            out.append(f"the {side} arm's joints")
        elif camera in have:
            out.append(f"the {side} wrist camera")
    return out


# Why a part is left out, as a clause after its name: (one part, several).
_CLAUSES = {
    "rezeroed": (
        "was zeroed after the calibration",
        "were zeroed after the calibration",
    ),
    "offset": (
        "has a joint offset over 5 degrees",
        "have a joint offset over 5 degrees",
    ),
    "accuracy": ("failed the arm accuracy check", "failed the arm accuracy check"),
    "far": ("is too far from CAD", "are too far from CAD"),
    "mount": (
        "sits turned over 8 degrees on the shoulder bar",
        "sit turned over 8 degrees on the shoulder bar",
    ),
    "axis": (
        "has a joint axis tilted over 3 degrees",
        "have a joint axis tilted over 3 degrees",
    ),
    "swapped": (
        "was swapped after the calibration",
        "were swapped after the calibration",
    ),
    "no_frame": (
        "has no place on this robot model",
        "have no place on this robot model",
    ),
}


def _message(model: CalibratedModel) -> str:
    if not model.in_use:
        return f"Not in use by Teleop: {_reason_text(model)}"
    missing = [s for s in model.skipped if s.part in PARTS]
    if not missing:
        return "In use by Teleop."
    left = _groups([s.part for s in missing])
    codes = {s.code for s in missing}
    clause = _CLAUSES.get(next(iter(codes))) if len(codes) == 1 else None
    if clause is None:
        return f"In use by Teleop, except {_names(left)}."
    return f"In use by Teleop, except {_names(left)}, which {clause[len(left) > 1]}."


# -- choosing the parts -------------------------------------------------------


def _side_of(name: str) -> str | None:
    return next((s for s in SIDES if name.startswith(f"{s}_")), None)


def _zeroed_since(latest: Mapping[str, Any] | None, calibrated_at: str) -> bool:
    """Whether an arm's latest zeroing is later than the calibration. For a
    calibration that names no zero for the arm (not every joint's zeroing was
    recorded then), so there is no ID to compare."""
    zeroed = parse_time(str(latest.get("zeroed_at", ""))) if latest else None
    calibrated = parse_time(calibrated_at)
    return zeroed is not None and calibrated is not None and zeroed > calibrated


def _arm_problems(
    calibration: CameraCalibration,
    zero: Any,
    max_offset_rad: float,
    max_mount_rad: float = MAX_ARM_MOUNT_RAD,
) -> dict[str, tuple[str, str]]:
    """``{side: (code, sentence)}`` for each arm whose calibration is not used."""
    out: dict[str, tuple[str, str]] = {}
    for side in SIDES:
        then = str(calibration.joint_zero.get(side) or "")
        latest = zero.arm(side) if zero is not None else None
        now = str(latest.get("zero_id", "")) if latest else ""
        if (then and now and then != now) or (
            not then and _zeroed_since(latest, calibration.calibrated_at)
        ):
            when = str(latest.get("zeroed_at", "")) if latest else ""
            day = when[:10] if parse_time(when) is not None else ""
            out[side] = (
                "rezeroed",
                f"this arm was zeroed{' on ' + day if day else ''}, after the "
                "calibration. Calibrate the cameras again.",
            )
            continue
        over = {
            name: value
            for name, value in calibration.joint_offsets.items()
            if _side_of(name) == side and abs(value) > max_offset_rad
        }
        if over:
            name, value = max(over.items(), key=lambda kv: abs(kv[1]))
            out[side] = (
                "offset",
                f"{name} reads {abs(math.degrees(value)):.1f} degrees off, more than "
                f"{math.degrees(max_offset_rad):g}. Zero this arm, then calibrate "
                "the cameras again.",
            )
            continue
        turned = {
            name: math.hypot(*rotvec_deg(rotation))
            for name, rotation in calibration.arm_mounts.items()
            if _side_of(name) == side
        }
        worst = max(turned.values(), default=0.0)
        if worst > math.degrees(max_mount_rad):
            out[side] = (
                "mount",
                f"the calibration has this arm turned {worst:.1f} degrees on the "
                f"shoulder bar, more than {math.degrees(max_mount_rad):g}. Check "
                "the arm's mounting bolts, then calibrate the cameras again.",
            )
            continue
        block = calibration.arm_accuracy_block.get("results")
        numbers = block.get(side) if isinstance(block, Mapping) else None
        if isinstance(numbers, Mapping):
            mm, deg = (
                numbers.get("translation_rmse_mm"),
                numbers.get("rotation_rmse_deg"),
            )
            bad_mm = isinstance(mm, int | float) and mm > MAX_ARM_MM
            bad_deg = isinstance(deg, int | float) and deg > MAX_ARM_DEG
            if bad_mm or bad_deg:
                out[side] = (
                    "accuracy",
                    f"its arm accuracy is over {MAX_ARM_MM:g} mm or {MAX_ARM_DEG:g} "
                    "degrees. Check the wrist camera mount and the gripper, then "
                    "calibrate the cameras again.",
                )
    return out


def camera_frame_serials(cameras: Mapping[str, Any] | None) -> dict[str, int]:
    """``{optical frame: serial}`` for a session's cameras (``{slot: serial}``),
    for :func:`select`'s swapped-camera check."""
    out: dict[str, int] = {}
    for slot, serial in (cameras or {}).items():
        try:
            number = int(serial)
        except (TypeError, ValueError):
            continue
        for frame in SLOT_FRAMES.get(str(slot), ()):
            out[frame] = number
    return out


def _part_of(child: str) -> str:
    if child.startswith("head_camera"):
        return HEAD_CAMERA
    side = _side_of(child)
    return f"{side}_wrist_camera" if side else child


@dataclass(frozen=True)
class Selection:
    """The parts of a calibration a model applies (:func:`select`)."""

    joint_offsets: dict[str, float]
    edges: dict[str, np.ndarray]
    applied: tuple[str, ...]
    skipped: tuple[Skipped, ...]
    arm_mounts: dict[str, np.ndarray] = field(default_factory=dict)
    joint_axes: dict[str, np.ndarray] = field(default_factory=dict)


def _tilt_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def select(
    tree: UrdfTree,
    calibration: CameraCalibration,
    *,
    zero: Any = None,
    max_offset_rad: float = MAX_JOINT_OFFSET_RAD,
    max_mount_rad: float = MAX_ARM_MOUNT_RAD,
    camera_serials: Mapping[str, int] | None = None,
) -> Selection:
    """Judge each part of ``calibration`` against ``tree`` (the nominal
    model), the joint zeroing record (``zero``, a
    :class:`~almond_axol.robot.joint_zero.ZeroState`) and the guide's limits.

    ``camera_serials`` maps an optical frame to the serial of the camera
    fitted now; a transform measured on another camera is left out.
    """
    skipped: list[Skipped] = []
    arms = _arm_problems(calibration, zero, max_offset_rad, max_mount_rad)
    for name, axis in calibration.joint_axes.items():
        side, joint = _side_of(name), tree.joints.get(name)
        if side is None or side in arms or joint is None:
            continue
        tilt = _tilt_deg(joint.axis, axis)
        if tilt > MAX_AXIS_TILT_DEG:
            arms[side] = (
                "axis",
                f"the calibration has {name} turning about an axis {tilt:.1f} "
                f"degrees off the drawing's, more than {MAX_AXIS_TILT_DEG:g}. "
                "Calibrate the cameras again.",
            )
    for side, (code, sentence) in arms.items():
        has_offsets = any(
            _side_of(n) == side
            for n in (
                *calibration.joint_offsets,
                *calibration.arm_mounts,
                *calibration.joint_axes,
            )
        )
        has_camera = any(_side_of(t.child) == side for t in calibration.transforms)
        if has_offsets:
            skipped.append(Skipped(f"{side}_joint_offsets", code, sentence))
        if has_camera:
            skipped.append(Skipped(f"{side}_wrist_camera", code, sentence))

    offsets: dict[str, float] = {}
    for name, value in sorted(calibration.joint_offsets.items()):
        side = _side_of(name)
        if side in arms or value == 0.0:
            continue
        joint = tree.joints.get(name)
        if joint is None or joint.type not in ("revolute", "continuous"):
            skipped.append(
                Skipped(name, "no_frame", "this robot model has no such arm joint.")
            )
            continue
        offsets[name] = float(value)

    mounts: dict[str, np.ndarray] = {}
    for name, rotation in sorted(calibration.arm_mounts.items()):
        side = _side_of(name)
        if side in arms:
            continue
        joint = tree.joints.get(name)
        if joint is None or joint.type not in ("revolute", "continuous"):
            skipped.append(
                Skipped(name, "no_frame", "this robot model has no such arm joint.")
            )
            continue
        mounts[name] = np.asarray(rotation, np.float64)

    axes: dict[str, np.ndarray] = {}
    for name, axis in sorted(calibration.joint_axes.items()):
        side = _side_of(name)
        if side in arms:
            continue
        joint = tree.joints.get(name)
        if joint is None or joint.type not in ("revolute", "continuous"):
            skipped.append(
                Skipped(name, "no_frame", "this robot model has no such arm joint.")
            )
            continue
        axes[name] = np.asarray(axis, np.float64)

    usable: list[FrameTransform] = []
    for entry in calibration.transforms:
        part = _part_of(entry.child)
        if _side_of(entry.child) in arms:
            continue
        fitted = (camera_serials or {}).get(entry.child)
        if (
            entry.camera_serial is not None
            and fitted is not None
            and fitted != entry.camera_serial
        ):
            skipped.append(
                Skipped(
                    part,
                    "swapped",
                    f"it was measured on camera SN{entry.camera_serial}, but "
                    f"SN{fitted} is fitted. Calibrate the cameras again.",
                )
            )
            continue
        if not tree.has_link(entry.child) or not tree.has_link(entry.parent):
            skipped.append(
                Skipped(part, "no_frame", "this robot model has no frame for it.")
            )
            continue
        try:
            nominal = tree.fk(entry.parent, entry.child, {})
        except KeyError:
            nominal = None
        # measured_edge judges the motorized head's camera.
        if nominal is not None and not _head_between(tree, entry.parent, entry.child):
            mm, deg = _difference(nominal, entry.matrix())
            max_mm, max_deg = (
                (MAX_HEAD_CAMERA_MM, MAX_HEAD_CAMERA_DEG)
                if _on_head(tree, entry.child)
                else (MAX_CAMERA_MM, MAX_CAMERA_DEG)
            )
            if mm > max_mm or deg > max_deg:
                skipped.append(
                    Skipped(
                        part,
                        "far",
                        f"it is {mm:.0f} mm and {deg:.1f} degrees from CAD, more "
                        f"than {max_mm:g} mm or {max_deg:g} degrees. "
                        "Check the camera mount is tight, then calibrate again.",
                    )
                )
                continue
        usable.append(entry)

    edges, placed, reasons = mount_edges(tree, usable)
    for reason in reasons:
        child, _, text = reason.partition(": ")
        skipped.append(Skipped(_part_of(child), "frame", f"{text}."))
    follower_edges(tree, edges, placed)

    applied: list[str] = []
    if any(_part_of(c) == HEAD_CAMERA for c in placed):
        applied.append(HEAD_CAMERA)
    for side in SIDES:
        if any(_side_of(n) == side for n in (*offsets, *mounts, *axes)):
            applied.append(f"{side}_joint_offsets")
        if any(_part_of(c) == f"{side}_wrist_camera" for c in placed):
            applied.append(f"{side}_wrist_camera")
    order = {part: i for i, part in enumerate(PARTS)}
    applied.sort(key=lambda p: order.get(p, len(PARTS)))
    return Selection(offsets, edges, tuple(applied), tuple(skipped), mounts, axes)


def calibrated_xml(
    nominal_xml: str,
    joint_offsets: Mapping[str, float],
    edges: Mapping[str, np.ndarray],
    header: Mapping[str, Any] | None = None,
    arm_mounts: Mapping[str, np.ndarray] | None = None,
    joint_axes: Mapping[str, np.ndarray] | None = None,
) -> str:
    """The nominal URDF text with ``joint_offsets`` (rad, by joint name) and
    ``arm_mounts`` (3x3, by joint name) baked into their joint origins and
    ``edges`` (fixed joint transforms, by child link) in place of the
    nominal ones."""
    tree = UrdfTree(nominal_xml)
    origins: dict[str, np.ndarray] = {}
    mounts = dict(arm_mounts or {})
    axes = {n: a for n, a in (joint_axes or {}).items() if n in tree.joints}
    for name in sorted(set(joint_offsets) | set(mounts)):
        joint = tree.joints.get(name)
        if joint is None:
            continue
        origins[name] = offset_origin(
            joint, float(joint_offsets.get(name, 0.0)), mounts.get(name), axes.get(name)
        )
    for child, transform in edges.items():
        joint = tree.parent_joint.get(child)
        if joint is None:
            continue
        origins[joint.name] = np.asarray(transform, np.float64)
    return patch_urdf(nominal_xml, origins, header, axes)


# -- the cache ----------------------------------------------------------------


def cache_root() -> Path:
    """Where calibrated URDFs are kept (``~/.almond/cache/calibrated_model``)."""
    from ..utils.paths import almond_path

    return almond_path("cache", "calibrated_model")


def _write_model(nominal: Path, xml: str, root: Path | None) -> Path:
    """Save ``xml`` beside a link to ``nominal``'s meshes and return its path.

    The file is named by its content, so the same calibration always gives
    the same path and two processes can write it at once.
    """
    root = Path(root) if root is not None else cache_root()
    source = nominal.parent.resolve()
    folder = root / hashlib.sha256(str(source).encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    meshes = source / "meshes"
    link = folder / "meshes"
    if meshes.is_dir() and not (link.is_symlink() and link.resolve() == meshes):
        tmp = folder / f".meshes-{os.getpid()}-{threading.get_ident()}"
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(meshes, tmp, target_is_directory=True)
        os.replace(tmp, link)
    digest = hashlib.sha256(xml.encode()).hexdigest()
    path = folder / f"{nominal.stem}.cal-{digest[:16]}.urdf"
    try:
        if path.read_text() == xml:
            return path
    except OSError:
        pass
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}")
    tmp.write_text(xml)
    os.replace(tmp, path)
    return path


# -- resolving ----------------------------------------------------------------


def _nominal(
    path: Path, reason: str, detail: str = "", **extra: Any
) -> CalibratedModel:
    return CalibratedModel(
        nominal=path, path=path, reason=reason, detail=detail, **extra
    )


def _file_reason(
    calibration: CameraCalibration, robot_serial: str | None, now: datetime | None
) -> tuple[str, str] | None:
    """``(reason, detail)`` when the whole file can't be used, else ``None``."""
    if calibration.status != "pass":
        return REASON_FAILED, calibration.calibration_id
    due = parse_time(calibration.due_at) if calibration.due_at else None
    if due is not None and (now or datetime.now(UTC)) >= due:
        return REASON_EXPIRED, calibration.due_at[:10]
    if calibration.robot_serial:
        if not robot_serial:
            return REASON_NO_SERIAL, ""
        if calibration.robot_serial != robot_serial:
            return REASON_OTHER_ROBOT, calibration.robot_serial
    return None


def resolve(
    nominal: Path | str,
    *,
    enabled: bool = True,
    sim: bool = False,
    calibration_path: Path | str | None = None,
    robot_serial: str | None = None,
    joint_zero_path: Path | str | None = None,
    camera_serials: Mapping[str, int] | None = None,
    cache_dir: Path | str | None = None,
    alignment_path: Path | str | None = None,
    now: datetime | None = None,
) -> CalibratedModel:
    """The model for the bundled URDF at ``nominal`` on this robot: the camera
    calibration, and on Jelly the upper body where ``axol calibration.lidar``
    measured it (each used with or without the other).

    Never raises for a missing, broken or unusable calibration: the result
    is then the nominal model with the reason.
    """
    nominal = Path(nominal)
    if not enabled:
        return _nominal(nominal, REASON_OFF)
    if sim:
        return _nominal(nominal, REASON_SIM)
    model = _with_cameras(
        nominal,
        calibration_path=calibration_path,
        robot_serial=robot_serial,
        joint_zero_path=joint_zero_path,
        camera_serials=camera_serials,
        cache_dir=cache_dir,
        now=now,
    )
    return _with_body(model, robot_serial, alignment_path, cache_dir)


def _with_body(
    model: CalibratedModel,
    robot_serial: str | None,
    alignment_path: Path | str | None,
    cache_dir: Path | str | None,
) -> CalibratedModel:
    """``model`` with the upper body where it sits on Jelly."""
    from ..lidar.alignment import body_origins, body_shift

    shift = body_shift(robot_serial, Path(alignment_path) if alignment_path else None)
    if shift == (0.0, 0.0):
        return model
    xml = model.path.read_text()
    origins = body_origins(UrdfTree(xml), shift)
    if not origins:
        return model
    xml = patch_urdf(xml, origins)
    try:
        written = _write_model(
            model.nominal, xml, Path(cache_dir) if cache_dir else None
        )
    except OSError as exc:
        _logger.warning("the upper body's place on Jelly isn't used: %s", exc)
        return model
    return replace(
        model,
        path=written,
        sha256=hashlib.sha256(xml.encode()).hexdigest(),
        body_on_jelly=shift,
    )


def _with_cameras(
    nominal: Path,
    *,
    calibration_path: Path | str | None,
    robot_serial: str | None,
    joint_zero_path: Path | str | None,
    camera_serials: Mapping[str, int] | None,
    cache_dir: Path | str | None,
    now: datetime | None,
) -> CalibratedModel:
    """The bundled URDF at ``nominal`` with the camera calibration applied."""
    path = Path(calibration_path) if calibration_path is not None else CALIBRATION_PATH
    try:
        calibration = load_calibration_file(path)
    except CalibrationFileError as exc:
        return _nominal(nominal, REASON_UNREADABLE, str(exc))
    if calibration is None:
        return _nominal(nominal, REASON_NO_FILE, str(path))
    known = {
        "calibration_id": calibration.calibration_id,
        "calibrated_at": calibration.calibrated_at,
    }
    refused = _file_reason(calibration, robot_serial, now)
    if refused is not None:
        return _nominal(nominal, *refused, **known)

    from ..robot import joint_zero

    zero = joint_zero.state(
        robot_serial or "", Path(joint_zero_path) if joint_zero_path else None
    )
    nominal_xml = nominal.read_text()
    tree = UrdfTree(nominal_xml)
    chosen = select(tree, calibration, zero=zero, camera_serials=camera_serials)
    if not (
        chosen.joint_offsets or chosen.edges or chosen.arm_mounts or chosen.joint_axes
    ):
        return _nominal(
            nominal, REASON_NOTHING_APPLIES, skipped=chosen.skipped, **known
        )
    header = {
        "calibration_id": calibration.calibration_id,
        "calibration_sha256": calibration.sha256,
        "nominal": nominal.name,
        "nominal_sha256": hashlib.sha256(nominal_xml.encode()).hexdigest(),
        "applied": list(chosen.applied),
        "joint_offsets_rad": dict(chosen.joint_offsets),
        "arm_mounts": _mount_rows(chosen.arm_mounts),
        "joint_axes": _axis_rows(chosen.joint_axes),
    }
    xml = calibrated_xml(
        nominal_xml,
        chosen.joint_offsets,
        chosen.edges,
        header,
        chosen.arm_mounts,
        chosen.joint_axes,
    )
    try:
        written = _write_model(nominal, xml, Path(cache_dir) if cache_dir else None)
    except OSError as exc:
        return _nominal(
            nominal,
            REASON_NO_CACHE,
            exc.strerror or str(exc),
            skipped=chosen.skipped,
            **known,
        )
    return CalibratedModel(
        nominal=nominal,
        path=written,
        joint_offsets=dict(chosen.joint_offsets),
        arm_mounts=dict(chosen.arm_mounts),
        joint_axes=dict(chosen.joint_axes),
        axis_tilts_deg={
            n: _tilt_deg(tree.joints[n].axis, a) for n, a in chosen.joint_axes.items()
        },
        applied=chosen.applied,
        skipped=chosen.skipped,
        edges=dict(chosen.edges),
        sha256=hashlib.sha256(xml.encode()).hexdigest(),
        **known,
    )


def derived_urdf(base: Path | str, model_urdf: Path | str | None) -> Path:
    """Another URDF of the same arms (``base``: the Mink solver's model) with
    the joint offsets of the session's calibrated model (``model_urdf``, from
    ``KinematicsConfig.model_urdf``) baked in. ``base`` itself when the
    session's model is nominal or carries no joint offsets.
    """
    base = Path(base)
    if not model_urdf:
        return base
    header = read_header(model_urdf)
    offsets = header.get("joint_offsets_rad")
    offsets = offsets if isinstance(offsets, dict) else {}
    mounts = _mounts_from_rows(header.get("arm_mounts"))
    axes = _axes_from_rows(header.get("joint_axes"))
    if not offsets and not mounts and not axes:
        return base
    nominal_xml = base.read_text()
    tree = UrdfTree(nominal_xml)
    named = {
        str(name): float(value)
        for name, value in offsets.items()
        if str(name) in tree.joints
    }
    missing = sorted(
        (set(map(str, offsets)) - set(named))
        | ((set(mounts) | set(axes)) - set(tree.joints))
    )
    if missing:
        raise ValueError(f"{base.name} has no joint named {', '.join(missing)}")
    xml = calibrated_xml(
        nominal_xml,
        named,
        {},
        {
            "calibration_id": header.get("calibration_id", ""),
            "nominal": base.name,
            "joint_offsets_rad": named,
            "arm_mounts": _mount_rows(mounts),
            "joint_axes": _axis_rows(axes),
        },
        mounts,
        axes,
    )
    # Beside the session's model, so both live in one cache.
    return _write_model(base, xml, Path(model_urdf).parent.parent)


def _mount_rows(mounts: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
    """Arm mounts for a model's header: 9 numbers (row-major) each."""
    return {
        name: [float(v) for v in np.asarray(r, np.float64).reshape(-1)]
        for name, r in sorted(mounts.items())
    }


def _axis_rows(axes: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
    """Joint axes for a model's header."""
    return {
        name: [float(v) for v in np.asarray(a, np.float64)]
        for name, a in sorted(axes.items())
    }


def _axes_from_rows(value: Any) -> dict[str, np.ndarray]:
    """:func:`_axis_rows` read back; anything malformed is left out."""
    if not isinstance(value, dict):
        return {}
    out: dict[str, np.ndarray] = {}
    for name, row in value.items():
        try:
            a = np.asarray(row, np.float64).reshape(3)
        except (TypeError, ValueError):
            continue
        norm = float(np.linalg.norm(a))
        if np.all(np.isfinite(a)) and norm > 0.5:
            out[str(name)] = a / norm
    return out


def _mounts_from_rows(value: Any) -> dict[str, np.ndarray]:
    """:func:`_mount_rows` read back; anything malformed is left out."""
    if not isinstance(value, dict):
        return {}
    out: dict[str, np.ndarray] = {}
    for name, rows in value.items():
        try:
            r = np.asarray(rows, np.float64).reshape(3, 3)
        except (TypeError, ValueError):
            continue
        if np.all(np.isfinite(r)):
            out[str(name)] = r
    return out


# -- the session --------------------------------------------------------------

_lock = threading.Lock()
_session: CalibratedModel | None = None
_preview: tuple[float, str, bool, CalibratedModel] | None = None
_PREVIEW_S = 5.0


def robot_serial() -> str | None:
    """This robot's identity (the Axol hub serial), or None when unknown."""
    try:
        from ..robot.identity import hub_serial

        return hub_serial() or None
    except Exception:  # noqa: BLE001 - an unknown robot uses no calibration
        _logger.debug("calibration: the hub serial can't be read", exc_info=True)
        return None


def start_session(
    nominal: Path | str, *, enabled: bool = True, sim: bool = False, **options: Any
) -> CalibratedModel:
    """Resolve the model for a Teleop session, log it and make it the one
    :func:`status` and :func:`live_urdf` report until :func:`end_session`.

    ``options`` are :func:`resolve`'s; the robot's serial is read here when
    it is not given.
    """
    global _session
    if enabled and not sim and "robot_serial" not in options:
        options["robot_serial"] = robot_serial()
    try:
        model = resolve(nominal, enabled=enabled, sim=sim, **options)
    except Exception as exc:  # noqa: BLE001 - Teleop starts on the bundled model
        _logger.exception("calibration: building the calibrated model failed")
        model = _nominal(Path(nominal), REASON_UNREADABLE, str(exc))
    log = _logger.info if model.in_use or model.reason in _QUIET else _logger.warning
    log("%s", model.log_line())
    with _lock:
        _session = model
    return model


_QUIET = (REASON_OFF, REASON_SIM, REASON_NO_FILE)


def end_session(model: CalibratedModel | None = None) -> None:
    """Forget the session's model (``model``: only if it is still the one)."""
    global _session
    with _lock:
        if model is None or _session is model:
            _session = None


def session() -> CalibratedModel | None:
    """The running Teleop session's model, or None."""
    with _lock:
        return _session


def use_calibration_setting() -> bool:
    """The saved ``kinematics.use_calibration`` setting (on when unset)."""
    try:
        from ..settings import shared_config
        from .config import KinematicsConfig

        return bool(
            shared_config(KinematicsConfig, "teleop", "kinematics").use_calibration
        )
    except Exception:  # noqa: BLE001 - an unreadable setting keeps the default
        _logger.debug("calibration: the setting can't be read", exc_info=True)
        return True


def preview(nominal: Path | str) -> CalibratedModel:
    """What the next Teleop session will use for ``nominal`` (cached a few
    seconds: it reads the settings, the files and the hub serial)."""
    global _preview
    nominal = Path(nominal)
    enabled = use_calibration_setting()
    with _lock:
        cached = _preview
    if (
        cached is not None
        and cached[1] == str(nominal)
        and cached[2] == enabled
        and time.monotonic() - cached[0] < _PREVIEW_S
    ):
        return cached[3]
    model = resolve(nominal, enabled=enabled, robot_serial=robot_serial())
    with _lock:
        _preview = (time.monotonic(), str(nominal), enabled, model)
    return model


def live_urdf(nominal: Path | str) -> Path:
    """The URDF to draw or pose the robot with in place of the bundled one at
    ``nominal``: the running session's model, else the next session's."""
    nominal = Path(nominal)
    try:
        current = session()
        if current is not None:
            same = current.nominal.resolve() == nominal.resolve()
            return current.path if same else nominal
        return preview(nominal).path
    except Exception:  # noqa: BLE001 - drawing falls back to the bundled model
        _logger.exception("calibration: can't resolve the model for %s", nominal.name)
        return nominal


def status(nominal: Path | str | None = None) -> dict[str, Any]:
    """Whether the calibration is in use, what is applied and why anything
    isn't: the running session's model, else the next session's for
    ``nominal`` (this host's robot model when None)."""
    current = session()
    if current is not None:
        return {**current.status(), "session": True}
    if nominal is None:
        nominal = settings_urdf()
    return {**preview(nominal).status(), "session": False}


def settings_urdf() -> Path:
    """The bundled URDF of the robot model the settings describe."""
    from ..constants import AxolModel, urdf_path
    from ..settings import (
        resolve_gripper,
        resolve_jelly_design,
        resolve_robot_model,
        resolve_wrist_camera,
    )

    model = resolve_robot_model()
    mobile = model is AxolModel.MOBILE
    return urdf_path(
        model,
        gripper=resolve_gripper(None) if mobile else "parallel",
        jelly=resolve_jelly_design(None) if mobile else "v1",
        wrist_camera=resolve_wrist_camera(None)
        if model is not AxolModel.CLASSIC
        else "zed_x_one_s",
    )
