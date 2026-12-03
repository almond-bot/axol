"""What the MCAP recorder knows about the robot before an episode starts.

:class:`Scene` holds the URDF tree, which joints are measured and how, and
the per-camera calibration. It is built once per session in the recorder
process and shared by every episode.

Camera naming. The control panel's camera slots are ``overhead`` (the ZED X
Mini head camera, usually stereo) and ``left_arm`` / ``right_arm`` (the wrist
cameras). Their topics and optical frames follow the customer-facing names:

=========================  =====================  ============================
camera                     topic prefix           optical frame (URDF link)
=========================  =====================  ============================
``overhead``, left eye     ``/head/left``         ``head_camera_left_optical``
``overhead``, right eye    ``/head/right``        ``head_camera_right_optical``
``left_arm``               ``/wrist/left``        ``left_wrist_camera_optical``
``right_arm``              ``/wrist/right``       ``right_wrist_camera_optical``
=========================  =====================  ============================

Any other camera name is used as-is (``/<name>``, ``<name>_optical``).
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ...constants import GRIPPER_TIP_OFFSET, PARCEL_GRIPPERS, urdf_arm_joint_names
from .rings import JOINT_NAMES, SIDES
from .urdf_tree import UrdfTree, rpy_from_matrix
from .zed_conf import (
    CalibrationFile,
    Intrinsics,
    camera_intrinsics,
    load_calibration,
    stereo_transform,
)

_WRIST_SLOTS = {"left_arm": "left", "right_arm": "right"}
LIFT_JOINT = "lift"
BASE_JOINTS = ("base_x", "base_y", "base_yaw")

# Where the released source tree is served, with CORS, so viewers such as
# Foxglove can fetch the URDF's meshes by URL.
MESH_REPO_URL = "https://raw.githubusercontent.com/almond-bot/axol"
_PACKAGE_ROOT = Path(__file__).resolve().parents[3]
_RELEASE = re.compile(r"^\d+\.\d+\.\d+$")
_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def mesh_base_url(urdf_path: Path, software_version: str) -> str:
    """The URL prefix of the meshes next to ``urdf_path``, at the release tag
    of ``software_version``.

    Empty when the URDF isn't one this package ships, or the version isn't a
    release (``X.Y.Z``): the meshes then keep their relative paths.
    """
    if not _RELEASE.match(software_version or ""):
        return ""
    try:
        folder = Path(urdf_path).resolve().parent.relative_to(_PACKAGE_ROOT)
    except ValueError:
        return ""
    if not folder.parts or folder.parts[0] != "almond_axol":
        return ""
    return f"{MESH_REPO_URL}/v{software_version}/{folder.as_posix()}/"


def camera_topic(camera: str, eye: str | None) -> str:
    """Topic prefix for a recorded camera (``/head/left``, ``/wrist/right``)."""
    if camera == "overhead":
        return f"/head/{eye or 'left'}"
    if camera in _WRIST_SLOTS:
        return f"/wrist/{_WRIST_SLOTS[camera]}"
    return f"/{camera}" + (f"/{eye}" if eye else "")


def camera_base_topic(camera: str) -> str:
    """Topic prefix for a whole camera (both eyes), such as ``/head``."""
    if camera == "overhead":
        return "/head"
    return camera_topic(camera, None)


def imu_topic(camera: str) -> str:
    """The topic a camera's IMU samples go to (``/head/imu``)."""
    return f"{camera_base_topic(camera)}/imu"


# The headset's tracking space, the frame of the raw headset input.
VR_FRAME = "vr_world"


def imu_frame_id(camera: str) -> str:
    """A camera IMU's frame (``head_camera_imu`` for the head camera)."""
    if camera == "overhead":
        return "head_camera_imu"
    return f"{camera}_imu"


def camera_frame_id(camera: str, eye: str | None) -> str:
    """The camera's optical frame: +z out of the lens, +x right, +y down."""
    if camera == "overhead":
        return f"head_camera_{eye or 'left'}_optical"
    if camera in _WRIST_SLOTS:
        return f"{_WRIST_SLOTS[camera]}_wrist_camera_optical"
    return f"{camera}_{eye}_optical" if eye else f"{camera}_optical"


@dataclass
class CameraSource:
    """One recorded image stream and its calibration."""

    source: str
    camera: str
    eye: str | None
    topic: str
    frame_id: str
    width: int
    height: int
    fps: int
    codec: str
    serial: int | None
    resolution: str | None
    stereo: bool
    intrinsics: Intrinsics | None = None
    calibration: CalibrationFile | None = None
    # The socket this camera's IMU samples arrive on (stereo cameras whose
    # ZED plugin has Axol's IMU patch), else None.
    imu_socket: str | None = None
    imu_requested: bool = False

    @classmethod
    def from_meta(cls, source: str, meta: dict[str, Any]) -> CameraSource:
        camera = str(meta.get("camera") or source)
        eye = meta.get("eye")
        serial = meta.get("serial")
        return cls(
            source=source,
            camera=camera,
            eye=str(eye) if eye else None,
            topic=camera_topic(camera, str(eye) if eye else None),
            frame_id=camera_frame_id(camera, str(eye) if eye else None),
            width=int(meta["width"]),
            height=int(meta["height"]),
            fps=int(meta["fps"]),
            codec=str(meta.get("codec", "h264")),
            serial=int(serial) if serial is not None else None,
            resolution=str(meta["resolution"]) if meta.get("resolution") else None,
            stereo=bool(meta.get("stereo", False)),
            imu_socket=str(meta["imu_socket"]) if meta.get("imu_socket") else None,
            imu_requested=bool(meta.get("imu_requested", False)),
        )

    def load_calibration(self, directory: Path) -> None:
        """Fill :attr:`intrinsics` from the camera's factory calibration file."""
        if self.serial is None or self.resolution is None:
            return
        self.calibration = load_calibration(self.serial, directory)
        if self.calibration is None:
            return
        self.intrinsics = camera_intrinsics(
            self.calibration,
            eye=self.eye or "left",
            capture_resolution=self.resolution,
            width=self.width,
            height=self.height,
            # The Camera Kit's mono cameras are the ZED X One S fisheye.
            fisheye=not self.stereo,
        )


def _set_origin(joint: ElementTree.Element, transform: np.ndarray) -> None:
    origin = joint.find("origin")
    if origin is None:
        origin = ElementTree.SubElement(joint, "origin")
    origin.set("xyz", " ".join(repr(float(v)) for v in transform[:3, 3]))
    origin.set("rpy", " ".join(repr(v) for v in rpy_from_matrix(transform[:3, :3])))


def finger_travel(path: Path, tree: UrdfTree) -> tuple[float, float] | None:
    """``(closed, stroke)`` of the left finger joint, or ``None`` without one.

    At gripper opening ``g`` (0 closed, 1 open) each driving finger joint is
    at ``closed + g * stroke``: the same mapping IK uses
    (:func:`almond_axol.kinematics.model.finger_slide`). The closed end is the
    joint limit where the two fingers' collision hulls are nearest.
    """
    driver = next(
        (
            j
            for j in tree.joints.values()
            if j.type == "prismatic" and j.child == "left_finger_1" and j.mimic is None
        ),
        None,
    )
    if driver is None or driver.lower is None or driver.upper is None:
        return None
    try:
        import trimesh

        root = ElementTree.fromstring(tree.xml)
        centroids: dict[str, np.ndarray] = {}
        for link in root.findall("link"):
            name = link.get("name")
            if name not in ("left_finger_1", "left_finger_2"):
                continue
            points = []
            for col in link.findall("collision"):
                mesh_el = col.find("geometry/mesh")
                if mesh_el is None:
                    continue
                mesh = trimesh.load(
                    path.parent / str(mesh_el.get("filename")), force="mesh"
                )
                points.append(np.asarray(mesh.vertices))
            if points:
                centroids[str(name)] = np.vstack(points).mean(axis=0)
        if len(centroids) != 2:
            return None
        base = driver.parent

        def gap(q: float) -> float:
            values = {driver.name: q}
            ends = []
            for link_name, centroid in centroids.items():
                transform = tree.fk(base, link_name, values)
                ends.append(transform[:3, :3] @ centroid + transform[:3, 3])
            return float(np.linalg.norm(ends[0] - ends[1]))

        closed, opened = sorted((driver.lower, driver.upper), key=gap)
    except Exception:  # noqa: BLE001 - fingers are optional in the TF tree
        return None
    return closed, opened - closed


@dataclass
class Scene:
    """The robot model and cameras one recording session describes."""

    tree: UrdfTree
    urdf_name: str
    urdf_sha256: str
    has_gripper: bool
    jelly_wheels: bool
    jelly_lift: bool
    cameras: dict[str, CameraSource]
    arm_joints: dict[str, list[str]] = field(default_factory=dict)
    finger: tuple[float, float] | None = None
    lift_travel: float = 0.0
    stereo: np.ndarray | None = None
    stereo_source: str = ""
    # Where each gripper's fingers close, in its mount link (None: no
    # gripper, or one without a defined tool centre).
    tool_offset: tuple[float, float, float] | None = None
    # URL prefix that /robot_description puts before each relative mesh
    # path ("" keeps the paths relative).
    mesh_base: str = ""

    @classmethod
    def build(
        cls,
        urdf_path: Path,
        *,
        has_gripper: bool,
        jelly_wheels: bool,
        jelly_lift: bool,
        cameras: dict[str, CameraSource],
        calibration_dir: Path,
        gripper: str | None = None,
        software_version: str = "",
    ) -> Scene:
        urdf_path = Path(urdf_path)
        raw = urdf_path.read_bytes()
        tree = UrdfTree(raw.decode())
        scene = cls(
            tree=tree,
            urdf_name=urdf_path.name,
            urdf_sha256=hashlib.sha256(raw).hexdigest(),
            has_gripper=has_gripper,
            jelly_wheels=jelly_wheels and all(j in tree.joints for j in BASE_JOINTS),
            jelly_lift=jelly_lift and LIFT_JOINT in tree.joints,
            cameras=cameras,
            mesh_base=mesh_base_url(urdf_path, software_version),
        )
        scene.arm_joints = {
            side: urdf_arm_joint_names(is_left=side == "left") for side in SIDES
        }
        if has_gripper:
            scene.finger = finger_travel(urdf_path, tree)
            if gripper not in PARCEL_GRIPPERS:
                scene.tool_offset = GRIPPER_TIP_OFFSET
        lift = tree.joints.get(LIFT_JOINT)
        if lift is not None and lift.upper is not None:
            scene.lift_travel = float(lift.upper)
        for camera in cameras.values():
            camera.load_calibration(calibration_dir)
        scene._load_stereo()
        return scene

    def _load_stereo(self) -> None:
        for camera in self.cameras.values():
            if camera.camera != "overhead" or not camera.stereo:
                continue
            if camera.calibration is None or camera.resolution is None:
                continue
            transform = stereo_transform(camera.calibration, camera.resolution)
            if transform is not None:
                self.stereo = transform
                self.stereo_source = f"ZED factory calibration SN{camera.serial}"
                return

    # -- joint values ------------------------------------------------------

    def finger_joint(self, side: str) -> str | None:
        """The URDF joint that slides ``side``'s fingers, or ``None`` for a
        gripper without sliding fingers (the parcel gripper) or none."""
        if not self.has_gripper or self.finger is None:
            return None
        return f"{side}_finger_1_joint"

    def joint_state_names(self) -> list[str]:
        """``/joint_states`` names: URDF arm joints, then the gripper.

        The gripper is its finger joint (:meth:`finger_joint`, in metres)
        when the URDF has sliding fingers, else ``<side>_gripper`` (the
        opening, 0 closed to 1 open).
        """
        names: list[str] = []
        for side in SIDES:
            names += self.arm_joints[side]
            if self.has_gripper:
                names.append(self.finger_joint(side) or f"{side}_gripper")
        return names

    def joint_devices(self) -> list[str]:
        """The device of each :meth:`joint_state_names` entry: ``<side>_arm``
        or ``<side>_gripper``."""
        devices: list[str] = []
        for side in SIDES:
            devices += [f"{side}_arm"] * len(self.arm_joints[side])
            if self.has_gripper:
                devices.append(f"{side}_gripper")
        return devices

    def joint_units(self) -> tuple[np.ndarray, np.ndarray]:
        """``(scale, shift)`` per :meth:`joint_columns` entry.

        A published position is ``reading * scale + shift`` and a velocity
        ``reading * scale``. Arm joints are as read (rad). A finger joint is
        ``closed + opening * stroke`` (m): the mapping ``/tf`` and IK use,
        without the clip to the joint's limits, so the opening can be got
        back exactly. A gripper without sliding fingers stays the opening.
        """
        scale: list[float] = []
        shift: list[float] = []
        for side in SIDES:
            scale += [1.0] * len(self.arm_joints[side])
            shift += [0.0] * len(self.arm_joints[side])
            if self.has_gripper:
                if self.finger_joint(side) is not None and self.finger is not None:
                    closed, stroke = self.finger
                    scale.append(stroke)
                    shift.append(closed)
                else:
                    scale.append(1.0)
                    shift.append(0.0)
        return np.array(scale), np.array(shift)

    def joint_columns(self) -> list[int]:
        """Index into a 16-joint (Joint order, left then right) vector per name."""
        columns: list[int] = []
        for s, _side in enumerate(SIDES):
            base = s * len(JOINT_NAMES)
            columns += [base + i for i in range(len(JOINT_NAMES) - 1)]
            if self.has_gripper:
                columns.append(base + len(JOINT_NAMES) - 1)
        return columns

    def urdf_values(self, joints16: np.ndarray) -> dict[str, float]:
        """URDF joint values for the arms (and fingers) from 16 joint readings."""
        values: dict[str, float] = {}
        n = len(JOINT_NAMES)
        for s, side in enumerate(SIDES):
            for i, name in enumerate(self.arm_joints[side]):
                values[name] = float(joints16[s * n + i])
            if self.finger is not None:
                opening = float(joints16[s * n + n - 1])
                if np.isfinite(opening):
                    closed, stroke = self.finger
                    g = min(max(opening, 0.0), 1.0)
                    values[f"{side}_finger_1_joint"] = closed + g * stroke
        return values

    def urdf_value_arrays(self, joints16: np.ndarray) -> dict[str, np.ndarray]:
        """:meth:`urdf_values` for ``n`` samples: ``(n, 16)`` -> name to ``(n,)``.

        A finger with no reading is 0, as a missing value is in
        :meth:`.urdf_tree.UrdfTree.value`.
        """
        values: dict[str, np.ndarray] = {}
        n = len(JOINT_NAMES)
        for s, side in enumerate(SIDES):
            for i, name in enumerate(self.arm_joints[side]):
                values[name] = joints16[:, s * n + i].astype(float)
            if self.finger is not None:
                opening = joints16[:, s * n + n - 1].astype(float)
                closed, stroke = self.finger
                with np.errstate(invalid="ignore"):
                    finger = closed + np.clip(opening, 0.0, 1.0) * stroke
                values[f"{side}_finger_1_joint"] = np.where(
                    np.isfinite(opening), finger, 0.0
                )
        return values

    def arm_tf_joints(self) -> list[str]:
        """Moving joints published with every joint sample."""
        names = [
            n for side in SIDES for n in self.arm_joints[side] if n in self.tree.joints
        ]
        if self.finger is not None:
            for joint in self.tree.joints.values():
                if not joint.moving:
                    continue
                driver = joint.mimic[0] if joint.mimic else joint.name
                if driver in ("left_finger_1_joint", "right_finger_1_joint"):
                    names.append(joint.name)
        return names

    def driven_by(self, driver: str) -> list[str]:
        """Moving joints whose value is ``driver``'s (itself and its mimics)."""
        return [
            j.name
            for j in self.tree.joints.values()
            if j.moving and (j.name == driver or (j.mimic and j.mimic[0] == driver))
        ]

    def dynamic_joints(self) -> set[str]:
        """Every moving joint this session publishes on ``/tf``."""
        names = set(self.arm_tf_joints())
        if self.jelly_lift:
            names.update(self.driven_by(LIFT_JOINT))
        if self.jelly_wheels:
            names.update(BASE_JOINTS)
        return names

    def assumed_joints(self) -> list[str]:
        """Moving joints nothing measures, written once at zero on ``/tf_static``.

        Jelly's wheels are left out: their spin does not move any other frame.
        """
        dynamic = self.dynamic_joints()
        return [
            j.name
            for j in self.tree.joints.values()
            if j.moving and j.name not in dynamic and not j.name.startswith("wheel_")
        ]

    def lift_value(self, raised: float) -> float:
        """URDF lift joint value (m lowered) for Jelly's raised fraction."""
        return (1.0 - min(max(raised, 0.0), 1.0)) * self.lift_travel

    def static_transforms(self) -> list[tuple[str, str, np.ndarray]]:
        """Every ``/tf_static`` transform without a camera calibration file.

        See :func:`.mounts.resolve` for the sources (URDF, the ZED factory
        stereo calibration, tool centres).
        """
        from .mounts import resolve

        return [(f.parent, f.child, f.transform) for f in resolve(self).frames]

    def tool_frames(self) -> list[tuple[str, str, np.ndarray]]:
        """``(<side>_gripper, <side>_tcp, transform)``: where the fingers close."""
        if self.tool_offset is None:
            return []
        out = []
        for side in SIDES:
            mount, tcp = f"{side}_gripper", f"{side}_tcp"
            if self.tree.has_link(mount) and not self.tree.has_link(tcp):
                transform = np.eye(4)
                transform[:3, 3] = self.tool_offset
                out.append((mount, tcp, transform))
        return out

    def imu_camera(self, topic: str) -> CameraSource | None:
        """The camera whose IMU publishes on ``topic``."""
        for camera in self.cameras.values():
            if imu_topic(camera.camera) == topic:
                return camera
        return None

    def imu_frame_for(self, topic: str) -> str | None:
        """The IMU frame of the camera whose IMU publishes on ``topic``."""
        camera = self.imu_camera(topic)
        return imu_frame_id(camera.camera) if camera is not None else None

    def imu_parent(self, imu_frame: str) -> str | None:
        """The optical frame a camera IMU's factory pose is given in."""
        for camera in self.cameras.values():
            if imu_frame_id(camera.camera) == imu_frame:
                return camera_frame_id(camera.camera, "left")
        return None

    def robot_description(
        self,
        edges: dict[str, np.ndarray],
        added: list[tuple[str, str, np.ndarray]],
        frame_names: dict[str, str] | None = None,
    ) -> str:
        """The URDF with measured joint origins (``edges``, by child link) and
        the ``added`` frames, so the robot model matches ``/tf_static``.

        ``frame_names`` renames links (default name to new), as the episode
        renames its frames; joint names stay. With :attr:`mesh_base`, each
        relative mesh path becomes a URL.
        """
        if not edges and not added and not frame_names and not self.mesh_base:
            return self.tree.xml
        root = ElementTree.fromstring(self.tree.xml)
        if self.mesh_base:
            for mesh in root.iter("mesh"):
                name = mesh.get("filename", "")
                if name and not _URL.match(name) and not name.startswith("/"):
                    mesh.set("filename", self.mesh_base + name)
        for el in root.findall("joint"):
            child = el.find("child")
            link = child.get("link") if child is not None else None
            if link in edges:
                _set_origin(el, edges[link])
        for parent, child, transform in added:
            ElementTree.SubElement(root, "link", name=child)
            joint = ElementTree.SubElement(
                root, "joint", name=f"{child}_joint", type="fixed"
            )
            ElementTree.SubElement(joint, "parent", link=parent)
            ElementTree.SubElement(joint, "child", link=child)
            _set_origin(joint, transform)
        if frame_names:
            for el in root.findall("link"):
                name = el.get("name")
                if name in frame_names:
                    el.set("name", frame_names[name])
            for el in root.findall("joint"):
                for end in ("parent", "child"):
                    ref = el.find(end)
                    if ref is not None and ref.get("link") in frame_names:
                        ref.set("link", frame_names[ref.get("link")])
        return ElementTree.tostring(root, encoding="unicode")

    def frame_ids(self) -> list[str]:
        """Every frame an episode can name: the URDF's links, the TCPs, the
        camera IMUs and the headset's tracking space."""
        names = set(self.tree.links)
        names.update(child for _, child, _ in self.tool_frames())
        names.update(
            imu_frame_id(c.camera)
            for c in self.cameras.values()
            if c.imu_requested or c.imu_socket
        )
        names.add(VR_FRAME)
        return sorted(names)

    def imus(self) -> dict[str, tuple[str, str]]:
        """``{topic: (socket path, frame_id)}`` for every camera IMU recorded.

        A camera's IMU samples are given in its left eye's optical frame axes
        (the ZED plugin opens the camera in the SDK's IMAGE coordinate system).
        """
        out: dict[str, tuple[str, str]] = {}
        for camera in self.cameras.values():
            if camera.imu_socket:
                out.setdefault(
                    imu_topic(camera.camera),
                    (camera.imu_socket, camera_frame_id(camera.camera, "left")),
                )
        return out

    def ee_links(self) -> dict[str, str]:
        """End-effector link per side (the gripper mount), when the URDF has it."""
        return {
            side: f"{side}_gripper"
            for side in SIDES
            if self.tree.has_link(f"{side}_gripper")
        }

    def ee_frames(self) -> dict[str, str]:
        """The frame each side's end-effector pose is for: the TCP, or the
        gripper mount for a gripper without one (parcel grippers)."""
        tcp = {mount: child for mount, child, _ in self.tool_frames()}
        return {side: tcp.get(link, link) for side, link in self.ee_links().items()}

    def ee_base(self) -> str:
        """Frame the end-effector poses are given in: the torso (``root``)."""
        return "root" if self.tree.has_link("root") else self.tree.root
