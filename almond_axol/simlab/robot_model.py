"""The robot's URDF as part of a MuJoCo model.

:func:`add_robot` writes Axol on Jelly into an MJCF tree: every link of the
URDF with its mass, its visual meshes (:mod:`.mesh`) and its contact hull. The
arm joints get the motors' friction and rotor inertia. Each finger gets boxes
where its inner face is, instead of its hull: a hull is rounded where a part is
held. The base, its lift and nothing else are moved by hand
(:class:`~.world.World` sets their positions and speeds), so they are joints
whose forces don't matter.

The world's origin is the floor under the base where the robot starts, ``+x``
ahead of it: the 3D scene's frame at the start.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .mesh import light_mesh

SIDES = ("left", "right")
BASE_JOINTS = ("base_x", "base_y", "base_yaw")
LIFT_JOINTS = ("lift", "lift_2")

# Contact bits: what each kind of geom is, and what it meets. A robot never
# meets itself, except one arm the other.
WORLD, LEFT, RIGHT, BODY = 1, 2, 4, 8
CONTACT = {
    "world": (WORLD, WORLD | LEFT | RIGHT | BODY),
    "left": (LEFT, WORLD | RIGHT),
    "right": (RIGHT, WORLD | LEFT),
    "body": (BODY, WORLD),
}

# The fingers' inner faces, in the gripper's frame with the gripper closed and
# for the finger that opens toward -X: boxes as (from, to) corners (m). From
# the finger meshes: the tip reaches 150 mm past the mount, 15 mm wide and
# flat; behind it the finger is wider and set back.
FINGER_BOXES = (
    ((-0.0052, -0.0078, -0.1503), (0.0, 0.0078, -0.1260)),
    ((-0.0180, -0.0185, -0.1260), (-0.0024, 0.0185, -0.0860)),
)
# The renderer's group of each link's looks: a camera doesn't see the housing
# round its own lens, which has a group of its own. Contact hulls are in 3.
VISUAL_GROUPS = {"head": "1", "left_wrist_camera": "4", "right_wrist_camera": "5"}
# The rotor inertia each arm joint carries through its gearbox (kg m^2), and
# the grippers' carriages' mass (kg).
ARMATURE = (0.30, 0.30, 0.12, 0.12, 0.05, 0.02, 0.02)
FINGER_MASS = 0.15
FINGER_FRICTION_N = 1.5
# The fingers are flexible: how hard one pushes back along its length and across
# its width (N/m). At 15 N both together give about 2 mm.
FINGER_GIVE = (4500.0, 3000.0)
# A fingertip's grip on what it holds: sliding, twisting (m), rolling (m).
FINGER_GRIP = (1.0, 0.008, 0.0004)


def fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def rpy_matrix(rpy: Iterable[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def quat_of(rotation: np.ndarray) -> np.ndarray:
    """``[w, x, y, z]`` of a rotation matrix."""
    import mujoco  # noqa: PLC0415

    out = np.empty(4)
    mujoco.mju_mat2Quat(out, np.asarray(rotation, np.float64).reshape(9))
    return out


def _origin(element: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    """``(xyz, quaternion)`` of a URDF origin."""
    node = None if element is None else element.find("origin")
    if node is None:
        return np.zeros(3), np.array([1.0, 0, 0, 0])
    xyz = np.array([float(v) for v in (node.get("xyz") or "0 0 0").split()])
    rpy = [float(v) for v in (node.get("rpy") or "0 0 0").split()]
    return xyz, quat_of(rpy_matrix(rpy))


def _side_of(link: str) -> str:
    for side in SIDES:
        if link.startswith(f"{side}_"):
            return side
    return "body"


def add_robot(
    root: ET.Element,
    urdf: Path,
    *,
    friction: dict[str, float],
    visuals: bool = True,
) -> None:
    """Add the robot of ``urdf`` to the MJCF ``root`` (with ``asset``,
    ``worldbody``, ``equality`` and ``contact`` elements). ``friction`` is each
    arm joint's friction torque (Nm) by URDF joint name."""
    from ..constants import urdf_arm_joint_names  # noqa: PLC0415
    from ..scene.posing import RobotPoser  # noqa: PLC0415

    robot = ET.parse(urdf).getroot()
    links = {str(e.get("name")): e for e in robot.findall("link")}
    below: dict[str, list[ET.Element]] = {}
    for joint in robot.findall("joint"):
        parent = joint.find("parent")
        assert parent is not None
        below.setdefault(str(parent.get("link")), []).append(joint)
    armature: dict[str, float] = {}
    for side in SIDES:
        names = urdf_arm_joint_names(is_left=side == "left")
        armature.update(zip(names, ARMATURE, strict=True))

    asset = root.find("asset")
    world = root.find("worldbody")
    equality = root.find("equality")
    assert asset is not None and world is not None and equality is not None
    meshes: dict[tuple[str, bool], str] = {}
    materials: dict[str, str] = {}

    def mesh_of(filename: str, visual: bool) -> str:
        key = (filename, visual)
        if key not in meshes:
            meshes[key] = f"robot_mesh_{len(meshes)}"
            path = (urdf.parent / filename).resolve()
            if visual:
                small = "finger" in filename or "wrist" in filename
                path = light_mesh(path, 0.003 if small else 0.007)
            ET.SubElement(
                asset, "mesh", name=meshes[key], file=str(path), inertia="shell"
            )
        return meshes[key]

    def material_of(rgba: str) -> str:
        if rgba not in materials:
            materials[rgba] = f"robot_mat_{len(materials)}"
            ET.SubElement(
                asset, "material", name=materials[rgba], rgba=rgba,
                specular="0.3", shininess="0.4",
            )  # fmt: skip
        return materials[rgba]

    def add_link(parent: ET.Element, name: str, joint: ET.Element | None) -> None:
        link = links[name]
        side = _side_of(name)
        xyz, quat = _origin(joint)
        if joint is None:
            # The tree starts at the URDF's world link, placed so the base
            # frame of the 3D scene is the world's.
            poser = RobotPoser.from_urdf(urdf)
            T = poser.base_from("world", lift_raised=1.0, raw=True)
            xyz, quat = T[:3, 3], quat_of(T[:3, :3])
        body = ET.SubElement(
            parent, "body", name=f"robot/{name}", pos=fmt(xyz), quat=fmt(quat)
        )
        kind = "fixed" if joint is None else str(joint.get("type"))
        jname = "" if joint is None else str(joint.get("name"))
        moves = kind in ("revolute", "prismatic")
        if moves:
            assert joint is not None
            axis = joint.find("axis")
            limit = joint.find("limit")
            assert axis is not None and limit is not None
            item = ET.SubElement(
                body, "joint", name=jname, axis=str(axis.get("xyz")),
                type="hinge" if kind == "revolute" else "slide",
            )  # fmt: skip
            if jname in armature:
                item.set("armature", fmt([armature[jname]]))
                item.set("frictionloss", fmt([friction.get(jname, 0.0)]))
                item.set("damping", "0.2")
                item.set("range", f"{limit.get('lower')} {limit.get('upper')}")
                item.set("limited", "true")
            elif "finger" in jname:
                item.set("armature", fmt([FINGER_MASS]))
                item.set("damping", "8")
                item.set("range", "-0.0003 0.0475")
                item.set("limited", "true")
                if jname.endswith("finger_1_joint"):
                    item.set("frictionloss", fmt([FINGER_FRICTION_N]))
                _add_flex(body, joint, jname)
            else:  # the base and the lift, moved by hand
                item.set("armature", "50000")
        inertial = link.find("inertial")
        mass = 0.0
        if inertial is not None:
            node = inertial.find("mass")
            mass = 0.0 if node is None else float(node.get("value") or 0.0)
        if mass > 0 and inertial is not None:
            at, turned = _origin(inertial)
            inertia = inertial.find("inertia")
            i = {} if inertia is None else dict(inertia.attrib)
            full = [float(i.get(k, 0.0)) for k in
                    ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]  # fmt: skip
            least = 1e-5 * max(mass, 0.1)
            m = np.array(
                [
                    [full[0], full[3], full[4]],
                    [full[3], full[1], full[5]],
                    [full[4], full[5], full[2]],
                ]
            )
            w, v = np.linalg.eigh(m)
            w = np.maximum(w, least)
            # The triangle rule, for an inertia read from a thin shell.
            w[2] = min(w[2], 0.999 * (w[0] + w[1]))
            if np.linalg.det(v) < 0:
                v[:, 2] = -v[:, 2]
            R = np.zeros(9)
            import mujoco  # noqa: PLC0415

            mujoco.mju_quat2Mat(R, turned)
            ET.SubElement(
                body, "inertial", pos=fmt(at), mass=fmt([mass]),
                quat=fmt(quat_of(R.reshape(3, 3) @ v)), diaginertia=fmt(w),
            )  # fmt: skip
        elif moves:
            ET.SubElement(
                body, "inertial", pos="0 0 0", mass="0.01", diaginertia="1e-5 1e-5 1e-5"
            )
        if visuals:
            for i, vis in enumerate(link.findall("visual")):
                mesh = vis.find("geometry/mesh")
                if mesh is None:
                    continue
                at, turned = _origin(vis)
                color = vis.find("material/color")
                rgba = None if color is None else color.get("rgba")
                ET.SubElement(
                    body, "geom", name=f"robot/{name}/visual{i}", type="mesh",
                    mesh=mesh_of(str(mesh.get("filename")), True),
                    material=material_of(rgba or "0.7 0.7 0.7 1"),
                    pos=fmt(at), quat=fmt(turned), contype="0", conaffinity="0",
                    group=VISUAL_GROUPS.get(name, "2"), mass="0",
                )  # fmt: skip
        contype, conaffinity = CONTACT[side]
        if name.startswith("wheel_"):
            # The base is moved by hand: the floor's friction on its wheels
            # would only drag on everything it carries.
            contype = conaffinity = 0
        if "_finger_" in name:
            _add_finger(body, link, joint, name, contype, conaffinity)
        else:
            for i, col in enumerate(link.findall("collision")):
                mesh = col.find("geometry/mesh")
                if mesh is None:
                    continue
                at, turned = _origin(col)
                ET.SubElement(
                    body, "geom", name=f"robot/{name}/hull{i}", type="mesh",
                    mesh=mesh_of(str(mesh.get("filename")), False),
                    pos=fmt(at), quat=fmt(turned), contype=str(contype),
                    conaffinity=str(conaffinity), group="3", mass="0",
                    friction="0.5 0.005 0.0001", rgba="0.8 0.3 0.3 0.4",
                )  # fmt: skip
        for child in below.get(name, []):
            node = child.find("child")
            assert node is not None
            add_link(body, str(node.get("link")), child)

    add_link(world, "world", None)
    for side in SIDES:
        ET.SubElement(
            equality, "joint", name=f"{side}_fingers",
            joint1=f"{side}_finger_2_joint", joint2=f"{side}_finger_1_joint",
            polycoef="0 1 0 0 0", solref="0.004 1", solimp="0.95 0.99 0.001",
        )  # fmt: skip


def _add_flex(body: ET.Element, joint: ET.Element, name: str) -> None:
    """Let a finger give along its length and across its width
    (:data:`FINGER_GIVE`)."""
    import mujoco  # noqa: PLC0415

    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, _origin(joint)[1])
    for kind, axis, stiffness in (
        ("along", (0.0, 0.0, 1.0), FINGER_GIVE[0]),
        ("across", (0.0, 1.0, 0.0), FINGER_GIVE[1]),
    ):
        ET.SubElement(
            body, "joint", name=f"{name}/{kind}", type="slide",
            axis=fmt(R.reshape(3, 3).T @ np.array(axis)), stiffness=fmt([stiffness]),
            damping="35", armature="0.10", range="-0.003 0.003", limited="true",
        )  # fmt: skip


def _add_finger(
    body: ET.Element,
    link: ET.Element,
    joint: ET.Element | None,
    name: str,
    contype: int,
    conaffinity: int,
) -> None:
    """The finger's inner faces as boxes (:data:`FINGER_BOXES`), from the
    gripper's frame into the finger's."""
    import mujoco  # noqa: PLC0415

    xyz, quat = _origin(joint)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    R = R.reshape(3, 3)
    first = name.endswith("finger_1")
    for i, (lo, hi) in enumerate(FINGER_BOXES):
        a, b = np.array(lo), np.array(hi)
        centre, half = (a + b) / 2.0, (b - a) / 2.0
        if not first:
            centre = centre * np.array([-1.0, 1.0, 1.0])
        at = R.T @ (centre - xyz)
        # The finger's frame is turned in quarter turns from the gripper's.
        size = np.abs(R.T @ np.diag(half)).sum(axis=1)
        ET.SubElement(
            body, "geom", name=f"robot/{name}/pad{i}", type="box", pos=fmt(at),
            size=fmt(size), contype=str(contype), conaffinity=str(conaffinity),
            condim="6" if i == 0 else "4", friction=fmt(FINGER_GRIP), group="3",
            priority="1", solref="0.003 1", solimp="0.97 0.995 0.0005", mass="0",
            rgba="0.2 0.9 0.3 0.5",
        )  # fmt: skip
