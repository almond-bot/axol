"""The parcel gripper that carries a ZED X Nano, on Jelly v2
(``scripts/build_urdfs.py``, ``fit_parcel_nano``).

Its CAD is the left gripper. The right one is its mirror image, except the
camera, which is the same part on both.
"""

from __future__ import annotations

import importlib.util
import sys
from xml.etree import ElementTree

import numpy as np
import pytest
import trimesh
import yourdfpy

from almond_axol.constants import URDF_DIR, AxolModel, urdf_path
from almond_axol.kinematics.arm_ik import ArmKinematics
from almond_axol.teleop import box
from almond_axol.teleop.config import VRTeleopConfig

PATH = urdf_path(AxolModel.MOBILE, gripper="parcel", jelly="v2")
SIDES = ("left", "right")
MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location(
        "build_urdfs", PATH.parents[3] / "scripts" / "build_urdfs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def urdf() -> yourdfpy.URDF:
    out = yourdfpy.URDF.load(
        str(PATH), load_meshes=False, build_collision_scene_graph=False
    )
    out.update_cfg({n: 0.0 for n in out.actuated_joint_names})
    return out


@pytest.fixture(scope="module")
def links() -> dict[str, ElementTree.Element]:
    root = ElementTree.parse(PATH).getroot()
    return {ln.attrib["name"]: ln for ln in root.findall("link")}


def _mesh(link: ElementTree.Element, tag: str, k: int = 0) -> trimesh.Trimesh:
    ref = link.findall(f"{tag}/geometry/mesh")[k].attrib["filename"]
    return trimesh.load(URDF_DIR / ref, force="mesh")


@pytest.mark.parametrize("side", SIDES)
def test_the_mount_and_camera_are_on_the_gripper(urdf, links, side: str) -> None:
    link = links[f"{side}_wrist_camera"]
    joint = urdf.joint_map[f"{side}_wrist_camera_0"]
    assert (joint.type, joint.parent) == ("fixed", f"{side}_gripper")
    refs = [m.attrib["filename"] for m in link.findall("visual/geometry/mesh")]
    assert [r.rsplit("/", 1)[1] for r in refs] == [
        f"{side}_wrist_mount.stl",
        f"{side}_wrist_camera.stl",
    ]
    # The mount bolts to the jaw's flat side, which faces -y.
    jaw = _mesh(links[f"{side}_gripper"], "visual")
    mount = _mesh(link, "visual")
    assert abs(mount.bounds[1][1] - jaw.bounds[0][1]) < 2e-3
    # The camera hangs off it, clear of the jaw.
    assert _mesh(link, "visual", 1).bounds[1][1] < jaw.bounds[0][1]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("part", ["gripper", "wrist_camera"])
def test_collision_shapes_cover_what_is_drawn(links, side: str, part: str) -> None:
    link = links[f"{side}_{part}"]
    points = np.vstack(
        [_mesh(link, "visual", k).vertices for k in range(len(link.findall("visual")))]
    )
    hull = _mesh(link, "collision").convex_hull
    # The hull is snapped to a 2 mm grid.
    outside = points @ hull.face_normals.T - np.einsum(
        "ij,ij->i", hull.face_normals, hull.triangles_center
    )
    assert outside.max() < 2e-3
    (capsule,) = link.findall("ik_collision")
    xyz, rpy = (
        [float(v) for v in capsule.find("origin").attrib[k].split()]
        for k in ("xyz", "rpy")
    )
    shape = capsule.find("geometry/cylinder").attrib
    axis = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")[:3, 2]
    half = float(shape["length"]) / 2
    along = np.clip((points - xyz) @ axis, -half, half)
    gap = np.linalg.norm(points - xyz - along[:, None] * axis, axis=1)
    assert gap.max() < float(shape["radius"]) + 1e-3


def test_the_right_gripper_is_the_left_ones_mirror_image(urdf, links) -> None:
    for part, k in (("gripper", 0), ("plate", 0), ("wrist_camera", 0)):
        left, right = (
            _mesh(links[f"{side}_{part}"], "visual", k).apply_transform(
                urdf.get_transform(f"{side}_{part}", f"{side}_gripper")
            )
            for side in SIDES
        )
        mirrored = trimesh.transform_points(left.vertices, MIRROR)
        assert len(mirrored) == len(right.vertices), part
        bounds = np.array([mirrored.min(axis=0), mirrored.max(axis=0)])
        np.testing.assert_allclose(bounds, right.bounds, atol=2e-5, err_msg=part)
        assert left.volume == pytest.approx(right.volume, rel=1e-3)


def test_the_camera_is_the_same_part_on_both(build, links) -> None:
    # Turned into place on the mirrored mount, not mirrored.
    left, right = (_mesh(links[f"{s}_wrist_camera"], "visual", 1) for s in SIDES)
    turn = build._parcel_camera_turn()  # noqa: SLF001
    assert np.linalg.det(turn[:3, :3]) == pytest.approx(1.0)
    moved = trimesh.transform_points(left.vertices, turn)
    np.testing.assert_allclose(moved, right.vertices, atol=1e-5)


@pytest.mark.parametrize("side", SIDES)
def test_the_folded_plate_lies_along_the_jaw(urdf, links, side: str) -> None:
    plate = _mesh(links[f"{side}_plate"], "visual").apply_transform(
        urdf.get_transform(f"{side}_plate", f"{side}_gripper")
    )
    # The blade: its largest flat face is square to the gripper's x.
    blade = max(plate.facets, key=lambda f: plate.area_faces[f].sum())
    assert abs(plate.face_normals[blade[0]][0]) > 0.99999


def test_the_cad_puts_the_lenses_in_the_camera(build, links) -> None:
    for side in SIDES:
        lens = build._frame_pose(*build.NANO_WRIST_FRAMES[side])  # noqa: SLF001
        body = _mesh(links[f"{side}_wrist_camera"], "visual", 1).convex_hull
        baseline = 2 * build.NANO_HALF_BASELINE_M
        ends = lens[:3, 3] + np.outer([0.0, baseline], lens[:3, 0])
        assert body.contains(ends).all()
        # 22.5 degrees toward the front of the jaw, 10 degrees across it.
        pitch = np.degrees(np.arcsin(lens[1, 2]))
        assert pitch == pytest.approx(22.5, abs=0.01)
    left, right = (build._frame_pose(*build.NANO_WRIST_FRAMES[s]) for s in SIDES)  # noqa: SLF001
    # The mounts mirror each other, so each left lens is where the other
    # camera's right lens is mirrored.
    other = left[:3, 3] + baseline * left[:3, 0]
    np.testing.assert_allclose(MIRROR[:3, :3] @ other, right[:3, 3], atol=2e-5)
    np.testing.assert_allclose(MIRROR[:3, :3] @ left[:3, 2], right[:3, 2], atol=1e-5)


@pytest.mark.parametrize("side", SIDES)
def test_the_model_has_the_lenses_where_the_cad_does(build, urdf, side: str) -> None:
    have = urdf.get_transform(f"{side}_wrist_nano_left_optical", f"{side}_gripper")
    want = build._frame_pose(*build.NANO_WRIST_FRAMES[side])  # noqa: SLF001
    np.testing.assert_allclose(have, want, atol=1e-5)


@pytest.fixture(scope="module")
def tool_meshes(urdf, links) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """The left jaw and its plate at the open stop, as ``(forward, in, up)``
    (teleop/box.py): the box is on the open plate's side, the gripper's -x."""
    hinge = urdf.joint_map["left_plate_joint"]
    turn = trimesh.transformations.rotation_matrix(hinge.limit.lower, hinge.axis)
    to_tool = np.zeros((4, 4))
    to_tool[0, 2] = to_tool[1, 0] = to_tool[2, 1] = -1.0
    to_tool[3, 3] = 1.0
    jaw = _mesh(links["left_gripper"], "visual")
    plate = _mesh(links["left_plate"], "visual").apply_transform(hinge.origin @ turn)
    return jaw.apply_transform(to_tool), plate.apply_transform(to_tool)


def _largest_face(mesh: trimesh.Trimesh, low: float, high: float):
    """Normal and corners of the largest flat face turned ``low`` to ``high``
    degrees forward of straight at the box."""
    best = (0.0, None, None)
    for facet in mesh.facets:
        normal = mesh.face_normals[facet[0]]
        turn = np.degrees(np.arctan2(normal[0], normal[1]))
        area = mesh.area_faces[facet].sum()
        if low < turn < high and area > best[0]:
            best = (area, normal, mesh.vertices[np.unique(mesh.faces[facet])])
    return best[1:]


def test_box_mode_has_the_blade_where_the_jaw_does(tool_meshes) -> None:
    jaw, _ = tool_meshes
    # The part of the blade nearest the box, ahead of the jaw's body.
    blade = jaw.vertices[jaw.vertices[:, 0] > box.PARCEL_BLADE_REAR_M]
    assert blade[:, 1].max() == pytest.approx(box.PARCEL_BLADE_IN_M, abs=2e-4)
    # The face is hollow, but no more than 3 mm.
    ys = np.linspace(box.PARCEL_BLADE_REAR_M, box.PARCEL_BLADE_FRONT_M, 11)
    starts = np.column_stack([ys, np.full(11, 0.2), np.full(11, 0.004)])
    hits, rays, _ = jaw.ray.intersects_location(starts, np.tile([0.0, -1, 0], (11, 1)))
    face = np.array([hits[rays == k][:, 1].max() for k in range(11)])
    assert face.max() < box.PARCEL_BLADE_IN_M + 2e-4
    assert face.min() > box.PARCEL_BLADE_IN_M - 3e-3


def test_box_mode_has_the_open_plate_where_the_model_does(tool_meshes) -> None:
    _, plate = tool_meshes
    normal, face = _largest_face(plate, -1.0, 1.0)
    assert face[:, 1].mean() == pytest.approx(box.PARCEL_PLATE_IN_M, abs=2e-4)
    half = np.ptp(face[:, 2]) / 2
    assert half == pytest.approx(box.PARCEL_PLATE_HALF_HEIGHT_M, abs=3e-4)
    # The chamfer in front of it, and the edge where the two planes meet.
    normal, facet = _largest_face(plate, 30.0, 50.0)
    turn = np.degrees(np.arctan2(normal[0], normal[1]))
    assert turn == pytest.approx(box.PARCEL_FACET_DEG, abs=0.2)
    centre = (facet.min(axis=0) + facet.max(axis=0)) / 2
    assert centre[0] == pytest.approx(box.PARCEL_FACET_FWD_M, abs=3e-4)
    assert centre[1] == pytest.approx(box.PARCEL_FACET_IN_M, abs=3e-4)
    assert facet[:, 2].max() == pytest.approx(box.PARCEL_PLATE_FRONT_TOP_M, abs=3e-4)
    edge = (normal @ centre - normal[1] * face[:, 1].mean()) / normal[0]
    assert edge == pytest.approx(box.PARCEL_EDGE_FWD_M, abs=3e-4)


def test_box_mode_has_the_blades_tip_where_the_jaw_does(tool_meshes) -> None:
    # What the angled grasp touches with: the part of the blade that reaches
    # furthest toward the box once the gripper is turned.
    jaw, _ = tool_meshes
    turn = np.radians(VRTeleopConfig().box_flush_deg)
    toward = np.array([np.sin(turn), np.cos(turn), 0.0])
    blade = jaw.vertices[jaw.vertices[:, 0] > 0.12]
    tip = np.array([box.PARCEL_TIP_FWD_M, box.PARCEL_TIP_IN_M, 0.0])
    assert (blade @ toward).max() == pytest.approx(tip @ toward, abs=2e-4)
    near = blade[blade @ toward > (blade @ toward).max() - 1e-4]
    assert np.linalg.norm(near[:, :2] - tip[:2], axis=1).min() < 1.5e-3
    half = np.abs(near[:, 2]).max()
    assert half == pytest.approx(box.PARCEL_TIP_HALF_HEIGHT_M, abs=1e-3)


def test_the_cameras_keep_clear_at_rest_and_working() -> None:
    arms = ArmKinematics("mobile", gripper="parcel_v2", jelly="v2", urdf=str(PATH))
    config = VRTeleopConfig()
    rest = np.concatenate([config.rest_pose_left, config.rest_pose_right])
    working = np.array([-0.28, 0, 0, 1.58, 0, 0, -0.51, 0.28, 0, 0, -1.58, 0, 0, 0.51])
    for q in (np.zeros(14), rest.astype(float), working):
        assert arms.clearances(q).min() > 0.0
