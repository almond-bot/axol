"""Jelly's wheels turn clear of its base's collision hulls.

The wheels sit inside the deck's outline, so the deck's physics hull
(``<collision>``) is split into two that leave them room (``cut_wheel_wells``
in ``scripts/build_urdfs.py``). Simulators that let a link touch its parent
would otherwise jam the wheels.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest
import trimesh
import yourdfpy
from scipy.spatial import ConvexHull

from almond_axol.constants import URDF_PATH

URDF_DIR = URDF_PATH.parent
MODELS = sorted(URDF_DIR.glob("axol_jelly*.urdf"))
WHEELS = [f"wheel_{k}" for k in range(1, 5)]
MIN_CLEARANCE_M = 0.003


def _hulls(urdf: yourdfpy.URDF, path: Path, link: str) -> dict[str, trimesh.Trimesh]:
    """A link's ``<collision>`` hulls by file name, in the jelly frame."""
    out = {}
    for col in urdf.link_map[link].collisions:
        file = path.parent / col.geometry.mesh.filename
        out[file.name] = trimesh.load(file, force="mesh").apply_transform(
            urdf.get_transform(link, "jelly") @ col.origin
        )
    return out


def _swept_gap(
    tyre: np.ndarray, centre: np.ndarray, axis: np.ndarray, hull: trimesh.Trimesh
) -> float:
    """How far a wheel stays from a convex ``hull`` through a full turn (m),
    measured along the hull's face normals; negative when no face separates
    them."""
    along = (tyre - centre) @ axis
    radius = np.linalg.norm(tyre - centre - np.outer(along, axis), axis=1).max()
    normals = hull.face_normals
    faces = np.einsum("ij,ij->i", normals, hull.triangles[:, 0])
    tilt = normals @ axis
    ends = np.minimum(tilt * along.min(), tilt * along.max())
    rim = radius * np.sqrt(np.clip(1.0 - tilt**2, 0.0, None))
    return float((normals @ centre + ends - rim - faces).max())


def test_every_jelly_model_is_checked() -> None:
    assert [p.stem for p in MODELS] == [
        "axol_jelly",
        "axol_jelly_head",
        "axol_jelly_nano",
        "axol_jelly_nano_head",
        "axol_jelly_parcel",
        "axol_jelly_parcel_head",
        "axol_jelly_v2",
        "axol_jelly_v2_head",
        "axol_jelly_v2_nano",
        "axol_jelly_v2_nano_head",
        "axol_jelly_v2_parcel",
        "axol_jelly_v2_parcel_head",
    ]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_the_wheels_clear_the_base_through_a_full_turn(path: Path) -> None:
    urdf = yourdfpy.URDF.load(
        str(path), load_meshes=False, build_collision_scene_graph=False
    )
    base = _hulls(urdf, path, "jelly")
    assert {"jelly__deck_body_collision.stl", "jelly__deck_top_collision.stl"} <= set(
        base
    )
    for wheel in WHEELS:
        pose = urdf.get_transform(f"{wheel}_link", "jelly")
        axis = pose[:3, :3] @ urdf.joint_map[wheel].axis
        (tyre,) = _hulls(urdf, path, f"{wheel}_link").values()
        for name, hull in base.items():
            gap = _swept_gap(tyre.vertices, pose[:3, 3], axis, hull)
            assert gap > MIN_CLEARANCE_M, (wheel, name)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_the_wheels_touch_nothing_when_links_may_touch_their_parent(
    path: Path,
) -> None:
    root = ElementTree.parse(path).getroot()
    ElementTree.SubElement(
        ElementTree.SubElement(root, "mujoco"),
        "compiler",
        strippath="false",
        meshdir=str(path.parent),
        discardvisual="true",
    )
    model = mujoco.MjModel.from_xml_string(
        ElementTree.tostring(root, encoding="unicode")
    )
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
    data = mujoco.MjData(model)
    turn = [model.joint(wheel).qposadr[0] for wheel in WHEELS]
    for angle in np.linspace(0.0, 2 * np.pi, 8, endpoint=False):
        data.qpos[turn] = angle
        mujoco.mj_forward(model, data)
        touching = {
            model.body(model.geom_bodyid[geom]).name
            for contact in data.contact
            for geom in contact.geom
        }
        assert not touching & {f"{wheel}_link" for wheel in WHEELS}, angle


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_the_deck_still_covers_its_outline(path: Path) -> None:
    root = ElementTree.parse(path).getroot()
    (jelly,) = (ln for ln in root.findall("link") if ln.get("name") == "jelly")

    def points(tag: str, part: str) -> np.ndarray:
        files = [m.get("filename") for m in jelly.findall(f"{tag}/geometry/mesh")]
        meshes = [trimesh.load(path.parent / f) for f in files if part in f]
        return np.vstack([m.vertices for m in meshes])

    drawn, hulls = points("visual", "jelly_0"), points("collision", "__deck")
    top = hulls[:, 2].max()
    drawn = drawn[drawn[:, 2] <= top]
    assert hulls[:, 2].min() == pytest.approx(drawn[:, 2].min(), abs=2e-3)
    # From above, the hulls reach as far as the drawn deck at the deck's top
    # (they are snapped to a 2 mm grid).
    outline = ConvexHull(hulls[hulls[:, 2] > top - 1e-4][:, :2])
    outside = drawn[:, :2] @ outline.equations[:, :2].T + outline.equations[:, 2]
    assert outside.max() < 3e-3
