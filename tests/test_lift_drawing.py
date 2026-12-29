"""Jelly v2's lift is drawn in one piece at every height.

Its sections slide inside each other, and the CAD leaves out the part of each
that stays inside. ``draw_hidden_lift`` (``scripts/build_urdfs.py``) adds that
part as visuals of its own, so nothing but the drawing may change with it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
import yourdfpy

from almond_axol.constants import URDF_PATH

MODELS = sorted(URDF_PATH.parent.glob("axol_jelly_v2*.urdf"))
# Each inner lift section and the one it slides into.
INSIDE = (("base", "lift_stage"), ("lift_stage", "jelly"))
MIN_OVERLAP_M = 0.02


def _load(path: Path) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(
        str(path), load_meshes=False, build_collision_scene_graph=False
    )


def _drawn(urdf: yourdfpy.URDF, path: Path) -> dict[str, dict[str, trimesh.Trimesh]]:
    """Each lift section's visual meshes by file name, in its link's frame."""
    out: dict[str, dict[str, trimesh.Trimesh]] = {}
    for link in ("base", "lift_stage", "jelly"):
        out[link] = {}
        for vis in urdf.link_map[link].visuals:
            file = path.parent / vis.geometry.mesh.filename
            mesh = trimesh.load(file, force="mesh")
            if vis.origin is not None:
                mesh.apply_transform(vis.origin)
            out[link][file.name] = mesh
    return out


def _inside(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Which points the closed mesh winds around. (``mesh.contains`` casts
    rays, and one that meets an edge can count wrong.)"""
    a, b, c = np.moveaxis(mesh.triangles[None] - points[:, None, None], 2, 0)
    la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
    det = np.einsum("...i,...i", a, np.cross(b, c))
    ab, bc, ca = (np.einsum("...i,...i", u, v) for u, v in ((a, b), (b, c), (c, a)))
    angle = 2 * np.arctan2(det, la * lb * lc + ab * lc + bc * la + ca * lb)
    return np.abs(angle.sum(axis=1)) > 2 * np.pi


def _heights(urdf: yourdfpy.URDF) -> np.ndarray:
    return np.linspace(0.0, float(urdf.joint_map["lift"].limit.upper), 15)


def _pose(urdf: yourdfpy.URDF, lift: float) -> None:
    urdf.update_cfg({n: 0.0 for n in urdf.actuated_joint_names} | {"lift": lift})


def test_every_jelly_v2_model_is_checked() -> None:
    assert [p.stem for p in MODELS] == [
        "axol_jelly_v2",
        "axol_jelly_v2_head",
        "axol_jelly_v2_nano",
        "axol_jelly_v2_nano_head",
        "axol_jelly_v2_parcel",
        "axol_jelly_v2_parcel_head",
    ]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_the_lift_sections_overlap_at_every_height(path: Path) -> None:
    urdf = _load(path)
    drawn = _drawn(urdf, path)
    for lift in _heights(urdf):
        _pose(urdf, lift)
        spans = {}
        for link, meshes in drawn.items():
            z = np.concatenate([m.vertices[:, 2] for m in meshes.values()])
            z = z + urdf.get_transform(link, "world")[2, 3]
            spans[link] = (z.min(), z.max())
        for inner, outer in INSIDE:
            overlap = spans[outer][1] - spans[inner][0]
            assert overlap > MIN_OVERLAP_M, (inner, outer, lift)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_the_hidden_part_stays_inside_the_section_below(path: Path) -> None:
    urdf = _load(path)
    drawn = _drawn(urdf, path)
    for inner, outer in INSIDE:
        hidden = drawn[inner][f"{inner}_hidden.stl"]
        section = drawn[inner][f"{inner}_0.stl"]
        # It carries on from the section's end.
        top, bottom = hidden.vertices[:, 2].max(), hidden.vertices[:, 2].min()
        assert top == pytest.approx(section.vertices[:, 2].min(), abs=1e-6)
        end = hidden.vertices[hidden.vertices[:, 2] < bottom + 1e-5]
        for lift in _heights(urdf):
            _pose(urdf, lift)
            to_outer = urdf.get_transform(inner, outer)
            # Its lower end always, and all of it once the lift is down.
            lowered = lift == urdf.joint_map["lift"].limit.upper
            points = hidden.vertices if lowered else end
            points = trimesh.transform_points(points, to_outer)
            inside = np.any([_inside(m, points) for m in drawn[outer].values()], axis=0)
            assert inside.all(), (inner, outer, lift)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_the_hidden_part_is_only_drawn(path: Path) -> None:
    urdf = _load(path)
    for link in ("base", "lift_stage"):
        section, hidden = urdf.link_map[link].visuals
        assert hidden.geometry.mesh.filename.endswith(f"/{link}_hidden.stl")
        assert hidden.material.name == section.material.name
    for link in urdf.robot.links:
        for col in link.collisions:
            mesh = col.geometry.mesh
            assert mesh is None or "_hidden" not in mesh.filename
