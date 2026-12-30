"""Real to sim (almond_axol/realsim) on synthetic views of a known shelf.

The views are cast here from boxes (a board and items, each its own colour
and stripes), so what comes out can be compared with what went in: the
registration finds a camera that was off, the fused mesh has the items, the
texture has their colours, inference adds only what no view saw, and the
agent's loop runs the twin tools with a scripted model. Rendering the twin
(MuJoCo, OpenGL) is tested where OpenGL works; the simulator's proof is
``tests/simlab_realsim.py`` with ``AXOL_SIMLAB_E2E=1``.
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Not pytest.importorskip: ``unittest discover`` reports that as an error.
if importlib.util.find_spec("open3d") is None:
    raise unittest.SkipTest("the realsim extra (open3d) is not installed")

from almond_axol.realsim import build as _build
from almond_axol.realsim import capture, infer, register, texture
from almond_axol.realsim.model import Capture, View
from almond_axol.realsim.twin import Work

# CoACD itself, kept before the fixture below swaps in one hull a part.
CONVEX_PIECES = _build.convex_pieces

K = (300.0, 300.0, 159.5, 119.5)
GRID = (240, 320)
BOARD = (np.array([0.75, 0.0, 0.66]), np.array([0.20, 0.50, 0.01]), (150, 150, 155))
ITEMS = {
    "red box": (
        np.array([0.62, -0.05, 0.71]),
        np.array([0.08, 0.07, 0.04]),
        (200, 40, 40),
    ),
    "blue box": (
        np.array([0.66, 0.18, 0.73]),
        np.array([0.09, 0.07, 0.06]),
        (40, 60, 200),
    ),
}


def _cast(
    T: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray, tuple]]
) -> tuple[np.ndarray, np.ndarray]:
    h, w = GRID
    fx, fy, cx, cy = K
    r, c = np.mgrid[0:h, 0:w]
    d = (
        np.stack([(c.ravel() - cx) / fx, (r.ravel() - cy) / fy, np.ones(h * w)], axis=1)
        @ T[:3, :3].T
    )
    o = T[:3, 3]
    depth = np.full(h * w, np.inf)
    rgb = np.zeros((h * w, 3), np.uint8)
    for centre, half, colour in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (centre - half - o) / d
            t2 = (centre + half - o) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < depth)
        depth[hit] = tmin[hit]
        p = o + d[hit] * tmin[hit][:, None]
        stripe = (np.floor(p[:, 1] / 0.01).astype(int) % 2) * 40
        rgb[hit] = np.clip(np.asarray(colour)[None] - stripe[:, None], 0, 255)
    depth[~np.isfinite(depth)] = 0.0
    return depth.reshape(h, w).astype(np.float32), rgb.reshape(h, w, 3)


def _capture(shift_view: int | None = None) -> Capture:
    centre = np.array([0.64, 0.05, 0.71])
    boxes = [BOARD, *ITEMS.values()]
    views = []
    # Four wrist views and a head view: enough overlap, and quick.
    plans = capture.plan_views(
        centre, standoff=0.42, elevations=(25.0, 50.0), azimuths=(30.0,)
    )
    poses = [p.at for p in plans]
    poses.append(np.array([0.1, 0.0, 1.15]))
    for k, at in enumerate(poses):
        T = capture.camera_pose(at, centre, 0.0)
        depth, rgb = _cast(T, boxes)
        if k == shift_view:
            T = T.copy()
            T[:3, 3] += [0.0, 0.0, 0.02]  # this camera's pose is 2 cm off
        views.append(
            View("overhead" if k == len(poses) - 1 else "left_arm", depth, rgb, K, T)
        )
    return Capture(
        name="synthetic", views=views,
        region={"centre": centre.tolist(), "half": [0.18, 0.35, 0.10]},
        T_scene_base=np.eye(4), lift=0.6,
        names={"red box": [0.62, -0.05, 0.75], "blue box": [0.66, 0.18, 0.79]},
    )  # fmt: skip


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Work:
    from almond_axol.realsim import build

    # Small textures and one hull a part: the steps, quickly
    # (test_coacd_splits_what_isn_t_convex runs CoACD itself).
    saved = (build.MAP_TEXTURE, build.ITEM_TEXTURE, build.convex_pieces)
    build.MAP_TEXTURE, build.ITEM_TEXTURE = 512, 256
    build.convex_pieces = lambda v, f, **_kw: [v]
    os.environ["AXOL_REALSIM_DIR"] = str(tmp_path_factory.mktemp("realsim"))
    cap = _capture()
    cap.save(Path(os.environ["AXOL_REALSIM_DIR"]) / "captures" / "synthetic")
    w = Work.create(cap, "shelf")
    w.save()
    yield w
    del os.environ["AXOL_REALSIM_DIR"]
    build.MAP_TEXTURE, build.ITEM_TEXTURE, build.convex_pieces = saved


def test_registration_moves_a_camera_that_was_off_back() -> None:
    cap = _capture(shift_view=2)
    from almond_axol.realsim.reconstruct import bounds

    lo, hi = bounds(cap)
    before = register.consistency(cap, lo, hi, near=0.005)
    out = register.refine(cap)
    after = register.consistency(cap, lo, hi, near=0.005)
    assert out["refined"] and after > before
    moved = {v["view"]: v["moved_cm"] for v in out["views"] if v["moved_cm"]}
    others = np.median([m for k, m in moved.items() if k != 2], axis=0)
    # Back by the 2 cm it was off, against the others (whichever is held).
    assert moved[2][2] - others[2] == pytest.approx(-2.0, abs=0.5)


def test_the_fused_mesh_has_the_items_where_they_are(work: Work) -> None:
    f = work.fused
    assert len(f.faces) > 1000
    names = {s.name for s in work.segments.values()}
    assert {"red box", "blue box"} <= names
    for name, (centre, half, _c) in ITEMS.items():
        s = work.segment(name)
        p = f.vertices[work.vertices_of(s)]
        assert np.allclose((p.min(0) + p.max(0)) / 2, centre, atol=0.015), name
        # Only what the views saw: no surface behind or under it.
        assert p[:, 2].min() > centre[2] - half[2] - 0.01


def test_the_texture_has_each_item_s_colour(work: Work) -> None:
    s = work.segment("red box")
    from almond_axol.realsim.build import _face_labels, submesh

    v, f = submesh(work.fused.vertices, work.fused.faces, _face_labels(work) == s.id)
    v, f = texture.clean(v, f)
    atlas = texture.unwrap(v, f, 256)
    baked = texture.bake(v, f, atlas, work.capture)
    assert baked.covered > 0.8
    mean = baked.image[baked.seen].mean(axis=0)
    assert mean[0] > mean[1] + 60 and mean[0] > mean[2] + 60  # red
    # The fallback atlas lays out any mesh.
    box = texture.box_atlas(v, f, 256)
    assert box.uv.shape == (len(f), 3, 2) and np.all((box.uv >= 0) & (box.uv <= 1))


def test_inference_adds_only_what_no_view_saw(work: Work) -> None:
    s = work.segment("blue box")
    part = infer.complete_box(
        work, s.id, confidence=0.8, reason="a box: its back faces the shelf"
    )
    assert part.faces and part.kind == "complete_box" and part.confidence == 0.8
    p = np.asarray(part.vertices)
    centre, half, _c = ITEMS["blue box"]
    assert np.all(np.abs(p - centre) <= half + 0.012)
    # Its front, which the views saw, isn't covered over: the added cells are
    # the back (+x), the far side or the underside.
    tri = p[np.asarray(part.faces)].mean(axis=1)
    front = tri[:, 0] < centre[0] - half[0] + 0.003
    assert front.mean() < 0.2
    filled = infer.fill(
        work, s.id, material="wood", fraction=0.5, reason="it holds blocks"
    )
    assert filled.mass > 0 and filled.material == "wood"
    with pytest.raises(ValueError, match="material is one of"):
        infer.fill(work, s.id, material="cheese")
    infer.articulate(work, s.id, kind="slide", axis=[1, 0, 0], anchor=[0.6, 0.18, 0.7],
                     range_=[0, 0.1], reason="a drawer")  # fmt: skip
    assert s.articulation["type"] == "slide"
    phys = infer.estimate_physics(work, s)
    assert phys["mass"] > filled.mass and 0 < phys["friction"] < 1


def test_segments_are_made_merged_split_and_put_back(work: Work) -> None:
    red = work.segment("red box")
    centre, half, _c = ITEMS["red box"]
    new = work.split(red.id, list(centre), [0, 1, 0], name="red right half")
    assert work.vertices_of(new).size and work.vertices_of(red).size
    merged = work.merge([red.id, new.id])
    assert merged.id == red.id and "red right half" not in {
        s.name for s in work.segments.values()
    }
    made = work.from_box3d(
        list(centre - half - 0.01), list(centre + half + 0.01), "again"
    )
    assert made.name == "again" and "red box" not in {
        s.name for s in work.segments.values()
    }
    assert "part of the map" in work.to_map(made.id)
    assert (work.labels[work.labels == made.id]).size == 0
    with pytest.raises(KeyError, match="Segments:"):
        work.segment("nothing")
    with pytest.raises(ValueError, match="role is item or map"):
        work.assign(work.segment("blue box").id, role="furniture")
    assert work.unassigned(min_vertices=50)  # the red box is in the map now
    # Saved and loaded as it was.
    work.save()
    again = Work.load(work.name)
    assert set(again.segments) == set(work.segments)
    assert (again.labels == work.labels).all()


def test_mjcf_has_textured_items_convex_collision_and_check_cameras(work: Work) -> None:
    pytest.importorskip("coacd")
    mujoco = pytest.importorskip("mujoco")
    from almond_axol.realsim import build

    out = build.export(work)
    folder = Path(out["folder"])
    m = mujoco.MjModel.from_xml_path(str(folder / "twin.xml"))
    names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)
    ]
    assert any(n.startswith("visual:map") for n in names)
    assert any(n.startswith("collision:item_") for n in names)
    assert any(n.startswith("inferred:") for n in names)
    assert m.ntex >= 2 and m.nmat >= 2
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "blue box")
    assert b >= 0 and m.body_mass[b] > 0
    # The blue box was articulated: a slide joint, not a free one.
    assert any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE for j in range(m.njnt))
    c = mujoco.MjModel.from_xml_path(str(folder / "twin_check.xml"))
    assert c.ncam == len(work.capture.views)


def test_the_check_renders_every_view_where_opengl_works(work: Work) -> None:
    pytest.importorskip("coacd")
    pytest.importorskip("skimage")
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        import mujoco

        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8).close()
    except Exception:  # noqa: BLE001
        pytest.skip("No OpenGL here for MuJoCo's renderer.")
    from almond_axol.realsim import build

    build.export(work)
    rep = build.check(work, save_views=(0,))
    assert rep["views"] and rep["depth_median_mm"] < 8
    assert rep["psnr"] > 18 and rep["ssim"] > 0.5
    assert (
        Path(os.environ["AXOL_REALSIM_DIR"]) / "twins" / "shelf" / "check_view_00.jpg"
    ).exists()


def test_the_agent_loop_runs_the_twin_tools_with_a_scripted_model(
    work: Work, tmp_path: Path
) -> None:
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    from almond_axol.agent.chat import AgentKeys, AgentSettings, server_tools
    from almond_axol.realsim import pipeline

    keys = AgentKeys(tmp_path / "agent.json", env={})
    keys.save("sk-ant-api03-testkey000000000000")
    called: list[str] = []

    class Client:
        def __init__(self, chat: Any) -> None:
            self.chat = chat

        async def query(self, text: str) -> None:
            assert "synthetic" in text and "inferred" in text

        async def receive_response(self) -> Any:
            tools = {t.name: t for t in server_tools(self.chat)}

            async def use(name: str, args: dict[str, Any]) -> Any:
                called.append(name)
                out = await tools[name].handler(args)
                assert not out.get("is_error"), out
                return AssistantMessage(content=[TextBlock(f"{name} done")], model="m")

            yield await use("make_twin", {"scan": "synthetic", "twin": "looped"})
            yield await use(
                "twin_segment",
                {
                    "twin": "looped",
                    "op": "assign",
                    "segment": "red box",
                    "material": "cardboard",
                },
            )
            yield await use(
                "twin_infer",
                {
                    "twin": "looped",
                    "op": "complete_box",
                    "segment": "red box",
                    "confidence": 0.7,
                    "reason": "its back faces the shelf",
                },
            )
            yield await use("twin_info", {"twin": "looped"})
            yield AssistantMessage(
                content=[TextBlock("Measured: ...; inferred: ...")], model="m"
            )
            yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                                is_error=False, num_turns=1, session_id="s")  # fmt: skip

        async def interrupt(self) -> None: ...

        async def disconnect(self) -> None: ...

    async def factory(_options: Any) -> Any:
        return Client(chat_ref[0])

    chat_ref: list[Any] = []
    import almond_axol.agent.chat as chat_mod

    real = chat_mod.AgentChat

    class Recording(real):  # type: ignore[misc, valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            chat_ref.append(self)

    lines: list[str] = []
    chat_mod.AgentChat = Recording
    try:
        out = pipeline.agent(
            "synthetic", "looped", printer=lines.append, timeout_s=120,
            keys=keys, settings=AgentSettings(tmp_path / "s.json"),
            client_factory=factory, reachable=lambda: True, workdir=tmp_path / "w",
        )  # fmt: skip
    finally:
        chat_mod.AgentChat = real
    assert called == ["make_twin", "twin_segment", "twin_infer", "twin_info"]
    seg = next(s for s in out["summary"]["segments"] if s["name"] == "red box")
    assert seg["material"] == "cardboard" and seg["inferred"][0]["confidence"] == 0.7
    assert any("Measured" in line for line in lines)


@pytest.mark.skipif(
    not os.environ.get("AXOL_SIMLAB_E2E"), reason="minutes long: set AXOL_SIMLAB_E2E=1"
)
def test_a_scan_of_the_labelled_shelf_becomes_a_faithful_twin(tmp_path: Path) -> None:
    """The simulator's proof: scan_scene in simlab's labelled shelf, the twin
    made with the agent's tools, rendered from every captured pose and
    compared with the views, and its surfaces with the scene's."""
    import json
    import subprocess
    import sys

    from almond_axol.agent import realsim_tools as tools
    from almond_axol.realsim import truth

    env = {
        **os.environ,
        "AXOL_SIMLAB_DIR": str(tmp_path),
        "AXOL_REALSIM_DIR": str(tmp_path),
    }

    def cli(*args: str) -> dict[str, Any]:
        out = subprocess.run(
            [sys.executable, "-m", "almond_axol.simlab", "--name", "realsim", *args],
            capture_output=True, text=True, env=env, timeout=900, check=False,
        )  # fmt: skip
        return json.loads(out.stdout)

    try:
        assert cli("start", "shelf_label", "--seed", "1")["ok"]
        box = cli("state")["things"]["box"]["torso_cm"]
        scan = cli("tool", "scan_scene", json.dumps({
            "centre_cm": [box[0], box[1], box[2] + 3], "half_cm": [25, 30, 15],
            "name": "label", "things": ["brown box"],
        }))  # fmt: skip
        assert scan["ok"], scan
    finally:
        cli("stop")
    os.environ["AXOL_REALSIM_DIR"] = str(tmp_path)
    try:
        _img, info = tools.run(None, "make_twin", {"scan": "label", "twin": "label"})
        box_seg = next(s for s in info["segments"] if s["name"] == "brown box")
        tools.run(None, "twin_segment", {"twin": "label", "op": "assign",
                                         "segment": box_seg["id"], "material": "cardboard"})  # fmt: skip
        tools.run(None, "twin_infer", {"twin": "label", "op": "complete_box",
                                       "segment": box_seg["id"], "open_top": True,
                                       "confidence": 0.8, "reason": "an open box"})  # fmt: skip
        _img, rep = tools.run(None, "twin_check", {"twin": "label", "views": [0]})
        from almond_axol.realsim.twin import Work

        work = Work.load("label")
        rows = truth.compare(
            work, truth.scene_surfaces("shelf_label", 1), work.capture.T_scene_base
        )
    finally:
        del os.environ["AXOL_REALSIM_DIR"]
    assert rep["depth_median_mm"] < 3.0 and rep["psnr"] > 20 and rep["ssim"] > 0.75, rep
    found = [r for r in rows if r.get("found")]
    assert found and all(r["accuracy_mm"] < 6.0 for r in found), rows


def test_coacd_splits_what_isn_t_convex() -> None:
    pytest.importorskip("coacd")
    import open3d as o3d

    # An L of two boxes: no single convex piece is it.
    m = o3d.geometry.TriangleMesh.create_box(0.2, 0.05, 0.05)
    m += o3d.geometry.TriangleMesh.create_box(0.05, 0.2, 0.05)
    pieces = CONVEX_PIECES(np.asarray(m.vertices), np.asarray(m.triangles),
                                 most=8, threshold=0.05)  # fmt: skip
    assert len(pieces) >= 2
