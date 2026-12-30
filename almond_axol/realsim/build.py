"""From a :class:`~.twin.Work` to a MuJoCo twin, and how faithful it is.

:func:`export` writes, in the twin's folder:

- ``map.obj``/``map.png`` and ``item_<k>.obj``/``.png``: each segment's
  measured surface, textured from the captured images (:mod:`.texture`);
- each inferred part (:mod:`.infer`) as a geom of its own, coloured like its
  segment and named ``inferred:...`` so it stays told apart;
- collision: each item's surface (with its inferred parts) split into convex
  pieces by CoACD; the map's (decimated) surface too, so the shelf is
  something things stand on and hit, never a primitive standing in for it;
- ``twin.xml``: the map a fixed body, each item a free body (or jointed to
  the map, when it is articulated) with its mass, friction and centre of
  mass; ``twin_check.xml``: the same with a camera at every captured pose
  and the textures shown as they are (no lights), for the check.

:func:`check` renders colour and depth from every captured pose (MuJoCo,
offscreen) and compares them with the capture where the capture saw
something in the region: overall and per segment, PSNR and SSIM of the
colour (each view's brightness matched first, as the texture's is), and
the depth's median and 90th percentile error. It saves real, render and
difference images.
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from . import texture
from .infer import estimate_physics
from .model import View
from .reconstruct import bounds
from .twin import MAP, PALETTE, Work, folder_of

MAP_FACES = 120_000
ITEM_FACES = 40_000
COLLISION_FACES = 12_000
# CoACD's search: about 10 s for a shelf's map, a few for an item.
COACD = {"resolution": 30, "mcts_iterations": 20, "mcts_max_depth": 1}
MAP_TEXTURE = 2048
ITEM_TEXTURE = 1024
# About 1.5 texels per mm: finer than the wrist cameras see at 30 cm.
TEXELS_PER_M = 1500


def _o3d() -> Any:
    import open3d as o3d  # noqa: PLC0415

    return o3d


def submesh(
    vertices: np.ndarray, faces: np.ndarray, keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    f = faces[keep]
    used = np.unique(f)
    remap = -np.ones(len(vertices), int)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[f]


def decimate(
    v: np.ndarray, f: np.ndarray, target: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(f) <= target:
        return v, f
    o3d = _o3d()
    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f)
    )
    m = m.simplify_quadric_decimation(int(target))
    return np.asarray(m.vertices).copy(), np.asarray(m.triangles).copy()


def convex_pieces(
    v: np.ndarray, f: np.ndarray, *, most: int, threshold: float
) -> list[np.ndarray]:
    """The surface split into convex pieces (each a vertex array): CoACD,
    or one convex hull when CoACD isn't installed or fails."""
    v, f = decimate(v, f, COLLISION_FACES)
    try:
        import coacd  # noqa: PLC0415

        coacd.set_log_level("error")
        parts = coacd.run_coacd(
            coacd.Mesh(v.astype(np.float64), f.astype(np.int64)),
            threshold=threshold, max_convex_hull=most, preprocess_mode="auto",
            **COACD,
        )  # fmt: skip
        out = [np.asarray(pv) for pv, _pf in parts if len(pv) >= 4]
        if out:
            return out
    except Exception:  # noqa: BLE001 - a hull is still a fair collision shape
        pass
    return [v]


def export(
    work: Work, *, folder: Path | None = None, coacd_threshold: float = 0.06
) -> dict[str, Any]:
    """Write the twin's meshes, textures, collision and MJCF (module docs)."""
    folder = folder or folder_of(work.name)
    folder.mkdir(parents=True, exist_ok=True)
    f = work.fused
    flab = _face_labels(work)
    out: dict[str, Any] = {"segments": [], "inferred": []}
    bodies: list[dict[str, Any]] = []
    groups = [("map", MAP, None)] + [
        (f"item_{s.id}", s.id, s) for s in work.segments.values()
    ]
    for key, label, seg in groups:
        keep = flab == label
        if not keep.any():
            continue
        v, fa = submesh(f.vertices, f.faces, keep)
        v, fa = decimate(v, fa, MAP_FACES if seg is None else ITEM_FACES)
        v, fa = texture.clean(v, fa)
        size = texture_size(v, fa, MAP_TEXTURE if seg is None else ITEM_TEXTURE)
        atlas = texture.unwrap(v, fa, size)
        baked = texture.bake(v, fa, atlas, work.capture)
        import cv2  # noqa: PLC0415

        cv2.imwrite(
            str(folder / f"{key}.png"), cv2.cvtColor(baked.image, cv2.COLOR_RGB2BGR)
        )
        texture.write_obj(folder / f"{key}.obj", v, fa, atlas, f"{key}.png")
        parts = list(work.map_parts) if seg is None else list(seg.inferred)
        colour = (
            (np.median(baked.image[baked.seen], axis=0) / 255.0)
            if baked.seen.any()
            else np.array([0.5, 0.5, 0.5])
        )
        # Collision: the measured surface with its inferred parts.
        allv, allf = [v], [fa]
        n = len(v)
        for p in parts:
            if p.vertices and p.faces:
                allv.append(np.asarray(p.vertices))
                allf.append(np.asarray(p.faces) + n)
                n += len(p.vertices)
        cv_, cf_ = np.vstack(allv), np.vstack(allf)
        pieces = convex_pieces(
            cv_, cf_, most=48 if seg is None else 12, threshold=coacd_threshold
        )
        taken = {x["body"] for x in bodies}
        bname = "map" if seg is None else seg.name
        if bname in taken:
            bname = f"{bname} ({seg.id})" if seg is not None else bname
        body = {"key": key, "seg": seg, "pieces": pieces, "parts": parts, "body": bname,
                "colour": [float(c) for c in colour[:3]]}  # fmt: skip
        if seg is not None:
            body["physics"] = estimate_physics(work, seg)
        bodies.append(body)
        out["segments"].append({
            "name": "map" if seg is None else seg.name, "faces": int(len(fa)),
            "texture_seen": round(baked.covered, 3), "collision_pieces": len(pieces),
            "inferred_parts": len(parts),
        })  # fmt: skip
        for p in parts:
            out["inferred"].append({"of": "map" if seg is None else seg.name, "kind": p.kind,
                                    "confidence": p.confidence, "reason": p.reason})  # fmt: skip
    (folder / "twin.xml").write_text(_mjcf(work, bodies, check=False))
    (folder / "twin_check.xml").write_text(_mjcf(work, bodies, check=True))
    (folder / "export.json").write_text(json.dumps(out, indent=1))
    out["folder"] = str(folder)
    return out


def texture_size(v: np.ndarray, f: np.ndarray, most: int) -> int:
    """A texture side (a power of two) giving the surface about
    :data:`TEXELS_PER_M` texels per metre, at least 256 and at most ``most``."""
    area = (
        0.5
        * np.linalg.norm(
            np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
        ).sum()
    )
    want = math.sqrt(max(float(area), 1e-6)) * TEXELS_PER_M * 1.4
    return int(min(most, max(256, 2 ** math.ceil(math.log2(want)))))


def _face_labels(work: Work) -> np.ndarray:
    from .mesh import face_labels  # noqa: PLC0415

    return face_labels(work.fused.faces, work.labels)


def _fmt(v: Any) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.ravel(v))


def camera_attrs(v: View) -> dict[str, str]:
    """MuJoCo camera attributes for a captured view, at its image's size."""
    ih, iw = v.rgb.shape[:2]
    h, w = v.depth.shape
    fx, fy, cx, cy = v.K
    sx, sy = iw / w, ih / h
    fxr, fyr = fx * sx, fy * sy
    cxr, cyr = (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
    R = v.T_base_cam[:3, :3]
    return {
        "pos": _fmt(v.T_base_cam[:3, 3]),
        "xyaxes": _fmt(np.r_[R[:, 0], -R[:, 1]]),
        "resolution": f"{iw} {ih}",
        "focalpixel": f"{fxr:.4f} {fyr:.4f}",
        "principalpixel": f"{(iw - 1) / 2 - cxr:.4f} {(ih - 1) / 2 - cyr:.4f}",
        "sensorsize": f"{iw * 1e-5:.6f} {ih * 1e-5:.6f}",
    }


def _mjcf(work: Work, bodies: list[dict[str, Any]], *, check: bool) -> str:
    root = ET.Element("mujoco", model=f"twin {work.name}")
    ET.SubElement(root, "compiler", angle="radian", meshdir=".", texturedir=".")
    ET.SubElement(root, "option", timestep="0.002")
    vis = ET.SubElement(root, "visual")
    w = max((v.rgb.shape[1] for v in work.capture.views), default=640)
    h = max((v.rgb.shape[0] for v in work.capture.views), default=480)
    ET.SubElement(vis, "global", offwidth=str(w), offheight=str(h))
    ET.SubElement(vis, "map", znear="0.01", zfar="30")
    if check:
        ET.SubElement(
            vis, "headlight", ambient="0 0 0", diffuse="0 0 0", specular="0 0 0"
        )
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    if not check:
        ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", diffuse="0.8 0.8 0.8")
    for b in bodies:
        key, seg = b["key"], b["seg"]
        ET.SubElement(asset, "texture", name=f"tex_{key}", type="2d", file=f"{key}.png")
        ET.SubElement(asset, "material", name=f"mat_{key}", texture=f"tex_{key}",
                      emission="1" if check else "0.2", specular="0", shininess="0")  # fmt: skip
        ET.SubElement(asset, "mesh", name=f"vis_{key}", file=f"{key}.obj")
        if seg is None:
            body = ET.SubElement(world, "body", name="map")
        else:
            phys = b["physics"]
            body = ET.SubElement(world, "body", name=b["body"])
            art = seg.articulation
            if art:
                ET.SubElement(body, "joint", name=f"{b['body']}/{art['type']}",
                              type=art["type"], axis=_fmt(art["axis"]),
                              pos=_fmt(art["anchor"]), range=_fmt(art["range"]),
                              limited="true")  # fmt: skip
            else:
                ET.SubElement(body, "freejoint", name=f"{b['body']}/free")
            ET.SubElement(body, "inertial", pos=_fmt(phys["com"]), mass=f"{phys['mass']:.4g}",
                          diaginertia=_fmt(_box_inertia(b["pieces"], phys["mass"])))  # fmt: skip
        ET.SubElement(body, "geom", name=f"visual:{key}", type="mesh", mesh=f"vis_{key}",
                      material=f"mat_{key}", contype="0", conaffinity="0", group="1",
                      mass="0")  # fmt: skip
        mu = b.get("physics", {}).get("friction", 0.6)
        for i, piece in enumerate(b["pieces"]):
            name = f"col_{key}_{i}"
            ET.SubElement(asset, "mesh", name=name, vertex=_fmt(piece))
            ET.SubElement(body, "geom", name=f"collision:{key}/{i}", type="mesh", mesh=name,
                          group="3", rgba="0 0 0 0", friction=f"{mu:.3f} 0.005 0.0001",
                          mass="0")  # fmt: skip
        rgba = _fmt([*b["colour"], 1.0])
        for i, p in enumerate(b["parts"]):
            if not p.vertices or not p.faces:
                continue
            name = f"inf_{key}_{i}"
            ET.SubElement(
                asset, "mesh", name=name, vertex=_fmt(p.vertices), face=_fmt(p.faces)
            )
            ET.SubElement(body, "geom", name=f"inferred:{key}/{p.kind}/{i}", type="mesh",
                          mesh=name, rgba=rgba, contype="0", conaffinity="0", group="2",
                          mass="0")  # fmt: skip
    if check:
        for i, v in enumerate(work.capture.views):
            ET.SubElement(world, "camera", name=f"view_{i}", **camera_attrs(v))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def _box_inertia(pieces: list[np.ndarray], mass: float) -> list[float]:
    p = np.vstack(pieces)
    x, y, z = np.maximum(p.max(0) - p.min(0), 0.01)
    return [
        mass * (y * y + z * z) / 12,
        mass * (x * x + z * z) / 12,
        mass * (x * x + y * y) / 12,
    ]


# -- the check --------------------------------------------------------------------------


def check(work: Work, *, folder: Path | None = None, save_views: tuple[int, ...] = (),
          step: int = 1) -> dict[str, Any]:  # fmt: skip
    """Render every captured pose and compare (module docs)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2  # noqa: PLC0415
    import mujoco  # noqa: PLC0415
    from skimage.metrics import structural_similarity  # noqa: PLC0415

    folder = folder or folder_of(work.name)
    model = mujoco.MjModel.from_xml_path(str(folder / "twin_check.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Geom -> segment name (the map, an item, or inferred).
    seg_of: dict[int, str] = {}
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("visual:"):
            key = name.split(":", 1)[1]
            seg_of[g] = (
                "map" if key == "map" else work.segments[int(key.split("_")[1])].name
            )
        elif name.startswith("inferred:"):
            seg_of[g] = "inferred"
    lo, hi = bounds(work.capture)
    rows = []
    per: dict[str, dict[str, list[float]]] = {}
    all_rgb_err, all_depth_err, ssim_vals, psnr_vals = [], [], [], []
    for i, v in enumerate(work.capture.views):
        ih, iw = v.rgb.shape[:2]
        r = mujoco.Renderer(model, ih, iw)
        try:
            r.update_scene(data, camera=f"view_{i}")
            rgb = r.render().copy()
            r.enable_depth_rendering()
            r.update_scene(data, camera=f"view_{i}")
            depth = r.render().copy()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            r.update_scene(data, camera=f"view_{i}")
            seg = r.render()[..., 0].copy()
            r.disable_segmentation_rendering()
        finally:
            r.close()
        # The capture's depth at the image's size, and where it counts.
        D = cv2.resize(v.depth, (iw, ih), interpolation=cv2.INTER_NEAREST)
        good = (D > 0.12) & ~cv2.resize(v.edges().astype(np.uint8), (iw, ih),
                                         interpolation=cv2.INTER_NEAREST).astype(bool)  # fmt: skip
        good &= _in_region(v, D, lo, hi)
        drawn = seg >= 0
        mask = good & drawn
        if mask.sum() < 500:
            continue
        real = v.rgb.astype(np.float64)
        rend = rgb.astype(np.float64)
        gain = float(
            np.sum(real[mask] * rend[mask]) / max(np.sum(rend[mask] ** 2), 1e-9)
        )
        rend_g = np.clip(rend * gain, 0, 255)
        err = (real - rend_g)[mask]
        mse = float(np.mean(err**2))
        psnr = 10 * math.log10(255.0**2 / max(mse, 1e-9))
        _s, smap = structural_similarity(
            real.astype(np.uint8), rend_g.astype(np.uint8), channel_axis=2, full=True,
            data_range=255,
        )  # fmt: skip
        ssim = float(smap.mean(axis=2)[mask].mean())
        derr = np.abs(depth[mask] - D[mask])
        all_rgb_err.append(err)
        all_depth_err.append(derr)
        psnr_vals.append(psnr)
        ssim_vals.append(ssim)
        rows.append({"view": i, "camera": v.camera, "psnr": round(psnr, 2), "ssim": round(ssim, 3),
                     "depth_median_mm": round(float(np.median(derr)) * 1000, 1),
                     "gain": round(gain, 3)})  # fmt: skip
        names = sorted(set(seg_of.values()))
        lut = np.full(model.ngeom + 1, -1, np.int64)
        for g, name in seg_of.items():
            lut[g + 1] = names.index(name)
        segidx = lut[np.clip(seg, -1, model.ngeom - 1) + 1]
        for k, name in enumerate(names):
            m = mask & (segidx == k)
            if m.sum() < 200:
                continue
            e = (real - rend_g)[m]
            d = per.setdefault(name, {"sq": [], "n": [], "depth": [], "ssim": []})
            d["sq"].append(float(np.sum(e**2)))
            d["n"].append(float(e.size))
            d["depth"].extend(
                np.abs(depth[m] - D[m]).tolist()[:: max(1, int(m.sum()) // 5000)]
            )
            d["ssim"].append(float(smap.mean(axis=2)[m].mean()))
        if i in save_views:
            diff = np.abs(real - rend_g).mean(axis=2)
            diff = np.clip(diff * 3, 0, 255).astype(np.uint8)
            diff = cv2.applyColorMap(diff, cv2.COLORMAP_INFERNO)
            shown = rend_g.astype(np.uint8).copy()
            shown[~drawn] = 0
            panel = np.hstack([v.rgb, shown, cv2.cvtColor(diff, cv2.COLOR_BGR2RGB)])
            cv2.imwrite(str(folder / f"check_view_{i:02d}.jpg"),
                        cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])  # fmt: skip
    if not rows:
        return {"passed": False, "why": "No view saw the twin."}
    e = np.concatenate(all_rgb_err)
    overall = 10 * math.log10(255.0**2 / max(float(np.mean(e**2)), 1e-9))
    d = np.concatenate(all_depth_err)
    report = {
        "views": rows,
        "psnr": round(overall, 2),
        "ssim": round(float(np.mean(ssim_vals)), 3),
        "depth_median_mm": round(float(np.median(d)) * 1000, 1),
        "depth_p90_mm": round(float(np.percentile(d, 90)) * 1000, 1),
        "segments": {},
    }
    for name, dd in per.items():
        mse = sum(dd["sq"]) / max(sum(dd["n"]), 1)
        report["segments"][name] = {
            "psnr": round(10 * math.log10(255.0**2 / max(mse, 1e-9)), 2),
            "ssim": round(float(np.mean(dd["ssim"])), 3),
            "depth_median_mm": round(float(np.median(dd["depth"])) * 1000, 1),
        }
    report["passed"] = bool(
        report["psnr"] >= LIMITS["psnr"] and report["ssim"] >= LIMITS["ssim"]
        and report["depth_median_mm"] <= LIMITS["depth_median_mm"]
    )  # fmt: skip
    (folder / "check.json").write_text(json.dumps(report, indent=1))
    return report


LIMITS = {"psnr": 20.0, "ssim": 0.6, "depth_median_mm": 10.0}


def _in_region(v: View, D: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    ih, iw = D.shape
    h, w = v.depth.shape
    fx, fy, cx, cy = v.K
    sx, sy = iw / w, ih / h
    cols, rows = np.meshgrid(np.arange(iw), np.arange(ih))
    u = (cols + 0.5) / sx - 0.5
    r = (rows + 0.5) / sy - 0.5
    z = D
    cam = np.stack([(u - cx) / fx * z, (r - cy) / fy * z, z], axis=-1)
    p = cam @ v.T_base_cam[:3, :3].T + v.T_base_cam[:3, 3]
    return np.all((p >= lo) & (p <= hi), axis=-1)


def palette(k: int) -> tuple[int, int, int]:
    return PALETTE[k % len(PALETTE)]
