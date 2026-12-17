"""Checking a twin: its depth from every captured view against the capture.

The twin's shapes are cast with rays from each view's camera pose
(:func:`render`), so the check needs no renderer, display or MuJoCo: boxes,
cylinders and convex hulls, and an open box's floor and walls. Only the
captured pixels whose points fall in the region (:func:`.reconstruct.bounds`)
count, so the room beyond and the robot itself (cut out by the 3D scene) are
left out.

:func:`check` gives, over every view:

- ``depth_median_mm`` and ``depth_p90_mm``: how far the twin's depth is from
  the captured depth where both see something;
- ``covered``: the share of captured pixels the twin explains (within
  :data:`NEAR_M`); ``extra``: the share where the twin has something in front
  of what was seen;
- each object's ``iou``: its pixels in the twin's views against the captured
  pixels whose points fall in or on it, and its ``issues``.

``passed`` holds when every one is within :data:`LIMITS`.

:func:`against_truth` compares a twin with where a simlab scene really put
things (the simulator's proof).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Capture, Obj, Plane, Twin, View
from .reconstruct import WALL_M, bounds

NEAR_M = 0.02
LIMITS = {
    "depth_median_mm": 10.0,
    "depth_p90_mm": 35.0,
    "covered": 0.85,
    "extra": 0.05,
    "iou": 0.6,
}
# An object's captured pixels: their points within this of its shape (m).
ON_M = 0.015
# A point this close to a plane's height (m) is the plane.
PLANE_NEAR_M = 0.004
# A cup's wall: this many flat sides.
CUP_SIDES = 16
# Fewer pixels than this (over all views) don't make an issue: edge noise.
MIN_ISSUE_PX = 400
# A twin object this close (m) to a true one may be it.
MATCH_M = 0.05


@dataclass
class Solid:
    """A convex shape to cast rays at, and the object it is part of."""

    owner: int
    """Index into the twin's objects, or -1 - k for its plane k."""
    kind: str
    centre: np.ndarray
    R: np.ndarray
    half: np.ndarray
    """Box half sizes; a cylinder's radius, radius, half height."""
    planes: np.ndarray | None = None
    """A hull's faces: rows ``n, offset`` with ``n . x + offset <= 0`` inside."""


def _Rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def solids_of(t: Twin) -> list[Solid]:
    out: list[Solid] = []
    for k, p in enumerate(t.planes):
        if p.floor:
            out.append(
                Solid(
                    -1 - k,
                    "box",
                    np.array([0.0, 0.0, p.z - 0.05]),
                    np.eye(3),
                    np.array([50.0, 50.0, 0.05]),
                )  # fmt: skip
            )
            continue
        out.append(
            Solid(
                -1 - k,
                "box",
                np.array([*p.centre, p.z - p.thick / 2]),
                _Rz(p.yaw),
                np.array([p.size[0] / 2, p.size[1] / 2, p.thick / 2]),
            )  # fmt: skip
        )
    for i, o in enumerate(t.objects):
        out += _object_solids(i, o)
    return out


def _object_solids(i: int, o: Obj) -> list[Solid]:
    c = np.asarray(o.centre, np.float64)
    R = _Rz(o.yaw)
    hx, hy, hz = (float(v) / 2 for v in o.size)
    if o.kind == "cylinder":
        return [Solid(i, "cylinder", c, R, np.array([hx, hx, hz]))]
    if o.kind == "cup":
        w = WALL_M / 2
        out = [Solid(i, "cylinder", c + np.array([0.0, 0.0, -hz + w]), R,
                     np.array([hx, hx, w]))]  # fmt: skip
        for k in range(CUP_SIDES):
            a = 2 * math.pi * k / CUP_SIDES
            Rk = _Rz(o.yaw + a)
            side = hx * math.tan(math.pi / CUP_SIDES) * 1.05
            out.append(
                Solid(
                    i,
                    "box",
                    c + Rk @ np.array([hx - w, 0.0, 0.0]),
                    Rk,
                    np.array([w, side, hz]),
                )  # fmt: skip
            )
        return out
    if o.kind == "hull" and o.hull:
        from scipy.spatial import ConvexHull  # noqa: PLC0415

        try:
            h = ConvexHull(np.asarray(o.hull, np.float64))
            return [Solid(i, "hull", c, np.eye(3), np.zeros(3), h.equations)]
        except Exception:  # noqa: BLE001 - flat: as a box
            pass
    if o.kind == "open_box":
        w = WALL_M / 2
        parts = [
            (np.array([0.0, 0.0, -hz + w]), np.array([hx, hy, w])),
            (np.array([hx - w, 0.0, 0.0]), np.array([w, hy, hz])),
            (np.array([-hx + w, 0.0, 0.0]), np.array([w, hy, hz])),
            (np.array([0.0, hy - w, 0.0]), np.array([hx, w, hz])),
            (np.array([0.0, -hy + w, 0.0]), np.array([hx, w, hz])),
        ]
        return [Solid(i, "box", c + R @ at, R, half) for at, half in parts]
    return [Solid(i, "box", c, R, np.array([hx, hy, hz]))]


def _hit_box(o: np.ndarray, d: np.ndarray, s: Solid) -> np.ndarray:
    ol = s.R.T @ (o - s.centre)
    dl = d @ s.R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-s.half - ol) / dl
        t2 = (s.half - ol) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= tmin) & (tmin > 0)
    return np.where(hit, tmin, np.inf)


def _hit_cylinder(o: np.ndarray, d: np.ndarray, s: Solid) -> np.ndarray:
    ol = s.R.T @ (o - s.centre)
    dl = d @ s.R
    r, h = s.half[0], s.half[2]
    a = dl[:, 0] ** 2 + dl[:, 1] ** 2
    b = 2 * (ol[0] * dl[:, 0] + ol[1] * dl[:, 1])
    c = ol[0] ** 2 + ol[1] ** 2 - r * r
    disc = b * b - 4 * a * c
    best = np.full(len(d), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.where(disc >= 0, disc, np.nan))
        for sign in (-1.0, 1.0):
            t = (-b + sign * root) / (2 * a)
            z = ol[2] + t * dl[:, 2]
            ok = (t > 0) & (np.abs(z) <= h)
            best = np.where(ok & (t < best), t, best)
        for cap in (-h, h):
            t = (cap - ol[2]) / dl[:, 2]
            x = ol[0] + t * dl[:, 0]
            y = ol[1] + t * dl[:, 1]
            ok = (t > 0) & (x * x + y * y <= r * r)
            best = np.where(ok & (t < best), t, best)
    return np.nan_to_num(best, nan=np.inf)


def _hit_hull(o: np.ndarray, d: np.ndarray, s: Solid) -> np.ndarray:
    assert s.planes is not None
    n, off = s.planes[:, :3], s.planes[:, 3]
    denom = d @ n.T
    num = -(n @ o + off)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num / denom
    enter = np.where(denom < 0, t, -np.inf).max(axis=1)
    leave = np.where(denom > 0, t, np.inf).min(axis=1)
    outside = ((denom == 0) & (num < 0)).any(axis=1)
    hit = (enter <= leave) & (enter > 0) & ~outside
    return np.where(hit, enter, np.inf)


HITS = {"box": _hit_box, "cylinder": _hit_cylinder, "hull": _hit_hull}


def render(view: View, solids: list[Solid]) -> tuple[np.ndarray, np.ndarray]:
    """The twin's depth (m along the optical axis, 0: nothing) and which
    solid's owner each pixel shows (``-9999``: nothing), at ``view``'s
    camera pose and grid."""
    h, w = view.depth.shape
    fx, fy, cx, cy = view.K
    rows, cols = np.mgrid[0:h, 0:w]
    dc = np.stack(
        [(cols.ravel() - cx) / fx, (rows.ravel() - cy) / fy, np.ones(h * w)], axis=1
    )
    R, o = view.T_base_cam[:3, :3], view.T_base_cam[:3, 3]
    d = dc @ R.T
    depth = np.full(h * w, np.inf)
    owner = np.full(h * w, -9999, np.int64)
    for s in solids:
        t = HITS[s.kind](o, d, s)
        closer = t < depth
        depth[closer] = t[closer]
        owner[closer] = s.owner
    depth[~np.isfinite(depth) | (depth > 100.0)] = 0.0
    return depth.reshape(h, w).astype(np.float32), owner.reshape(h, w)


def _inside(o: Obj, p: np.ndarray, margin: float) -> np.ndarray:
    if o.kind == "hull" and o.hull:
        from scipy.spatial import ConvexHull  # noqa: PLC0415

        try:
            eq = ConvexHull(np.asarray(o.hull, np.float64)).equations
            return np.all(p @ eq[:, :3].T + eq[:, 3] <= margin, axis=1)
        except Exception:  # noqa: BLE001
            pass
    local = (p - np.asarray(o.centre)) @ _Rz(o.yaw)
    half = np.asarray(o.size, np.float64) / 2 + margin
    if o.kind in ("cylinder", "cup"):
        return (np.hypot(local[:, 0], local[:, 1]) <= half[0]) & (
            np.abs(local[:, 2]) <= half[2]
        )
    return np.all(np.abs(local) <= half, axis=1)


def check(twin: Twin, capture: Capture, *, step: int = 2) -> dict[str, Any]:
    """The twin against every view of the capture (module docs). ``step``
    uses every so-many-th pixel each way."""
    lo, hi = bounds(capture)
    solids = solids_of(twin)
    errs: list[np.ndarray] = []
    seen = covered = extra = 0
    inter = np.zeros(len(twin.objects))
    union = np.zeros(len(twin.objects))
    too_small = np.zeros(len(twin.objects))
    too_big = np.zeros(len(twin.objects))
    sim_px = np.zeros(len(twin.objects))
    for v in capture.views:
        sub = View(
            v.camera, v.depth[::step, ::step], v.rgb,
            (v.K[0] / step, v.K[1] / step, (v.K[2] + 0.5) / step - 0.5,
             (v.K[3] + 0.5) / step - 0.5),
            v.T_base_cam,
        )  # fmt: skip
        sim, owner = render(sub, solids)
        D = sub.depth
        good = (D > 0.12) & (D < 3.0) & ~sub.edges()
        rows, cols = np.nonzero(good)
        z = D[rows, cols].astype(np.float64)
        fx, fy, cx, cy = sub.K
        cam = np.stack([(cols - cx) / fx * z, (rows - cy) / fy * z, z], axis=1)
        pts = cam @ sub.T_base_cam[:3, :3].T + sub.T_base_cam[:3, 3]
        roi = np.all((pts >= lo) & (pts <= hi), axis=1)
        rows, cols, z, pts = rows[roi], cols[roi], z[roi], pts[roi]
        s = sim[rows, cols].astype(np.float64)
        own = owner[rows, cols]
        both = s > 0
        seen += len(z)
        e = np.abs(s[both] - z[both])
        errs.append(e)
        covered += int((e <= NEAR_M).sum())
        extra += int((both & (s < z - 0.03)).sum())
        insides = [_inside(o, pts, ON_M) for o in twin.objects]
        on_plane = np.zeros(len(pts), bool)
        for p in twin.planes:
            on_plane |= p.contains(pts[:, :2], margin=0.01) & (
                np.abs(pts[:, 2] - p.z) < PLANE_NEAR_M
            )
        for i, o in enumerate(twin.objects):
            mine = own == i
            # Its captured pixels: points in or on it, not the surface it
            # stands on.
            near = insides[i] & (~on_plane | _inside(o, pts, 0.0))
            others = on_plane.copy()
            for k, other in enumerate(insides):
                if k != i:
                    others |= other
            inter[i] += float((mine & near).sum())
            union[i] += float((mine | near).sum())
            sim_px[i] += float(mine.sum())
            # Seen round it but outside its shape: it is too small there.
            around = _inside(o, pts, 0.04) & ~near & ~others
            too_small[i] += float(around.sum())
            too_big[i] += float((mine & (s < z - 0.03)).sum())
    e = np.concatenate(errs) if errs else np.zeros(0)
    report: dict[str, Any] = {
        "views": len(capture.views),
        "pixels": int(seen),
        "depth_median_mm": round(float(np.median(e)) * 1000, 1) if len(e) else None,
        "depth_p90_mm": round(float(np.percentile(e, 90)) * 1000, 1)
        if len(e)
        else None,
        "covered": round(covered / max(1, seen), 3),
        "extra": round(extra / max(1, seen), 3),
        "objects": [],
    }
    ok = (
        report["depth_median_mm"] is not None
        and report["depth_median_mm"] <= LIMITS["depth_median_mm"]
        and report["depth_p90_mm"] <= LIMITS["depth_p90_mm"]
        and report["covered"] >= LIMITS["covered"]
        and report["extra"] <= LIMITS["extra"]
    )
    for i, o in enumerate(twin.objects):
        iou = inter[i] / union[i] if union[i] else 0.0
        issues = []
        if union[i] and iou < iou_limit(o):
            issues.append("doesn't match what the cameras saw")
        if union[i] and too_small[i] > max(0.15 * inter[i], MIN_ISSUE_PX):
            issues.append("more was seen round it than it covers: too small or turned")
        if sim_px[i] and too_big[i] > max(0.15 * sim_px[i], MIN_ISSUE_PX):
            issues.append("it sticks out where the cameras saw past it: too big")
        if not union[i]:
            issues.append("no view saw it")
        report["objects"].append(
            {"name": o.name, "iou": round(float(iou), 2), "issues": issues}
        )
        if issues and o.free:
            ok = False
    report["passed"] = bool(ok)
    return report


def iou_limit(o: Obj) -> float:
    """The least overlap for ``o``: less for small things, whose edges are
    a bigger share of them (:data:`LIMITS` from 10 cm up)."""
    return max(0.35, LIMITS["iou"] * min(1.0, max(o.size) / 0.10) ** 0.5)


def score(report: dict[str, Any]) -> float:
    """One number to compare two checks by: lower is better."""
    med = report.get("depth_median_mm") or 999.0
    ious = [o["iou"] for o in report.get("objects", [])] or [0.0]
    return (
        med / LIMITS["depth_median_mm"]
        + (1.0 - report.get("covered", 0.0)) * 5.0
        + report.get("extra", 1.0) * 10.0
        + (1.0 - float(np.mean(ious))) * 2.0
    )


# -- the simulator's truth ------------------------------------------------------


def scene_truth(scene: str, seed: int = 0, **options: Any) -> dict[str, Any]:
    """Where a simlab scene puts its things (world frame): each body's box
    round its shapes, and each shelf board's and table's top."""
    import xml.etree.ElementTree as ET  # noqa: F401, PLC0415

    from ..simlab.builder import Builder  # noqa: PLC0415
    from ..simlab.scenes import make_scene  # noqa: PLC0415

    sc = make_scene(scene, seed, **options)
    b = Builder.new(sc.rng, timestep=0.002, sizes=(64, 64))
    sc.build(b)
    bodies: dict[str, Any] = {}
    boards: list[dict[str, Any]] = []

    def quat(e: Any) -> np.ndarray:
        w, x, y, z = (float(v) for v in (e.get("quat") or "1 0 0 0").split())
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])  # fmt: skip

    for body in b.world.findall("body"):
        name = body.get("name") or ""
        if name.startswith(("robot", "base")):
            continue
        Rb = quat(body)
        pb = np.array([float(v) for v in body.get("pos", "0 0 0").split()])
        corners = []
        for g in body.iter("geom"):
            kind = g.get("type") or "sphere"
            if kind not in ("box", "cylinder", "capsule", "sphere"):
                continue
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                continue  # seen, never touched: not part of its shape
            gname = g.get("name") or ""
            raw = [float(v) for v in g.get("size").split()]
            if kind == "box":
                size = np.array(raw[:3])
            elif kind == "cylinder":
                size = np.array([raw[0], raw[0], raw[1]])
            elif kind == "capsule":
                size = np.array([raw[0], raw[0], raw[1] + raw[0]])
            else:
                size = np.array([raw[0]] * 3)
            pg = np.array([float(v) for v in g.get("pos", "0 0 0").split()])
            Rg = quat(g)
            c = pb + Rb @ pg
            R = Rb @ Rg
            if "/level" in gname or gname.endswith("/top"):
                boards.append({"name": gname, "top": float(c[2] + size[2]),
                               "centre": c[:2].tolist(), "size": (2 * size[:2]).tolist()})  # fmt: skip
                continue
            if kind == "box":
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            corners.append(c + R @ (size * [sx, sy, sz]))
            else:
                # Round about its own z: its reach along each world axis.
                axis = R[:, 2]
                reach = np.abs(axis) * size[2] + size[0] * np.sqrt(
                    np.clip(1 - axis**2, 0.0, 1.0)
                )
                corners += [c - reach, c + reach]
        if corners and body.find("freejoint") is not None:
            P = np.array(corners)
            lo, hi = P.min(axis=0), P.max(axis=0)
            bodies[name] = {
                "centre": ((lo + hi) / 2).tolist(),
                "size": (hi - lo).tolist(),
            }
    return {"objects": bodies, "boards": boards}


def against_truth(
    twin: Twin, truth: dict[str, Any], T_world_base: np.ndarray
) -> dict[str, Any]:
    """Each true object's nearest twin object, and how far off its place
    (cm) and size (cm, footprint sides compared longer to longer) are; each
    board's nearest plane and its height error (mm)."""
    R, t = T_world_base[:3, :3], T_world_base[:3, 3]
    # Nearest pairs first, each twin object used once.
    pairs = []
    for name, tb in truth["objects"].items():
        c = np.asarray(tb["centre"])
        for o in twin.objects:
            dd = float(np.linalg.norm(R @ np.asarray(o.centre) + t - c))
            if dd < MATCH_M:
                pairs.append((dd, name, o))
    found: dict[str, tuple[Obj, float]] = {}
    used: set[int] = set()
    for dd, name, o in sorted(pairs, key=lambda p: p[0]):
        if name not in found and id(o) not in used:
            found[name] = (o, dd)
            used.add(id(o))
    rows = []
    for name, tb in truth["objects"].items():
        if name not in found:
            rows.append({"truth": name, "found": None})
            continue
        best, dist = found[name]
        ts = sorted(tb["size"][:2], reverse=True) + [tb["size"][2]]
        # The twin's footprint box as the world's axes see it.
        if best.kind in ("cylinder", "cup"):
            ws = [best.size[0], best.size[0], best.size[2]]
        else:
            cy, sy = abs(math.cos(best.yaw)), abs(math.sin(best.yaw))
            fx = best.size[0] * cy + best.size[1] * sy
            fy = best.size[0] * sy + best.size[1] * cy
            ws = sorted([fx, fy], reverse=True) + [best.size[2]]
        rows.append({
            "truth": name, "found": best.name,
            "place_err_cm": round(dist * 100, 2),
            "size_err_cm": [round(abs(a - b) * 100, 2) for a, b in zip(ws, ts, strict=True)],
        })  # fmt: skip
    planes = []
    for board in truth["boards"]:
        z = board["top"] - float(t[2])
        near = [p for p in twin.planes if abs(p.z - z) < 0.05]
        if not near:
            planes.append({"truth": board["name"], "found": None})
            continue
        p = min(near, key=lambda q: abs(q.z - z))
        planes.append({"truth": board["name"], "found": p.name,
                       "height_err_mm": round(abs(p.z - z) * 1000, 1)})  # fmt: skip
    return {"objects": rows, "planes": planes}


__all__ = [
    "LIMITS",
    "Plane",
    "against_truth",
    "check",
    "render",
    "scene_truth",
    "score",
]
