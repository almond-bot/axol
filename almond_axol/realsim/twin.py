"""A mesh twin while it is made: the fused mesh, its segments, and the edits.

A :class:`Work` is kept in ``<root>/twins/<name>/``:

    work.npz    the fused mesh (vertices, faces, colours, how many views saw
                each vertex) and each vertex's segment (-1: the map)
    work.json   the scan, the registration, each segment's name, role
                (``map`` or ``item``), kind, material, physics, the parts
                inferred for it, its articulation, and notes

The agent makes the twin by changing it (:mod:`.infer` adds the parts no view
saw, :mod:`.build` textures, decomposes, exports and checks it). Segment
operations:

- :meth:`Work.from_box2d`: the surface inside a box drawn on a captured view
  (from the agent's own look, or a vision tool's box), the piece of it
  nearest the camera that isn't a support plane;
- :meth:`Work.from_box3d`: the surface inside a box in the base frame;
- :meth:`Work.from_colour`: the surface of one colour in a region;
- :meth:`Work.merge`, :meth:`Work.split` (a plane through it),
  :meth:`Work.to_map` (back to the fixed part), :meth:`Work.assign`;
- :meth:`Work.overlay`: a captured view with the segments drawn on it, the
  way the agent checks them.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import mesh as meshes
from . import register, root
from .model import MATERIALS, Capture

MAP = meshes.MAP
ROLES = ("item", "map")
# Colours segments are drawn in on a view (RGB).
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (128, 0, 0), (170, 255, 195),
]  # fmt: skip


@dataclass
class Part:
    """Geometry the agent inferred: no view saw it."""

    kind: str
    """What made it: ``complete_box``, ``extend_plane``, ``mirror``, ``fill``."""
    reason: str
    confidence: float
    vertices: list[list[float]]
    faces: list[list[int]]
    material: str | None = None
    mass: float | None = None


@dataclass
class Segment:
    id: int
    name: str
    role: str = "item"
    kind: str = ""
    """What it is, in words: ``cardboard box``, ``bin``, ``board``."""
    material: str = "unknown"
    words: list[str] = field(default_factory=list)
    mass: float | None = None
    friction: float | None = None
    com: list[float] | None = None
    """Its centre of mass (m, base frame); its volume's centre when None."""
    inferred: list[Part] = field(default_factory=list)
    articulation: dict[str, Any] | None = None
    """``{"type": "hinge" | "slide", "axis": [x, y, z], "anchor": [x, y,
    z], "range": [lo, hi]}``: how it moves against the map."""
    notes: list[str] = field(default_factory=list)


def folder_of(name: str) -> Path:
    return root() / "twins" / name


_CACHE: dict[str, tuple[tuple[float, ...], Work]] = {}


def _stamp(folder: Path) -> tuple[float, ...]:
    """When the twin's files last changed (and where they are)."""
    out = [hash(str(folder.resolve()))]
    for f in ("work.json", "work.npz"):
        try:
            out.append((folder / f).stat().st_mtime_ns)
        except OSError:
            out.append(-1)
    return tuple(out)


class Work:
    """A twin being made (module docs)."""

    def __init__(self, name: str, capture: Capture, fused: meshes.Fused,
                 labels: np.ndarray, segments: dict[int, Segment],
                 registration: dict[str, Any]) -> None:  # fmt: skip
        self.name = name
        self.capture = capture
        self.fused = fused
        self.labels = labels
        self.segments = segments
        self.registration = registration
        self.notes: list[str] = []
        self.map_parts: list[Part] = []
        """Geometry inferred for the map (a board behind things)."""

    # -- making, saving, loading ----------------------------------------------------

    @classmethod
    def create(cls, capture: Capture, name: str | None = None) -> Work:
        """Register the views, fuse them, and label a first guess."""
        reg = register.refine(capture)
        fused = meshes.fuse(capture)
        labels, items = meshes.auto_segments(fused, capture)
        segs = {}
        for it in items:
            segs[it["label"]] = Segment(it["label"], it["name"], words=[it["name"]])
        work = cls(name or capture.name, capture, fused, labels, segs, reg)
        return work

    def save(self) -> Path:
        folder = folder_of(self.name)
        folder.mkdir(parents=True, exist_ok=True)
        f = self.fused
        np.savez(
            folder / "work.npz", vertices=f.vertices, faces=f.faces,
            colours=f.colours, seen=f.seen, labels=self.labels,
        )  # fmt: skip
        poses = [v.T_base_cam.tolist() for v in self.capture.views]
        doc = {
            "name": self.name, "scan": self.capture.name, "registration": self.registration,
            "poses": poses, "notes": self.notes,
            "map_parts": [asdict(p) for p in self.map_parts],
            "segments": [asdict(s) for s in self.segments.values()],
        }  # fmt: skip
        (folder / "work.json").write_text(json.dumps(doc, indent=1))
        _CACHE[self.name] = (_stamp(folder), self)
        return folder

    @classmethod
    def load(cls, name: str) -> Work:
        """The twin ``name``: the one already loaded when its files haven't
        changed since (each agent tool call loads it)."""
        folder = folder_of(name)
        hit = _CACHE.get(name)
        if hit is not None and hit[0] == _stamp(folder):
            return hit[1]
        work = cls._read(name)
        _CACHE[name] = (_stamp(folder), work)
        return work

    @classmethod
    def _read(cls, name: str) -> Work:
        from .pipeline import capture_folder  # noqa: PLC0415

        folder = folder_of(name)
        doc = json.loads((folder / "work.json").read_text())
        capture = Capture.load(capture_folder(doc["scan"]))
        for v, T in zip(capture.views, doc.get("poses") or [], strict=False):
            v.T_base_cam = np.asarray(T, np.float64)  # the registered poses
        with np.load(folder / "work.npz") as z:
            fused = meshes.Fused(z["vertices"], z["faces"], z["colours"], z["seen"])
            labels = z["labels"]
        segs = {}
        for s in doc["segments"]:
            s["inferred"] = [Part(**p) for p in s.get("inferred", [])]
            segs[s["id"]] = Segment(**s)
        work = cls(
            doc["name"], capture, fused, labels, segs, doc.get("registration") or {}
        )
        work.notes = doc.get("notes") or []
        work.map_parts = [Part(**p) for p in doc.get("map_parts") or []]
        return work

    # -- reading ----------------------------------------------------------------------

    def segment(self, ref: Any) -> Segment:
        """A segment by its number or name."""
        for s in self.segments.values():
            if str(s.id) == str(ref) or s.name == str(ref):
                return s
        have = ", ".join(f"{s.id} {s.name}" for s in self.segments.values()) or "none"
        raise KeyError(f"There is no segment {ref!r}. Segments: {have}.")

    def _name_free(self, name: str | None, mine: Segment | None = None) -> None:
        if name and any(
            s.name == name and s is not mine for s in self.segments.values()
        ):
            raise ValueError(
                f"There is already a segment called {name!r}: merge into it, or "
                "choose another name."
            )

    def vertices_of(self, seg: Segment) -> np.ndarray:
        return np.nonzero(self.labels == seg.id)[0]

    def summary(self) -> dict[str, Any]:
        def cm(v: Any) -> list[float]:
            return [round(float(x) * 100, 1) for x in v]

        out = []
        for s in self.segments.values():
            idx = self.vertices_of(s)
            p = self.fused.vertices[idx] if len(idx) else np.zeros((1, 3))
            lo, hi = p.min(0), p.max(0)
            seen = self.fused.seen[idx] if len(idx) else np.zeros(1)
            out.append({
                "id": s.id, "name": s.name, "role": s.role, "kind": s.kind,
                "material": s.material, "vertices": int(len(idx)),
                "centre_cm": cm((lo + hi) / 2), "size_cm": cm(hi - lo),
                "seen_by_2_or_more": round(float((seen >= 2).mean()), 2),
                "inferred": [{"kind": q.kind, "confidence": q.confidence, "reason": q.reason}
                             for q in s.inferred],
                "articulation": s.articulation, "mass_kg": s.mass,
            })  # fmt: skip
        mapped = int((self.labels == MAP).sum())
        return {
            "twin": self.name, "scan": self.capture.name,
            "views": len(self.capture.views),
            "registration": {k: v for k, v in self.registration.items() if k != "views"},
            "map_vertices": mapped, "segments": out,
        }  # fmt: skip

    # -- segmenting --------------------------------------------------------------------

    def _new(self, idx: np.ndarray, name: str | None, role: str = "item") -> Segment:
        if len(idx) == 0:
            raise ValueError("No surface is there.")
        self._name_free(name)
        k = max(self.segments, default=-1) + 1
        seg = Segment(
            k, name or f"item {k + 1}", role=role, words=[name] if name else []
        )
        old = set(np.unique(self.labels[idx]).tolist()) - {MAP}
        self.labels[idx] = k
        self.segments[k] = seg
        for o in old:  # a segment emptied by this one goes
            if not (self.labels == o).any():
                del self.segments[o]
        return seg

    def _visible_in(self, view_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each vertex's pixel in the view's image, and whether the view saw
        it (its depth agrees there)."""
        v = self.capture.views[view_idx]
        T = np.linalg.inv(v.T_base_cam)
        q = self.fused.vertices @ T[:3, :3].T + T[:3, 3]
        z = q[:, 2]
        fx, fy, cx, cy = v.K
        h, w = v.depth.shape
        ih, iw = v.rgb.shape[:2]
        ok = z > 0.05
        u = np.where(ok, q[:, 0] / np.where(ok, z, 1) * fx + cx, -1)
        r = np.where(ok, q[:, 1] / np.where(ok, z, 1) * fy + cy, -1)
        ui, ri = np.round(u).astype(int), np.round(r).astype(int)
        inb = ok & (ui >= 0) & (ui < w) & (ri >= 0) & (ri < h)
        d = np.zeros(len(z))
        d[inb] = v.depth[ri[inb], ui[inb]]
        seen = inb & (d > 0) & (np.abs(d - z) < 0.03)
        px = np.stack([(u + 0.5) * iw / w - 0.5, (r + 0.5) * ih / h - 0.5], axis=1)
        return px, seen, z

    def from_box2d(
        self, view_idx: int, box: list[float], name: str | None = None
    ) -> Segment:
        """The thing inside ``box`` (x1, y1, x2, y2 in the view's image
        pixels): the surface the view saw there, without the support planes,
        its largest connected piece."""
        px, seen, _z = self._visible_in(view_idx)
        x1, y1, x2, y2 = (float(v) for v in box)
        inside = (
            seen
            & (px[:, 0] >= x1)
            & (px[:, 0] <= x2)
            & (px[:, 1] >= y1)
            & (px[:, 1] <= y2)
        )
        idx = np.nonzero(inside & ~self._on_planes())[0]
        return self._new(self._largest_piece(idx), name)

    def from_box3d(
        self, lo: list[float], hi: list[float], name: str | None = None
    ) -> Segment:
        p = self.fused.vertices
        inside = np.all((p >= np.asarray(lo)) & (p <= np.asarray(hi)), axis=1)
        return self._new(np.nonzero(inside & ~self._on_planes())[0], name)

    def from_colour(self, colour: str, lo: list[float], hi: list[float],
                    name: str | None = None) -> Segment:  # fmt: skip
        import cv2  # noqa: PLC0415

        from ..vision import color as colors  # noqa: PLC0415

        # Per vertex (no blur: neighbours in the array aren't neighbours).
        rgb = np.clip(self.fused.colours * 255, 0, 255).astype(np.uint8)[None]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for h0, h1, s0, s1, v0, v1 in colors.ranges_for(colour):
            mask |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        mask = mask[0] > 0
        p = self.fused.vertices
        inside = np.all((p >= np.asarray(lo)) & (p <= np.asarray(hi)), axis=1)
        return self._new(self._largest_piece(np.nonzero(mask & inside)[0]), name)

    def _on_planes(self) -> np.ndarray:
        from .reconstruct import Cloud, bounds, find_planes, off_planes  # noqa: PLC0415

        if not hasattr(self, "_planes_mask"):
            lo, hi = bounds(self.capture)
            f = self.fused
            cloud = Cloud(f.vertices, f.colours, np.ones(len(f.vertices), int), lo, hi)
            planes = find_planes(cloud, meshes.normals(f.vertices))
            self._planes_mask = ~off_planes(cloud, planes)
        return self._planes_mask

    def _largest_piece(self, idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return idx
        from scipy.sparse import coo_matrix  # noqa: PLC0415
        from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

        keep = np.zeros(len(self.fused.vertices), bool)
        keep[idx] = True
        f = self.fused.faces
        sel = keep[f].all(axis=1)
        e = np.vstack([f[sel][:, [0, 1]], f[sel][:, [1, 2]], f[sel][:, [2, 0]]])
        n = len(self.fused.vertices)
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        _k, comp = connected_components(g, directed=False)
        c = comp[idx]
        best = np.bincount(c).argmax()
        return idx[c == best]

    def merge(self, refs: list[Any]) -> Segment:
        segs = [self.segment(r) for r in refs]
        keep = segs[0]
        for s in segs[1:]:
            self.labels[self.labels == s.id] = keep.id
            keep.inferred += s.inferred
            del self.segments[s.id]
        return keep

    def split(self, ref: Any, point: list[float], normal: list[float],
              name: str | None = None) -> Segment:  # fmt: skip
        """The part of the segment on ``normal``'s side of the plane through
        ``point`` becomes a segment of its own."""
        s = self.segment(ref)
        idx = self.vertices_of(s)
        side = (self.fused.vertices[idx] - np.asarray(point)) @ np.asarray(normal) > 0
        if side.all() or not side.any():
            raise ValueError("That plane doesn't cut it: every part is on one side.")
        return self._new(idx[side], name)

    def to_map(self, ref: Any) -> str:
        s = self.segment(ref)
        self.labels[self.labels == s.id] = MAP
        del self.segments[s.id]
        return f"{s.name} is part of the map now"

    def assign(self, ref: Any, **fields: Any) -> Segment:
        s = self.segment(ref)
        for key, value in fields.items():
            if value is None:
                continue
            if key == "role" and value not in ROLES:
                raise ValueError("role is item or map.")
            if key == "material" and value not in MATERIALS:
                raise ValueError(f"material is one of {', '.join(MATERIALS)}.")
            if key == "name":
                self._name_free(value, s)
                s.words = [value, *[w for w in s.words if w != value]]
            setattr(s, key, value)
        return s

    def unassigned(self, min_vertices: int = 200) -> list[dict[str, Any]]:
        """Pieces of the map that are off the support planes and stand on
        their own: maybe items not separated yet."""
        idx = np.nonzero((self.labels == MAP) & ~self._on_planes())[0]
        out = []
        if len(idx) == 0:
            return out
        from scipy.sparse import coo_matrix  # noqa: PLC0415
        from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

        keep = np.zeros(len(self.fused.vertices), bool)
        keep[idx] = True
        f = self.fused.faces
        sel = keep[f].all(axis=1)
        e = np.vstack([f[sel][:, [0, 1]], f[sel][:, [1, 2]], f[sel][:, [2, 0]]])
        n = len(self.fused.vertices)
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        _k, comp = connected_components(g, directed=False)
        for c in np.unique(comp[idx]):
            members = idx[comp[idx] == c]
            if len(members) < min_vertices:
                continue
            p = self.fused.vertices[members]
            out.append({
                "vertices": int(len(members)),
                "lo_cm": [round(float(v) * 100, 1) for v in p.min(0)],
                "hi_cm": [round(float(v) * 100, 1) for v in p.max(0)],
            })  # fmt: skip
        return sorted(out, key=lambda r: -r["vertices"])[:12]

    # -- seeing ------------------------------------------------------------------------

    def overlay(self, view_idx: int, *, width: int = 1280) -> bytes:
        """The view's image with each segment's surface tinted in its colour
        and named, and the map left plain."""
        import cv2  # noqa: PLC0415

        from ..agent.robot import encode_jpeg  # noqa: PLC0415

        v = self.capture.views[view_idx]
        img = v.rgb.copy()
        px, seen, _z = self._visible_in(view_idx)
        tint = np.zeros_like(img)
        have = np.zeros(img.shape[:2], bool)
        r = max(2, img.shape[1] // 320)
        for k, s in enumerate(self.segments.values()):
            colour = PALETTE[k % len(PALETTE)]
            idx = np.nonzero(seen & (self.labels == s.id))[0]
            if not len(idx):
                continue
            pts = np.round(px[idx]).astype(int)
            for x, y in pts[:: max(1, len(pts) // 4000)]:
                cv2.circle(tint, (int(x), int(y)), r, colour, -1)
                cv2.circle(have.view(np.uint8), (int(x), int(y)), r, 1, -1)
            c = np.median(pts, axis=0).astype(int)
            cv2.putText(img, f"{s.id} {s.name}", (int(c[0]), int(c[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)  # fmt: skip
        img[have] = (0.55 * img[have] + 0.45 * tint[have]).astype(np.uint8)
        if img.shape[1] > width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])))
        return encode_jpeg(img)


def angle_of(normal: list[float]) -> float:
    return math.degrees(math.atan2(normal[1], normal[0]))
