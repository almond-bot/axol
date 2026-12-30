"""A scene made from a scan of a real work area (``almond_axol.realsim``).

The twin's own MJCF (``twin.xml``: the textured map, each item a textured
free body with its convex collision pieces and physics, inferred parts as
geoms of their own) goes into the room, with the robot where it stood for the
scan and its lift as it was. There is no task to check: the scene is for
trying a skill on the real place.

Options: ``twin`` (the twin's name, kept under ``~/.almond/realsim/twins``,
or its folder) and ``variant`` (a number: each item moved, turned, weighed
and rubbed within its ranges with that seed; as scanned when None).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from ..builder import Builder
from .base import Scene

PREFIX = "twin_"
REFS = ("mesh", "material", "texture")


def twin_folder(name: str) -> Path:
    from ...realsim import root  # noqa: PLC0415

    p = Path(name)
    if (p / "twin.xml").exists():
        return p
    return root() / "twins" / name


class TwinScene(Scene):
    name = "twin"
    options = {"twin": None, "variant": None}

    def __init__(self, seed: int = 0, **options: Any) -> None:
        super().__init__(seed, **options)
        if not self.chosen["twin"]:
            raise ValueError("twin needs the twin's name: --set twin=NAME.")
        self.folder = twin_folder(str(self.chosen["twin"]))
        if not (self.folder / "twin.xml").exists():
            raise ValueError(
                f"There is no twin at {self.folder}: build it with twin_check."
            )
        self.doc = ET.parse(self.folder / "twin.xml").getroot()
        work = self.folder / "work.json"
        self.items: list[str] = []
        if work.exists():
            meta = json.loads(work.read_text())
            self.items = [
                s["name"] for s in meta.get("segments", []) if s.get("role") == "item"
            ]
            lift = _scan_lift(meta.get("scan"))
            if lift is not None:
                self.lift = lift

    def build(self, b: Builder) -> None:
        rename = {}
        for e in self.doc.find("asset") or []:
            new = PREFIX + e.get("name", "")
            rename[(e.tag, e.get("name"))] = new
            e.set("name", new)
            if e.get("file"):
                e.set("file", str((self.folder / e.get("file")).resolve()))
            b.asset.append(e)
        for m in b.asset.findall("material"):
            if ("texture", m.get("texture")) in rename:
                m.set("texture", rename[("texture", m.get("texture"))])
        rng = (
            np.random.default_rng(self.chosen["variant"])
            if self.chosen["variant"] is not None
            else None
        )
        for body in self.doc.find("worldbody").findall("body"):
            for g in body.iter("geom"):
                for ref in ("mesh", "material"):
                    if g.get(ref):
                        g.set(ref, rename.get((ref, g.get(ref)), g.get(ref)))
            if rng is not None and body.find("freejoint") is not None:
                _vary(body, rng)
            b.world.append(body)
            name = body.get("name") or ""
            free = body.find("freejoint") is not None or body.find("joint") is not None
            b.thing(name, (name,), name, fixed=not free, solid=free)
        self.task = f"The twin of {self.folder.name}: {len(self.items)} items on the scanned map."

    def checks(self, world: Any) -> dict[str, bool]:
        return {"the twin loaded": True}


def _scan_lift(scan: str | None) -> float | None:
    if not scan:
        return None
    from ...realsim.pipeline import capture_folder  # noqa: PLC0415

    try:
        m = json.loads((capture_folder(scan) / "manifest.json").read_text())
    except (OSError, ValueError):
        return None
    return None if m.get("lift") is None else float(m["lift"])


def _vary(
    body: ET.Element,
    rng: np.random.Generator,
    pose_m: float = 0.01,
    yaw_deg: float = 3.0,
) -> None:
    """Move and turn a free body a little about its centre of mass, and vary
    its mass and friction (``realsim.randomize``'s ranges)."""
    inertial = body.find("inertial")
    com = np.array(
        [
            float(v)
            for v in (inertial.get("pos") if inertial is not None else "0 0 0").split()
        ]
    )
    dx, dy = rng.uniform(-pose_m, pose_m, 2)
    a = math.radians(float(rng.uniform(-yaw_deg, yaw_deg)))
    # The body's frame turned about the vertical through its centre of mass.
    c, s = math.cos(a), math.sin(a)
    shift = com[:2] - np.array([c * com[0] - s * com[1], s * com[0] + c * com[1]])
    body.set("pos", f"{shift[0] + dx:.5f} {shift[1] + dy:.5f} 0")
    body.set("quat", f"{math.cos(a / 2):.6f} 0 0 {math.sin(a / 2):.6f}")
    if inertial is not None:
        m = float(inertial.get("mass", "0.1")) * float(rng.uniform(0.6, 1.5))
        inertial.set("mass", f"{m:.4g}")
    mu = float(rng.uniform(0.3, 0.9))
    for g in body.iter("geom"):
        if (g.get("name") or "").startswith("collision:"):
            g.set("friction", f"{mu:.3f} 0.005 0.0001")
