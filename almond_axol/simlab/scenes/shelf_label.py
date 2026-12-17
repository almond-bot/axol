"""The shelf box with a label and a sticker on its front: something to read.

The same task as ``shelf_box``, with a handwritten-looking label ("Cafe Jelly
Estop") and a salmon sticker on the box's front wall, textured, so a camera
sees writing and a colour spot where the real box has them. Real to sim's
photometric check (``almond_axol.realsim``) needs a scene whose looks can be
told apart from a plain one. Same options as ``shelf_box``.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..builder import Builder
from .shelf_box import ShelfBox

LABEL = "Cafe Jelly Estop"
LABEL_PX = (512, 192)


def label_image() -> Path:
    """The label's picture (PNG), kept in the temp folder."""
    import cv2  # noqa: PLC0415

    path = Path(tempfile.gettempdir()) / "axol-simlab-label.png"
    if path.exists():
        return path
    w, h = LABEL_PX
    img = np.full((h, w, 3), (130, 158, 190), np.uint8)  # cardboard, BGR
    rng = np.random.default_rng(3)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    cv2.putText(img, LABEL, (18, int(h * 0.6)), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.9,
                (40, 38, 36), 4, cv2.LINE_AA)  # fmt: skip
    cv2.circle(
        img, (int(w * 0.62), int(h * 0.82)), 22, (131, 132, 182), -1, cv2.LINE_AA
    )
    cv2.imwrite(str(path), img)
    return path


class ShelfLabel(ShelfBox):
    name = "shelf_label"

    def build(self, b: Builder) -> None:
        super().build(b)
        deep, across, tall = self.size
        box = next(e for e in b.world.iter("body") if e.get("name") == "box")
        ET.SubElement(
            b.asset, "texture", name="label", type="2d", file=str(label_image())
        )
        ET.SubElement(b.asset, "material", name="label", texture="label", specular="0")
        # A quad just in front of the front wall, facing the robot (-x).
        x = -deep / 2 - 0.0006
        y0, y1 = -across / 2 + 0.008, across / 2 - 0.008
        z0, z1 = 0.008, tall - 0.004
        verts = [(x, y1, z0), (x, y0, z0), (x, y0, z1), (x, y1, z1)]
        ET.SubElement(
            b.asset, "mesh", name="label",
            vertex=" ".join(f"{v:.5f}" for p in verts for v in p),
            texcoord="0 0 1 0 1 1 0 1", face="0 1 2 0 2 3", inertia="shell",
        )  # fmt: skip
        ET.SubElement(
            box, "geom", name="box/label", type="mesh", mesh="label", material="label",
            contype="0", conaffinity="0", mass="0",
        )  # fmt: skip
