"""The simulator's tasks, by name (:func:`make_scene`)."""

from __future__ import annotations

import importlib
from typing import Any

from .base import Scene

# Where each scene's class is: loaded when it is asked for.
SCENES: dict[str, tuple[str, str]] = {
    "desk": ("desk", "Desk"),
    "drawer": ("generic", "Drawer"),
    "peg": ("generic", "Peg"),
    "lid": ("generic", "Lid"),
    "switch": ("generic", "Switch"),
    "stack": ("generic", "Stack"),
    "plug": ("generic", "Plug"),
    "wipe": ("generic", "Wipe"),
    "hand": ("generic", "Hand"),
    "printer": ("printer", "Printer"),
    "wire": ("wire", "Wire"),
    "carton": ("carton", "Carton"),
    "shelf_box": ("shelf_box", "ShelfBox"),
    "tray": ("shelf_box", "Tray"),
    "shelf_label": ("shelf_label", "ShelfLabel"),
    "solder": ("solder", "Solder"),
    "twin": ("twin", "TwinScene"),
}


def make_scene(name: str, seed: int = 0, **options: Any) -> Scene:
    """The scene called ``name``, its variant chosen by ``seed`` and
    ``options`` (each scene's docs list them)."""
    if name not in SCENES:
        raise ValueError(f"There is no scene {name!r}. Scenes: {', '.join(SCENES)}.")
    module, cls = SCENES[name]
    scene = getattr(importlib.import_module(f"{__name__}.{module}"), cls)
    return scene(seed, **options)


__all__ = ["SCENES", "Scene", "make_scene"]
