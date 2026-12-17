"""A twin as MuJoCo shapes: into a simlab scene, or as a standalone MJCF.

:func:`build_into` writes a twin into a simlab :class:`~almond_axol.simlab.builder.Builder`:
each plane a fixed board, each object a body (free when it moves) with its
shape, mass and friction, and a *thing* the simulator's vision model knows by
the object's name. The simlab scene ``twin`` (:mod:`almond_axol.simlab.scenes.twin`)
uses it, so the robot in the simulator stands where it stood for the scan.

:func:`mjcf` is the same world without the robot: the room, the twin and its
lights, as MJCF text that MuJoCo loads by itself.

Geoms are named ``twin:<object>/<part>``, bodies by the object's name, so a
randomizer (:mod:`.randomize`) finds them in the compiled model.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .model import Obj, Twin
from .reconstruct import WALL_M


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _friction(o: Obj) -> str:
    mu = float(np.mean(o.friction_range))
    return f"{mu:.3f} 0.005 0.0001"


def body_name(o: Obj) -> str:
    return o.name


def build_into(b: Any, twin: Twin) -> None:
    """Write ``twin`` into the simlab builder ``b`` (module docs)."""
    for p in twin.planes:
        if p.floor:
            continue
        body = b.body(
            f"plane:{p.name}", (p.centre[0], p.centre[1], 0.0), _yaw_quat(p.yaw)
        )
        b.geom(
            body, "box", (p.size[0] / 2, p.size[1] / 2, p.thick / 2),
            (0.0, 0.0, p.z - p.thick / 2), colour=(0.55, 0.55, 0.57),
            name=f"twin:{p.name}/top",
        )  # fmt: skip
        b.thing(p.name, (p.name, "shelf", "surface", "table"), f"plane:{p.name}",
                fixed=True, solid=False)  # fmt: skip
    for o in twin.objects:
        _object_into(b, o)


def _object_into(b: Any, o: Obj) -> None:
    colour = tuple(float(v) for v in o.colour[:3])
    hx, hy, hz = (float(v) / 2 for v in o.size)
    if o.kind == "hull" and o.hull:
        centre = np.asarray(o.hull, np.float64).mean(axis=0)
        body = b.body(body_name(o), tuple(centre), free=o.free)
        mesh = b.unique("twin_mesh").replace("#", "_")
        verts = (np.asarray(o.hull, np.float64) - centre).round(5)
        ET.SubElement(
            b.asset, "mesh", name=mesh, vertex=" ".join(f"{v:g}" for v in verts.ravel())
        )
        b.geom(
            body, "mesh", (1, 1, 1), colour=colour, mass=o.mass if o.free else None,
            name=f"twin:{o.name}/hull", mesh=mesh, friction=_friction(o),
        )  # fmt: skip
    else:
        bottom = o.centre[2] - hz
        body = b.body(body_name(o), (o.centre[0], o.centre[1], bottom), _yaw_quat(o.yaw),
                      free=o.free)  # fmt: skip
        if o.kind == "open_box":
            inner = (
                max(0.002, o.size[0] - 2 * WALL_M),
                max(0.002, o.size[1] - 2 * WALL_M),
            )
            b.open_box(body, inner, o.size[2], wall=WALL_M, base=WALL_M, colour=colour,
                       mass=max(0.01, o.mass - o.held_mass))  # fmt: skip
            if o.held_mass > 0:
                b.geom(
                    body, "box", (inner[0] / 3, inner[1] / 3, 0.005),
                    (0.0, 0.0, WALL_M + 0.005), colour=(0.85, 0.85, 0.85),
                    mass=o.held_mass, name=f"twin:{o.name}/held",
                )  # fmt: skip
            for g in body.iter("geom"):
                g.set("friction", _friction(o))
        elif o.kind == "cup":
            b.round_wall(
                body, max(0.003, hx - WALL_M), o.size[2], wall=WALL_M, base=WALL_M,
                colour=colour, mass=max(0.01, o.mass - o.held_mass), sides=16,
            )  # fmt: skip
            for g in body.iter("geom"):
                g.set("friction", _friction(o))
        elif o.kind == "cylinder":
            b.geom(
                body, "cylinder", (hx, hz), (0.0, 0.0, hz), colour=colour,
                mass=o.mass if o.free else None, name=f"twin:{o.name}/shape",
                friction=_friction(o),
            )  # fmt: skip
        else:
            b.geom(
                body, "box", (hx, hy, hz), (0.0, 0.0, hz), colour=colour,
                mass=o.mass if o.free else None, name=f"twin:{o.name}/shape",
                friction=_friction(o),
            )  # fmt: skip
    words = tuple(dict.fromkeys([*o.words, o.name]))
    b.thing(o.name, words, body_name(o), fixed=not o.free, solid=o.free)


def mjcf(twin: Twin, *, seed: int = 0) -> str:
    """The twin with the room and no robot (module docs)."""
    from ..simlab.builder import Builder  # noqa: PLC0415

    b = Builder.new(np.random.default_rng(seed), timestep=0.002, sizes=(640, 480))
    build_into(b, twin)
    # simlab's integrator is MuJoCo 4's; this file loads in 3.x too.
    option = b.root.find("option")
    if option is not None and option.get("integrator") == "discrete":
        option.set("integrator", "implicitfast")
    ET.indent(b.root)
    return ET.tostring(b.root, encoding="unicode")


def write(twin: Twin, folder: Path) -> Path:
    path = folder / "scene.xml"
    path.write_text(mjcf(twin))
    return path
