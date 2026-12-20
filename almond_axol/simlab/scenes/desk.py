"""Small parts on a desk, each to go into a container of its own.

Options: ``parts`` (how many, 1 to 7), ``clutter`` (how many more lie about),
``containers`` (2 to 4), ``only`` (one kind of part, such as ``"screw"``) and
``height`` (the desk's, m; by the seed when None).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..builder import Builder, yaw_quat
from .base import Scene, held, spread, still, within

PART_COLOURS = ("red", "green", "yellow", "orange", "purple", "black")
# A round part lying down rolls, but not for ever.
ROLLS = {"condim": "6", "friction": (0.6, 0.005, 0.0006)}
CONTAINER_COLOURS = ("blue", "white", "grey", "brown")


def add_part(
    b: Builder, kind: str, name: str, colour: str, at: tuple[float, float, float],
    yaw: float, rng: np.random.Generator,
) -> dict[str, Any]:  # fmt: skip
    """A small part of ``kind`` lying at ``at`` (the surface under it)."""
    x, y, z = at
    words: tuple[str, ...]
    shiny = 0.0
    if kind == "block":
        s = float(rng.uniform(0.012, 0.020))
        body = b.body(name, (x, y, z + s + 0.001), yaw_quat(yaw), free=True)
        b.geom(body, "box", (s, s, s), colour=colour, mass=6000 * s**3)
        words, size = ("block", "cube", "box"), 2 * s
    elif kind == "brick":
        a, c, h = (float(rng.uniform(*r)) for r in
                   ((0.025, 0.035), (0.010, 0.015), (0.008, 0.012)))  # fmt: skip
        body = b.body(name, (x, y, z + h + 0.001), yaw_quat(yaw), free=True)
        b.geom(body, "box", (a, c, h), colour=colour, mass=8000 * a * c * h)
        words, size = ("brick", "bar", "block"), 2 * h
    elif kind == "cylinder":
        r, h = float(rng.uniform(0.010, 0.017)), float(rng.uniform(0.015, 0.025))
        body = b.body(name, (x, y, z + h + 0.001), yaw_quat(yaw), free=True)
        b.geom(body, "cylinder", (r, h), colour=colour, mass=5000 * r * r * h)
        words, size = ("cylinder", "can", "peg"), 2 * h
    elif kind == "screw":
        r, n = 0.0030, float(rng.uniform(0.010, 0.016))
        body = b.body(name, (x, y, z + 0.0058), (*yaw_quat(yaw),), free=True)
        q = (math.sqrt(0.5), 0, math.sqrt(0.5), 0)
        b.geom(body, "cylinder", (r, n), quat=q, colour="silver", mass=0.004, **ROLLS)
        b.geom(body, "cylinder", (0.0055, 0.0025), (n + 0.0025, 0, 0), q,
               colour="silver", mass=0.003)  # fmt: skip
        words, size, colour, shiny = ("screw", "bolt"), 0.006, "silver", 0.3
    elif kind == "ring":
        r, n = 0.016, 8
        body = b.body(name, (x, y, z + 0.0055), yaw_quat(yaw), free=True)
        for k in range(n):
            a = 2 * math.pi * k / n
            b.geom(
                body, "capsule", (0.004, 0.0055),
                (r * math.cos(a), r * math.sin(a), 0),
                # Along the circle: the capsule's z turned into the tangent.
                tangent(a), colour=colour, mass=0.0015,
            )  # fmt: skip
        words, size = ("ring", "washer", "loop"), 0.008
    elif kind == "pen":
        body = b.body(name, (x, y, z + 0.0065), yaw_quat(yaw), free=True)
        q = (math.sqrt(0.5), 0, math.sqrt(0.5), 0)
        b.geom(
            body, "cylinder", (0.005, 0.055), quat=q, colour=colour, mass=0.010, **ROLLS
        )
        b.geom(body, "box", (0.018, 0.0015, 0.0025), (-0.030, 0, 0.0045),
               colour=colour, mass=0.001)  # fmt: skip
        words, size = ("pen", "marker", "stick"), 0.010
    elif kind == "bracket":
        body = b.body(name, (x, y, z + 0.0035), yaw_quat(yaw), free=True)
        b.geom(body, "box", (0.020, 0.011, 0.0020), (0.0, 0, 0), colour=colour,
               mass=0.012)  # fmt: skip
        b.geom(body, "box", (0.0020, 0.011, 0.014), (-0.018, 0, 0.014), colour=colour,
               mass=0.009)  # fmt: skip
        words, size = ("bracket", "angle", "L-shaped part"), 0.028
    else:
        raise ValueError(f"no part of kind {kind!r}")
    b.thing(name, words, name, colour=colour, shiny=shiny)
    return {"name": name, "kind": kind, "colour": colour, "height": size}


def tangent(a: float) -> tuple[float, float, float, float]:
    """A capsule's ``[w, x, y, z]`` along a circle at angle ``a``."""
    from ..robot_model import quat_of  # noqa: PLC0415

    z = np.array([-math.sin(a), math.cos(a), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    return tuple(quat_of(np.column_stack([x, np.cross(z, x), z])))  # type: ignore[return-value]


KINDS = ("block", "cylinder", "brick", "screw", "ring", "pen", "bracket")


def add_container(
    b: Builder, kind: str, name: str, colour: str, at: tuple[float, float, float],
    yaw: float,
) -> dict[str, Any]:  # fmt: skip
    """An open container standing at ``at``."""
    body = b.body(name, (at[0], at[1], at[2] + 0.001), yaw_quat(yaw), free=True)
    if kind == "box":
        inner, height = (0.11, 0.15), 0.06
        b.open_box(body, inner, height, colour=colour, mass=0.25)
        words, half, round_ = ("box", "bin", "container"), (0.055, 0.075), False
    elif kind == "tray":
        inner, height = (0.15, 0.20), 0.022
        b.open_box(body, inner, height, colour=colour, mass=0.35)
        words, half, round_ = ("tray", "container"), (0.075, 0.10), False
    elif kind == "bowl":
        height = 0.05
        b.round_wall(body, 0.070, height, lower=0.040, colour=colour, mass=0.30)
        words, half, round_ = ("bowl", "dish", "container"), (0.070, 0.0), True
    elif kind == "cup":
        height = 0.085
        b.round_wall(body, 0.036, height, colour=colour, mass=0.28, sides=12)
        words, half, round_ = ("cup", "mug", "container"), (0.036, 0.0), True
    else:
        raise ValueError(f"no container of kind {kind!r}")
    b.thing(name, words, name, colour=colour, solid=False)
    return {"name": name, "kind": kind, "colour": colour, "half": half,
            "height": height, "round": round_}  # fmt: skip


RADIUS = {"box": 0.10, "tray": 0.13, "bowl": 0.08, "cup": 0.05}


class Desk(Scene):
    name = "desk"
    options = {
        "parts": None, "clutter": None, "containers": 2, "only": None, "height": None,
    }  # fmt: skip

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        height = float(o["height"] or round(rng.uniform(0.70, 0.78), 3))
        self.height = height
        b.table("desk", (0.72, 0.0), (0.68, 1.3), height,
                colour=self.choose(((0.72, 0.60, 0.44), (0.62, 0.63, 0.64),
                                    (0.82, 0.80, 0.75))))  # fmt: skip
        kinds = list(rng.permutation(["box", "bowl", "cup", "tray"]))
        kinds = kinds[: int(o["containers"])]
        colours = list(rng.permutation(CONTAINER_COLOURS))
        spots = spread(rng, len(kinds), (0.50, 0.66), (-0.40, 0.40),
                       [RADIUS[k] for k in kinds])  # fmt: skip
        self.containers = []
        for kind, colour, at in zip(kinds, colours, spots, strict=False):
            self.containers.append(
                add_container(b, kind, f"{colour} {kind}", colour, (*at, height),
                              float(rng.uniform(-40, 40)))
            )  # fmt: skip
        parts = int(o["parts"] or rng.integers(2, 5))
        clutter = int(o["clutter"] if o["clutter"] is not None else rng.integers(0, 3))
        count = min(parts + clutter, len(KINDS) * len(PART_COLOURS))
        chosen: list[tuple[str, str]] = []
        while len(chosen) < count:
            kind = o["only"] or self.choose(KINDS)
            colour = "silver" if kind == "screw" else str(self.choose(PART_COLOURS))
            pair = (str(kind), colour)
            if pair not in chosen or (kind == "screw" and o["only"]):
                chosen.append(pair)
        taken = [(*s, RADIUS[k]) for s, k in zip(spots, kinds, strict=True)]
        radius = [0.065 if k == "pen" else 0.045 for k, _ in chosen]
        places = spread(rng, count, (0.46, 0.66), (-0.36, 0.36), radius, taken)
        self.parts = []
        self.goal: dict[str, dict[str, Any]] = {}
        said = []
        for i, ((kind, colour), at) in enumerate(zip(chosen, places, strict=True)):
            name = f"{colour} {kind}"
            if name in b.things:
                name = f"{name} {i + 1}"
            part = add_part(b, kind, name, colour, (*at, height),
                            float(rng.uniform(-180, 180)), rng)  # fmt: skip
            self.parts.append(part)
            if i < parts:
                into = self.containers[int(rng.integers(len(self.containers)))]
                if into["kind"] == "cup" and kind in ("bracket", "brick"):
                    into = self.containers[0 if into is not self.containers[0] else 1]
                self.goal[name] = into
                said.append(f"the {name} in the {into['name']}")
        self.task = "Put " + ", ".join(said[:-1]) + (" and " if said[1:] else "")
        self.task += said[-1] + "."

    def checks(self, world: Any) -> dict[str, bool]:
        out = {}
        for name, box in self.goal.items():
            out[f"{name} in {box['name']}"] = (
                within(world, name, box["name"], box["half"], box["height"] + 0.06,
                       round_=box["round"])
                and not held(world, name)
                and still(world, name)
            )  # fmt: skip
        for box in self.containers:
            out[f"{box['name']} upright"] = world.pose(box["name"])[2, 2] > 0.94
        return out
