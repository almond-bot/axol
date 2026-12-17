"""Building a scene: the room, its furniture and the things on it.

A :class:`Builder` holds the MJCF a scene writes into and the list of *things*
in it: what each body is called and the words a person would use for it, which
the segmenter answers from (:mod:`.segmenter`). Lengths are metres and masses
kilograms. World frame: the floor under the robot at its start, ``+x`` ahead of
the robot, ``+y`` to its left.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .robot_model import CONTACT, fmt, quat_of

COLOURS: dict[str, tuple[float, float, float]] = {
    "red": (0.80, 0.12, 0.10),
    "orange": (0.95, 0.45, 0.08),
    "yellow": (0.92, 0.78, 0.10),
    "green": (0.15, 0.58, 0.22),
    "blue": (0.12, 0.28, 0.75),
    "purple": (0.48, 0.20, 0.62),
    "black": (0.06, 0.06, 0.07),
    "white": (0.92, 0.92, 0.90),
    "grey": (0.50, 0.50, 0.52),
    "brown": (0.48, 0.31, 0.17),
    "silver": (0.70, 0.71, 0.74),
    "copper": (0.80, 0.45, 0.25),
}
FRICTION = (0.6, 0.005, 0.0001)


def yaw_quat(degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def rot(axis: Sequence[float], degrees: float) -> tuple[float, ...]:
    """``[w, x, y, z]`` of a turn about ``axis``."""
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    half = math.radians(degrees) / 2.0
    return (math.cos(half), *(float(v) for v in a * math.sin(half)))


@dataclass
class Thing:
    """Something in the scene the agent may look for."""

    name: str
    words: tuple[str, ...]
    """Phrases for it, the most usual first: ``("red block", "cube")``."""
    body: str
    within: str | None = None
    """The thing it is a part of (a door's handle)."""
    colour: str | None = None
    fixed: bool = False
    shiny: float = 0.0
    """The share of it the depth cameras get nothing on."""
    solid: bool = True
    """Whether it counts as one of the small objects ("object", "part")."""


@dataclass
class Builder:
    """The MJCF of one scene (see the module docs)."""

    rng: np.random.Generator
    root: ET.Element
    asset: ET.Element
    world: ET.Element
    equality: ET.Element
    actuator: ET.Element
    things: dict[str, Thing] = field(default_factory=dict)
    _n: int = 0

    @classmethod
    def new(cls, rng: np.random.Generator, *, timestep: float, sizes: Any) -> Builder:
        root = ET.Element("mujoco", model="simlab")
        ET.SubElement(root, "compiler", angle="radian", autolimits="true")
        option = ET.SubElement(
            root, "option", timestep=fmt([timestep]), integrator="discrete",
            solver="Newton", cone="elliptic", impratio="20", iterations="40",
            ls_iterations="20", tolerance="1e-7",
        )  # fmt: skip
        # Several points for a flat or a round side: with one, a tool turns in the
        # jaws at a touch.
        ET.SubElement(option, "flag", multiccd="enable")
        ET.SubElement(root, "size", memory="80M")
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "global", offwidth=str(sizes[0]), offheight=str(sizes[1]))
        ET.SubElement(visual, "quality", shadowsize="0", offsamples="0")
        ET.SubElement(
            visual, "headlight", ambient="0.45 0.45 0.45", diffuse="0.15 0.15 0.15",
            specular="0 0 0",
        )  # fmt: skip
        ET.SubElement(visual, "map", znear="0.008", zfar="30")
        ET.SubElement(root, "statistic", extent="1", center="0.6 0 0.8")
        default = ET.SubElement(root, "default")
        contype, conaffinity = CONTACT["world"]
        ET.SubElement(
            default, "geom", contype=str(contype), conaffinity=str(conaffinity),
            condim="3", friction=fmt(FRICTION), solref="0.005 1",
            solimp="0.9 0.97 0.001",
        )  # fmt: skip
        asset = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        ET.SubElement(root, "contact")
        equality = ET.SubElement(root, "equality")
        actuator = ET.SubElement(root, "actuator")
        b = cls(rng, root, asset, world, equality, actuator)
        b._room()
        return b

    def _room(self) -> None:
        ET.SubElement(
            self.asset, "texture", name="floor", type="2d", builtin="checker",
            rgb1="0.56 0.55 0.52", rgb2="0.47 0.46 0.44", width="256", height="256",
        )  # fmt: skip
        ET.SubElement(
            self.asset, "material", name="floor", texture="floor", texrepeat="8 8"
        )
        ET.SubElement(
            self.world, "geom", name="floor", type="plane", size="5 5 0.1",
            material="floor",
        )  # fmt: skip
        for i, (pos, size) in enumerate(
            (
                ((4.0, 0, 1.4), (0.02, 4.0, 1.4)),
                ((-4.0, 0, 1.4), (0.02, 4.0, 1.4)),
                ((0, 4.0, 1.4), (4.0, 0.02, 1.4)),
                ((0, -4.0, 1.4), (4.0, 0.02, 1.4)),
            )
        ):
            ET.SubElement(
                self.world, "geom", name=f"wall{i}", type="box", pos=fmt(pos),
                size=fmt(size), rgba="0.80 0.80 0.77 1", contype="0",
                conaffinity="0",
            )  # fmt: skip
        for pos, at, diffuse in (
            ((1.0, 1.2, 2.6), (0.7, 0.0, 0.7), "0.55 0.55 0.52"),
            ((0.3, -1.4, 2.6), (0.7, 0.0, 0.7), "0.35 0.35 0.36"),
        ):
            ET.SubElement(
                self.world, "light", pos=fmt(pos),
                dir=fmt(np.subtract(at, pos)), diffuse=diffuse, specular="0.1 0.1 0.1",
                castshadow="false", cutoff="80", attenuation="1 0 0",
            )  # fmt: skip

    # -- names -----------------------------------------------------------------------

    def unique(self, stem: str) -> str:
        self._n += 1
        return f"{stem}#{self._n}"

    def thing(self, name: str, words: Iterable[str], body: str, **kw: Any) -> Thing:
        if name in self.things:
            raise ValueError(f"two things called {name!r}")
        self.things[name] = Thing(name, tuple(words), body, **kw)
        return self.things[name]

    def flex(self, name: str, words: Iterable[str], **kw: Any) -> Thing:
        """A thing that is a flex (a wire): ``name`` is the flex's."""
        kw.setdefault("solid", False)
        return self.thing(name, words, f"flex:{name}", **kw)

    # -- bodies ----------------------------------------------------------------------

    def body(
        self,
        name: str,
        pos: Iterable[float],
        quat: Iterable[float] = (1, 0, 0, 0),
        *,
        parent: ET.Element | None = None,
        free: bool = False,
        mocap: bool = False,
    ) -> ET.Element:
        body = ET.SubElement(
            self.world if parent is None else parent, "body", name=name,
            pos=fmt(pos), quat=fmt(quat),
        )  # fmt: skip
        if free:
            ET.SubElement(body, "freejoint", name=f"{name}/free")
        if mocap:
            body.set("mocap", "true")
        return body

    def geom(
        self,
        body: ET.Element,
        kind: str,
        size: Iterable[float],
        pos: Iterable[float] = (0, 0, 0),
        quat: Iterable[float] = (1, 0, 0, 0),
        *,
        colour: str | tuple[float, ...] = "grey",
        mass: float | None = None,
        name: str | None = None,
        ghost: bool = False,
        **attributes: Any,
    ) -> ET.Element:
        """A shape on ``body``: ``box`` (half sizes), ``cylinder`` and
        ``capsule`` (radius, half length), ``sphere`` (radius) or
        ``ellipsoid`` (half sizes). ``ghost``: seen but never touched."""
        rgb = COLOURS[colour] if isinstance(colour, str) else tuple(colour)
        rgba = (*rgb, 1.0) if len(rgb) == 3 else rgb
        node = ET.SubElement(
            body, "geom", name=name or self.unique(str(body.get("name"))), type=kind,
            size=fmt(size), pos=fmt(pos), quat=fmt(quat), rgba=fmt(rgba),
        )  # fmt: skip
        if mass is not None:
            node.set("mass", fmt([mass]))
        if ghost:
            node.set("contype", "0")
            node.set("conaffinity", "0")
            node.set("mass", "0")
        for key, value in attributes.items():
            node.set(
                key.rstrip("_"),
                value if isinstance(value, str) else fmt(np.atleast_1d(value)),
            )
        return node

    # -- furniture --------------------------------------------------------------------

    def table(
        self,
        name: str,
        centre: tuple[float, float],
        size: tuple[float, float],
        height: float,
        *,
        colour: str | tuple[float, ...] = (0.72, 0.60, 0.44),
        words: Sequence[str] = ("table", "desk"),
        thick: float = 0.03,
        yaw: float = 0.0,
    ) -> ET.Element:
        """A table with four legs, its top at ``height``."""
        body = self.body(name, (*centre, 0.0), yaw_quat(yaw))
        hx, hy = size[0] / 2.0, size[1] / 2.0
        self.geom(
            body, "box", (hx, hy, thick / 2.0), (0, 0, height - thick / 2.0),
            colour=colour, name=f"{name}/top",
        )  # fmt: skip
        leg = (height - thick) / 2.0
        for sx in (-1, 1):
            for sy in (-1, 1):
                self.geom(
                    body, "box", (0.02, 0.02, leg),
                    (sx * (hx - 0.03), sy * (hy - 0.03), leg), colour="grey",
                )  # fmt: skip
        self.thing(name, words, name, fixed=True, solid=False)
        return body

    def shelf(
        self,
        name: str,
        centre: tuple[float, float],
        size: tuple[float, float],
        heights: Sequence[float],
        *,
        yaw: float = 0.0,
        colour: str | tuple[float, ...] = "grey",
        words: Sequence[str] = ("shelf", "rack"),
    ) -> ET.Element:
        """Open shelves at ``heights`` between four posts. ``size`` is its
        depth (along the shelf's x) and its width."""
        body = self.body(name, (*centre, 0.0), yaw_quat(yaw))
        hx, hy = size[0] / 2.0, size[1] / 2.0
        for i, h in enumerate(heights):
            self.geom(
                body, "box", (hx, hy, 0.010), (0, 0, h - 0.010), colour=colour,
                name=f"{name}/level{i}",
            )  # fmt: skip
        top = max(heights) / 2.0 + 0.02
        for sx in (-1, 1):
            for sy in (-1, 1):
                self.geom(
                    body, "box", (0.012, 0.012, top), (sx * hx, sy * hy, top),
                    colour=colour,
                )  # fmt: skip
        self.thing(name, words, name, fixed=True, solid=False)
        return body

    # -- containers --------------------------------------------------------------------

    def open_box(
        self,
        body: ET.Element,
        inner: tuple[float, float],
        height: float,
        *,
        wall: float = 0.004,
        base: float = 0.004,
        colour: str | tuple[float, ...] = "blue",
        mass: float = 0.15,
        at: tuple[float, float, float] = (0, 0, 0),
    ) -> None:
        """Walls and a floor with ``at`` the middle of its underside."""
        x, y, z = at
        a, b = inner[0] / 2.0, inner[1] / 2.0
        share = mass / 5.0
        self.geom(
            body, "box", (a + wall, b + wall, base / 2.0), (x, y, z + base / 2.0),
            colour=colour, mass=share,
        )  # fmt: skip
        h = (height - base) / 2.0
        zc = z + base + h
        for sx in (-1, 1):
            self.geom(
                body, "box", (wall / 2.0, b + wall, h),
                (x + sx * (a + wall / 2.0), y, zc), colour=colour, mass=share,
            )  # fmt: skip
        for sy in (-1, 1):
            self.geom(
                body, "box", (a, wall / 2.0, h),
                (x, y + sy * (b + wall / 2.0), zc), colour=colour, mass=share,
            )  # fmt: skip

    def round_wall(
        self,
        body: ET.Element,
        radius: float,
        height: float,
        *,
        lower: float | None = None,
        wall: float = 0.004,
        base: float = 0.004,
        sides: int = 16,
        colour: str | tuple[float, ...] = "white",
        mass: float = 0.15,
        at: tuple[float, float, float] = (0, 0, 0),
        floor: bool = True,
    ) -> None:
        """A cup or bowl: ``sides`` flat walls round a circle of inner
        ``radius`` at the rim and ``lower`` at the bottom."""
        lower = radius if lower is None else lower
        x, y, z = at
        if floor:
            self.geom(
                body, "cylinder", (lower + wall, base / 2.0), (x, y, z + base / 2.0),
                colour=colour, mass=mass * 0.3,
            )  # fmt: skip
        lift = 0.001 if floor else 0.0  # only the floor stands on the table
        lean = math.atan2(radius - lower, height - lift)
        slant = math.hypot(radius - lower, height - lift) / 2.0
        mid = (radius + lower) / 2.0 + wall / 2.0
        wide = (radius + wall) * math.tan(math.pi / sides) * 1.02
        for k in range(sides):
            a = 2.0 * math.pi * k / sides
            Rz = np.array(
                [
                    [math.cos(a), -math.sin(a), 0],
                    [math.sin(a), math.cos(a), 0],
                    [0, 0, 1],
                ]
            )
            Ry = np.array(
                [
                    [math.cos(lean), 0, math.sin(lean)],
                    [0, 1, 0],
                    [-math.sin(lean), 0, math.cos(lean)],
                ]
            )
            self.geom(
                body, "box", (wall / 2.0, wide, slant),
                (x + mid * math.cos(a), y + mid * math.sin(a), z + (height + lift) / 2.0),
                quat_of(Rz @ Ry), colour=colour, mass=mass * 0.7 / sides,
            )  # fmt: skip
