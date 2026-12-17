"""Cleaning a draft twin, and the edits an agent (or a person) makes to it.

:func:`polish` runs the fixed passes, each one small and safe to repeat:

- ``contents``: something inside an open box's walls, no higher than them,
  is what the box holds. It goes into the box (its mass with it).
- ``tiny``: pieces smaller than a couple of centimetres every way go.
- ``stand``: an object's bottom goes onto the plane it stands on.
- ``square``: an object turned within a few degrees of its plane's sides
  is turned square to them (things on a shelf usually are); a post's turn
  is free a quarter turn either way.
- ``under``: an object that reaches into the plane above it is cut there.
- ``mass``: mass and friction ranges from size and material.

:func:`edit` applies one named edit (``rename``, ``shape``, ``size``,
``move``, ``material``, ``mass``, ``friction``, ``fixed``, ``merge``,
``split``, ``delete``, ``on``) and says what it did; a wrong name or value
raises ``ValueError`` or ``KeyError`` with what to give instead.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .model import KINDS, MATERIALS, Obj, Twin

TINY_M = 0.02
# Pieces closer than this (m), their tops within this (m) and their colours
# this close (RGB distance, 0-1 each) are one thing.
JOIN_GAP_M = 0.012
JOIN_TOP_M = 0.01
JOIN_COLOUR = 0.2
SQUARE_DEG = 12.0
# Hollow things: how much of the guessed mass the range spans either way.
MASS_SPREAD = 2.0
CARDBOARD_HUE = (15.0, 45.0)


def _hue(rgb: list[float]) -> tuple[float, float, float]:
    """Hue (degrees), saturation and value of an RGB colour (0-1)."""
    import colorsys  # noqa: PLC0415

    h, s, v = colorsys.rgb_to_hsv(*(min(1.0, max(0.0, c)) for c in rgb))
    return h * 360.0, s, v


def guess_material(o: Obj) -> str:
    """A material from colour alone: brownish is cardboard, else unknown."""
    h, s, v = _hue(o.colour)
    if (
        CARDBOARD_HUE[0] <= h <= CARDBOARD_HUE[1]
        and 0.25 <= s <= 0.8
        and 0.2 <= v <= 0.8
    ):
        return "cardboard"
    return "unknown"


def mass_of(o: Obj) -> tuple[float, list[float]]:
    """A mass and its range from size and material (module docs)."""
    m = MATERIALS.get(o.material, MATERIALS["unknown"])
    x, y, z = (max(0.005, float(v)) for v in o.size)
    if o.kind in ("cylinder", "cup"):
        area = math.pi * x * x / 2 + math.pi * x * z
        volume = math.pi * x * x / 4 * z
    else:
        area = 2 * (x * y + x * z + y * z)
        volume = x * y * z
    if m.get("hollow"):
        mass = m["areal"] * area
        # Something in it: up to a quarter of its volume of water.
        low, high = mass, mass + 250.0 * volume
    else:
        mass = m["density"] * volume
        low, high = mass / MASS_SPREAD, mass * MASS_SPREAD
    mass = max(0.01, mass)
    return round(mass, 3), [round(max(0.005, low), 3), round(max(mass, high), 3)]


def _local(o: Obj, p: np.ndarray) -> np.ndarray:
    c, s = math.cos(-o.yaw), math.sin(-o.yaw)
    d = np.atleast_2d(p)[:, :2] - np.asarray(o.centre[:2])
    return np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], axis=1)


def _corners(o: Obj) -> np.ndarray:
    c, s = math.cos(o.yaw), math.sin(o.yaw)
    hx, hy = o.size[0] / 2, o.size[1] / 2
    pts = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T + np.asarray(o.centre[:2])


def inside_share(inner: Obj, outer: Obj) -> float:
    """How much of ``inner``'s footprint (its corners and middle) is inside
    ``outer``'s."""
    pts = np.vstack([_corners(inner), [inner.centre[:2]]])
    loc = _local(outer, pts)
    ok = (np.abs(loc[:, 0]) <= outer.size[0] / 2 + 0.005) & (
        np.abs(loc[:, 1]) <= outer.size[1] / 2 + 0.005
    )
    return float(ok.mean())


def _angle_diff(a: float, b: float, period: float) -> float:
    return (a - b + period / 2) % period - period / 2


def pass_contents(t: Twin) -> list[str]:
    done = []
    for box in [o for o in t.objects if o.kind == "open_box"]:
        for o in list(t.objects):
            if o is box or o.kind == "open_box":
                continue
            if inside_share(o, box) >= 0.8 and o.top <= box.top + 0.01:
                t.objects.remove(o)
                box.held_mass = round(box.held_mass + o.mass, 3)
                box.mass = round(box.mass + o.mass, 3)
                box.mass_range = [round(v + o.mass, 3) for v in box.mass_range]
                done.append(f"{o.name} is what {box.name} holds")
    return done


def _perimeter(o: Obj, n: int = 12) -> np.ndarray:
    c = _corners(o)
    out = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        for f in np.linspace(0.0, 1.0, n, endpoint=False):
            out.append(a + (b - a) * f)
    return np.asarray(out)


def footprint_gap(a: Obj, b: Obj) -> float:
    """How far apart two footprints are (m); 0 when they overlap."""
    if inside_share(a, b) > 0 or inside_share(b, a) > 0:
        return 0.0
    pa, pb = _perimeter(a), _perimeter(b)
    return float(np.min(np.linalg.norm(pa[:, None] - pb[None], axis=2)))


def pass_join(t: Twin) -> list[str]:
    """Pieces of one thing: close, as high and the same colour (a tray's
    low rim seen in parts)."""
    done = []
    joined = True
    while joined:
        joined = False
        free = [o for o in t.objects if o.free and o.on is not None]
        for i, a in enumerate(free):
            for b in free[i + 1 :]:
                if a.on != b.on or abs(a.top - b.top) > JOIN_TOP_M:
                    continue
                if float(np.linalg.norm(np.subtract(a.colour, b.colour))) > JOIN_COLOUR:
                    continue
                if footprint_gap(a, b) > JOIN_GAP_M:
                    continue
                open_ = "open_box" in (a.kind, b.kind) or "hull" in (a.kind, b.kind)
                edit(t, {"op": "merge", "objects": [a.name, b.name]})
                if open_:
                    a.kind = "open_box"
                done.append(f"{b.name} joined to {a.name}")
                joined = True
                break
            if joined:
                break
    return done


def pass_tiny(t: Twin) -> list[str]:
    done = []
    for o in list(t.objects):
        if max(o.size) < TINY_M:
            t.objects.remove(o)
            done.append(f"{o.name} was too small to keep")
    return done


def pass_stand(t: Twin) -> list[str]:
    done = []
    for o in t.objects:
        if o.on is None:
            continue
        try:
            p = t.plane(o.on)
        except KeyError:
            continue
        gap = o.bottom - p.z
        if abs(gap) > 0.001:
            top = o.top
            o.size[2] = max(0.005, top - p.z)
            o.centre[2] = p.z + o.size[2] / 2
            if abs(gap) > 0.005:
                done.append(f"{o.name} now stands on {p.name}")
    return done


def pass_square(t: Twin) -> list[str]:
    done = []
    for o in t.objects:
        if o.kind in ("cylinder", "cup", "hull"):
            continue
        ref = 0.0
        if o.on is not None:
            try:
                ref = t.plane(o.on).yaw
            except KeyError:
                ref = 0.0
        else:
            supports = [p for p in t.planes if not p.floor]
            ref = supports[0].yaw if supports else 0.0
        d = _angle_diff(o.yaw, ref, math.pi / 2)
        if abs(math.degrees(d)) <= SQUARE_DEG and abs(d) > 1e-4:
            o.yaw = o.yaw - d
            done.append(f"{o.name} squared to its surface")
    return done


def pass_under(t: Twin) -> list[str]:
    done = []
    for o in t.objects:
        for p in t.planes:
            if p.z - p.thick <= o.bottom + 0.01:
                continue
            if not p.contains(np.asarray([o.centre[:2]]), margin=0.0)[0]:
                continue
            ceiling = p.z - p.thick
            if o.top > ceiling:
                o.size[2] = max(0.005, ceiling - o.bottom)
                o.centre[2] = o.bottom + o.size[2] / 2
                done.append(f"{o.name} cut under {p.name}")
    return done


def pass_mass(t: Twin) -> list[str]:
    for o in t.objects:
        if o.material == "unknown":
            o.material = guess_material(o)
        mass, rng = mass_of(o)
        o.mass = round(mass + o.held_mass, 3)
        o.mass_range = [rng[0] + o.held_mass, round(rng[1] + o.held_mass, 3)]
        o.friction_range = list(MATERIALS[o.material]["friction"])
    return []


PASSES = {
    "join": pass_join,
    "tiny": pass_tiny,
    "stand": pass_stand,
    "square": pass_square,
    "under": pass_under,
    "mass": pass_mass,
    "contents": pass_contents,
}


def polish(t: Twin, passes: tuple[str, ...] = tuple(PASSES)) -> tuple[Twin, list[str]]:
    """A cleaned copy of ``t`` and what each pass changed."""
    t = copy.deepcopy(t)
    log: list[str] = []
    for name in passes:
        log += PASSES[name](t)
    return t, log


# -- edits -------------------------------------------------------------------


def _need(e: dict[str, Any], key: str) -> Any:
    if key not in e:
        raise ValueError(f"{e.get('op')} needs {key}.")
    return e[key]


def _cm3(v: Any, key: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"{key} is [x, y, z] in cm.")
    return [float(x) / 100.0 for x in v]


def edit(t: Twin, e: dict[str, Any]) -> str:
    """Apply one edit to ``t`` in place (module docs); what it did."""
    op = str(e.get("op", ""))
    if op == "merge":
        names = _need(e, "objects")
        if not isinstance(names, list) or len(names) < 2:
            raise ValueError("merge needs objects: two or more names.")
        objs = [t.obj(str(n)) for n in names]
        corners = np.vstack([_corners(o) for o in objs])
        from .reconstruct import _rect  # noqa: PLC0415

        centre, size, yaw = _rect(corners)
        bottom = min(o.bottom for o in objs)
        top = max(o.top for o in objs)
        keep = objs[0]
        keep.centre = [centre[0], centre[1], (bottom + top) / 2]
        keep.size = [size[0], size[1], top - bottom]
        keep.yaw = yaw
        keep.kind = "box" if keep.kind == "hull" else keep.kind
        keep.hull = None
        keep.points = sum(o.points for o in objs)
        for o in objs[1:]:
            t.objects.remove(o)
        return f"merged {', '.join(names)} into {keep.name}"
    o = t.obj(str(_need(e, "object")))
    if op == "rename":
        to = str(_need(e, "to"))
        if any(x.name == to for x in t.objects if x is not o):
            raise ValueError(f"There is already an object {to!r}.")
        old, o.name = o.name, to
        o.words = [to, *[w for w in o.words if w != old and w != to]]
        return f"{old} is now {to}"
    if op == "shape":
        kind = str(_need(e, "kind"))
        if kind not in KINDS or kind == "hull":
            raise ValueError("kind is box, cylinder, cup or open_box.")
        o.kind = kind
        o.hull = None
        if kind in ("cylinder", "cup"):
            d = float(np.mean(o.size[:2]))
            o.size[0] = o.size[1] = d
        return f"{o.name} is a {kind}"
    if op == "size":
        size = _cm3(_need(e, "size_cm"), "size_cm")
        bottom = o.bottom
        o.size = size
        o.centre[2] = bottom + size[2] / 2
        return f"{o.name} resized"
    if op == "move":
        by = _cm3(_need(e, "by_cm"), "by_cm")
        o.centre = [a + b for a, b in zip(o.centre, by, strict=True)]
        if o.hull:
            o.hull = [[a + b for a, b in zip(p, by, strict=True)] for p in o.hull]
        return f"{o.name} moved"
    if op == "turn":
        o.yaw += math.radians(float(_need(e, "by_deg")))
        return f"{o.name} turned"
    if op == "material":
        mat = str(_need(e, "material"))
        if mat not in MATERIALS:
            raise ValueError(f"material is one of {', '.join(MATERIALS)}.")
        o.material = mat
        mass, rng = mass_of(o)
        o.mass = round(mass + o.held_mass, 3)
        o.mass_range = [rng[0] + o.held_mass, round(rng[1] + o.held_mass, 3)]
        o.friction_range = list(MATERIALS[mat]["friction"])
        return f"{o.name} is {mat}"
    if op == "mass":
        if "range_kg" in e:
            lo, hi = (float(v) for v in e["range_kg"])
            if not 0 < lo <= hi:
                raise ValueError("range_kg is [least, most], above 0.")
            o.mass_range = [lo, hi]
            o.mass = round((lo + hi) / 2, 3)
        else:
            kg = float(_need(e, "kg"))
            if kg <= 0:
                raise ValueError("kg is above 0.")
            o.mass = kg
            o.mass_range = [kg / 1.5, kg * 1.5]
        return f"{o.name} weighs {o.mass:g} kg"
    if op == "friction":
        lo, hi = (float(v) for v in _need(e, "range"))
        if not 0 < lo <= hi <= 2:
            raise ValueError("range is [least, most], between 0 and 2.")
        o.friction_range = [lo, hi]
        return f"{o.name}'s friction is {lo:g} to {hi:g}"
    if op == "fixed":
        o.free = not bool(_need(e, "fixed"))
        return (
            f"{o.name} is {'part of the furniture' if not o.free else 'free to move'}"
        )
    if op == "split":
        axis = 0 if o.size[0] >= o.size[1] else 1
        a, b = copy.deepcopy(o), copy.deepcopy(o)
        half = o.size[axis] / 2
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        d = np.array([c, s]) if axis == 0 else np.array([-s, c])
        for part, sign in ((a, -1.0), (b, 1.0)):
            part.size[axis] = half
            part.centre[0] += sign * d[0] * half / 2
            part.centre[1] += sign * d[1] * half / 2
            part.kind = "box" if part.kind == "hull" else part.kind
            part.hull = None
            part.mass = round(o.mass / 2, 3)
        b.name = f"{o.name} (2)"
        t.objects[t.objects.index(o)] = a
        t.objects.append(b)
        return f"{o.name} split in two along its longer side"
    if op == "delete":
        t.objects.remove(o)
        return f"{o.name} deleted"
    if op == "on":
        plane = t.plane(str(_need(e, "plane")))
        o.on = plane.name
        pass_stand(t)
        return f"{o.name} stands on {plane.name}"
    raise ValueError(
        f"There is no edit {op!r}. Edits: rename, shape, size, move, turn, "
        "material, mass, friction, fixed, merge, split, delete, on."
    )
