"""Taught stations: exact places at a fixture or machine, kept and found again.

A **station** is something that stays put and has places on it the robot comes
back to: a soldering fixture, a wire machine, a printer, a shelf. It has a
frame of its own. Its **points** are the places: a solder joint, the guide
hole, the door handle, a slot. A point keeps the arm's *measured* joints there
(:mod:`.repeat` puts them back to a fraction of a millimetre) and the gripper's
pose in the station's frame, so it can follow the station when the robot or
the fixture has moved.

**Where the station is now.** ``frame`` is where the station's frame was in
the torso frame when it was taught, ``now`` where it is. They are the same
until :mod:`.locate` measures it again. :func:`goal_of` turns a point into the
joints to have now: the taught ones when nothing moved, else the same posture
solved for the moved pose.

**When that is still true.** The base drove, the lift moved, or the robot
started again: :func:`moved_since` says so, and the station has to be found
again before a point is used. How well it was found (``found.cov``) and how well the
arm repeats give what to expect at each point (:func:`expect_mm`).
:func:`too_loose` refuses a point whose tolerance is tighter than that.

**Patterns.** :func:`grid` makes the points of a row (two taught corners) or a
grid (three) between its corners. :func:`copies` puts the same points on every
part of a row or grid of parts.

Everything is one folder per station under ``stations`` in the agent's folder:
``station.json``, what its looks saw (``*.npz``), and ``history.jsonl``, how
far off each arrival was.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from . import repeat
from .memory import slug
from .robot import AgentError

_logger = logging.getLogger(__name__)

# Most stations kept, points on one, and points one pattern makes.
MAX_STATIONS = 40
MAX_POINTS = 300
MAX_PATTERN = 200
NAME_CHARS = 60
# Lines of arrivals kept, and how many of the newest say how a point repeats.
HISTORY_KEPT = 2000
HISTORY_USED = 20
# A point's own error when it was taught (mm, one standard deviation), by how.
TAUGHT_MM = {"hand": 0.3, "camera": 0.8, "contact": 0.5, "nudge": 0.3, "pattern": 0.2}
# The furthest a point is pushed into by going past it (m).
PRESS_MOST_M = 0.003
# What is asked of a point when nothing is said (mm).
TOLERANCE_MM = 2.0
# A point is refused when this many standard deviations don't fit into its
# tolerance.
SURE = 2.0
# The lift counts as moved past this share of its travel (its reading's step
# is 0.001), and the base past this (m, rad) by its own wheels.
LIFT_MOVED = 0.0015
BASE_MOVED_M, BASE_MOVED_RAD = 0.0005, 0.0005


def _list(a: Any) -> list[Any]:
    return np.asarray(a, np.float64).round(7).tolist()


@dataclass
class Point:
    """One place on a station (see the module docs). Poses are 4x4 in the
    station's frame, joints radians."""

    name: str
    arm: str
    q: list[float]
    """The arm's joints there, as measured when it was taught."""
    tip: list[list[float]]
    """The gripper tip's pose there."""
    away: list[float]
    """The way back out (station frame, unit)."""
    offset: list[float] = field(default_factory=lambda: [0.0] * 7)
    """What is sent beyond ``q`` (learned, :mod:`.repeat`)."""
    standoff: float = repeat.STANDOFF_M
    speed: float = repeat.SPEED_M_S
    via: list[float] | None = None
    """Joints to go through on the way to it and back, or None."""
    tool: str | None = None
    """The held tool whose end is at the point, or None: the gripper's tip."""
    end: list[list[float]] | None = None
    """That end's pose there."""
    do: dict[str, Any] = field(default_factory=dict)
    """What to do there (:data:`DO`)."""
    tolerance_mm: float = TOLERANCE_MM
    how: str = "hand"
    sigma_mm: float = 0.3
    opening: float | None = None
    """How open the gripper was."""
    group: str | None = None
    """The pattern it is of."""
    part: int | None = None
    """Which of the station's identical parts it is on (from 1)."""
    look: str | None = None
    """What the wrist camera saw from *out*, for :func:`.locate.compare`."""
    taught: float = 0.0


# What a point's ``do`` may say, and what each is.
DO = {
    "dwell_s": "how long to stay (s)",
    "push_n": "press on it until this push (N), up to beyond_mm past the point",
    "beyond_mm": "how far past the point to go for the touch (mm)",
    "press_mm": "the point is a touch: push there by going this far past it (mm)",
    "opening": "open or close the gripper to this there (0 to 1)",
    "expect_held": "whether the gripper must hold something after that",
}


@dataclass
class Found:
    """How the station's frame was measured last."""

    how: str = "taught"
    when: float = 0.0
    cov: list[list[float]] | None = None
    """The 6x6 covariance of that (m, rad: a shift and a turn of the torso
    frame about :attr:`about`), or None: it is where it was taught."""
    about: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mark: dict[str, Any] = field(default_factory=dict)
    """Where the base and the lift stood then (:func:`mark_of`)."""


@dataclass
class Station:
    name: str
    frame: list[list[float]]
    """Its frame in the torso frame when it was taught."""
    now: list[list[float]]
    """Where that is now."""
    lift: float | None = None
    setup: str = ""
    """The robot it was taught on (``RobotTools.camera_setup``)."""
    base: list[float] | None = None
    """Where the base stood on the map (x, y, yaw), to park there again."""
    about: str = ""
    points: list[Point] = field(default_factory=list)
    looks: list[dict[str, Any]] = field(default_factory=list)
    """Where it is measured from: each look's ``file``, ``arm`` and joints
    ``q`` there."""
    markers: dict[str, float] = field(default_factory=dict)
    """The printed markers on it: number and size (m)."""
    found: Found = field(default_factory=Found)
    parts: dict[str, Any] | None = None
    """Its identical parts: ``count`` (a list), and the steps between them
    (``steps``, station frame, m)."""
    created: float = 0.0

    def point(self, name: str, part: int | None = None) -> Point:
        key = _key(name)
        same = [p for p in self.points if _key(p.name) == key]
        if part is not None:
            same = [p for p in same if (p.part or 1) == part]
        if same:
            return same[0]
        names = ", ".join(dict.fromkeys(p.name for p in self.points)) or "none yet"
        where = "" if part is None else f" on part {part}"
        raise AgentError(
            f"{self.name} has no point called {name!r}{where}. Points: {names}."
        )

    def group(self, name: str) -> list[Point]:
        """The points of pattern ``name`` in order, or the point of that
        name."""
        key = _key(name)
        found = [p for p in self.points if p.group and _key(p.group) == key]
        return found or [self.point(name)]

    def put(self, point: Point) -> None:
        for n, p in enumerate(self.points):
            if _key(p.name) == _key(point.name) and p.part == point.part:
                self.points[n] = point
                return
        if len(self.points) >= MAX_POINTS:
            raise AgentError(f"A station has at most {MAX_POINTS} points.")
        self.points.append(point)

    @property
    def moved(self) -> np.ndarray:
        """How the station moved in the torso frame since it was taught."""
        return np.asarray(self.now) @ np.linalg.inv(np.asarray(self.frame))


def _key(name: str) -> str:
    return " ".join(str(name).lower().split())


def _load(cls: Any, data: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


# -- keeping them ----------------------------------------------------------------------


class Stations:
    """The stations in folder ``root`` (module docs). Reading never raises;
    a station that can't be read counts as none."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.RLock()

    def folder(self, name: str) -> Path:
        key = slug(name)
        if not key:
            raise AgentError("Give the station a name of a few words.")
        return self.root / key

    def names(self) -> list[str]:
        return [s.name for s in self.all()]

    def all(self) -> list[Station]:
        with self._lock:
            try:
                folders = sorted(p for p in self.root.iterdir() if p.is_dir())
            except OSError:
                return []
            found = [self._read(p) for p in folders]
        return [s for s in found if s is not None]

    def _read(self, folder: Path) -> Station | None:
        try:
            data = json.loads((folder / "station.json").read_text())
            station = _load(Station, data)
            station.points = [_load(Point, p) for p in data.get("points") or []]
            station.found = _load(Found, data.get("found") or {})
            assert np.asarray(station.frame).shape == (4, 4)
            assert np.asarray(station.now).shape == (4, 4)
        except (OSError, ValueError, TypeError, AssertionError):
            return None
        return station

    def find(self, name: str) -> Station | None:
        key = slug(str(name))
        if not key:
            return None
        with self._lock:
            return self._read(self.root / key)

    def get(self, name: str) -> Station:
        station = self.find(name)
        if station is None:
            names = ", ".join(self.names()) or "none yet"
            raise AgentError(f"No station called {name!r}. Stations: {names}.")
        return station

    def save(self, station: Station) -> None:
        folder = self.folder(station.name)
        with self._lock:
            if not folder.exists() and len(self.names()) >= MAX_STATIONS:
                raise AgentError(
                    f"There are {MAX_STATIONS} stations already. Ask the operator "
                    "which one to forget."
                )
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / ".station.json.tmp"
            tmp.write_text(json.dumps(asdict(station), indent=1))
            os.replace(tmp, folder / "station.json")

    def delete(self, name: str) -> bool:
        with self._lock:
            folder = self.folder(name)
            if not folder.is_dir():
                return False
            shutil.rmtree(folder)
            return True

    # -- how each arrival went -------------------------------------------------------

    def log(self, station: str, point: Point, entry: dict[str, Any]) -> None:
        """Keep how an arrival at ``point`` went. Never raises."""
        with contextlib.suppress(Exception):
            path = self.folder(station) / "history.jsonl"
            line = {"at": round(time.time(), 1), "point": point.name, **entry}
            if point.part is not None:
                line["part"] = point.part
            with self._lock:
                with path.open("a") as f:
                    f.write(json.dumps(line) + "\n")
                if path.stat().st_size > 400 * HISTORY_KEPT:
                    kept = path.read_text().splitlines()[-HISTORY_KEPT // 2 :]
                    path.write_text("\n".join(kept) + "\n")

    def history(self, station: str, point: str | None = None) -> list[dict[str, Any]]:
        try:
            text = (self.folder(station) / "history.jsonl").read_text()
        except OSError:
            return []
        out = []
        for raw in text.splitlines():
            with contextlib.suppress(ValueError):
                line = json.loads(raw)
                if point is None or _key(line.get("point", "")) == _key(point):
                    out.append(line)
        return out

    def repeats_mm(self, station: str, point: str) -> float:
        """How far from its middle this point's gripper ends (mm, one standard
        deviation), from how it went lately, else from the recordings."""
        offs = [
            float(h["off_mm"])
            for h in self.history(station, point)[-HISTORY_USED:]
            if isinstance(h.get("off_mm"), (int, float)) and not h.get("touched")
        ]
        if len(offs) < 5:
            return repeat.SAME_WAY_MM
        return max(0.25, float(np.sqrt(np.mean(np.square(offs)))))


# -- where the robot stands -------------------------------------------------------------

_STARTED = round(time.time())


def mark_of(session: Any) -> dict[str, Any]:
    """Where the base's wheels and the lift have it now, to tell whether
    either moved since."""
    # The wheels start counting at 0 with every Teleop and server start.
    out: dict[str, Any] = {"boot": _STARTED}
    raised = session.lift_raised() if hasattr(session, "lift_raised") else None
    if raised is not None:
        out["lift"] = float(raised)
    controller = getattr(session, "controller", session)
    try:
        base = controller.base_pose()
    except Exception:  # noqa: BLE001 - a robot without a base
        base = None
    if base is not None:
        out["base"] = [float(v) for v in base]
        out["session"] = id(controller)
    return out


def moved_since(station: Station, session: Any) -> str | None:
    """Why the station has to be found again before a point is used, or None."""
    was, now = station.found.mark, mark_of(session)
    if not was:
        return "it hasn't been found from where the robot stands"
    lift, at = was.get("lift"), now.get("lift")
    if lift is not None and (at is None or abs(lift - at) > LIFT_MOVED):
        return "the lift moved since it was found"
    base, here = was.get("base"), now.get("base")
    if base is None and here is None:
        return None  # nothing it stands on drives
    if base is None or here is None or was.get("session") != now.get("session"):
        return "Teleop started again since it was found"
    if was.get("boot") != now.get("boot"):
        return "the robot started again since it was found"
    if (
        math.hypot(base[0] - here[0], base[1] - here[1]) > BASE_MOVED_M
        or abs(math.remainder(base[2] - here[2], 2 * math.pi)) > BASE_MOVED_RAD
    ):
        return "the base moved since it was found"
    return None


def wrong_setup(station: Station, tools: Any) -> str | None:
    """Why this robot can't use the station's joints, or None."""
    if station.setup and station.setup != tools.camera_setup():
        return (
            f"{station.name} was taught on another robot setup (its arms, gripper, "
            "wrist camera or calibration changed since). Teach its points again."
        )
    return None


# -- what to expect ---------------------------------------------------------------------


def shift_at(cov: Any, about: Any, where: Any) -> float:
    """How far off ``where`` is (m, one standard deviation over all three
    directions) when a frame is off by ``cov`` about ``about``."""
    r = np.asarray(where, np.float64) - np.asarray(about, np.float64)
    J = np.zeros((3, 6))
    J[:, :3] = np.eye(3)
    J[:, 3:] = -np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
    return float(np.sqrt(np.trace(J @ np.asarray(cov, np.float64) @ J.T)))


def ends_of(station: Station, arm: str) -> np.ndarray:
    """Where the station's points of ``arm`` are now: the tool's end, else the
    gripper's tip (torso frame, ``(n, 3)``)."""
    now = np.asarray(station.now)
    out = [
        (now @ np.asarray(p.end if p.end is not None else p.tip))[:3, 3]
        for p in station.points
        if p.arm == arm
    ]
    return np.array(out).reshape(-1, 3)


def target_of(station: Station, point: Point) -> np.ndarray:
    """The gripper tip's pose for ``point`` now (torso frame)."""
    return np.asarray(station.now) @ np.asarray(point.tip)


def within_mm(point: Point) -> float:
    """How near the measured gripper has to be for ``point`` (mm): it comes in
    again until it is."""
    return max(0.3, 0.5 * point.tolerance_mm)


def expect_mm(station: Station, point: Point, repeats_mm: float) -> dict[str, float]:
    """What the gripper's error at ``point`` is made of (mm, one standard
    deviation): how the arm ``repeats``, how well the station was ``found``,
    how well the point was ``taught``, and all of it."""
    found = 0.0
    if station.found.cov is not None:
        where = target_of(station, point)
        if point.end is not None:
            where = np.asarray(station.now) @ np.asarray(point.end)
        found = shift_at(station.found.cov, station.found.about, where[:3, 3]) * 1000.0
    # It comes in again until the joints have it within that, so only what is
    # left then counts, and what the joints don't show.
    left = min(repeats_mm, 0.6 * within_mm(point))
    parts = {
        "repeats": math.hypot(left, repeat.UNSEEN_MM),
        "found": found,
        "taught": float(point.sigma_mm),
    }
    total = math.sqrt(sum(v * v for v in parts.values()))
    return {**{k: round(v, 2) for k, v in parts.items()}, "all": round(total, 2)}


def too_loose(station: Station, point: Point, expected: dict[str, float]) -> str | None:
    """Why ``point`` isn't used: what to expect doesn't fit its tolerance."""
    if SURE * expected["all"] <= point.tolerance_mm:
        return None
    worst = max((k for k in expected if k != "all"), key=lambda k: expected[k])
    todo = {
        "found": (
            "The station isn't found well enough. Find it from closer or from a "
            "place that shows more of its shape, put a printed marker next to the "
            "point, or teach the point again from here."
        ),
        "repeats": (
            "The arm doesn't repeat that well here. Choose a posture with the "
            "elbow closer in, rest the gripper or the tool on the fixture, or "
            "let the tool find the last millimetre by contact."
        ),
        "tool": (
            "The tool slipped in the gripper. Seat it again and measure it with "
            "measure_tool."
        ),
        "taught": "Teach the point itself instead of working it out from a pattern.",
    }[worst]
    return (
        f"{point.name} needs {point.tolerance_mm:g} mm, and the gripper would be "
        f"within {SURE * expected['all']:.1f} mm 19 times of 20. {todo}"
    )


# -- a point as joints -----------------------------------------------------------------


def goal_of(
    session: Any,
    station: Station,
    point: Point,
    *,
    slip: np.ndarray | None = None,
) -> repeat.Goal:
    """The way in to ``point`` where the station is now. ``slip``: how the
    tool the gripper holds moved in it since the point was taught (4x4, tip
    frame), so that the tool's end is at the point."""
    q = np.asarray(point.q, np.float64)
    target = target_of(station, point)
    if slip is not None:
        target = target @ np.linalg.inv(slip)
    taught = repeat.tip_of(session, point.arm, q)
    mm, deg = repeat.apart(target, taught)
    if mm > 0.02 or deg > 0.005:
        q = repeat.solve(session, point.arm, q, target, within=5e-5)
    away = np.asarray(station.now)[:3, :3] @ np.asarray(point.away)
    beyond = float(point.do.get("beyond_mm") or 0.0) / 1000.0
    force = point.do.get("push_n")
    if force is not None and beyond <= 0.0:
        beyond = 0.004
    press = float(point.do.get("press_mm") or 0.0) / 1000.0
    if press > 0.0:
        beyond = min(press, PRESS_MOST_M)
    return repeat.Goal(
        q,
        away,
        np.asarray(point.offset, np.float64),
        float(point.standoff),
        float(point.speed),
        beyond,
        None if force is None else float(force),
        press > 0.0,
    )


# -- patterns ----------------------------------------------------------------------------


def _between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The rotation ``share`` of the way from ``a`` to ``b``."""
    from ..kinematics.arm_ik import exp_rotation, rotation_vector  # noqa: PLC0415

    return exp_rotation(rotation_vector(b @ a.T) * share) @ a


def grid(
    session: Any,
    station: Station,
    name: str,
    corners: list[Point],
    counts: tuple[int, ...],
) -> list[Point]:
    """``name``'s points: a row of ``counts[0]`` between two corners, or a grid
    of ``counts[0]`` by ``counts[1]`` from three (the first, the end of its
    first row, the end of its first column). The corners stay what was taught."""
    if len(corners) != len(counts) + 1 or not 1 <= len(counts) <= 2:
        raise AgentError("A row takes 2 taught corners and a count, a grid 3 and two.")
    if any(c < 2 for c in counts) or math.prod(counts) > MAX_PATTERN:
        raise AgentError(
            f"A row or column has at least 2 points, a pattern at most {MAX_PATTERN}."
        )
    first = corners[0]
    if any(c.arm != first.arm or c.tool != first.tool for c in corners):
        raise AgentError("Teach all corners with the same arm and the same tool.")
    tips = [np.asarray(c.tip) for c in corners]
    steps = [(t[:3, 3] - tips[0][:3, 3]) / (n - 1) for t, n in zip(tips[1:], counts)]
    if min(float(np.linalg.norm(s)) for s in steps) < 5e-4:
        raise AgentError("Two corners are in the same place. Teach them again.")
    rows = counts[1] if len(counts) == 2 else 1
    out: list[Point] = []
    for j in range(rows):
        for i in range(counts[0]):
            share = [i / (counts[0] - 1), j / (rows - 1) if rows > 1 else 0.0]
            tip = tips[0].copy()
            tip[:3, 3] = tips[0][:3, 3] + i * steps[0]
            tip[:3, :3] = _between(tips[0][:3, :3], tips[1][:3, :3], share[0])
            if rows > 1:
                tip[:3, 3] += j * steps[1]
                turn = _between(tips[0][:3, :3], tips[2][:3, :3], share[1])
                tip[:3, :3] = turn @ tips[0][:3, :3].T @ tip[:3, :3]
            taught = {(0, 0): 0, (counts[0] - 1, 0): 1, (0, rows - 1): 2}.get((i, j))
            number = j * counts[0] + i + 1
            near = (
                corners[taught]
                if taught is not None and taught < len(corners)
                else None
            )
            if near is not None:
                point = _copy(near, name=f"{name} {number}", group=name)
            else:
                weight = np.array([1.0 - share[0] - share[1], share[0], share[1]])
                weight = np.clip(weight, 0.0, None)[: len(corners)]
                weight /= weight.sum()
                point = moved_point(
                    session, station, corners[int(np.argmax(weight))], tip,
                    name=f"{name} {number}", group=name,
                )  # fmt: skip
                point.offset = _list(
                    sum(w * np.asarray(c.offset) for w, c in zip(weight, corners))
                )
                point.sigma_mm = float(
                    math.hypot(
                        math.sqrt(sum((w * c.sigma_mm) ** 2 for w, c in zip(weight, corners))),
                        TAUGHT_MM["pattern"],
                    )
                )  # fmt: skip
            out.append(point)
    return out


def _copy(point: Point, **changes: Any) -> Point:
    data = asdict(point)
    data.update(changes)
    return _load(Point, data)


def moved_point(
    session: Any, station: Station, point: Point, tip: np.ndarray, **changes: Any
) -> Point:
    """``point`` with its gripper at ``tip`` (station frame) instead, in the
    same posture. The joints are for where the station was taught."""
    target = np.asarray(station.frame) @ tip
    q = repeat.solve(session, point.arm, np.asarray(point.q), target, within=5e-5)
    end = point.end
    if end is not None:
        end = _list(tip @ np.linalg.inv(np.asarray(point.tip)) @ np.asarray(end))
    return _copy(
        point, tip=_list(tip), q=_list(q), end=end, how="pattern", look=None, **changes
    )


def copies(
    session: Any,
    station: Station,
    points: list[Point],
    corners: list[Point],
    counts: tuple[int, ...],
) -> list[Point]:
    """``points`` (all on part 1) on every part of a row or grid of identical
    parts. ``corners`` are one and the same place on the first part, on the last
    part of the first row and, for a grid, on the first part of the last row."""
    if len(corners) != len(counts) + 1:
        raise AgentError(
            "Give the same place on the first and the last part (and, for a grid, "
            "on the first part of the last row), and how many parts there are."
        )
    total = math.prod(counts)
    if total * len(points) > MAX_PATTERN or any(c < 1 for c in counts) or total < 2:
        raise AgentError(f"Between 2 parts and {MAX_PATTERN} points in all.")
    tips = [np.asarray(c.tip) for c in corners]
    steps = [
        (t[:3, 3] - tips[0][:3, 3]) / max(1, n - 1) for t, n in zip(tips[1:], counts)
    ]
    station.parts = {"count": list(counts), "steps": [_list(s) for s in steps]}
    out = []
    for k in range(total):
        i, j = k % counts[0], k // counts[0]
        shift = i * steps[0] + (j * steps[1] if len(steps) > 1 else 0.0)
        for point in points:
            if k == 0:
                out.append(_copy(point, part=1))
                continue
            tip = np.asarray(point.tip).copy()
            tip[:3, 3] += shift
            new = moved_point(session, station, point, tip, part=k + 1)
            new.sigma_mm = math.hypot(point.sigma_mm, TAUGHT_MM["pattern"])
            out.append(new)
    return out


def summary(station: Station, *, why: str | None = None) -> dict[str, Any]:
    """A station in a few lines, for the agent."""
    seen: dict[str, dict[str, Any]] = {}
    for p in station.points:
        name = p.group or p.name
        line = seen.setdefault(
            name, {"arm": p.arm, "tolerance_mm": p.tolerance_mm, "points": 0}
        )
        line["points"] += 1
        if p.tool:
            line["tool"] = p.tool
        if p.do:
            line["do"] = p.do
    for line in seen.values():
        if line["points"] == 1:
            del line["points"]
    out: dict[str, Any] = {"station": station.name, "points": seen}
    if station.about:
        out["about"] = station.about
    if station.parts:
        out["parts"] = math.prod(station.parts["count"])
    if station.markers:
        out["markers"] = sorted(station.markers)
    if why is not None:
        out["find_first"] = f"Call find_station before you use it: {why}."
    return out
