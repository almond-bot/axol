"""The task's workspace: where the things the agent works with are.

A ``survey`` (:mod:`.flow`) finds the task's objects and containers once,
from the head camera with the arms out of the way, and keeps each here by
name. Every later step (``pick_item``, ``place_in``, ``pick`` and ``line_up``
with an item) works from the kept position, so the head camera doesn't have
to see the desk again and the arms don't go to rest between picks.

**An item** is its place and what a pick needs: the middle of its top, its
size, the two points its fingers close on, the camera and time it was seen,
and its status (``on desk``, ``held``, ``placed in <container>``,
``missing``). **A container** is an item with an opening: its middle at the
rim, its size, how high the rim stands, and, after the first place into it,
the pose the arm dropped from.

**Frames.** Points are kept twice: in the torso frame as they were seen (to
read), and in the 3D scene's frame (to use). The scene's frame stays with
the room while the lift and base move, so a kept point is turned back into
the torso frame as it is now with ``T_torso_scene``. When the scene starts
over its frame starts over too: every item is then only a hint, and the
tools ask for a new survey.

**Setups.** Everything the agent keeps is stamped with the setup it was
learned on (:func:`stamp`): the robot's model, gripper and wrist camera, the
lift's height and, on a robot found on its map, where the base stood.
:func:`differs` says why a kept entry no longer holds as a fact.

Everything lives in one JSON file in the agent's folder
(``workspace.json``), so a task goes on after a new message, and a file
that can't be read counts as an empty workspace.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .robot import AgentError

_logger = logging.getLogger(__name__)

ON_DESK = "on desk"
HELD = "held"
MISSING = "missing"
# Most items one workspace keeps.
MAX_ITEMS = 40
# The base counts as moved when it stands this far (m) or is turned this far
# (degrees) from where an entry was learned.
BASE_MOVED_M = 0.03
BASE_TURNED_DEG = 3.0
# A container's walls as keep-out points: this far apart (m), and the walls
# taken to be this thick (m) when the opening is sized from the outside.
WALL_STEP_M = 0.01
WALL_M = 0.005


def placed_in(container: str) -> str:
    return f"placed in {container}"


@dataclass
class Item:
    """One thing in the workspace (see the module docs). Lengths in metres."""

    name: str
    kind: str = "item"
    """``item`` or ``container``."""
    words: str = ""
    """The words that find it."""
    what: str = ""
    """What kind of thing it is, in words a vision model knows ("screw"):
    without the place or number its name may have ("left screw 2")."""
    looks: str = ""
    """What it looks like: colour, material and shape ("black metal part").
    A trade name often means nothing to a vision model, its look does."""
    phrase: str = ""
    """The phrase that found it last, asked for first the next time."""
    look: list[float] | None = None
    """How it differs from what is round it, as the survey's camera saw it
    (``servo/things.py``'s ``look_of``)."""
    middle: list[float] | None = None
    """Its own middle in the scene frame, when ``scene`` is where the
    agent's finger points were on it instead."""
    sized: bool = False
    """Whether ``width`` and ``length`` are the whole thing's, for an item
    whose grasp line the agent chose."""
    aim: list[float] | None = None
    """The aim error in its position, when a wrist camera placed it (scene
    frame, m; see :mod:`.sight`)."""
    scene: list[float] = field(default_factory=list)
    """The middle of its top (a container: of its opening, at the rim), in
    the scene frame."""
    torso: list[float] = field(default_factory=list)
    """The same point in the torso frame when it was seen."""
    width: float = 0.0
    """Across its narrow side (a container: its opening's short side)."""
    length: float = 0.0
    height: float = 0.0
    """How far its top (a container: its rim) is above what it stands on."""
    grasp: list[list[float]] | None = None
    """The two points the fingers close on, scene frame; None for a container."""
    grasp_by: str = "finder"
    """Who chose the grasp line: ``finder`` or ``agent`` (its own pixels)."""
    camera: str = ""
    seen: float = 0.0
    epoch: int | None = None
    """The scene epoch its points are in."""
    status: str = ON_DESK
    arm: str | None = None
    """The arm on its side (an item that is held: the arm that holds it)."""
    refined: bool = False
    """Whether a wrist camera placed it since the survey."""
    setup: dict[str, Any] = field(default_factory=dict)
    axes: list[list[float]] | None = None
    """A container's opening: its two half sides as scene-frame vectors."""
    drop: dict[str, Any] | None = None
    """A container's drop pose once a place worked: the saved pose's name,
    the arm, and the gripper's place above the opening (scene frame)."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Item | None:
        known = {f.name for f in fields(cls)}
        try:
            item = cls(**{k: v for k, v in data.items() if k in known})
        except TypeError:
            return None
        if not isinstance(item.name, str) or len(item.scene) != 3:
            return None
        return item

    @property
    def is_container(self) -> bool:
        return self.kind == "container"


# Words that say where or which one, not what: a name's, not a kind's.
_PLACE_WORDS = frozenset(
    "the a an this that one two three four five six first second third fourth "
    "last other another left right upper lower top bottom middle center centre "
    "central far near nearest farthest furthest closest front back rear inner "
    "outer leftmost rightmost remaining loose single".split()
)
# Words that start a place ("black resistor on the desk").
_PLACE_STARTS = frozenset(
    "on in at to of by next under below above behind beside between from near "
    "inside outside with without".split()
)


def kind_name(text: str) -> str:
    """What ``text`` names, without its place or number: "right screw 2" is
    a "screw", "black resistor on desk to the right" a "black resistor"."""
    kept: list[str] = []
    for word in str(text).replace(",", " ").split():
        bare = word.strip(".;:()[]#").lower()
        if kept and bare in _PLACE_STARTS:
            break
        if not bare or bare in _PLACE_WORDS or bare.strip("#").isdigit():
            continue
        kept.append(bare)
    return " ".join(kept) or " ".join(str(text).split())


def kind_of(item: Item) -> str:
    """The words for ``item``'s kind: what the survey was told, else from
    its words or name."""
    return item.what or kind_name(item.words or item.name)


# What finds most small parts when nothing more exact does.
ANY_PART = "small object"
# The most words a look is asked for in.
LOOKS_WORDS = 4


def _short(looks: str) -> str:
    """``looks`` in at most :data:`LOOKS_WORDS` words (:func:`phrases`)."""
    words = looks.lower().replace(",", " ").split()
    if len(words) <= LOOKS_WORDS:
        return " ".join(words)
    # What follows "with" or "and" are its details.
    ends = [words.index(w) for w in ("with", "and", "on", "in", "of") if w in words]
    head = words[: min(ends)] if ends and min(ends) > 0 else words
    return " ".join([head[0], *head[1:][-2:]])


def phrases(item: Item, others: Iterable[Item] = ()) -> tuple[str, ...]:
    """What to ask a vision model for to find ``item``, in order: the
    phrase that worked for it (or for one of ``others`` of its kind), its
    kind, what it looks like, then :data:`ANY_PART`. A long description
    finds nothing ("black ribbed rectangular metal part with wire ends"), so
    one over :data:`LOOKS_WORDS` words is cut to its first word and the
    thing it says it is ("black metal part")."""
    kind = kind_of(item)
    worked = [item.phrase, *(o.phrase for o in others if kind_of(o) == kind)]
    looks = _short(item.looks)
    order = [next((p for p in worked if p), ""), kind, looks, ANY_PART]
    out: list[str] = []
    for phrase in order:
        phrase = " ".join(phrase.lower().split())
        if phrase and phrase not in out:
            out.append(phrase)
    return tuple(out)


def _key(name: str) -> str:
    return " ".join(str(name).lower().split())


class Workspace:
    """The items of the task at hand, kept in ``path`` (module docs).
    Reading never raises; a name that isn't there raises
    :class:`~.robot.AgentError` with the names that are."""

    def __init__(self, path: Path, *, clock: Any = time.time) -> None:
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.RLock()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {"task": "", "items": []}
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            return {"task": "", "items": []}
        return data

    def _write(self, task: str, items: list[Item]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(
            json.dumps({"task": task, "items": [asdict(i) for i in items]}, indent=1)
        )
        os.replace(tmp, self.path)

    @property
    def task(self) -> str:
        with self._lock:
            return str(self._read().get("task") or "")

    def items(self) -> list[Item]:
        with self._lock:
            found = [
                Item.from_dict(d) for d in self._read()["items"] if isinstance(d, dict)
            ]
        return [i for i in found if i is not None]

    def clear(self, task: str = "") -> None:
        with self._lock:
            self._write(task, [])

    def find(self, name: str) -> Item | None:
        """The item called ``name``, or the only one whose name has all of
        its words; None when there is none or more than one."""
        key = _key(name)
        items = self.items()
        for item in items:
            if _key(item.name) == key:
                return item
        words = key.split()
        close = [i for i in items if words and all(w in _key(i.name) for w in words)]
        return close[0] if len(close) == 1 else None

    def get(self, name: str) -> Item:
        item = self.find(name)
        if item is None:
            names = ", ".join(i.name for i in self.items())
            if not names:
                raise AgentError(
                    "The workspace is empty. Call survey first to find the "
                    "task's objects and containers."
                )
            raise AgentError(f"No item called {name!r}. Items: {names}.")
        return item

    def put(self, item: Item, *, task: str | None = None) -> Item:
        """Keep ``item``, replacing the one of that name."""
        with self._lock:
            items = self.items()
            same = [n for n, i in enumerate(items) if _key(i.name) == _key(item.name)]
            if same:
                items[same[0]] = item
            elif len(items) >= MAX_ITEMS:
                raise AgentError(
                    f"The workspace keeps at most {MAX_ITEMS} items. Survey "
                    "again with fresh true to start over."
                )
            else:
                items.append(item)
            self._write(self.task if task is None else task, items)
        return item

    def update(self, name: str, **changes: Any) -> Item:
        with self._lock:
            item = self.get(name)
            for key, value in changes.items():
                setattr(item, key, value)
            return self.put(item)

    def update_if(self, name: str, was: str, /, **changes: Any) -> Item | None:
        """:meth:`update`, only while ``name``'s status still is ``was``: what a
        camera showed a moment ago doesn't overwrite what a tool did since.
        The item, or None when it has another status or is gone."""
        with self._lock:
            item = self.find(name)
            if item is None or item.status != was:
                return None
            return self.update(item.name, **changes)

    def held_by(self, arm: str) -> Item | None:
        for item in self.items():
            if item.status == HELD and item.arm == arm:
                return item
        return None

    def unique_name(self, wanted: str) -> str:
        """``wanted``, or it with the next free number."""
        taken = {_key(i.name) for i in self.items()}
        if _key(wanted) not in taken:
            return wanted
        n = 2
        while _key(f"{wanted} {n}") in taken:
            n += 1
        return f"{wanted} {n}"


# -- frames ---------------------------------------------------------------------------


def to_torso(T_torso_scene: np.ndarray, point: Any) -> np.ndarray:
    T = np.asarray(T_torso_scene, np.float64)
    return T[:3, :3] @ np.asarray(point, np.float64) + T[:3, 3]


def to_scene(T_torso_scene: np.ndarray, point: Any) -> np.ndarray:
    T = np.linalg.inv(np.asarray(T_torso_scene, np.float64))
    return T[:3, :3] @ np.asarray(point, np.float64) + T[:3, 3]


def opening(item: Item, T_torso_scene: np.ndarray) -> dict[str, Any]:
    """A container's opening in the torso frame now: its middle at the rim,
    its two half sides as vectors, and the rim's height above the surface
    the container stands on."""
    T = np.asarray(T_torso_scene, np.float64)
    axes = item.axes or [[item.width / 2.0, 0.0, 0.0], [0.0, item.length / 2.0, 0.0]]
    u, v = (T[:3, :3] @ np.asarray(a, np.float64) for a in axes)
    return {
        "centre": to_torso(T, item.scene),
        "u": u,
        "v": v,
        "rim": float(item.height),
    }


def inside(
    item: Item, T_torso_scene: np.ndarray, point: Any, slack: float = 0.0
) -> bool:
    """Whether torso-frame ``point`` is over a container's opening."""
    box = opening(item, T_torso_scene)
    r = np.asarray(point, np.float64) - box["centre"]
    for half in (box["u"], box["v"]):
        size = float(np.linalg.norm(half))
        if size < 1e-6 or abs(float(r @ half)) / size > size + slack:
            return False
    return True


def wall_points(item: Item, T_torso_scene: np.ndarray) -> np.ndarray:
    """A container's walls as torso-frame points, from the surface it
    stands on up to its rim: what the arm must plan round."""
    box = opening(item, T_torso_scene)
    centre, rim = box["centre"], max(0.0, box["rim"])
    points: list[np.ndarray] = []
    heights = np.arange(0.0, rim + 1e-9, WALL_STEP_M) if rim > 0 else np.array([0.0])
    for half, other in ((box["u"], box["v"]), (box["v"], box["u"])):
        size = float(np.linalg.norm(other))
        if size < 1e-6:
            continue
        grow = 1.0 + WALL_M / max(float(np.linalg.norm(half)), 1e-6)
        steps = max(2, int(math.ceil(2.0 * size / WALL_STEP_M)) + 1)
        for t in np.linspace(-1.0, 1.0, steps):
            for sign in (-1.0, 1.0):
                edge = centre + sign * half * grow + t * other
                for h in heights:
                    points.append(edge - np.array([0.0, 0.0, h]))
    return np.asarray(points, np.float64).reshape(-1, 3)


# -- setups ---------------------------------------------------------------------------


def stamp(tools: Any, base: tuple[float, float, float] | None = None) -> dict[str, Any]:
    """The setup something is learned on now (see the module docs)."""
    out: dict[str, Any] = {"setup": tools.camera_setup()}
    lift = None
    try:
        session = tools._session_fn()  # noqa: SLF001
        lift = None if session is None else session.lift_raised()
    except Exception:  # noqa: BLE001 - a stamp without the lift
        lift = None
    if lift is not None:
        out["lift"] = round(float(lift), 3)
    if base is not None:
        out["base"] = [round(float(v), 3) for v in base]
    return out


def differs(kept: Any, now: dict[str, Any]) -> str | None:
    """Why an entry stamped ``kept`` is only a hint on the setup ``now``, or
    None when it still holds."""
    if not isinstance(kept, dict) or not kept.get("setup"):
        return "it has no record of the setup it was learned on"
    if kept["setup"] != now.get("setup"):
        return "it was learned on another robot setup"
    was, at = kept.get("base"), now.get("base")
    if was is not None and at is None:
        return "the robot isn't found on the map now"
    if was is not None and at is not None:
        try:
            far = math.hypot(float(at[0]) - float(was[0]), float(at[1]) - float(was[1]))
            turned = abs(math.remainder(float(at[2]) - float(was[2]), 2 * math.pi))
        except (TypeError, ValueError, IndexError):
            return "it has no record of where the base stood"
        if far > BASE_MOVED_M or math.degrees(turned) > BASE_TURNED_DEG:
            return "the base has moved since"
    return None


def hint(kept: Any, now: dict[str, Any] | None) -> str:
    """What to add to an entry the agent reads: "" when it holds on the
    setup ``now``, else that it is a hint to verify, and why."""
    if now is None:
        return ""
    why = differs(kept, now)
    return "" if why is None else f" (a hint to verify: {why})"
