"""What the cameras show of the kept items, without asking the language model.

The workspace (:mod:`.workspace`) says where each item was when it was
surveyed. :class:`Sight` looks again, with the small vision model on the
robot (``servo/things.py``), and says where it is now. Nothing here moves
the robot. An answer may make a move stop, aim again within its own limits,
or go into a result.

**In the wrist camera** (:meth:`Sight.find`). Everything on the desk in
view is matched with every kept item at once (:mod:`.match`), so the item
is told from others like it by how they lie, however far the arm's aim is
off. The common shift is that arm's aim error. It is kept
(:meth:`Sight.aim`) and corrects the arm's next line-ups.

**Checks.** Each returns a :class:`Check`: ``yes``, ``no`` or ``unsure``,
why, and the image it was read from with what it found marked.

- :meth:`Sight.between_fingers`: whether an arm holds an item.
- :meth:`Sight.still_on_desk`: whether an item is where it was kept.
- :meth:`Sight.inside`: whether an item is in a container.
- :meth:`Sight.changes`: what is different on the desk since the survey.

A check says ``yes`` or ``no`` only for what an image shows. A view an arm
hides, or that shows too little, is ``unsure``.

**While a task runs** (:meth:`Sight.start` to :meth:`Sight.stop`) a thread
reads the head camera up to :data:`WATCH_HZ` times a second, when nothing
else uses the model, and keeps the workspace's statuses right. A change
counts after :data:`AGREE` looks in a row, over :data:`AGREE_S`, that show
it. It skips what an arm is
near, and every look while the lift or the base moves.
:meth:`Sight.line` is the workspace in one line, for a tool's result.

**Frames.** The survey's camera and each arm place things a few centimetres
apart. An item keeps the position of the camera that saw it last
(``Item.camera``); :meth:`Sight.correction` and :meth:`Sight.as_surveyed`
turn one into another with the arms' aim errors.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..servo.things import Thing, ThingsRequest
from . import workspace as ws
from .grasp import quat_axes
from .match import SURE_WORDS, TOLERANCE_M, Kept, Layout, alike, layouts, match, strays
from .robot import (
    ALIGN_MAX_M,
    PICK_WRIST_SLOTS,
    STOPPED,
    AgentError,
    Look,
    RobotTools,
    _cm,
    _depth_at,
    encode_jpeg,
    gripper_shape,
)
from .workspace import HELD, MISSING, ON_DESK, Item, Workspace

_logger = logging.getLogger(__name__)

UP = np.array([0.0, 0.0, 1.0])
# How often the head camera is read while a task runs (Hz) at most, and how
# long the watch rests after a look, in looks: a model that takes 250 to 400
# ms a frame is at work a quarter of the time, and the rest is for the arms'
# own looks, the depth cameras and the 3D scene.
WATCH_HZ = 2.0
WATCH_REST = 3.0
# Looks in a row, over this long (s), that make a change.
AGREE = 2
AGREE_S = 1.0
# Two looks at an item that moved agree within this (m).
AGREE_M = 0.01
# The head camera doesn't see an item when its depth there is this much
# nearer than the item (m): an arm is in between.
HIDDEN_M = 0.04
# The watch leaves items this close to a gripper alone (m, across).
NEAR_ARM_M = 0.12
# Two looks through the head camera place a thing this close together (m):
# the survey's own error, and a centimetre for the lift.
HEAD_SHIFT_M = 0.02
# An item that moved is looked for this far from where it was (m), and has
# moved when it is at least this far from there.
MOVED_FAR_M = 0.15
# In a wrist camera, at a pick, only this far (m): a gripper's nudge.
NUDGED_M = 0.05
MOVED_M = 0.015
CONTAINER_MOVED_M = 0.02
# The torso moving this far in the scene between two looks is a lift or
# base move (m, rad).
STILL_M = 0.004
STILL_RAD = 0.004
# What a gripper holds is this close to the point between its fingertips
# (m): across, and past them or behind them along the fingers.
HELD_ACROSS_M = 0.03
HELD_AHEAD_M = 0.05
# Its middle is at most this far outside the jaws (m).
BETWEEN_M = 0.004
# After a close, a thing this close to where the item lay (m) is the item.
SAME_PLACE_M = 0.01
# A gripper is off the desk with its fingertips this far above where the
# item lay (m).
LIFTED_M = 0.04
# A held thing smaller than this can be a part of the fingers (m).
SURE_LENGTH_M = 0.025
# The margin (pixels, a share of the image's width) inside which an item is
# taken to be in view.
EDGE_SHARE = 0.03
# The way in with the wrist camera following (WristTrack): how far the
# fingertips go from one look to the next (m), between these speeds (m/s),
# what a look takes before one was timed (s), how long without a good one
# the arm goes on (s), how long it then waits for one (s) and how often, and
# how far above the item the fingers begin to hide it (m).
PACE_M = 0.015
PACE_MIN_M_S = 0.01
PACE_MAX_M_S = 0.10
PERIOD_S = 0.4
LATE_S = 0.8
WAIT_S = 3.0
WAITS_MAX = 2
HIDES_M = 0.04
# Most kinds one look asks for in words.
KINDS_MAX = 3
# Around what is looked for in the head camera (m).
REGION_M = 0.06


@dataclass
class Check:
    """One answer: ``yes``, ``no`` or ``unsure``, why (one sentence), and
    the image it was read from (JPEG), when there is one."""

    answer: str
    why: str
    image: bytes | None = None

    @property
    def yes(self) -> bool:
        return self.answer == "yes"

    @property
    def no(self) -> bool:
        return self.answer == "no"

    def result(self) -> dict[str, str]:
        """What to add to a tool's result."""
        return {"seen": self.answer, "why": self.why}


@dataclass
class Found:
    """A kept item in a wrist camera's image (:meth:`Sight.find`)."""

    thing: Thing
    point: np.ndarray
    """Where to pick it: the middle of its top, or where the agent's own
    finger points were on it (torso frame, m)."""
    shift: np.ndarray
    """The arm's aim error (torso frame, m)."""
    look: Look
    others: int
    """How many other kept items the image shows where this one's place
    puts them."""


@dataclass
class Changes:
    """What is different on the desk (:meth:`Sight.changes`)."""

    seen: list[str] = field(default_factory=list)
    """Items where they were kept."""
    gone: list[str] = field(default_factory=list)
    moved: dict[str, np.ndarray] = field(default_factory=dict)
    """Items and containers that are somewhere else now: how far (torso
    frame, m)."""
    hidden: list[str] = field(default_factory=list)
    """What this look couldn't see."""
    new: int = 0
    """Things like the kept items that no item accounts for."""


def of(tools: RobotTools, space: Workspace) -> Sight:
    """The one :class:`Sight` of ``tools`` and ``space``."""
    sight = getattr(tools, "_sight", None)
    if sight is None or sight.space is not space:
        if sight is not None:
            sight.stop()
        sight = Sight(tools, space)
        with contextlib.suppress(AttributeError):  # a stand-in in tests
            tools._sight = sight  # type: ignore[attr-defined]  # noqa: SLF001
    return sight


def _marked(look: Look, boxes: list[list[float]]) -> bytes:
    """``look``'s image with ``boxes`` (the camera image's pixels) drawn."""
    from .perceive import _box, _shown_box  # noqa: PLC0415

    rgb = look.rgb
    for box in boxes:
        rgb = _box(rgb, _shown_box(look, box))
    return encode_jpeg(rgb)


def _agree(a: tuple[str, np.ndarray | None], b: tuple[str, np.ndarray | None]) -> bool:
    """Whether two looks say the same of an item."""
    if a[0] != b[0] or a[1] is None or b[1] is None:
        return a[0] == b[0]
    return float(np.linalg.norm(a[1] - b[1])) <= AGREE_M


def _level(v: Any) -> np.ndarray:
    p = np.array(v, np.float64)
    p[2] = 0.0
    return p


class Sight:
    """The kept items as the cameras show them now (see the module docs)."""

    def __init__(
        self,
        tools: RobotTools,
        space: Workspace,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tools = tools
        self.space = space
        self._clock = clock
        self._aims: dict[str, tuple[Any, np.ndarray]] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._halt = threading.Event()
        self._votes: dict[str, list[tuple[float, str, np.ndarray | None]]] = {}
        self._T: np.ndarray | None = None
        self._last: tuple[float, Changes] | None = None
        # What a check read from an image, by item, for the line.
        self._notes: dict[str, str] = {}

    # -- the model ----------------------------------------------------------------------

    def unavailable(self) -> str | None:
        """Why nothing can be found by sight on this robot, or None."""
        servo = getattr(self.tools, "_servo", None)
        if servo is None or not hasattr(servo, "things"):
            return "This robot has no vision model."
        return servo.unavailable(sim=self._sim())

    def status(self) -> dict[str, Any]:
        """The vision model for the chat's status (``servo/runner.py``)."""
        servo = getattr(self.tools, "_servo", None)
        if self.unavailable() is not None or not hasattr(servo, "status"):
            return {"model": None, "running": None}
        return servo.status(sim=self._sim())

    def _sim(self) -> bool:
        return not self.tools._on_hardware()  # noqa: SLF001

    def _see(
        self, msg: bytes, T: np.ndarray, request: ThingsRequest, background: bool
    ) -> list[Thing] | None:
        """The things one scene cloud's frame shows; None when the model is
        busy and this look can wait. Raises :class:`AgentError`."""
        from ..servo.sources import packet_of  # noqa: PLC0415

        packet = packet_of(msg, T)
        if packet is None:
            raise AgentError("The camera image couldn't be read. Look again.")
        stop = self._halt if background else self.tools._stop  # noqa: SLF001
        try:
            return self.tools._servo.things(  # noqa: SLF001
                packet,
                request,
                sim=self._sim(),
                background=background,
                stopped=stop.is_set,
            )
        except RuntimeError as exc:
            if "Stopped" in str(exc):
                raise AgentError(STOPPED) from None
            raise AgentError(str(exc)) from None

    # -- frames -----------------------------------------------------------------------

    def _setup(self) -> Any:
        return getattr(self.tools._scene, "epoch", None)  # noqa: SLF001

    def _torso(self) -> np.ndarray:
        T = self.tools._torso_now()  # noqa: SLF001
        if T is None:
            raise AgentError(
                "The 3D scene isn't running. Ask the operator to show it in Teleop."
            )
        return T

    def aim(self, arm: str) -> np.ndarray | None:
        """``arm``'s aim error, as its wrist camera last measured it (torso
        frame, m, level): where the arm finds things, less where the survey
        put them. None before it has looked, or in a new scene."""
        with self._lock:
            kept = self._aims.get(arm)
        return None if kept is None or kept[0] != self._setup() else kept[1].copy()

    def _measured(self, arm: str, shift: np.ndarray) -> None:
        with self._lock:
            self._aims[arm] = (self._setup(), _level(shift))

    @staticmethod
    def _seen_from(item: Item, T: np.ndarray) -> np.ndarray:
        """The aim error in ``item``'s kept position: the arm's whose wrist
        camera placed it, or none (torso frame now)."""
        if not item.refined or not item.aim:
            return np.zeros(3)
        return np.asarray(T)[:3, :3] @ np.asarray(item.aim, np.float64)

    def as_surveyed(self, item: Item, T: np.ndarray) -> np.ndarray:
        """Where ``item``'s middle is as the survey's camera places it
        (torso frame now, m)."""
        return ws.to_torso(T, item.middle or item.scene) - self._seen_from(item, T)

    def correction(
        self, item: Item, arm: str, learned: np.ndarray | None
    ) -> np.ndarray | None:
        """What to add to ``item``'s kept position to line ``arm`` up on
        it (torso frame, m, at most :data:`~.robot.ALIGN_MAX_M`), or None.
        ``learned`` is the correction from earlier picks, used until this
        arm has looked itself."""
        if item.refined and item.camera == f"{arm}_arm":
            return None
        aim = self.aim(arm)
        if aim is None:
            aim = None if learned is None else np.asarray(learned, np.float64)
        was = self._seen_from(item, self._torso())
        if aim is None:
            return None if not was.any() else -was
        by = aim - was
        far = float(np.linalg.norm(by))
        if far < 1e-4:
            return None
        return by * min(1.0, ALIGN_MAX_M / far)

    # -- what is looked for -------------------------------------------------------------

    def _kept(self, item: Item, T: np.ndarray) -> Kept:
        sized = item.sized or item.grasp_by == "finder"
        return Kept(
            name=item.name,
            at=self.as_surveyed(item, T),
            width=item.width if sized else 0.0,
            length=item.length if sized else 0.0,
            look=item.look,
            phrases=ws.phrases(item),
        )

    def _items(self, *statuses: str) -> list[Item]:
        epoch = self._setup()
        return [
            i
            for i in self.space.items()
            if not i.is_container
            and (not statuses or i.status in statuses)
            and (i.epoch is None or epoch is None or i.epoch == epoch)
        ]

    def _containers(self) -> list[Item]:
        epoch = self._setup()
        return [
            i
            for i in self.space.items()
            if i.is_container and (i.epoch is None or epoch is None or i.epoch == epoch)
        ]

    def _request(
        self,
        look: Look,
        kept: Sequence[Kept],
        shift: np.ndarray,
        *,
        low: float = 0.03,
        high: float = 0.05,
        **more: Any,
    ) -> ThingsRequest:
        """What to ask of ``look``'s frame to find ``kept``: their sizes,
        heights and where they are expected."""
        tops = [float(k.at[2]) for k in kept]
        points = []
        for k in kept:
            at = self.tools.project(look, np.asarray(k.at) + shift)
            if at is not None:
                points.append(self.tools._prompt_pixels(look, *at))  # noqa: SLF001
        more.setdefault("heights", (min(tops) - low, max(tops) + high))
        return ThingsRequest(
            sizes=tuple((k.width, k.length) for k in kept),
            points=tuple(points),
            **more,
        )

    def _in_view(self, look: Look) -> Callable[[np.ndarray], bool]:
        """Whether a torso-frame point shows in ``look``, clear of the
        image's edge and of anything in front of it (the fingers, an arm)."""
        T = self._torso()
        M = np.linalg.inv(look.T_scene_cam) @ np.linalg.inv(T)
        sw, sh = look.shown
        edge = EDGE_SHARE * sw

        def shows(p: np.ndarray) -> bool:
            at = self.tools.project(look, p)
            if at is None:
                return False
            if not (edge <= at[0] < sw - edge and edge <= at[1] < sh - edge):
                return False
            c = M[:3, :3] @ np.asarray(p, np.float64) + M[:3, 3]
            z = _depth_at(look, c)
            return z is None or z > float(c[2]) - HIDDEN_M

        return shows

    def _boxed(self, T: np.ndarray) -> Callable[[Thing, np.ndarray], bool]:
        """Whether a thing is in a kept container, when what the camera
        sees is ``shift`` from where the survey put it."""
        boxes = self._containers()

        def inside(thing: Thing, shift: np.ndarray) -> bool:
            p = np.asarray(thing.top) - np.r_[shift, 0.0]
            return any(ws.inside(b, T, p) for b in boxes)

        return inside

    # -- the wrist camera ----------------------------------------------------------------

    def _words(self, first: Item, items: Sequence[Item], depth: int) -> tuple[str, ...]:
        """What to ask the model for to find ``items`` in one image: the
        first ``depth`` phrases (:func:`~.workspace.phrases`) of each kind,
        ``first``'s kind first, at most :data:`KINDS_MAX` kinds."""
        kinds: dict[str, Item] = {ws.kind_of(first): first}
        for item in items:
            kinds.setdefault(ws.kind_of(item), item)
        out: list[str] = []
        for item in list(kinds.values())[:KINDS_MAX]:
            for phrase in ws.phrases(item, items)[:depth]:
                if phrase not in out:
                    out.append(phrase)
        return tuple(out)

    def _worked(self, name: str, thing: Thing) -> None:
        """Remember the phrase that found ``name`` most surely."""
        item = self.space.find(name)
        if item is None:
            return
        mine = [(thing.words.get(p, 0.0), p) for p in ws.phrases(item)]
        score, phrase = max(mine, default=(0.0, ""))
        if score >= SURE_WORDS and phrase not in ("", ws.ANY_PART, item.phrase):
            self.space.update_if(name, item.status, phrase=phrase)

    def find(self, arm: str, item: Item) -> tuple[Found | None, str]:
        """The kept ``item`` in ``arm``'s wrist image now, or None and why
        not. What the image shows of the other kept items goes into the
        workspace too, and the arm's aim error is kept."""
        self.tools._check()  # noqa: SLF001
        T = self._torso()
        items = self._items(ON_DESK)
        if not any(i.name == item.name for i in items):
            return None, "it isn't on the desk"
        kept = [self._kept(i, T) for i in items]
        prior = self._prior(arm)
        look, msg = self.tools._take_look(f"{arm}_arm")  # noqa: SLF001
        how = {
            "prior": prior,
            "in_view": self._in_view(look),
            "ignore": self._boxed(T),
        }
        # One frame, asked three times at most: for the phrase that should
        # find each kind and at the pixels where the items should be, then
        # for the next phrases too, then for any small part and at pixels
        # all over the desk. The model encodes the frame once for all of it,
        # and a phrase costs it a quarter of that.
        why = "it shows nothing like it"
        for depth, grid in ((1, False), (3, False), (4, True)):
            request = self._request(
                look, kept, prior, words=self._words(item, items, depth), grid=grid
            )
            things = self._see(msg, T, request, False) or []
            best = match(kept, things, item.name, **how)
            if best.thing is not None and best.layout is not None and best.sure:
                thing = things[best.thing]
                off = float(np.linalg.norm(best.layout.shift - prior[:2]))
                said = max(thing.words.values(), default=0.0)
                if grid or said >= SURE_WORDS or off <= TOLERANCE_M:
                    return self._keep(arm, item, look, things, best.layout), ""
            why = best.why or why
            if grid and best.thing is None and best.sure:
                # The others are where they should be and it isn't: pushed
                # a little, or gone.
                mine = [k for k in kept if k.name == item.name]
                went = strays(mine, things, best.layout, NUDGED_M)
                if best.layout is not None and item.name in went:
                    best.layout.pairs[item.name] = went[item.name]
                    return self._keep(arm, item, look, things, best.layout), ""
        return None, why

    def _prior(self, arm: str) -> np.ndarray:
        """``arm``'s aim error as far as it is known: as its camera last
        measured it, else as earlier picks needed it, else none."""
        aim = self.aim(arm)
        if aim is None:
            aim = self.tools.learned_offset(arm)
        return np.zeros(3) if aim is None else np.asarray(aim, np.float64)

    def _keep(
        self, arm: str, item: Item, look: Look, things: list[Thing], layout: Layout
    ) -> Found:
        """Keep what a wrist image showed: the aim error, and the place of
        every other item it shows whole. ``item`` itself is kept once the
        gripper is centred on it."""
        T = self._torso()
        shift = np.r_[layout.shift, 0.0]
        thing = things[layout.pairs[item.name]]
        self._measured(arm, shift)
        for name, k in layout.pairs.items():
            self._worked(name, things[k])
            if name != item.name and not things[k].cut:
                self.place(name, things[k], f"{arm}_arm", T)
        return Found(
            thing=thing,
            point=self._pick_point(item, thing, T),
            shift=shift,
            look=look,
            others=len(layout.pairs) - 1,
        )

    @staticmethod
    def _pick_point(item: Item, thing: Thing, T: np.ndarray) -> np.ndarray:
        """Where on ``thing`` the fingers go: its middle, or as far from it
        as the agent's own finger points were at the survey."""
        top = np.asarray(thing.top, np.float64)
        if item.middle is None:
            return top
        return top + _level(
            np.asarray(T)[:3, :3] @ (np.asarray(item.scene) - np.asarray(item.middle))
        )

    def place(self, name: str, thing: Thing, camera: str, T: np.ndarray) -> None:
        """Keep ``name`` where ``camera`` sees it as ``thing``. Its status
        stays. Never raises."""
        try:
            item = self.space.find(name)
            if item is None:
                return
            at = self._pick_point(item, thing, T)
            scene = ws.to_scene(T, at)
            by = scene - np.asarray(item.scene)
            changes: dict[str, Any] = {
                "scene": [float(v) for v in scene],
                "torso": [float(v) for v in at],
                "camera": camera,
                "seen": time.time(),
                "refined": camera in PICK_WRIST_SLOTS,
                "aim": None,
            }
            aim = self.aim(camera.split("_")[0])
            if changes["refined"] and aim is not None:
                R = np.asarray(T, np.float64)[:3, :3]
                changes["aim"] = [float(v) for v in R.T @ aim]
            if item.middle is not None:
                changes["middle"] = [float(v) for v in np.asarray(item.middle) + by]
            if item.grasp is not None:
                changes["grasp"] = [
                    [float(v) for v in np.asarray(p) + by] for p in item.grasp
                ]
            self.space.update_if(name, item.status, **changes)
        except (AgentError, OSError):
            _logger.warning("agent: keeping an item's place failed", exc_info=True)

    def follow(self, arm: str, item: Item, found: Found) -> WristTrack | None:
        """Follow ``item`` in ``arm``'s wrist camera from where
        :meth:`find` saw it, for the move that goes in. None when it can't."""
        from ..servo.sources import CloudSource  # noqa: PLC0415
        from ..servo.types import Prompt  # noqa: PLC0415

        servo = self.tools._servo  # noqa: SLF001
        if self.unavailable() is not None or not hasattr(servo, "follow"):
            return None
        source = CloudSource(self.tools._scene, f"{arm}_arm")  # noqa: SLF001
        packet = source.latest()
        if packet is None:
            return None
        prompt = Prompt(box=tuple(found.thing.box))  # type: ignore[arg-type]
        follow = servo.follow(source, packet, prompt, UP, sim=self._sim())
        if follow is None:
            return None
        top = float(np.asarray(found.thing.top)[2])

        def above() -> float:
            """How far the fingertips are above the item's top (m)."""
            tips = self._fingertips(arm)[0]
            return float(tips[2]) - top

        track = WristTrack(follow, above, clock=self.tools._clock)  # noqa: SLF001
        # The gripper goes in once the camera has the item.
        try:
            if track.ready(self.tools._sleep, self.tools._check):  # noqa: SLF001
                return track
        except AgentError:
            track.close()
            raise
        track.close()
        _logger.warning("agent: the wrist camera doesn't follow %s", item.name)
        return None

    def _fingertips(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """The point between ``arm``'s fingertips and the way back from them
        (torso frame)."""
        from ..constants import GRIPPER_TIP_OFFSET  # noqa: PLC0415

        session = self.tools._session()  # noqa: SLF001
        position, quaternion = self.tools._tip(session, arm)  # noqa: SLF001
        za = np.asarray(quat_axes(quaternion)[2], np.float64)
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        past = shape.reach_m - abs(GRIPPER_TIP_OFFSET[2])
        return np.asarray(position, np.float64) - za * past, za

    def _jaws(self, arm: str) -> tuple[np.ndarray, float]:
        """The line ``arm``'s jaws close along (torso frame) and half how
        far they are apart (m)."""
        session = self.tools._session()  # noqa: SLF001
        _, quaternion = self.tools._tip(session, arm)  # noqa: SLF001
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        gap = self.tools._opening_m(session, arm, shape)  # noqa: SLF001
        return np.asarray(quat_axes(quaternion)[0], np.float64), gap / 2.0

    # -- checks ---------------------------------------------------------------------------

    @staticmethod
    def _image(look: Look, things: Sequence[Thing]) -> bytes:
        return _marked(look, [t.box for t in things])

    def _checked(self, name: str, check: Check, note: str) -> Check:
        with self._lock:
            self._notes[name] = note if check.answer != "unsure" else ""
        return check

    def _guarded(self, work: Callable[[], Check]) -> Check:
        """``work``'s answer; a problem other than a stop is ``unsure``."""
        why = self.unavailable()
        if why is not None:
            return Check("unsure", why)
        try:
            return work()
        except AgentError as exc:
            if str(exc) == STOPPED:
                raise
            return Check("unsure", str(exc))
        except Exception as exc:  # noqa: BLE001 - a check never stops a tool
            _logger.warning("agent: a check by sight failed", exc_info=True)
            return Check("unsure", f"The check failed: {exc}")

    def between_fingers(self, arm: str, name: str) -> Check:
        """Whether ``arm``'s gripper has the kept item ``name`` between its
        fingers, from its wrist camera. Call it after a close, and again
        after the lift: only then does the desk under the item show."""
        return self._guarded(lambda: self._between(arm, self.space.get(name)))

    def _between(self, arm: str, item: Item) -> Check:
        tools = self.tools
        T = self._torso()
        tips, za = self._fingertips(arm)
        aim = self._prior(arm)
        mine = self._kept(item, T)
        desk = [self._kept(i, T) for i in self._items(ON_DESK) if i.name != item.name]
        lifted = float(tips[2]) > float(mine.at[2]) + LIFTED_M
        tools._wait_fresh(f"{arm}_arm")  # noqa: SLF001
        look, msg = tools._take_look(f"{arm}_arm")  # noqa: SLF001
        kept = [mine, *desk]
        low = min(float(k.at[2]) for k in kept) - 0.03
        request = self._request(
            look,
            kept,
            aim,
            heights=(low, float(tips[2]) + HELD_AHEAD_M),
            words=self._words(item, [item], 4),
        )
        things = self._see(msg, T, request, False) or []

        xa, half = self._jaws(arm)

        def held(thing: Thing) -> bool:
            if alike(mine, thing) is None:
                return False
            d = np.asarray(thing.top) - tips
            along = float(d @ za)
            # What the jaws hold has its middle between them. The fingers,
            # which a phrase such as "black metal part" also finds, don't.
            return (
                abs(along) <= HELD_AHEAD_M
                and abs(float(d @ xa)) <= half + BETWEEN_M
                and float(np.linalg.norm(d - za * along)) <= HELD_ACROSS_M
            )

        near = [t for t in things if lifted and held(t)]
        below = [
            t for t in things
            if t.top[2] <= max(float(k.at[2]) for k in kept) + 0.03 and t not in near
        ]  # fmt: skip
        on_desk = match(
            kept, below, item.name, prior=aim, in_view=self._in_view(look),
            ignore=self._boxed(T),
        )  # fmt: skip
        if on_desk.thing is not None and on_desk.sure:
            thing = below[on_desk.thing]
            top = np.asarray(thing.top)
            away = float(np.linalg.norm(_level(top - tips)))
            from_place = float(np.linalg.norm(_level(top - mine.at - aim)))
            if from_place > SAME_PLACE_M:
                # One like it that nobody surveyed, or this one pushed there.
                return self._checked(
                    item.name,
                    Check(
                        "unsure",
                        f"Can't tell whether the gripper has {item.name}: one "
                        f"like it lies {_cm(from_place)} cm from its place.",
                        self._image(look, [thing]),
                    ),
                    "",
                )
            if lifted or away > HELD_ACROSS_M:
                return self._checked(
                    item.name,
                    Check(
                        "no",
                        f"{item.name} is still on the desk.",
                        self._image(look, [thing]),
                    ),
                    "still on the desk",
                )
        empty = on_desk.thing is None and on_desk.sure
        if near:
            big = max(near, key=lambda t: t.length_m)
            if empty or big.length_m >= SURE_LENGTH_M:
                return self._checked(
                    item.name,
                    Check(
                        "yes",
                        f"{item.name} is between the fingers.",
                        self._image(look, [big]),
                    ),
                    "seen between the fingers",
                )
        why = (
            "its place on the desk is empty, but the image doesn't show it "
            "between the fingers"
            if empty
            else "the fingers are still down at the desk"
            if not lifted
            else "the image doesn't show it, and its place is out of view"
        )
        return self._checked(
            item.name,
            Check("unsure", f"Can't tell whether the gripper has {item.name}: {why}.",
                  self._image(look, near)),
            "",
        )  # fmt: skip

    def still_on_desk(self, name: str) -> Check:
        """Whether the kept item ``name`` lies where it was kept: from the
        head camera when nothing is in the way, else from a wrist camera
        that sees its place."""
        return self._guarded(lambda: self._on_desk(self.space.get(name)))

    def _on_desk(self, item: Item) -> Check:
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        cameras = self.tools.cameras()
        if HEAD_SLOT in cameras:
            others = [i for i in self._items(ON_DESK) if i.name != item.name]
            seen = self._through_head([item, *others], background=False)
            if seen is not None:
                look, changes, boxes = seen
                image = self._image(look, boxes)
                if item.name in changes.seen:
                    return Check("yes", f"{item.name} is where it was.", image)
                if item.name in changes.moved:
                    far = _cm(np.linalg.norm(changes.moved[item.name]))
                    return Check("no", f"{item.name} moved {far} cm.", image)
                if item.name in changes.gone:
                    return Check("no", f"{item.name} is gone from its place.", image)
        for arm in ("left", "right"):
            if f"{arm}_arm" not in cameras:
                continue
            T = self._torso()
            aim = self._prior(arm)
            look, msg = self.tools._take_look(f"{arm}_arm")  # noqa: SLF001
            kept = [self._kept(item, T)] + [
                self._kept(i, T) for i in self._items(ON_DESK) if i.name != item.name
            ]
            if not self._in_view(look)(kept[0].at + aim):
                continue
            things = self._see(msg, T, self._request(look, kept, aim), False) or []
            best = match(
                kept, things, item.name, prior=aim, in_view=self._in_view(look),
                ignore=self._boxed(T),
            )  # fmt: skip
            if best.sure and best.thing is not None:
                image = self._image(look, [things[best.thing]])
                return Check("yes", f"{item.name} is where it was.", image)
            if best.sure:
                return Check(
                    "no", f"{item.name} is gone from its place.", encode_jpeg(look.rgb)
                )
        return Check("unsure", f"No camera has a clear view of {item.name}'s place.")

    def inside(self, container: str, name: str, *, arm: str | None = None) -> Check:
        """Whether the kept item ``name`` is in the kept ``container``, from
        ``arm``'s wrist camera above the opening (the arm that let it go)
        or, without one, from the head camera."""
        return self._guarded(
            lambda: self._inside(self.space.get(container), self.space.get(name), arm)
        )

    def _inside(self, box: Item, item: Item, arm: str | None) -> Check:
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        T = self._torso()
        camera = HEAD_SLOT if arm is None else f"{arm}_arm"
        aim = np.zeros(3) if arm is None else self._prior(arm)
        self.tools._wait_fresh(camera)  # noqa: SLF001
        look, msg = self.tools._take_look(camera)  # noqa: SLF001
        centre = ws.to_torso(T, box.scene) + aim
        if not self._in_view(look)(centre):
            return Check("unsure", f"The {camera} camera doesn't show into {box.name}.")
        mine = self._kept(item, T)
        rim = float(centre[2])
        around = self._region(look, [(centre, max(box.width, box.length) / 2)])
        things = self._see(
            msg,
            T,
            ThingsRequest(
                sizes=((mine.width, mine.length),),
                region=around,
                words=self._words(item, [item], 4),
                heights=(rim - max(box.height, 0.02) - 0.03, rim + 0.01),
            ),
            False,
        )
        found = [
            t
            for t in things or []
            if alike(mine, t) is not None and ws.inside(box, T, np.asarray(t.top) - aim)
        ]
        before = 0
        for other in self._items(ws.placed_in(box.name)):
            if other.name == item.name:
                continue
            same = self._kept(other, T)
            before += any(alike(same, t) is not None for t in found)
        image = self._image(look, found)
        if len(found) > before:
            return self._checked(
                item.name,
                Check("yes", f"{item.name} is in {box.name}.", image),
                f"seen in {box.name}",
            )
        desk = self._on_desk(item) if item.status != HELD else None
        if desk is not None and desk.yes:
            return Check("no", f"{item.name} is still on the desk.", desk.image)
        return Check(
            "unsure",
            f"The image shows {len(found)} of its kind in {box.name}, and "
            f"{before} went in before it.",
            image,
        )

    # -- the head camera ------------------------------------------------------------------

    def _region(
        self, look: Look, around: Sequence[tuple[np.ndarray, float]]
    ) -> tuple[float, float, float, float] | None:
        """The part of ``look``'s camera image round torso-frame points,
        each with how far round it (m). None: none of them shows."""
        xs: list[float] = []
        ys: list[float] = []
        for centre, reach in around:
            for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                d = (reach + REGION_M) * np.array([dx, dy, 0.0])
                at = self.tools.project(look, np.asarray(centre) + d)
                if at is None:
                    continue
                x, y = self.tools._prompt_pixels(look, *at)  # noqa: SLF001
                xs.append(x)
                ys.append(y)
        if len(xs) < 2 or max(xs) - min(xs) < 8 or max(ys) - min(ys) < 8:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    def _through_head(
        self, items: list[Item], *, background: bool
    ) -> tuple[Look, Changes, list[Thing]] | None:
        """``items`` in the head camera's newest image: which are where
        they were kept, gone or moved, and the things they were found as.
        None when the model is busy."""
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        T = self._torso()
        look, msg = self.tools._take_look(HEAD_SLOT)  # noqa: SLF001
        shows = self._in_view(look)
        out = Changes()
        kept, away = [], []
        for item in items:
            k = self._kept(item, T)
            if item.status != ON_DESK:
                # Held, placed or missing: is it back at its place?
                if shows(k.at):
                    away.append((k, item.status))
            elif shows(k.at):
                kept.append(k)
            else:
                out.hidden.append(item.name)
        everyone = [*kept, *(k for k, _status in away)]
        if not everyone:
            return look, out, []
        region = self._region(look, [(k.at, k.length / 2) for k in everyone])
        # What lies in a container isn't on the desk.
        boxed = self._boxed(T)
        pairs: dict[str, int] = {}
        things: list[Thing] = []
        ways: list[Layout] = []
        # Only where the items were first, which is most looks' answer and
        # costs the model little. Everywhere when one isn't there.
        for grid in (False, True):
            request = self._request(
                look,
                everyone,
                np.zeros(3),
                region=region,
                grid=grid,
                words=self._words(items[0], items, 4) if grid else (),
            )
            seen = self._see(msg, T, request, background)
            if seen is None:
                return None
            things = [t for t in seen if not boxed(t, np.zeros(2))]
            ways = layouts(kept, things, max_shift=HEAD_SHIFT_M, in_view=shows)
            pairs = dict(ways[0].pairs) if ways else {}
            if len(pairs) == len(kept):
                break
        layout = ways[0] if ways else Layout(np.zeros(2))
        # Not at its place: the free thing like it near there, if any. Then
        # what wasn't on the desk, from what is left: an item beside the one
        # an arm holds isn't taken for it.
        lost = [k for k in kept if k.name not in pairs]
        moved = strays(lost, things, layout, MOVED_FAR_M)
        layout.pairs.update(moved)
        back = strays([k for k, _status in away], things, layout, TOLERANCE_M)
        layout.pairs.update(back)
        gone = [k for k, status in away if status == MISSING and k.name not in back]
        moved |= strays(gone, things, layout, MOVED_FAR_M)
        layout.pairs.update(moved)
        taken = set(layout.pairs.values())
        out.seen = [*pairs, *back]
        for k in (*lost, *gone):
            j = moved.get(k.name)
            by = None if j is None else _level(np.asarray(things[j].top) - k.at)
            if by is None or float(np.linalg.norm(by)) < MOVED_M:
                out.gone.append(k.name)
            else:
                out.moved[k.name] = by
        found = [things[j] for j in taken]
        out.new = sum(
            1
            for j, t in enumerate(things)
            if j not in taken and any((alike(k, t) or 0.0) > 0.5 for k in everyone)
        )
        return look, out, found

    def changes(self, *, background: bool = False) -> Changes | None:
        """What is different on the desk now from what the workspace says,
        as the head camera sees it. None when nothing is kept, the model is
        busy (``background``), or there is no head camera."""
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        if self.unavailable() is not None or HEAD_SLOT not in self.tools.cameras():
            return None
        items = self._items()
        if not items and not self._containers():
            return None
        seen = self._through_head(items, background=background)
        if seen is None:
            return None
        look, out, _found = seen
        self._containers_moved(look, out)
        return out

    def _containers_moved(self, look: Look, out: Changes) -> None:
        """Add the containers that stand somewhere else to ``out``, from the
        depth round where each was kept."""
        from .flow import _container_shape, _region_points  # noqa: PLC0415

        T = self._torso()
        shows = self._in_view(look)
        for box in self._containers():
            centre = ws.to_torso(T, box.scene)
            reach = max(box.width, box.length) / 2
            region = self._region(look, [(centre, reach)])
            if region is None or not shows(centre):
                out.hidden.append(box.name)
                continue
            points = _region_points(look, T, list(region))
            if len(points) and float(points[:, 2].max()) > centre[2] + HIDDEN_M:
                # Something taller is over it: an arm.
                out.hidden.append(box.name)
                continue
            shape = _container_shape(self.tools, points)
            if shape is None:
                continue
            size = sorted(2 * float(np.linalg.norm(shape[k])) for k in ("u", "v"))
            was = sorted((box.width, box.length))
            if any(abs(a - b) > 0.3 * b + 0.01 for a, b in zip(size, was)):
                # Not its rim: other things stand round it.
                continue
            by = _level(np.asarray(shape["centre"]) - centre)
            if float(np.linalg.norm(by)) >= CONTAINER_MOVED_M:
                out.moved[box.name] = by
            else:
                out.seen.append(box.name)

    # -- while a task runs -----------------------------------------------------------------

    def start(self) -> None:
        """A task works with the kept items: load the model, keep it loaded
        and watch the desk. Returns at once."""
        if self.unavailable() is not None:
            return
        servo = self.tools._servo  # noqa: SLF001
        servo.hold()
        servo.warm(sim=self._sim())
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._halt = threading.Event()
            self._thread = threading.Thread(
                target=self._watch, args=(self._halt,), name="agent-sight", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        """The task is over: stop watching, and let the model stop when it
        has been idle for a while."""
        self._halt.set()
        with self._lock:
            # It ends by itself within one look.
            self._thread = None
        servo = getattr(self.tools, "_servo", None)
        if servo is not None and hasattr(servo, "release"):
            servo.release()

    def _watch(self, halt: threading.Event) -> None:
        took = 0.0
        while not halt.wait(max(1.0 / WATCH_HZ, WATCH_REST * took)):
            began = time.monotonic()
            try:
                self.tick()
            except AgentError as exc:
                _logger.debug("agent: no look at the desk: %s", exc)
            except Exception:  # noqa: BLE001 - the watch goes on
                _logger.warning("agent: watching the desk failed", exc_info=True)
            took = time.monotonic() - began

    def _still(self) -> bool:
        """Whether the torso stands where it did at the last look."""
        T = self._torso()
        before, self._T = self._T, T
        if before is None:
            return True
        step = np.linalg.inv(before) @ T
        cos = (float(np.trace(step[:3, :3])) - 1.0) / 2.0
        return (
            float(np.linalg.norm(step[:3, 3])) <= STILL_M
            and math.acos(min(1.0, max(-1.0, cos))) <= STILL_RAD
        )

    def _near_arm(self, item: Item, T: np.ndarray) -> bool:
        session = self.tools._session_fn()  # noqa: SLF001
        if session is None:
            return False
        at = self.as_surveyed(item, T)
        for arm in ("left", "right"):
            try:
                tip, _ = self.tools._tip(session, arm)  # noqa: SLF001
            except AgentError:
                continue
            if float(np.linalg.norm((np.asarray(tip) - at)[:2])) < NEAR_ARM_M:
                return True
        return False

    def tick(self) -> Changes | None:
        """One background look at the desk, and what it changes in the
        workspace once enough looks agree."""
        if not self._still():
            self._votes.clear()
            return None
        status = {i.name: i.status for i in self.space.items()}
        changes = self.changes(background=True)
        if changes is None:
            return None
        self._last = (self._clock(), changes)
        T = self._torso()
        for name, was in status.items():
            item = self.space.find(name)
            if item is None or item.status != was or self._near_arm(item, T):
                self._votes.pop(name, None)
                continue
            vote: tuple[str, np.ndarray | None] | None = None
            if name in changes.seen:
                vote = ("seen", None)
            elif name in changes.gone:
                vote = ("gone", None)
            elif name in changes.moved:
                vote = ("moved", changes.moved[name])
            if vote is None:
                continue
            votes = self._votes.setdefault(name, [])
            if votes and not _agree(votes[-1][1:], vote):
                votes.clear()
            votes.append((self._clock(), *vote))
            if len(votes) >= AGREE and votes[-1][0] - votes[0][0] >= AGREE_S:
                self._settle(item, vote[0], vote[1], T)
        return changes

    def _settle(
        self, item: Item, kind: str, by: np.ndarray | None, T: np.ndarray
    ) -> None:
        """Write what :data:`AGREE` looks agree on into the workspace."""
        if kind == "seen":
            if item.status == ON_DESK or item.is_container:
                return
            # Its place isn't empty: it was never taken, or it came back.
            # The arm that "held" it holds nothing of it.
            side = "left" if item.torso and item.torso[1] >= 0 else "right"
            changed = self.space.update_if(
                item.name, item.status, status=ON_DESK, arm=side
            )
            note = "still on the desk"
        elif kind == "gone":
            if item.status != ON_DESK or item.is_container:
                return
            changed = self.space.update_if(item.name, ON_DESK, status=MISSING)
            note = "gone from its place"
        else:
            if by is None or item.status not in (ON_DESK, MISSING):
                return
            at = self.as_surveyed(item, T) + by
            offset = np.asarray(item.scene) - np.asarray(item.middle or item.scene)
            middle = ws.to_scene(T, at)
            moved = middle + offset - np.asarray(item.scene)
            changes: dict[str, Any] = {
                "status": ON_DESK,
                "scene": [float(v) for v in middle + offset],
                "torso": [float(v) for v in ws.to_torso(T, middle + offset)],
                "camera": "overhead",
                "refined": False,
                "aim": None,
                "seen": time.time(),
            }
            if item.middle is not None:
                changes["middle"] = [float(v) for v in middle]
            if item.grasp is not None:
                changes["grasp"] = [
                    [float(v) for v in np.asarray(p) + moved] for p in item.grasp
                ]
            if item.is_container:
                # The kept pose above it no longer ends over it.
                changes["drop"] = None
            changed = self.space.update_if(item.name, item.status, **changes)
            note = f"moved {_cm(np.linalg.norm(by))} cm"
        if changed is not None:
            self._votes.pop(item.name, None)
            with self._lock:
                self._notes[item.name] = note
            _logger.info("agent: by sight, %s: %s", item.name, note)

    # -- for the language model ------------------------------------------------------------

    def line(self) -> str | None:
        """The workspace in one line: what is where, what a camera showed
        of it, and how long ago the head camera last looked. None when
        nothing is kept."""
        items = self.space.items()
        if not items:
            return None
        with self._lock:
            notes = dict(self._notes)
        groups: dict[str, list[str]] = {}
        for item in items:
            note = notes.get(item.name)
            if item.is_container:
                if note:
                    groups.setdefault("containers", []).append(f"{item.name} ({note})")
                continue
            key = f"{item.arm} gripper" if item.status == HELD else item.status
            said = f"{item.name} ({note})" if note else item.name
            groups.setdefault(key, []).append(said)
        parts = [f"{key}: {', '.join(names)}" for key, names in groups.items()]
        if self._last is not None:
            at, changes = self._last
            if changes.new:
                parts.append(f"not surveyed: {changes.new} more like them")
            if changes.hidden:
                parts.append(f"hidden from the head camera: {len(changes.hidden)}")
            parts.append(f"looked {max(0, round(self._clock() - at))} s ago")
        return "; ".join(parts) if parts else None

    # -- at a survey --------------------------------------------------------------------------

    def surveyed(
        self, look: Look, msg: bytes, T: np.ndarray, items: list[Item]
    ) -> None:
        """Measure what ``items`` look like in the survey's own frame and
        keep it with them: each one's middle, true size and look. An item
        the image doesn't single out keeps what it has. Never raises."""
        things_of = [i for i in items if not i.is_container]
        if not things_of or self.unavailable() is not None:
            return
        try:
            kept = [self._kept(i, T) for i in things_of]
            region = self._region(look, [(k.at, 0.03) for k in kept])
            points = []
            for k in kept:
                at = self.tools.project(look, k.at)
                points.append(
                    (-1.0, -1.0) if at is None else self.tools._prompt_pixels(look, *at)  # noqa: SLF001
                )
            # Only where the items are: what else lies there isn't theirs.
            things = self._see(
                msg,
                T,
                ThingsRequest(
                    sizes=tuple((i.width, 0.0) for i in things_of),
                    points=tuple(points),
                    region=region,
                    grid=False,
                ),
                False,
            )
            for n, item in enumerate(things_of):
                mine = [t for t in things or [] if n in t.asked]
                if len(mine) != 1 or len(mine[0].asked) != 1:
                    continue
                thing = mine[0]
                changes: dict[str, Any] = {"look": list(thing.look)}
                if item.grasp_by == "agent" and thing.width_m <= 2.5 * item.width:
                    middle = np.array([*thing.top[:2], item.torso[2]])
                    changes.update(
                        middle=[float(v) for v in ws.to_scene(T, middle)],
                        length=max(float(thing.length_m), item.width),
                        sized=True,
                    )
                self.space.update(item.name, **changes)
        except (AgentError, OSError) as exc:
            if str(exc) == STOPPED:
                raise
            _logger.warning("agent: measuring the surveyed items failed: %s", exc)


class WristTrack:
    """The item a gripper goes in on, followed in its wrist camera: what a
    move's guard reads (the part of :class:`~.track.ObjectTrack` it uses).

    It says where the item is only while the image shows it whole. Once the
    fingers hide part of it its middle isn't known, so it says nothing
    more: the item neither moves nor goes.

    **The arm keeps to the camera.** The model may take 250 to 400 ms a
    frame. The way down goes at most :data:`PACE_M` from one look to the
    next (:meth:`pace`). Until the fingertips are :data:`HIDES_M` above the
    item, the arm also waits when no good look came for a while
    (:meth:`late`, :meth:`wait`). When the looks that come then don't show
    the item, it is gone, and the pick stops (``lost``). When none come at
    all, the model has stopped: the way down goes on as planned, as it does
    on a robot without one."""

    # Less of the item than this share in view, or a score under this, says
    # nothing.
    MIN_CONFIDENCE = 0.8

    def __init__(
        self,
        follow: Any,
        above: Callable[[], float] = lambda: 0.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._follow = follow
        self._above = above
        self._clock = clock
        self._reference: np.ndarray | None = None
        self._next: np.ndarray | None = None
        self._seen_at = clock()
        self._waits = 0
        self._off = False
        self.lost = False
        """Whether the item was gone from where it was followed."""
        self.applied = np.zeros(3)

    def _period(self) -> float:
        """How long one look takes (s)."""
        return float(getattr(self._follow, "period", None) or PERIOD_S)

    def _read(self) -> np.ndarray | None:
        """Where a new look shows the item, whole, or None."""
        estimate = self._follow.latest()
        if (
            estimate is None
            or not estimate.found
            or estimate.confidence < self.MIN_CONFIDENCE
        ):
            return None
        at = estimate.array("top")
        if at is not None:
            self._seen_at = self._clock()
            if self._reference is None:
                # From the same tracker, so only a real move differs from it.
                self._reference = at
        return at

    def ready(self, sleep: Callable[[float], None], check: Callable[[], None]) -> bool:
        """Wait for the first look that shows the item: False when none
        came within :data:`WAIT_S`."""
        end = self._clock() + WAIT_S
        while self._reference is None:
            check()
            if self._clock() >= end:
                return False
            if self._read() is None:
                sleep(0.05)
        return True

    def pace(self) -> float:
        """The fastest the fingertips go (m/s) for the looks to keep up."""
        return min(PACE_MAX_M_S, max(PACE_MIN_M_S, PACE_M / self._period()))

    def late(self) -> bool:
        """Whether the arm should wait for a look: none was good for
        :data:`LATE_S` (two looks of a slower model), and the fingers are
        still too high to hide the item."""
        if self._off or self._reference is None:
            return False
        unseen = self._clock() - self._seen_at
        return unseen > max(LATE_S, 2.0 * self._period()) and self._above() > HIDES_M

    def wait(self, sleep: Callable[[float], None], check: Callable[[], None]) -> None:
        """Wait, with the arm still, for a look that shows the item. Raises
        :class:`AgentError` when the looks that come don't."""
        self._waits += 1
        self._off = self._waits >= WAITS_MAX
        before = self._follow.answers
        end = self._clock() + WAIT_S
        while self._clock() < end:
            check()
            self._next = self._read()
            if self._next is not None:
                return
            sleep(0.05)
        if self._follow.answers - before >= 2:
            self.lost = True
            raise AgentError("The wrist camera no longer shows the object there.")
        self._off = True
        _logger.warning("agent: the camera model stopped answering on the way in")

    def sample(self, arms: Any = None) -> tuple[str, np.ndarray | None] | None:
        at, self._next = self._next, None
        if at is None:
            at = self._read()
        if at is None or self._reference is None:
            return None
        return "seen", _level(at - self._reference)

    def close(self) -> None:
        self._follow.close()
