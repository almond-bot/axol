"""The agent's tools for working by feel (:mod:`.contact`).

``push``, ``pull``, ``twist``, ``slide``, ``insert``, ``set_down``, ``weigh``
and ``take_hold``: each turns what the model asks for (centimetres, degrees,
directions in words) into one action of a :class:`~.contact.Feeler` on the
running Teleop session, and what came of it into plain words and numbers.
:func:`tools` gives them to the chat (:mod:`.chat`).

Before one starts: the 3D scene must be good enough to move in, the arm must
be able to go that far that way (:func:`reach_along`), and nothing the scene
shows may be in the way of the arm behind the gripper (:class:`SceneWatch`,
which keeps looking while it moves). What the gripper itself meets is what the
tools are for, so that is left to the force.

What a tool finds comes back as ``found``: the arm's joints as measured there
(``q``, rad), what to send to have them (``q`` plus ``offset``), and how sure it
is (``sigma_mm``). :func:`last_found` gives it to other tools, such as the
taught stations. Every action is kept with the agent's moves
(:data:`~.robot.MOVES_DIR`), with its force at every tick.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from . import contact, direct
from .comply import (
    Comply,
    JogArm,
    Limits,
    Line,
    Path,
    Poses,
    Turn,
    Until,
    limits,
)
from .contact import Feeler, Found, Outcome, Tare, Weight
from .force import resolution
from .grasp import axes_quat, orient_along, orient_at, quat_axes
from .guard import ARM_GAP_M
from .robot import AgentError, RobotTools, _cm, _keep, _unit

_logger = logging.getLogger(__name__)

TOOL_NAMES = (
    "push", "pull", "twist", "slide", "insert", "set_down", "weigh", "take_hold",
)  # fmt: skip
# Those that move things about (chat.MOVE_TOOLS).
NO_FEEL = (
    "This robot can't feel what its arms push against now, so it can't do that. "
    "It needs the real arms with their motors on and contact sensing on."
)
BUSY = "The arm is still moving. Wait until it stands still, then try again."
# How far the reach is looked at in one step (m, rad), and what share of the
# way must be in reach when all of it is needed.
REACH_STEP_M = 0.01
REACH_STEP_RAD = math.radians(5.0)
REACH_SHARE = 0.9
# Round the gripper the scene's points don't count (m: the arm, the hand): it
# is there to touch what they are.
ZONE_M = (0.10, 0.16)
# A hook or a pinch comes in from this far back (m), and goes at most this much
# further than asked when it feels nothing (m).
HOLD_STANDOFF_M = 0.08
# An image changed when this share of the part watched did, by this much
# (0..255), in this many looks in a row.
CHANGED_SHARE = 0.25
CHANGED_BY = 35.0
CHANGED_LOOKS = 2

WAYS = {
    "forward": (1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "up": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
}


@dataclass
class _Kept:
    """What the tools know of one robot between calls."""

    weights: dict[str, Weight] = field(default_factory=dict)
    tares: dict[str, Tare] = field(default_factory=dict)
    friction: dict[str, np.ndarray] = field(default_factory=dict)
    found: dict[str, dict[str, Any]] = field(default_factory=dict)


_kept: WeakKeyDictionary[RobotTools, _Kept] = WeakKeyDictionary()


def kept(tools: RobotTools) -> _Kept:
    return _kept.setdefault(tools, _Kept())


def last_found(tools: RobotTools, arm: str) -> dict[str, Any] | None:
    """What ``arm`` last found by touch (the ``found`` of its result)."""
    return kept(tools).found.get(arm)


# -- words to numbers -----------------------------------------------------------


def way(value: Any, rotation: np.ndarray, *, name: str = "direction") -> np.ndarray:
    """A direction (torso frame, unit): a word of :data:`WAYS`, ``in`` (the
    way the fingers point) or ``out``, or three numbers x, y and z."""
    if isinstance(value, str):
        word = value.strip().lower()
        if word in WAYS:
            return np.array(WAYS[word])
        if word in ("in", "out"):
            return rotation[:, 2] * (-1.0 if word == "in" else 1.0)
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            v = np.array([float(c) for c in value])
        except (TypeError, ValueError):
            v = np.zeros(3)
        size = float(np.linalg.norm(v))
        if math.isfinite(size) and size > 1e-6:
            return v / size
    raise AgentError(
        f"{name} is in, out, {', '.join(WAYS)}, or three numbers [x, y, z] in the "
        "torso frame."
    )


def _num(
    value: Any, name: str, low: float, high: float, default: float | None = None
) -> float:
    if value is None and default is not None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AgentError(f"{name} must be a number.")
    v = float(value)
    if not math.isfinite(v) or not low <= v <= high:
        raise AgentError(f"{name} must be between {low:g} and {high:g}.")
    return v


# -- before and while it moves -----------------------------------------------------


def _steps(path: Path) -> np.ndarray:
    step = REACH_STEP_RAD if path.turns else REACH_STEP_M
    return np.linspace(0.0, path.length, max(2, math.ceil(path.length / step) + 1))


def reach_along(
    kin: Any, q: np.ndarray, side: str, path: Path
) -> tuple[float, list[np.ndarray]]:
    """How far along ``path`` (m, rad) ``side`` can go from the arms' joints
    ``q`` ``(14,)``, and the joints on the way. ``path`` is begun here."""
    q = np.asarray(q, np.float64).copy()
    p, R = kin.tip(q, side)
    path.begin(np.asarray(p, np.float64), np.asarray(R, np.float64))
    way_q = [q.copy()]
    far = 0.0
    for s in _steps(path)[1:]:
        goal = path.pose(float(s))
        for _ in range(4):
            q = np.asarray(kin.servo_step(q, side, goal, 0.15).q, np.float64)
        p, R = kin.tip(q, side)
        off = float(np.linalg.norm(p - goal[0]))
        turned = float(np.trace(R.T @ goal[1]) - 1.0) / 2.0
        if off > 0.004 or math.acos(min(1.0, max(-1.0, turned))) > math.radians(3.0):
            break
        far = float(s)
        way_q.append(q.copy())
    return far, way_q


class SceneWatch:
    """Keeps the arm behind the gripper clear of what the 3D scene shows.

    It looks at the scene as it was when the move began: later the arm's own
    smear and the thing it moves are in it. The points round the gripper's way
    don't count (:data:`ZONE_M`)."""

    def __init__(
        self, tools: RobotTools, kin: Any, q: np.ndarray, side: str, tips: np.ndarray
    ) -> None:
        self._kin = kin
        self._side = side
        self._points = None
        raw = tools._obstacles(touch=True)  # noqa: SLF001
        if raw is None or not len(raw):
            return
        raw = raw.with_margin(getattr(raw, "margin", 0.02), ZONE_M)
        self._points = kin.scene_obstacles(raw, q, tips)

    def __call__(self, measured: np.ndarray, sent: np.ndarray) -> str | None:
        points = self._points
        if points is None:
            return None
        for q in (measured, sent):
            gap = self.gap(q)
            if gap is not None and gap < ARM_GAP_M:
                return (
                    f"The {self._side} arm came {_cm(max(0.0, gap))} cm from something "
                    "in the 3D scene."
                )
        return None

    def gap(self, q_arm: np.ndarray) -> float | None:
        """The arm's smallest distance to a point that counts (m), up to
        :data:`~.guard.ARM_GAP_M`; None: further."""
        from ..kinematics.arm_ik import (  # noqa: PLC0415
            capsule_gaps,
            points_near_capsules,
        )

        points = self._points
        assert points is not None
        a, b, radius, hand = self._kin.capsules(q_arm, self._side)
        near = points if points.hand is None else points.hand
        least = None
        for which, some in ((~hand, points), (hand, near)):
            if not which.any() or not len(some):
                continue
            within = ARM_GAP_M + some.radius
            idx = points_near_capsules(some, a[which], b[which], radius[which], within)
            if len(idx):
                gaps = capsule_gaps(some.points[idx], a[which], b[which], radius[which])
                gap = float(gaps.min()) - some.radius
                least = gap if least is None else min(least, gap)
        return least


def image_changes(tools: RobotTools, camera: str, box: Any) -> Callable[[], str | None]:
    """A check that says when the part ``box`` (x1, y1, x2, y2, pixels of the
    last image) of ``camera``'s view changes: a light comes on, a gap opens."""
    look = tools.last_look(camera)
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise AgentError("Give image_changes a camera and a box [x1, y1, x2, y2].")
    a = look.to_full(float(min(box[0], box[2])), float(min(box[1], box[3])))
    b = look.to_full(float(max(box[0], box[2])), float(max(box[1], box[3])))
    w, h = look.full
    x0, y0 = max(0, int(a[0])), max(0, int(a[1]))
    x1, y1 = min(w, math.ceil(b[0]) + 1), min(h, math.ceil(b[1]) + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise AgentError("The box to watch is too small, or outside the image.")

    def part() -> np.ndarray:
        rgb = tools._take_look(camera)[0].rgb  # noqa: SLF001
        return np.asarray(rgb[y0:y1, x0:x1], np.float32).mean(2)

    before = part()
    state = {"at": -math.inf, "votes": 0}

    def check() -> str | None:
        now = time.monotonic()
        if now - state["at"] < 0.1:
            return None
        state["at"] = now
        try:
            new = part()
        except AgentError:
            return None
        if new.shape != before.shape:
            return None
        # Brighter or darker all over is the camera's exposure.
        changed = np.abs((new - np.median(new)) - (before - np.median(before)))
        share = float((changed > CHANGED_BY).mean())
        share = max(share, float(abs(new.mean() - before.mean()) > CHANGED_BY))
        state["votes"] = state["votes"] + 1 if share >= CHANGED_SHARE else 0
        if state["votes"] >= CHANGED_LOOKS:
            return f"the {camera} camera's view there changed"
        return None

    return check


@dataclass
class Arm:
    """One arm ready to work by feel."""

    tools: RobotTools
    side: str
    session: Any
    jog: JogArm
    most: Limits
    feeler: Feeler
    rotation: np.ndarray
    position: np.ndarray

    def __enter__(self) -> Arm:
        self.jog.watch_stop()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.jog.close()

    def stopped(self) -> bool:
        return self.tools._stop.is_set() or self.jog.cancelled  # noqa: SLF001

    def clear(self, path: Path, *, need: float | None, what: str) -> float:
        """Check the way along ``path`` and watch the scene on it; how far it
        can go. ``need``: the share of it that must be in reach."""
        kin = self.jog.kinematics
        q = np.asarray(self.session.current_q(), np.float64)
        far, way_q = reach_along(kin, q, self.side, path)
        unit = "degrees" if path.turns else "cm"
        size = math.degrees if path.turns else _cm
        least = math.radians(5.0) if path.turns else 0.005
        short = far < min(least, 0.5 * path.length) or (
            need is not None and far < need * path.length
        )
        if short:
            raise AgentError(
                f"The {self.side} arm can {what} only {round(size(far), 1)} {unit} "
                "from here. Bring the gripper there another way round, or ask for "
                "less."
            )
        tips = np.asarray([kin.tip(one, self.side)[0] for one in way_q])
        self.watch(tips)
        for one in way_q[1:]:
            why = self.feeler.guards[0](one[self._span], one[self._span])
            if why:
                raise AgentError(
                    f"{why} It would on this way. Come at it from another side, or "
                    "ask the operator to clear it."
                )
        return far

    @property
    def _span(self) -> slice:
        return slice(0, 7) if self.side == "left" else slice(7, 14)

    def watch(self, tips: np.ndarray) -> None:
        q = np.asarray(self.session.current_q(), np.float64)
        watch = SceneWatch(self.tools, self.jog.kinematics, q, self.side, tips)
        self.feeler.guards = [watch]


def ready(
    tools: RobotTools,
    arm: Any,
    *,
    reach_out: float = 0.0,
    holding: bool | None = None,
    most: Limits | None = None,
) -> Arm:
    """``arm`` ready to work by feel, or :class:`AgentError` why not.
    ``reach_out``: how far what it holds sticks out past the fingertips (m)."""
    if arm not in ("left", "right"):
        raise AgentError("Say which arm: left or right.")
    tools._check()  # noqa: SLF001
    tools._check_scene()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    if not tools._can_feel(session):  # noqa: SLF001
        raise AgentError(NO_FEEL)
    if getattr(session.controller, "executing", False):
        raise AgentError(BUSY)
    jog = JogArm(session, arm)
    if jog.measured() is None or jog.residual() is None:
        raise AgentError(NO_FEEL)
    memory = kept(tools)
    if arm not in tools._grips:  # noqa: SLF001
        memory.weights.pop(arm, None)
    weight = memory.weights.get(arm)
    if holding is None:
        holding = tools.holds(arm)[0] == "yes"
    feeler = Feeler(
        jog,
        most=most or limits(),
        load=None if weight is None else weight.load,
        holding=holding,
        offset=np.array([0.0, 0.0, -reach_out]) if reach_out > 0.0 else None,
        friction=memory.friction.get(arm),
        clock=tools._clock,  # noqa: SLF001
        sleep=tools._sleep,  # noqa: SLF001
    )
    position, rotation = feeler.pose()
    out = Arm(tools, arm, session, jog, feeler.most, feeler, rotation, position)
    feeler.stopped = out.stopped
    out.watch(position[None])
    return out


# -- what came of it ------------------------------------------------------------------

ENDED = {
    "end": "It went all the way.",
    "force": "It pushes back as hard as asked.",
    "contact": "It touched.",
    "gives_way": "It gave way suddenly: a click, or it came loose.",
    "free": "Nothing pushes back any more.",
    "stuck": "It went no further, pushing as hard as asked.",
    "seated": "It went in.",
    "caught": "Something holds it.",
    "time": "It took too long and stopped.",
    "stopped": "Stopped by the operator.",
}


def found_dict(found: Found) -> dict[str, Any]:
    """A place found by touch, as a result shows it and a station keeps it."""
    q = [round(float(v), 5) for v in found.joints]
    offset = [round(float(a - b), 5) for a, b in zip(found.sent, found.joints)]
    out: dict[str, Any] = {
        "what": found.what,
        "arm": found.arm,
        "q": q,
        "offset": offset,
        "tip_cm": [round(float(v) * 100.0, 2) for v in found.position],
        "fingers_point": _unit(-found.rotation[:, 2]),
        "sigma_mm": round(found.sd_m * 1000.0, 2),
        "how": "contact",
    }
    if found.along is not None:
        out["known_only_along"] = _unit(found.along)
    return out


def report(
    arm: Arm, kind: str, out: Outcome, *, args: dict[str, Any]
) -> dict[str, Any]:
    """An action's result for the agent."""
    r = out.result
    size = math.degrees if r.turns else (lambda v: v * 100.0)
    far, push = ("moved_deg", "torque_nm") if r.turns else ("moved_cm", "push_n")
    digits = 2 if r.turns else 1
    result: dict[str, Any] = {
        "arm": arm.side,
        "done": bool(out.ok),
        "ended": r.ended,
        "why": r.message or ENDED.get(r.ended, ""),
        far: round(size(r.moved), 1),
        push: {
            "end": round(r.force, digits),
            "most": round(max(s.peak for s in out.steps), digits),
            "give_or_take": round(2.0 * r.sd, digits),
        },
        "push_along_the_way": [
            [round(size(s), 1), round(f, digits)] for s, f in r.profile
        ],
        "seconds": round(sum(s.seconds for s in out.steps), 1),
    }
    if not r.known:
        result["push_unsure"] = (
            "With the arm like this it can hardly tell a push that way. Bend the "
            "arm another way for a better reading."
        )
    if r.touched_at is not None:
        result["touched_after" + ("_deg" if r.turns else "_cm")] = round(
            size(r.touched_at), 1
        )
    if r.limited is not None:
        result["held_to"] = round(r.limited, 1)
        result["limit"] = (
            "The robot's settings allow no harder push than that. Ask the operator "
            "to raise Most push by feel in Settings if it needs more."
        )
    if r.seen:
        result["seen"] = r.seen
    if r.backed:
        result["backed_off"] = True
    if r.hinge is not None:
        result["hinge"] = {
            "point_cm": [_cm(v) for v in r.hinge["centre"]],
            "axis": _unit(r.hinge["axis"]),
            "radius_cm": _cm(r.hinge["radius"]),
            "sigma_mm": round(1000.0 * r.hinge["sd"], 1),
        }
    if out.found is not None:
        result["found"] = found_dict(out.found)
        kept(arm.tools).found[arm.side] = result["found"]
    _save(arm, kind, args, result, out)
    last = arm.feeler.last
    if last is not None:
        kept(arm.tools).friction[arm.side] = last.wrench.friction.copy()
    if r.ended == "stopped" or arm.stopped():
        from .robot import STOPPED  # noqa: PLC0415

        raise AgentError(STOPPED)
    if r.ended == "refused":
        raise AgentError(r.message)
    result.update(direct._pose_now(arm.tools, arm.session, arm.side))  # noqa: SLF001
    return result


def _save(
    arm: Arm, kind: str, args: dict[str, Any], result: dict[str, Any], out: Outcome
) -> None:
    """Keep what the arm felt with the agent's moves. Never raises."""
    from . import robot  # noqa: PLC0415

    run: Comply | None = arm.feeler.last
    snapshot = {
        "time": time.time(),
        "arm": arm.side,
        "kind": kind,
        "args": args,
        "result": dict(result),
        "outcome": out.result.ended,
        "steps": [(type(s).__name__, s.ended, s.moved, s.peak) for s in out.steps],
        "logs": [np.asarray(s.log, np.float32) for s in out.steps],
        "q": None if run is None else np.asarray(run.joints, np.float32),
        "residuals": None if run is None else np.asarray(run.torques, np.float32),
        "friction": None if run is None else run.wrench.friction,
    }
    _keep(robot.MOVES_DIR, robot.MOVES_KEPT, f"{arm.side}-{kind}", snapshot)


UNTIL = {
    "force": "force",
    "touch": "contact",
    "gives_way": "gives_way",
    "free": "free",
    "stuck": "stuck",
}


def _until(tools: RobotTools, args: dict[str, Any], default: list[str]) -> list[Until]:
    """The conditions a call asks for."""
    words = args.get("until")
    words = default if words is None else words
    if isinstance(words, str):
        words = [words]
    if not isinstance(words, list) or not all(w in UNTIL for w in words):
        raise AgentError(f"until is a list of {', '.join(UNTIL)}.")
    out = [Until(UNTIL[w]) for w in words]  # type: ignore[arg-type]
    watch = args.get("image_changes")
    if watch is not None:
        if not isinstance(watch, dict):
            raise AgentError("Give image_changes a camera and a box [x1, y1, x2, y2].")
        check = image_changes(tools, str(watch.get("camera", "")), watch.get("box"))
        out.append(Until("seen", check=check))
    return out


# -- the tools ---------------------------------------------------------------------------


def push(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Press, close or seat something along a straight line."""
    far = _num(args.get("distance_cm"), "distance_cm", 0.2, 60.0, 10.0) / 100.0
    force = _num(args.get("force_n"), "force_n", 1.0, 25.0, contact.PRESS_N)
    hold_s = _num(args.get("hold_s"), "hold_s", 0.0, 20.0, 0.0)
    speed = _num(args.get("speed_cm_s"), "speed_cm_s", 0.2, 5.0, 2.0) / 100.0
    out_cm = _num(args.get("tip_cm"), "tip_cm", 0.0, 40.0, 0.0)
    until = _until(tools, args, ["force", "gives_way", "stuck"])
    with ready(tools, args.get("arm"), reach_out=out_cm / 100.0) as arm:
        axis = way(args.get("direction", "in"), arm.rotation)
        path, far = _swung(arm, args, axis, far)
        reach = arm.clear(path or Line(axis, far), need=None, what="push")
        if path is None:
            far = min(far, reach)
        out = arm.feeler.push(
            axis, far, force=force, speed=speed, until=until, path=path,
            then="stay" if args.get("then") == "stay" else "back", hold_s=hold_s,
        )  # fmt: skip
        result = report(arm, "push", out, args=args)
        if out.result.ended == "end":
            result["why"] = (
                f"It went {result['moved_cm']} cm and nothing pushed back as asked."
            )
        return result


def _swung(
    arm: Arm, args: dict[str, Any], axis: np.ndarray, far: float
) -> tuple[Path | None, float]:
    """The arc about a given hinge, or None for a straight line."""
    hinge = _hinge(args, arm)
    if not isinstance(hinge, tuple):
        return None, far
    from .comply import Arc  # noqa: PLC0415

    centre, about = hinge
    lever = arm.position - centre
    lever = lever - about * float(lever @ about)
    radius = float(np.linalg.norm(lever))
    if radius < 0.02:
        raise AgentError("The gripper is on the hinge itself. Give its real position.")
    angle = args.get("angle_deg")
    swing = (
        far / radius
        if angle is None
        else math.radians(_num(angle, "angle_deg", 1, 180))
    )
    sign = 1.0 if float(np.cross(about, lever) @ axis) >= 0.0 else -1.0
    turn = args.get("turn_gripper", True) is not False
    return Arc(centre, about, sign * swing, turn=turn), far


def _hinge(args: dict[str, Any], arm: Arm) -> Any:
    hinge = args.get("hinge")
    if hinge is None or hinge == "find":
        return hinge
    if not isinstance(hinge, dict):
        raise AgentError('hinge is "find", or its point_cm and axis.')
    point = hinge.get("point_cm")
    if not isinstance(point, (list, tuple)) or len(point) != 3:
        raise AgentError("Give the hinge's point_cm as [x, y, z] in the torso frame.")
    centre = np.array([_num(v, "point_cm", -300, 300) for v in point]) / 100.0
    return centre, way(hinge.get("axis", "up"), arm.rotation, name="The hinge's axis")


def pull(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Pull what the gripper holds or hooks."""
    far = _num(args.get("distance_cm"), "distance_cm", 0.2, 60.0, 15.0) / 100.0
    force = _num(args.get("force_n"), "force_n", 1.0, 25.0, contact.PULL_N)
    speed = _num(args.get("speed_cm_s"), "speed_cm_s", 0.2, 5.0, 3.0) / 100.0
    until = _until(tools, args, [])
    with ready(tools, args.get("arm")) as arm:
        axis = way(args.get("direction", "out"), arm.rotation)
        hinge = _hinge(args, arm)
        angle = args.get("angle_deg")
        angle = (
            None if angle is None else math.radians(_num(angle, "angle_deg", 1, 180))
        )
        turn = args.get("turn_gripper", True) is not False
        path, _ = _swung(arm, args, axis, far)
        if hinge == "find":
            # Which way it swings isn't known: the arm is watched as it goes.
            arm.watch(arm.position + axis * np.linspace(0.0, far, 8)[:, None])
        else:
            arm.clear(path or Line(axis, far), need=REACH_SHARE, what="pull")
        out = arm.feeler.pull(
            axis, far, force=force, speed=speed, until=until, hinge=hinge,
            angle=angle, turn=turn, then="back" if args.get("then") == "back" else "stay",
        )  # fmt: skip
        result = report(arm, "pull", out, args=args)
        if not out.ok and out.result.ended == "stuck":
            result["why"] = (
                f"It went {result['moved_cm']} cm and no further at "
                f"{round(out.result.peak, 1)} N: locked, at its end, or pulled the "
                "wrong way."
            )
        return result


def twist(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Turn what the gripper holds, taking it again as needed."""
    degrees = _num(args.get("angle_deg"), "angle_deg", -1440.0, 1440.0)
    if abs(degrees) < 1.0:
        raise AgentError("Give an angle of at least 1 degree.")
    torque = _num(args.get("torque_nm"), "torque_nm", 0.2, 3.0, 1.0)
    word = args.get("until")
    if word not in (None, "tight", "loose"):
        raise AgentError("until is tight or loose.")
    until = {"tight": [Until("force")], "loose": [Until("gives_way"), Until("free")]}
    with ready(tools, args.get("arm"), holding=False) as arm:
        # Clockwise as seen from behind the gripper, along the fingers.
        ahead = way(args.get("axis", "in"), arm.rotation, name="axis")
        far = min(math.radians(abs(degrees)), contact.GRIP_TURN_RAD)
        sign = 1.0 if degrees >= 0.0 else -1.0
        reach = arm.clear(Turn(ahead, sign * far), need=None, what="turn")
        again = args.get("regrasp", True) is not False
        if not again and reach < REACH_SHARE * far:
            raise AgentError(
                f"The {arm.side} arm can turn it only {round(math.degrees(reach))} "
                "degrees in one go from here. Let it regrasp, or turn the gripper "
                "back first."
            )
        stroke = tools._stroke(arm.session)  # noqa: SLF001
        gap = None if stroke is None else tools._gap_now(arm.session, arm.side, stroke)  # noqa: SLF001

        def regrasp(close: bool) -> None:
            if close:
                tools.grip(arm.side, 0.0)
            elif stroke is None or gap is None:
                tools.grip(arm.side, 1.0)
            else:
                tools.grip(arm.side, min(1.0, (gap + 0.012) / stroke))

        out = arm.feeler.twist(
            ahead, math.radians(degrees), torque=torque, until=until.get(word or "", []),
            regrasp=regrasp if again else None, per_grip=0.95 * reach,
        )  # fmt: skip
        result = report(arm, "twist", out, args=args)
        result["turned_deg"] = round(math.degrees(out.extra["turned"]), 1)
        result["grips"] = 1 + sum(1 for s in out.steps[1:]) // 2
        return result


def slide(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Go along a surface, pressing on it lightly."""
    far = _num(args.get("distance_cm"), "distance_cm", 0.5, 60.0) / 100.0
    press_n = _num(args.get("press_n"), "press_n", 1.0, 15.0, contact.SEARCH_N)
    force = _num(args.get("force_n"), "force_n", 1.0, 25.0, contact.PULL_N)
    speed = _num(args.get("speed_cm_s"), "speed_cm_s", 0.2, 5.0, 3.0) / 100.0
    times = int(_num(args.get("times"), "times", 1, 20, 1))
    step = _num(args.get("step_cm"), "step_cm", -10.0, 10.0, 0.0) / 100.0
    out_cm = _num(args.get("tip_cm"), "tip_cm", 0.0, 40.0, 0.0)
    word = args.get("until")
    if word not in (None, "edge", "bump"):
        raise AgentError("until is edge or bump.")
    until = {"edge": [Until("deep", 0.004)], "bump": [Until("force")]}.get(
        word or "", []
    )
    with ready(tools, args.get("arm"), reach_out=out_cm / 100.0) as arm:
        into = way(args.get("press", "in"), arm.rotation, name="press")
        along = way(args.get("direction"), arm.rotation)
        along = along - into * float(along @ into)
        if float(np.linalg.norm(along)) < 0.3:
            raise AgentError("direction goes along the surface, press into it.")
        along = along / np.linalg.norm(along)
        side = np.cross(into, along)
        points = []
        at = np.zeros(3)
        for n in range(times):
            at = at + along * far * (1.0 if n % 2 == 0 else -1.0)
            points.append(at.copy())
            if n + 1 < times and step:
                at = at + side * step
                points.append(at.copy())
        path: Path = Line(along, far)
        if times > 1:
            path = Poses(arm.position + np.asarray(points))
        arm.clear(path, need=REACH_SHARE, what="slide")
        out = arm.feeler.slide(
            along, far, into, press_n=press_n, force=force, speed=speed, until=until,
            path=path, reach=0.04,
        )  # fmt: skip
        result = report(arm, "slide", out, args=args)
        if out.result.ended == "end" and not out.ok:
            result["why"] = "It found no surface to press on within 4 cm."
        elif word == "edge" and out.result.ended == "seated":
            result["why"] = "The surface ended: the gripper went over its edge."
        elif until and out.result.ended == "end":
            result["done"] = False
            result["why"] = f"It went all the way and met no {word}."
        return result


def insert(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Find an opening by feel with what the gripper holds, and push it in."""
    depth = _num(args.get("depth_cm"), "depth_cm", 0.2, 15.0) / 100.0
    out_cm = _num(args.get("tip_cm"), "tip_cm", 0.0, 40.0)
    gap = _num(args.get("gap_cm"), "gap_cm", 0.2, 15.0, 3.0) / 100.0
    reach = _num(args.get("search_mm"), "search_mm", 1.0, 15.0, 6.0) / 1000.0
    clearance = _num(args.get("clearance_mm"), "clearance_mm", 0.1, 10.0, 1.0) / 1000.0
    force = _num(args.get("force_n"), "force_n", 2.0, 25.0, contact.SEAT_N)
    with ready(tools, args.get("arm"), reach_out=out_cm / 100.0) as arm:
        axis = way(args.get("direction", "in"), arm.rotation)
        arm.clear(Line(axis, gap + depth), need=None, what="go in")
        out = arm.feeler.insert(
            axis, depth, gap=gap, reach=reach, clearance=clearance, force=force,
            measure=args.get("measure", True) is not False,
        )  # fmt: skip
        result = report(arm, "insert", out, args=args)
        if out.result.trouble:
            result["touched_surface"] = "surface" in out.extra
        elif out.say == "no_surface":
            result["why"] = (
                "It met nothing on the way. Bring the tip closer to the opening, or "
                "raise gap_cm."
            )
        elif out.say == "no_hole":
            result["why"] = (
                f"It touched the surface but found no opening within "
                f"{round(reach * 1000)} mm. Look at it from close up and start nearer."
            )
        elif out.say == "seated":
            if out.extra.get("straight_in"):
                result["why"] = "It went straight in and stands at the bottom."
            else:
                result["depth_cm"] = round(out.extra["depth"] * 100.0, 2)
                result["why"] = "It went in and is seated."
            if out.extra.get("too_deep"):
                result["slid"] = (
                    "The gripper went deeper than the part can go: it may have slid "
                    "back in the jaws. Look, and grip it nearer its end."
                )
            off = out.extra.get("off")
            if off is not None:
                result["opening_was_off_mm"] = round(
                    float(np.linalg.norm(off)) * 1000, 1
                )
        return result


def set_down(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Lower what the gripper holds until it stands, and let go."""
    far = _num(args.get("distance_cm"), "distance_cm", 0.5, 40.0, 15.0) / 100.0
    below = _num(args.get("below_cm"), "below_cm", 0.0, 40.0, 0.0) / 100.0
    press = args.get("press_n")
    press_n = None if press is None else _num(press, "press_n", 1.0, 15.0)
    with ready(tools, args.get("arm"), reach_out=below) as arm:
        down = np.array([0.0, 0.0, -1.0])
        far = min(far, arm.clear(Line(down, far), need=None, what="lower it"))
        weight = kept(tools).weights.get(arm.side)
        out = arm.feeler.set_down(far, press_n=press_n)
        result = report(arm, "set_down", out, args=args)
        if not out.ok:
            if out.result.ended == "end":
                result["why"] = (
                    f"It went down {result['moved_cm']} cm and stood on nothing. It is "
                    "still held."
                )
            return result
        if weight is not None:
            result["weight_n"] = round(weight.load.weight, 1)
        result["why"] = "It stands."
        if args.get("open", True) is False:
            arm.feeler.run(contact.settle(down))
            return result
    steps: list[str] = []
    opened = tools.let_go(arm.side, steps)
    result["opened"] = opened.get("measured_opening", opened.get("opening"))
    kept(tools).weights.pop(arm.side, None)
    tip, quaternion = tools._tip(tools._session(), arm.side)  # noqa: SLF001
    up = [tip[0], tip[1], tip[2] + 0.05]
    try:
        tools.move_to(arm.side, up, quaternion, reach=False, touch=True)
        steps.append("rose 5 cm")
    except AgentError as exc:
        steps.append(f"stayed there: {exc}")
    result["steps"] = steps
    result.update(direct._pose_now(tools, tools._session(), arm.side))  # noqa: SLF001
    return result


def weigh(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """What the gripper holds weighs, and where its middle is."""
    empty = args.get("empty") is True
    with ready(tools, args.get("arm")) as arm:
        arm.clear(Line((0.0, 0.0, 1.0), contact.WEIGH_M), need=REACH_SHARE, what="rise")
        memory = kept(tools)
        weight, tare, out = arm.feeler.weigh(memory.tares.get(arm.side))
        if weight is None:
            result = report(arm, "weigh", out, args=args)
            result["done"] = False
            return result
        if empty:
            memory.tares[arm.side] = tare
            memory.weights.pop(arm.side, None)
            _save(arm, "weigh", args, {"empty": True}, out)
            return {
                "arm": arm.side,
                "done": True,
                "note": "Kept the empty gripper's reading. Weigh the object near here, "
                "with the gripper turned the same way.",
            }
        memory.weights[arm.side] = weight
        grams, sd = weight.kg * 1000.0, weight.sd_kg * 1000.0
        result = {
            "arm": arm.side,
            "done": True,
            "grams": round(grams / 10.0) * 10,
            "give_or_take_grams": round(2.0 * sd / 10.0) * 10,
            "compared_with_empty": weight.tared,
        }
        if grams > 4.0 * sd:
            centre, unsure = weight.centre * 100.0, 2.0 * weight.sd_m * 100.0
            result["centre_cm"] = {
                "along_closing_line": round(float(centre[0]), 1),
                "across_it": round(float(centre[1]), 1),
                "give_or_take": round(float(max(unsure[0], unsure[1])), 1),
            }
        elif grams < 2.0 * sd:
            result["note"] = "Too light to tell from nothing."
        if not weight.tared:
            result["better"] = (
                "Weigh the empty gripper here first (empty true) to halve the error."
            )
        _save(arm, "weigh", args, result, out)
        return result


def take_hold(tools: RobotTools, args: dict[str, Any]) -> dict[str, Any]:
    """Pinch or hook a handle, a tab or an edge from any side."""
    side = args.get("arm")
    if side not in ("left", "right"):
        raise AgentError("Say which arm: left or right.")
    style = args.get("style", "pinch")
    if style not in ("pinch", "hook"):
        raise AgentError("style is pinch or hook.")
    session = tools._session()  # noqa: SLF001
    _, quaternion = tools._tip(session, side)  # noqa: SLF001
    if args.get("camera") is not None:
        point, _normal, T = tools.locate(
            str(args["camera"]),
            _num(args.get("x"), "x", 0, 1e4),
            _num(args.get("y"), "y", 0, 1e4),
        )
        place = T[:3, :3] @ point + T[:3, 3]
    else:
        try:
            place = np.array([float(args[k]) / 100.0 for k in ("x_cm", "y_cm", "z_cm")])
        except (KeyError, TypeError, ValueError):
            raise AgentError(
                "Give the handle's place: camera, x and y, or x_cm, y_cm and z_cm."
            ) from None
    now = np.column_stack(quat_axes(quaternion))
    ahead = way(args.get("pointing", "in"), now, name="pointing")
    close = args.get("close_along")
    angle = args.get("fingers_deg")
    if close is not None:
        x = way(close, now, name="close_along")
        x = x - ahead * float(x @ ahead)
        if float(np.linalg.norm(x)) < 0.3:
            raise AgentError("close_along is across the way the fingers point.")
        x = x / np.linalg.norm(x)
        if float(x @ now[:, 0]) < 0.0:
            x = -x  # the same grip, with less of a turn
        turned = axes_quat(x, np.cross(-ahead, x), -ahead)
    elif angle is not None:
        turned = orient_at(
            -ahead, math.radians(_num(angle, "fingers_deg", -180, 180)), quaternion
        )
    else:
        turned = orient_along(-ahead, quaternion)
    depth = _num(args.get("depth_cm"), "depth_cm", 0.0, 6.0, 1.0) / 100.0
    stroke = tools._stroke(session) or 0.09  # noqa: SLF001
    default = 0.0 if style == "hook" else 100.0 * min(stroke, 0.05)
    opening = _num(args.get("open_cm"), "open_cm", 0.0, 100.0 * stroke, default)
    back = place - ahead * HOLD_STANDOFF_M
    tools.move_to(
        side,
        [float(v) for v in back],
        turned,
        grip=opening / 100.0 / stroke,
        reach=False,
    )
    with ready(tools, side, holding=False) as arm:
        far = float((place + ahead * depth - arm.position) @ ahead)
        line = Line(ahead, max(far, 0.005))
        arm.clear(line, need=REACH_SHARE, what="go in")
        out = arm.feeler.push(
            ahead, line.length, force=4.0, speed=0.025, until=[Until("contact")],
            then="stay", what="stop",
        )  # fmt: skip
        result = report(arm, "take_hold", out, args=args)
        ended = out.result.ended
        if out.result.trouble:
            return result
        short = line.length - out.result.moved
        result["done"] = ended == "end" or short <= max(0.004, 0.5 * depth)
        result["touched"] = ended == "contact"
        result["why"] = (
            "It is in place."
            if result["done"]
            else f"The fingers touched something {_cm(short)} cm before they were there. "
            "Look at the wrist image: they may stand on the handle."
        )
    if style == "pinch" and result["done"]:
        result.update(tools.grip(side, 0.0))
        result["done"] = result.get("holding") != "no"
        if not result["done"]:
            result["why"] = "The jaws closed on nothing."
    result.update(direct._pose_now(tools, session, side))  # noqa: SLF001
    return result


def feel_figures(tools: RobotTools, arm: str) -> dict[str, float]:
    """The smallest push (N, Nm) ``arm`` can tell from none as it is now."""
    session = tools._session()  # noqa: SLF001
    kin = session.controller.planner.kinematics
    q = np.asarray(session.current_q(), np.float64)[
        slice(0, 7) if arm == "left" else slice(7, 14)
    ]
    return {k: round(v, 1) for k, v in resolution(kin, arm, q).items()}


RUN: dict[str, Callable[[RobotTools, dict[str, Any]], dict[str, Any]]] = {
    "push": push,
    "pull": pull,
    "twist": twist,
    "slide": slide,
    "insert": insert,
    "set_down": set_down,
    "weigh": weigh,
    "take_hold": take_hold,
}


# -- the chat's tools ------------------------------------------------------------------

_SIDE = {"type": "string", "enum": ["left", "right"]}
_WAY = {
    "anyOf": [
        {"type": "string", "enum": ["in", "out", *WAYS]},
        {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        },
    ],
    "description": "in: the way the fingers point. out: back. forward, left, up and so on, or [x, y, z]: torso frame.",
}
_UNTIL = {
    "type": "array",
    "items": {"type": "string", "enum": list(UNTIL)},
    "description": "What ends it, whichever comes first. force: it pushes back with force_n. touch: it starts to push back. gives_way: the push drops suddenly. free: it stops pushing back. stuck: no further at force_n.",
}
_IMAGE = {
    "type": "object",
    "properties": {
        "camera": {"type": "string"},
        "box": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4,
        },
    },
    "required": ["camera", "box"],
    "additionalProperties": False,
    "description": "Also end when this part of the last image from a camera changes: a lamp comes on, a gap opens. box is x1, y1, x2, y2 in pixels.",
}
_HINGE = {
    "anyOf": [
        {"type": "string", "enum": ["find"]},
        {
            "type": "object",
            "properties": {
                "point_cm": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "axis": _WAY,
            },
            "required": ["point_cm"],
            "additionalProperties": False,
        },
    ],
    "description": "For something that swings: a point on its hinge (torso frame) and the hinge's axis (default up), or find, to follow how it moves.",
}
_TIP = {
    "type": "number",
    "description": "How far what the gripper holds sticks out past the fingertips (cm).",
}


def _n(description: str) -> dict[str, Any]:
    return {"type": "number", "description": description}


TOOLS: tuple[tuple[str, str, dict[str, Any], list[str]], ...] = (
    (
        "push",
        "Push something by feel, in a straight line or round a hinge: press a "
        "button or a switch, close a door or a drawer, seat a plug, or touch a "
        "point lightly to measure it (until touch). Start within a few cm of it, "
        "with the jaws closed for a button. It goes slowly and pushes at most "
        "force_n. It says what ended it, the push along the way, and where the "
        "surface was (found). It goes back to where it started unless then is "
        "stay. It returns that arm's wrist image.",
        {
            "arm": _SIDE,
            "direction": _WAY,
            "distance_cm": _n("At most this far (default 10)."),
            "force_n": _n("The hardest it pushes (N, default 5)."),
            "until": _UNTIL,
            "image_changes": _IMAGE,
            "hinge": _HINGE,
            "angle_deg": _n("With a hinge: how far round."),
            "hold_s": _n("Keep pushing this long once it pushes back with force_n."),
            "speed_cm_s": _n("Default 2."),
            "tip_cm": _TIP,
            "then": {"type": "string", "enum": ["back", "stay"]},
        },
        ["arm"],
    ),
    (
        "pull",
        "Pull what the gripper holds or hooks: open a drawer, unplug, peel "
        "something off. Take it with take_hold first. It goes straight and gives "
        "way sideways, so a drawer leads it. For a door or a lid give hinge: it "
        "goes round it, and with find it learns the hinge from how it moves and "
        "reports it. To pull until something comes loose, use until gives_way. It "
        "returns that arm's wrist image.",
        {
            "arm": _SIDE,
            "direction": _WAY,
            "distance_cm": _n("How far (default 15)."),
            "force_n": _n("The hardest it pulls (N, default 8)."),
            "hinge": _HINGE,
            "angle_deg": _n("With a hinge: stop after it swung this far."),
            "turn_gripper": {
                "type": "boolean",
                "description": "With a hinge: the gripper turns with the door (default). false for a round handle that turns in the fingers.",
            },
            "until": _UNTIL,
            "image_changes": _IMAGE,
            "speed_cm_s": _n("Default 3."),
            "then": {"type": "string", "enum": ["stay", "back"]},
        },
        ["arm"],
    ),
    (
        "twist",
        "Turn a lid, a cap or a knob the gripper holds, about the way its fingers "
        "point. angle_deg is clockwise seen from behind the gripper: plus to "
        "tighten a lid from above, minus to undo it. It opens, turns back and "
        "takes it again as often as it needs to. until tight ends it when it "
        "holds torque_nm, loose when it comes free. It returns that arm's wrist "
        "image.",
        {
            "arm": _SIDE,
            "angle_deg": _n("How far in all, up to 1440."),
            "torque_nm": _n("The hardest it turns (Nm, default 1, at most 3)."),
            "until": {"type": "string", "enum": ["tight", "loose"]},
            "regrasp": {"type": "boolean"},
            "axis": _WAY,
        },
        ["arm", "angle_deg"],
    ),
    (
        "slide",
        "Go along a surface while pressing on it lightly: wipe, scrape, or feel "
        "for an edge. It comes down on the surface by itself and follows it up and "
        "down. press is the way into the surface, direction the way along it. "
        "times goes back and forth, step_cm moves over after each. It returns "
        "that arm's wrist image.",
        {
            "arm": _SIDE,
            "direction": _WAY,
            "distance_cm": _n("How far along it."),
            "press": _WAY,
            "press_n": _n("How hard it presses (N, default 3)."),
            "force_n": _n("The hardest it pushes along (N, default 8)."),
            "until": {
                "type": "string",
                "enum": ["edge", "bump"],
                "description": "edge: the surface ends. bump: something is in the way.",
            },
            "times": {"type": "integer", "minimum": 1, "maximum": 20},
            "step_cm": _n("Sideways between two strokes."),
            "speed_cm_s": _n("Default 3."),
            "tip_cm": _TIP,
        },
        ["arm", "direction", "distance_cm"],
    ),
    (
        "insert",
        "Put what the gripper holds into an opening: a plug, a pin, a wire, a "
        "part. Bring its tip to 1 to 3 cm in front of the opening first, pointing "
        "at it. It touches the surface, searches the opening in a small spiral "
        "with a light push, pushes the part in until it is seated, then measures "
        "the middle by touching the sides. found is where that is, good to a "
        "fraction of a millimetre: keep it, and the next one needs no search. It "
        "returns that arm's wrist image.",
        {
            "arm": _SIDE,
            "depth_cm": _n("How deep it goes in."),
            "tip_cm": _TIP,
            "direction": _WAY,
            "gap_cm": _n(
                "The surface is at most this far ahead of the tip (default 3). "
                "Touching later means it went straight in."
            ),
            "search_mm": _n("How far round to search (default 6)."),
            "clearance_mm": _n("How much wider the opening is (default 1)."),
            "force_n": _n("The hardest it pushes in (N, default 8)."),
            "measure": {
                "type": "boolean",
                "description": "false: skip measuring the middle.",
            },
        },
        ["arm", "depth_cm", "tip_cm"],
    ),
    (
        "set_down",
        "Lower what the gripper holds until it stands, by feel, then let go and "
        "rise: for something heavy, tall or fragile, or a surface whose height you "
        "don't know. Hold it over a clear spot first. It returns that arm's wrist "
        "image.",
        {
            "arm": _SIDE,
            "distance_cm": _n("At most this far down (default 15)."),
            "below_cm": _n("How far its bottom is below the fingertips."),
            "press_n": _n("Stands when it pushes back this much (N)."),
            "open": {"type": "boolean", "description": "false: keep holding it."},
        },
        ["arm"],
    ),
    (
        "weigh",
        "Weigh what the gripper holds by moving it a little up and down, and say "
        "where its middle is. Later moves by feel take its weight into account. "
        "For a good figure call it first with empty true, with nothing in the "
        "gripper, near the same place and turned the same way. Good to about 100 "
        "g, 50 g after that. It returns that arm's wrist image.",
        {"arm": _SIDE, "empty": {"type": "boolean"}},
        ["arm"],
    ),
    (
        "take_hold",
        "Take hold of a handle, a tab or an edge from any side, to pull or turn "
        "it. Give its place by a pixel (camera, x, y) or in cm in the torso frame. "
        "pointing is the way the fingers go in, close_along the line they close "
        "on. pinch closes on it. hook goes in beside it with the jaws closed, so a "
        "pull catches it. It stops at the first touch. It returns that arm's "
        "wrist image.",
        {
            "arm": _SIDE,
            "camera": {"type": "string"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "x_cm": {"type": "number"},
            "y_cm": {"type": "number"},
            "z_cm": {"type": "number"},
            "pointing": _WAY,
            "close_along": _WAY,
            "fingers_deg": _n("Instead of close_along, as in move_gripper_to."),
            "style": {"type": "string", "enum": ["pinch", "hook"]},
            "depth_cm": _n("How far past the place the fingertips go (default 1)."),
            "open_cm": _n("How wide the jaws are on the way in."),
        },
        ["arm"],
    ),
)

PROMPT = """\
- For anything you do by touch, use push (a button, a switch, closing a door), \
pull (a drawer, a door, a plug), twist (a lid, a knob), slide (wiping, finding \
an edge), insert (a plug, a pin or a wire into an opening) and set_down. They \
push no harder than you ask and stop when something happens. Get within a few \
cm of the thing first, and take a handle with take_hold. Start with a light \
force and raise it only when it ends with stuck. Read ended and why, then \
look at the wrist image. A push is told from about 2 N sideways and 4 N along \
the fingers: less reads as nothing. found in a result is where a touch was, \
as the arm's own joints: for a fixture, find it once and keep it.
"""


def label(name: str, args: dict[str, Any]) -> str | None:
    """A short line for the page about a call of one of these tools."""
    arm = args.get("arm")
    side = f"{arm} " if arm in ("left", "right") else ""
    if name == "push":
        until = args.get("until")
        if until in (["touch"], "touch"):
            return f"Touching with the {side}gripper"
        return f"Pushing with the {side}gripper"
    if name == "twist":
        degrees = args.get("angle_deg")
        if isinstance(degrees, (int, float)) and degrees < 0:
            return f"Undoing with the {side}gripper"
        return f"Turning with the {side}gripper"
    return {
        "pull": f"Pulling with the {side}gripper",
        "slide": f"Sliding the {side}gripper along a surface",
        "insert": f"Inserting with the {side}gripper",
        "set_down": f"Setting down what the {side}gripper holds",
        "weigh": (
            f"Weighing the empty {side}gripper"
            if args.get("empty") is True
            else f"Weighing what the {side}gripper holds"
        ),
        "take_hold": f"Taking hold with the {side}gripper",
    }.get(name)


def chat_tools(
    chat: Any,
    tool: Callable[..., Any],
    schema: Callable[[dict[str, Any], list[str]], dict[str, Any]],
    gripped: Callable[..., dict[str, Any]],
) -> list[Any]:
    """The tools, for :func:`.chat.server_tools`."""

    def work(name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = RUN[name](chat.tools, args)
        if name == "set_down" and "opened" in result:
            return gripped(args["arm"], result, closed=False)
        if name == "take_hold" and "holding" in result:
            return gripped(args["arm"], result, closed=True)
        return result

    def one(name: str, text: str, props: dict[str, Any], required: list[str]) -> Any:
        @tool(name, text, schema(props, required))
        async def run(args: dict[str, Any]) -> dict[str, Any]:
            return await chat.steer(
                name, str(args.get("arm")), lambda: work(name, args)
            )

        return run

    return [one(*spec) for spec in TOOLS]
