"""Both arms on one object: a carton, a crate, a tray too big for one gripper.

``hold_with_both`` brings the two grippers, closed, to the object's two sides,
pointing at each other, and presses them in together until each one is held
back by it (the arms' own joints say so), then a little more so they squeeze
it. ``move_both`` moves the two grippers by the same step along straight
lines, at the same time, so what they hold between them moves as one piece
and turns about its middle. ``let_go_with_both`` backs both out sideways.

The grippers move together on one joint path for both arms
(:meth:`~almond_axol.jog.controller.JogController.play_joints` with
``"both"``): each knot of the straight lines is solved for each arm from the
knot before, so neither arm swings to another posture on the way. While
something is held, the scene's points round it don't count as obstacles,
since the arms touch it on purpose. The base and the lift can move while
both arms hold: the arms keep their place on the torso.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from . import repeat
from .comply import JogArm
from .grasp import orient_at
from .robot import AgentError, RobotTools, _cm

TOOL_NAMES = ("hold_with_both", "move_both", "let_go_with_both")
SIDES = ("left", "right")
# How far apart the knots of a straight line are (m, rad).
KNOT_M = 0.01
KNOT_RAD = math.radians(3.0)
# The most one call moves (m) and turns (degrees).
MOST_M = 0.40
MOST_DEG = 45.0
# How fast the joints go (rad/s of the joint that moves most): carrying, and
# pressing in.
CARRY_RAD_S = 0.35
PRESS_RAD_S = 0.12
# Holding something, slow enough that the robot keeps learning its weight
# (which then doesn't count as a push: teleop/core.py's held load), after a
# pause for it to learn it standing still (s).
HELD_RAD_S = 0.15
LEARN_S = 1.5
# Each knot is reached to this (m) and this (degrees) or the move is refused.
REACH_M = 0.003
REACH_DEG = 1.0
# A gripper is held back by the object when it stands this far (m) short of
# where it is sent, along the way it presses.
HELD_BACK_M = 0.003
# Round what is held, this much (m) beyond its size is left out of the scene.
HELD_CLEAR_M = 0.04
# How hard (Nm off gravity) each arm's joints may push while both hold
# something: the squeeze and the weight are meant (the controller's
# allow_contact, said again every RENEW_S).
HOLD_NM = 20.0
RENEW_S = 0.1
# How far the side of closed fingers is from their middle (m).
FINGER_SIDE_M = 0.02
# Going to its side, what is this close to it (m) counts as it.
NEAR_M = 0.02
# Pointing down, the grippers come to this far (m) over its top first.
ABOVE_M = 0.06
POINTING = ("forward", "down", "inward")
# Pointing forward, the grippers go in along its sides as far as both reach
# (to its middle at most), and at least this far (m).
IN_LEAST_M = 0.05
# Pointing forward, the grippers start this far (m) in front of it.
FRONT_M = 0.10

PROMPT = """\
- For something too big or heavy for one gripper (a carton, a crate, a tray), \
use hold_with_both with its middle and its width between the arms, then \
move_both to lift and carry it (the base and the lift can move while both hold), \
and let_go_with_both once it stands. Lift a little first and check squeeze_mm.
"""


@dataclass
class Held:
    """What both arms hold: its middle and half-size (m, torso frame), the
    way across it from the right gripper to the left (a unit vector), and
    the joints both arms were sent to when it was taken."""

    centre: np.ndarray
    half: np.ndarray
    across: np.ndarray
    turn_deg: float
    pressed_m: float
    standoff: float = 0.1
    q: np.ndarray = field(default_factory=lambda: np.zeros(14))


_HELD: WeakKeyDictionary[RobotTools, Held] = WeakKeyDictionary()


class _InContact:
    """Says, again and again, that both arms push on purpose
    (:meth:`~almond_axol.jog.controller.JogController.allow_contact`),
    until :meth:`stop`."""

    def __init__(self, session: Any, torque: float) -> None:
        self._allow = getattr(
            getattr(session, "controller", None), "allow_contact", None
        )
        self._torque = torque
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        if self._allow is not None:
            self._say(torque)
            self._thread = threading.Thread(
                target=self._run, name="both-arms-contact", daemon=True
            )
            self._thread.start()

    def _say(self, torque: float | None) -> None:
        assert self._allow is not None
        for arm in SIDES:
            self._allow(arm, torque)

    def _run(self) -> None:
        while not self._done.wait(RENEW_S):
            self._say(self._torque)

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(1.0)
            self._say(None)


_CONTACT: WeakKeyDictionary[RobotTools, _InContact] = WeakKeyDictionary()


def _in_contact(tools: RobotTools, session: Any) -> None:
    if tools not in _CONTACT:
        _CONTACT[tools] = _InContact(session, HOLD_NM)


def _out_of_contact(tools: RobotTools) -> None:
    keeper = _CONTACT.pop(tools, None)
    if keeper is not None:
        keeper.stop()


def held(tools: RobotTools) -> Held | None:
    return _HELD.get(tools)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _arm_q(q: np.ndarray, arm: str) -> np.ndarray:
    return np.asarray(q, np.float64)[repeat.span(arm)]


def _tips(session: Any, q: np.ndarray) -> dict[str, np.ndarray]:
    return {arm: repeat.tip_of(session, arm, _arm_q(q, arm)) for arm in SIDES}


def _knots_for(front: np.ndarray, along: float, depth: float) -> int:
    """How many knots of the way in along ``front`` (m) take the grippers
    ``along`` (m) past its front."""
    far = float(np.linalg.norm(front))
    n = max(1, math.ceil(far / KNOT_M))
    need = FRONT_M + min(along, depth / 2.0)
    return min(n, math.ceil(n * need / far))


def _solve(session: Any, q: np.ndarray, targets: dict[str, np.ndarray]) -> np.ndarray:
    """Both arms' joints (14) for the tip poses ``targets`` (4x4), each arm
    from its joints in ``q``. Raises when one isn't reached."""
    kin = repeat.kinematics(session)
    out = np.asarray(q, np.float64).copy()
    for arm, T in targets.items():
        at = kin.solve(
            out, arm, (T[:3, 3], T[:3, :3]),
            position_tolerance=1e-5, orientation_tolerance=1e-4, max_iterations=120,
        )  # fmt: skip
        own = np.asarray(at.q, np.float64)[repeat.span(arm)]
        mm, deg = repeat.apart(repeat.tip_of(session, arm, own), T)
        if mm > REACH_M * 1000.0 or deg > REACH_DEG:
            raise AgentError(
                f"The {arm} arm can't reach that far ({mm:.0f} mm short). Move "
                "the base or the lift closer, or move less."
            )
        out[repeat.span(arm)] = own
    return out


def _line(
    session: Any,
    q: np.ndarray,
    shift: np.ndarray,
    turn_deg: float,
    about: np.ndarray,
    arms: tuple[str, ...] = SIDES,
    apart: dict[str, np.ndarray] | None = None,
    *,
    partial: bool = False,
) -> list[np.ndarray]:
    """Knots (14 joints each) moving the tips of ``arms`` by ``shift`` (m)
    and turning them ``turn_deg`` about the upright through ``about``,
    together; ``apart``: a further step of each arm's own (m). ``partial``:
    the knots up to the first that isn't reached, instead of refusing."""
    start = _tips(session, q)
    far = max(
        float(np.linalg.norm(shift)),
        *(float(np.linalg.norm(v)) for v in (apart or {}).values()),
        0.0,
    )
    n = max(
        1, math.ceil(far / KNOT_M), math.ceil(math.radians(abs(turn_deg)) / KNOT_RAD)
    )
    rows, at = [], np.asarray(q, np.float64)
    for k in range(1, n + 1):
        f = k / n
        R = _rot_z(turn_deg * f)
        targets = {}
        for arm in arms:
            T = start[arm].copy()
            T[:3, 3] = about + R @ (T[:3, 3] - about) + shift * f
            if apart is not None and arm in apart:
                T[:3, 3] += apart[arm] * f
            T[:3, :3] = R @ T[:3, :3]
            targets[arm] = T
        try:
            at = _solve(session, at, targets)
        except AgentError:
            if partial:
                return rows
            raise
        rows.append(at.copy())
    return rows


def _without(scene: Any, box: Held | None, clear: float) -> Any:
    """``scene`` without its points in ``box`` grown by ``clear`` (m)."""
    if scene is None or box is None or not len(scene):
        return scene
    R = _rot_z(box.turn_deg)
    local = (np.asarray(scene.points) - box.centre) @ R
    inside = np.all(np.abs(local) <= box.half + clear, axis=1)
    return scene.subset(~inside)


def _obstacles(tools: RobotTools, box: Held | None) -> Any:
    return _without(tools._obstacles(), box, HELD_CLEAR_M)  # noqa: SLF001


@contextlib.contextmanager
def _ignoring(tools: RobotTools, box: Held, clear: float) -> Iterator[None]:
    """The tools' own planned moves leave ``box`` out of the scene."""
    own = tools._obstacles  # noqa: SLF001

    def scene(*args: Any, **kw: Any) -> Any:
        return _without(own(*args, **kw), box, clear)

    tools._obstacles = scene  # type: ignore[method-assign]  # noqa: SLF001
    try:
        yield
    finally:
        del tools._obstacles  # noqa: SLF001


def _play(
    tools: RobotTools,
    rows: list[np.ndarray],
    speed: float,
    box: Held | None,
    *,
    touch: bool = False,
) -> None:
    from ..jog.session import JogError  # noqa: PLC0415

    session = tools._session()  # noqa: SLF001
    play = getattr(session, "play_joints", None)
    if play is None:
        raise AgentError("This robot can't move both arms together.")
    way = [np.stack([np.r_[_arm_q(r, "left"), _arm_q(r, "right")] for r in rows])]
    try:
        move = play(
            "both", way, speeds=speed, touch=touch, obstacles=_obstacles(tools, box)
        )
    except JogError as exc:
        raise AgentError(str(exc)) from exc
    if move.get("id") is not None:
        tools._wait(session, int(move["id"]), reach=False)  # noqa: SLF001


def _short(session: Any, arm: str, inward: np.ndarray) -> float | None:
    """How far (m) ``arm``'s gripper stands short of where it is sent, along
    ``inward``: what holds it back. None without a measured position."""
    reader = JogArm(session, arm)
    try:
        measured = reader.measured()
        sent = reader.command()
    finally:
        close = getattr(reader, "close", None)
        if close is not None:
            close()
    if measured is None:
        return None
    a = repeat.tip_of(session, arm, sent)[:3, 3]
    b = repeat.tip_of(session, arm, measured)[:3, 3]
    return float((a - b) @ inward)


def hold_with_both(
    tools: RobotTools,
    centre: tuple[float, float, float],
    width: float,
    *,
    depth: float = 0.2,
    height: float = 0.2,
    press_z: float | None = None,
    turn_deg: float = 0.0,
    squeeze: float = 0.02,
    standoff: float = 0.10,
    pointing: str = "forward",
) -> dict[str, Any]:
    """Take hold of an object between both grippers (module docs).
    ``centre`` (m, torso frame) is the middle of its top, ``width`` (m)
    its size between them, ``press_z`` the height they press at (default:
    half way down its sides), along the torso's y turned ``turn_deg`` about
    the upright. ``squeeze``: how far past its sides they are sent.
    ``pointing``: ``forward``, the grippers along its sides from in front,
    the arms beside it (a shelf, a table); ``down``, beside its sides from
    above (nothing over it); ``inward``, at each other."""
    if pointing not in POINTING:
        raise AgentError(f"pointing is {' or '.join(POINTING)}.")
    tools._check()  # noqa: SLF001
    if _HELD.get(tools) is not None:
        raise AgentError("Both arms already hold something. Let go first.")
    top = np.array([float(v) for v in centre], np.float64)
    if top.shape != (3,) or not np.all(np.isfinite(top)):
        raise AgentError("Give the middle of its top as x, y and z in cm.")
    if not 0.02 <= height <= 0.8:
        raise AgentError("height_cm is 2 to 80.")
    c = top - np.array([0.0, 0.0, height / 2.0])
    press = c[2] if press_z is None else float(press_z)
    if not top[2] - height <= press <= top[2]:
        raise AgentError("press_cm is between its top and its bottom.")
    if not 0.05 <= width <= 0.6:
        raise AgentError("The width between the arms is 5 to 60 cm.")
    if not 0.0 < squeeze <= 0.05:
        raise AgentError("squeeze_cm is up to 5.")
    session = tools._session()  # noqa: SLF001
    across = _rot_z(turn_deg) @ np.array([0.0, 1.0, 0.0])
    box = Held(
        centre=c,
        half=np.array([depth / 2.0, width / 2.0, height / 2.0]),
        across=across,
        turn_deg=float(turn_deg),
        pressed_m=0.0,
        standoff=standoff,
    )
    steps: list[str] = []
    # Each gripper closed, beside its side of the object and above it (or at
    # the height it presses at, pointing inward), on a planned way round the
    # scene.
    above = top[2] + ABOVE_M if pointing == "down" else press
    ahead = _rot_z(turn_deg) @ np.array([1.0, 0.0, 0.0])
    # Pointing forward, they start in front of it and go in along its sides.
    front = ahead * (depth / 2.0 + FRONT_M) if pointing == "forward" else np.zeros(3)
    for arm, sign in (("left", 1.0), ("right", -1.0)):
        side = sign * across
        at = c + side * (width / 2.0 + standoff) - front
        at[2] = above
        _, quaternion = tools._tip(session, arm)  # noqa: SLF001
        # A tip's +z points back up the gripper, away from where it points.
        if pointing == "down":
            # The fingers' closing line along the side, so the side of the
            # closed fingers presses on it.
            turns = [
                orient_at(np.array([0.0, 0.0, 1.0]), math.radians(a), quaternion)
                for a in (turn_deg, turn_deg + 90.0)
            ]
        elif pointing == "forward":
            turns = [
                orient_at(-ahead, math.radians(a), quaternion) for a in (0.0, 90.0)
            ]
        else:
            turns = [orient_at(side, math.radians(a), quaternion) for a in (90.0, 0.0)]
        for k, q in enumerate(turns):
            try:
                # It ends next to the object, which is planned round but
                # may be come near. Pointing forward or down it ends clear of
                # it (in front, or above), so it goes at the planned speed;
                # only pointing inward, beside its side, may it touch.
                with _ignoring(tools, box, NEAR_M):
                    tools.move_to(
                        arm,
                        [float(v) for v in at],
                        q,
                        grip=0.0,
                        reach=False,
                        touch=pointing == "inward",
                    )
                break
            except AgentError:
                if k == len(turns) - 1:
                    raise
        steps.append(f"the {arm} gripper went beside it, {_cm(standoff)} cm away")
    inward = {"left": -across, "right": across}
    # The side of the closed fingers meets it before their middle does.
    press_in = {
        arm: inward[arm] * (standoff + squeeze - FINGER_SIDE_M) for arm in SIDES
    }
    q_now = np.asarray(session.current_q(), np.float64)
    # In along its sides (forward) or down beside them (down), as far as both
    # reach the press from. It doesn't count as in the way now.
    if pointing == "forward":
        rows_in = _line(session, q_now, front, 0.0, c, partial=True)
    elif above > press:
        rows_in = _line(session, q_now, np.array([0.0, 0.0, press - above]), 0.0, c)
    else:
        rows_in = []
    least = 0 if pointing != "forward" else _knots_for(front, IN_LEAST_M, depth)
    rows: list[np.ndarray] = []
    if len(rows_in) < least:
        raise AgentError(
            "The arms can't reach along its sides from here. Drive the base "
            "closer, or raise or lower the lift so its sides are at the "
            "grippers' height."
        )
    for k in range(len(rows_in), least - 1, -1):
        start = rows_in[k - 1] if k else q_now
        try:
            rows = _line(session, start, np.zeros(3), 0.0, c, apart=press_in)
            rows_in = rows_in[:k]
            break
        except AgentError:
            if k == least:
                raise AgentError(
                    "The arms can't reach along its sides from here. Drive the "
                    "base closer, or raise or lower the lift so its sides are "
                    "at the grippers' height."
                ) from None
    if rows_in:
        _play(tools, rows_in, CARRY_RAD_S, box)
        if pointing == "down":
            steps.append("both went down beside its sides")
        else:
            went = (
                float(np.linalg.norm(front))
                * len(rows_in)
                / max(1, math.ceil(float(np.linalg.norm(front)) / KNOT_M))
            )
            along = went - FRONT_M
            steps.append(
                f"both went in {_cm(along)} cm along its sides, as far as both reach"
            )
    # In together, past the sides by squeeze: pushing on it is meant now.
    _in_contact(tools, session)
    try:
        _play(tools, rows, PRESS_RAD_S, box, touch=True)
    except AgentError:
        _out_of_contact(tools)
        raise
    short = {arm: _short(session, arm, inward[arm]) for arm in SIDES}
    out: dict[str, Any] = {"steps": steps, "width_cm": _cm(width)}
    measured = {k: v for k, v in short.items() if v is not None}
    if measured:
        out["squeeze_mm"] = {k: round(v * 1000.0, 1) for k, v in measured.items()}
        loose = [arm for arm, v in measured.items() if v < HELD_BACK_M]
        if loose:
            try:
                _back_out(tools, session, box, standoff)
            finally:
                _out_of_contact(tools)
            raise AgentError(
                f"The {' and '.join(loose)} gripper met nothing where the object "
                "should be, so both backed out. Measure its sides again: its "
                "middle or its width is off."
            )
    else:
        out["note"] = "This robot can't tell whether the grippers press on it."
    steps.append("both grippers pressed in on its sides")
    box.pressed_m = standoff + squeeze - FINGER_SIDE_M
    box.q = np.asarray(session.current_q(), np.float64)
    _HELD[tools] = box
    out["holding"] = True
    out["next"] = (
        "Lift it a little with move_both (dz_cm 2) and check squeeze_mm again "
        "before carrying it."
    )
    return out


def move_both(
    tools: RobotTools,
    shift: tuple[float, float, float],
    *,
    turn_deg: float = 0.0,
) -> dict[str, Any]:
    """Move both grippers by ``shift`` (m, torso frame) and turn them
    ``turn_deg`` about the upright through the middle of what they hold,
    together, along straight lines."""
    tools._check()  # noqa: SLF001
    d = np.array([float(v) for v in shift], np.float64)
    if d.shape != (3,) or not np.all(np.isfinite(d)) or not math.isfinite(turn_deg):
        raise AgentError("The move must be finite numbers.")
    if float(np.linalg.norm(d)) > MOST_M:
        raise AgentError(f"Move at most {round(MOST_M * 100)} cm at a time.")
    if abs(turn_deg) > MOST_DEG:
        raise AgentError(f"Turn at most {round(MOST_DEG)} degrees at a time.")
    if not np.any(d) and not turn_deg:
        raise AgentError("Give a distance to move or an angle to turn.")
    session = tools._session()  # noqa: SLF001
    box = _HELD.get(tools)
    q_now = np.asarray(session.current_q(), np.float64)
    tips = _tips(session, q_now)
    about = (
        box.centre
        if box is not None
        else (tips["left"][:3, 3] + tips["right"][:3, 3]) / 2.0
    )
    rows = _line(session, q_now, d, float(turn_deg), about)
    # Holding, the arms push on what they hold all the way: a move that
    # touches, as far as stopping for a push goes.
    if box is not None:
        tools._sleep(LEARN_S)  # noqa: SLF001
    try:
        _play(
            tools,
            rows,
            CARRY_RAD_S if box is None else HELD_RAD_S,
            box,
            touch=box is not None,
        )
    except AgentError as exc:
        if box is None:
            raise
        # A stop lets the arms go: what they held may have fallen.
        _HELD.pop(tools, None)
        _out_of_contact(tools)
        raise AgentError(
            f"{exc} The arms may have let go of what they held. Look with the "
            "overhead camera before anything else."
        ) from None
    out: dict[str, Any] = {"moved_cm": [_cm(v) for v in d]}
    if turn_deg:
        out["turned_deg"] = round(float(turn_deg), 1)
    if box is not None:
        box.centre = about + d
        box.turn_deg += float(turn_deg)
        box.across = _rot_z(float(turn_deg)) @ box.across
        inward = {"left": -box.across, "right": box.across}
        short = {arm: _short(session, arm, inward[arm]) for arm in SIDES}
        measured = {k: v for k, v in short.items() if v is not None}
        if measured:
            out["squeeze_mm"] = {k: round(v * 1000.0, 1) for k, v in measured.items()}
            loose = [arm for arm, v in measured.items() if v < HELD_BACK_M]
            if loose:
                out["warning"] = (
                    f"The {' and '.join(loose)} gripper no longer presses on it: "
                    "it may have slipped or dropped. Look before going on."
                )
        out["holding_at_cm"] = [_cm(v) for v in box.centre]
    out.update(_where(tools, session))
    return out


def _back_out(tools: RobotTools, session: Any, box: Held, distance: float) -> None:
    q_now = np.asarray(session.current_q(), np.float64)
    outward = {"left": box.across * distance, "right": -box.across * distance}
    rows = _line(session, q_now, np.zeros(3), 0.0, box.centre, apart=outward)
    _play(tools, rows, PRESS_RAD_S, box, touch=True)


def let_go_with_both(tools: RobotTools, *, back: float = 0.08) -> dict[str, Any]:  # noqa: D417
    """Back both grippers out of what they hold, sideways, by ``back`` past
    where they first pressed."""
    tools._check()  # noqa: SLF001
    box = _HELD.get(tools)
    if box is None:
        raise AgentError("Both arms hold nothing together.")
    if not 0.0 < back <= 0.2:
        raise AgentError("back_cm is up to 20.")
    session = tools._session()  # noqa: SLF001
    try:
        _back_out(tools, session, box, box.pressed_m - box.standoff + back)
    finally:
        _out_of_contact(tools)
    del _HELD[tools]
    out: dict[str, Any] = {"let_go": True, "left_at_cm": [_cm(v) for v in box.centre]}
    out.update(_where(tools, session))
    return out


def _where(tools: RobotTools, session: Any) -> dict[str, Any]:
    q = np.asarray(session.current_q(), np.float64)
    return {
        "grippers_cm": {
            arm: [_cm(v) for v in T[:3, 3]] for arm, T in _tips(session, q).items()
        }
    }


# -- for the chat --------------------------------------------------------------------


def _m(args: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = args.get(key, default)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AgentError(f"{key} must be a number.")
    return float(value) / 100.0


TOOLS = (
    (
        "hold_with_both",
        "Take hold of something too big or heavy for one gripper (a carton, a "
        "crate, a tray) with both arms: the grippers, closed, go to its two "
        "sides and press in together until each feels it, then squeeze. Give "
        "the middle of its top (as survey gives it), its width between the "
        "arms and how tall it is. squeeze_mm in the result says how hard each presses "
        "(more is firmer).",
        {
            "x_cm": {"type": "number", "description": "Middle, forward (torso)."},
            "y_cm": {"type": "number", "description": "Middle, left (torso)."},
            "top_cm": {
                "type": "number",
                "description": "The height of its top (torso), as survey gives it.",
            },
            "press_cm": {
                "type": "number",
                "description": "The height to press at (torso). Default: half way "
                "down its sides.",
            },
            "width_cm": {
                "type": "number",
                "description": "Its size between the arms, side to side.",
            },
            "depth_cm": {"type": "number", "description": "Its size front to back."},
            "height_cm": {
                "type": "number",
                "description": "How tall it is. Default 20.",
            },
            "turn_deg": {
                "type": "number",
                "description": "How far its sides are turned from facing the "
                "arms (positive: turned left). Default 0.",
            },
            "pointing": {
                "type": "string",
                "enum": list(POINTING),
                "description": "forward (default): the grippers go in along its "
                "sides from in front, the arms beside it, as for a shelf. down: "
                "they come down beside its sides, when nothing is over it. "
                "inward: they point at each other, for something low and narrow.",
            },
            "standoff_cm": {
                "type": "number",
                "description": "How far beside its sides the grippers stop before "
                "pressing in. Default 10.",
            },
            "squeeze_cm": {
                "type": "number",
                "description": "How far past its sides the grippers are sent: "
                "more squeezes harder. Default 2; 3 for a heavy one.",
            },
        },
        ["x_cm", "y_cm", "top_cm", "width_cm"],
    ),
    (
        "move_both",
        "Move both grippers together along straight lines, by the same step, "
        "so what they hold between them moves as one piece: lift it, carry it, "
        "set it down, or turn it about its middle. Without anything held it "
        "moves both grippers alike.",
        {
            "dx_cm": {"type": "number", "description": "Forward (torso)."},
            "dy_cm": {"type": "number", "description": "Left (torso)."},
            "dz_cm": {"type": "number", "description": "Up (torso)."},
            "turn_deg": {
                "type": "number",
                "description": "Turn about the upright through its middle "
                "(positive: to the left).",
            },
        },
        [],
    ),
    (
        "let_go_with_both",
        "Let go of what both arms hold: both grippers back out sideways "
        "together. Set it down on something first.",
        {"back_cm": {"type": "number", "description": "How far back. Default 8."}},
        [],
    ),
)


def run(tools: RobotTools, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "hold_with_both":
        return hold_with_both(
            tools,
            (_m(args, "x_cm"), _m(args, "y_cm"), _m(args, "top_cm")),
            _m(args, "width_cm"),
            press_z=None if args.get("press_cm") is None else _m(args, "press_cm"),
            depth=_m(args, "depth_cm", 20.0),
            height=_m(args, "height_cm", 20.0),
            turn_deg=float(args.get("turn_deg", 0.0)),
            squeeze=_m(args, "squeeze_cm", 2.0),
            pointing=str(args.get("pointing", "forward")),
            standoff=_m(args, "standoff_cm", 10.0),
        )
    if name == "move_both":
        return move_both(
            tools,
            (_m(args, "dx_cm"), _m(args, "dy_cm"), _m(args, "dz_cm")),
            turn_deg=float(args.get("turn_deg", 0.0)),
        )
    if name == "let_go_with_both":
        return let_go_with_both(tools, back=_m(args, "back_cm", 8.0))
    raise AgentError(f"No tool {name}.")


def label(name: str, args: dict[str, Any]) -> str | None:
    return {
        "hold_with_both": "Taking hold with both arms",
        "move_both": "Moving both arms together",
        "let_go_with_both": "Letting go with both arms",
    }.get(name)


def chat_tools(chat: Any, tool: Any, schema: Any) -> list[Any]:
    """The tools, for :func:`.chat.server_tools`."""

    def one(name: str, text: str, props: dict[str, Any], required: list[str]) -> Any:
        @tool(name, text, schema(props, required))
        async def go(args: dict[str, Any]) -> dict[str, Any]:
            return await chat.steer(name, "both", lambda: run(chat.tools, name, args))

        return go

    return [one(*spec) for spec in TOOLS]
