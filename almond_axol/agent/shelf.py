"""Taking a box out of a shelf, in one call: ``take_from_shelf``.

A box on a shelf often has others close on both sides, so no gripper fits
beside it, and the shelf above leaves little room over it. It comes out by its
front:

1. The base drives so the box is in front of the arms, at a reach both arms
   work at (small moves only, through the map's navigation).
2. One gripper (the pinch arm), closed and pointing forward and down, hooks
   inside the box's front wall from above and slides the box forward until its
   front stands past the board's edge.
3. The same gripper takes the front wall between its jaws near its own side
   of the box, one jaw above the wall and one under the box's floor, where it
   now stands past the edge.
4. It draws the box out until its middle is just behind the edge.
5. The other gripper (the support arm), closed, its fingers flat and pointing
   across under the box (turned a little toward the shelf), comes in from the
   box's other side, in front of the edge, and rises until the box rests on it.
   Two grippers side by side in front of the box don't fit: the arm model keeps
   the two arms further apart than that.
6. Both lift the box together, a little, off the board.
7. The base backs away from the shelf with the arms still: the arms don't
   draw back to where they bend badly. Without a base that can move, both arms
   draw back together.

Every leg near the box is a straight line solved knot by knot
(:mod:`.both_arms`), at the planned speed while the grippers are away from it
and slowly where they may touch it. Where a later line must reach far (the jaws
in, the support under it), the arm's posture before it is chosen so that line
goes all the way: a posture with the elbow out to the side, solved from a
neutral seed, keeps each arm clear of the other. The scene's points in and just
round the box, and where it stood before it was slid, don't count as in the way:
the grippers go there on purpose.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import both_arms as bh
from . import repeat
from .grasp import axes_quat, quat_axes
from .robot import AgentError, RobotTools, _cm

TOOL_NAMES = ("take_from_shelf",)
SIDES = ("left", "right")
# Where the arms work best on a box in front of them (m, torso frame): its
# front this far ahead, its middle this far to the side at most. Further off,
# the base drives first (when it is more than BASE_SLACK_M off).
FRONT_X = 0.42
SIDE_Y = 0.04
BASE_SLACK_M = 0.04
BASE_MOST_M = 0.30
# The hook: fingers this far down from forward (degrees; steeper, the wrist
# can't turn on to take its front), this far behind the
# front wall's outside (m), this far below its top (m), coming in from this
# far in front (m) and this high over it (m).
HOOK_PITCH_DEG = 30.0
HOOK_IN_M = 0.012
HOOK_DOWN_M = 0.03
HOOK_FRONT_M = 0.08
HOOK_OVER_M = 0.03
# How far the front stands past the board's edge before the jaws take it (m),
# and how far in past its front they go (m).
OVERHANG_M = 0.06
PINCH_IN_M = 0.045
PINCH_ROOM_M = 0.03
# After the pinch, the box comes out until its middle is this far behind the
# board's edge (m): it still rests on the board until the support is under it.
MIDDLE_BEHIND_M = 0.015
# The jaws take its front this far in from its side (m), on the pinch arm's
# side: the other gripper needs room beside them.
PINCH_SIDE_M = 0.025
# The support comes in from the box's other side, under its floor, once its
# front half stands past the edge (nothing beside it there): its fingertips
# this far in front of the edge (m), from this far beyond its side (m) to this
# far in under it (m), this far below its floor on the way (m), then pressed
# this far past it (m). Two grippers side by side in front of a box under 20 cm
# wide don't fit.
SUPPORT_EDGE_M = 0.045
SUPPORT_OUT_M = 0.06
SUPPORT_IN_M = 0.035
SUPPORT_BELOW_M = 0.015
SUPPORT_PRESS_M = 0.006
# Under it at least this far (m), and back from its front wall after the hook
# at least this far (m).
SUPPORT_LEAST_M = 0.02
# The support's fingers point this far (degrees) from straight across, toward
# the shelf: the gripper behind them stays clear of the board's front.
SUPPORT_YAW_DEG = 35.0
BACK_LEAST_M = 0.04
# A gripper stands this far short of where it is sent when something holds
# it back (m).
PRESSED_M = 0.003
# The lift off the board (m), and how far the base backs away (m) or, without
# a base, the arms draw back (m).
LIFT_M = 0.015
OUT_M = 0.25
ARMS_BACK_M = 0.15
# A joint this close to its limit (rad) is said to be bent far.
LIMIT_MARGIN_RAD = 0.15
# How a move that stopped where it touched ends (RobotTools._wait).
STOPPED_SHORT = "The move stopped before the end."
# Round the box, this much (m) of the scene doesn't count as in the way: the
# board's edge under it and its own walls.
ROUND_M = 0.015
BELOW_M = 0.04

PROMPT = """\
- For a box on a shelf (others close beside it, or no room over it), use \
take_from_shelf with its middle, top and size as survey gives them: one call \
slides it out by its front, takes it from the front and from under it with both \
arms, lifts it and backs the base away. Don't take it apart into nudges.
"""

# Drives the base: forward, left (m) and a turn (rad) in the robot's frame now;
# returns why it didn't get there (None when it did) and how far it moved.
BaseMove = Callable[[float, float, float], tuple[str | None, dict[str, Any]]]


@dataclass
class _Box:
    """The box (m, torso frame): the middle of its top, and its size across
    (y), front to back (x) and up."""

    top: np.ndarray
    across: float
    deep: float
    tall: float

    @property
    def front(self) -> float:
        return float(self.top[0]) - self.deep / 2.0

    @property
    def bottom(self) -> float:
        return float(self.top[2]) - self.tall

    def shifted(self, d: np.ndarray) -> _Box:
        return _Box(self.top + d, self.across, self.deep, self.tall)

    def swept(self, back: float) -> _Box:
        """It and where it stood ``back`` (m) further in, as one box."""
        return _Box(
            self.top + np.array([back / 2.0, 0.0, 0.0]), self.across,
            self.deep + back, self.tall,
        )  # fmt: skip

    def region(self, front_m: float = 0.0, *, below: float = BELOW_M) -> bh.Held:
        """Its room in the scene, grown by :data:`ROUND_M`, down by ``below``
        (the board's edge under it, where a gripper goes under it) and forward
        by ``front_m``."""
        lo = np.array(
            [self.front - ROUND_M - front_m, self.top[1] - self.across / 2 - ROUND_M,
             self.bottom - below],
        )  # fmt: skip
        hi = np.array(
            [self.front + self.deep + ROUND_M, self.top[1] + self.across / 2 + ROUND_M,
             float(self.top[2]) + ROUND_M],
        )  # fmt: skip
        return bh.Held(
            centre=(lo + hi) / 2.0,
            half=(hi - lo) / 2.0,
            across=np.array([0.0, 1.0, 0.0]),
            turn_deg=0.0,
            pressed_m=0.0,
        )


def _quat(ahead: np.ndarray, close: np.ndarray) -> list[float]:
    """The tip's orientation with its fingers pointing ``ahead`` and its jaws
    closing along ``close`` (the tip's +z points back up the gripper)."""
    z = -np.asarray(ahead, np.float64)
    z /= np.linalg.norm(z)
    x = np.asarray(close, np.float64)
    x = x - z * float(x @ z)
    x /= np.linalg.norm(x)
    return axes_quat(x, np.cross(z, x), z)


def _nearer(session: Any, arm: str, quaternion: list[float]) -> list[float]:
    """``quaternion`` or the same grip turned half a turn about the fingers,
    whichever is nearer how ``arm``'s gripper is turned now."""
    now = repeat.tip_of(session, arm, _q(session)[repeat.span(arm)])[:3, :3]
    goal = np.column_stack(quat_axes(quaternion))
    flipped = goal @ np.diag([-1.0, -1.0, 1.0])
    if float(np.trace(now.T @ flipped)) > float(np.trace(now.T @ goal)):
        return axes_quat(flipped[:, 0], flipped[:, 1], flipped[:, 2])
    return quaternion


def _q(session: Any) -> np.ndarray:
    return np.asarray(session.current_q(), np.float64)


def _tip(session: Any, arm: str) -> np.ndarray:
    return repeat.tip_of(session, arm, _q(session)[repeat.span(arm)])[:3, 3]


def _play(
    tools: RobotTools,
    rows: list[np.ndarray],
    speed: float,
    region: bh.Held | None,
    *,
    touch: bool,
) -> bool:
    """Play joint rows for both arms, the scene in ``region`` left out.
    False when a move that may touch stopped short where it touched."""
    from ..jog.session import JogError  # noqa: PLC0415

    if not rows:
        return True
    session = tools._session()  # noqa: SLF001
    play = getattr(session, "play_joints", None)
    if play is None:
        raise AgentError("This robot can't move its arms along a line.")
    scene = bh._without(tools._obstacles(), region, 0.0)  # noqa: SLF001
    way = [np.stack([np.r_[r[:7], r[7:14]] for r in rows])]
    try:
        move = play("both", way, speeds=speed, touch=touch, obstacles=scene)
    except JogError as exc:
        raise AgentError(str(exc)) from exc
    if move.get("id") is None:
        return True
    try:
        tools._wait(session, int(move["id"]), reach=False)  # noqa: SLF001
    except AgentError as exc:
        # A move that may touch ends where it touches; anything else (a stop,
        # limp arms) is said.
        if touch and str(exc) == STOPPED_SHORT:
            return False
        raise
    return True


def _line(
    tools: RobotTools,
    arms: tuple[str, ...],
    shift: np.ndarray,
    speed: float,
    region: bh.Held | None,
    *,
    touch: bool,
    partial: bool = False,
) -> float:
    """Move ``arms``' tips by ``shift`` (m) in a straight line, keeping their
    orientation. Returns the share of it gone (``partial``: as far as both
    reach)."""
    session = tools._session()  # noqa: SLF001
    shift = np.asarray(shift, np.float64)
    if float(np.linalg.norm(shift)) < 1e-4:
        return 1.0
    rows = bh._line(  # noqa: SLF001
        session, _q(session), shift, 0.0, np.zeros(3), arms, partial=partial
    )
    n = max(1, math.ceil(float(np.linalg.norm(shift)) / bh.KNOT_M))
    _play(tools, rows, speed, region, touch=touch)
    return len(rows) / n


def _glide(
    tools: RobotTools,
    arm: str,
    at: np.ndarray,
    quaternion: list[float],
    speed: float,
    region: bh.Held | None,
    *,
    touch: bool = False,
) -> None:
    """Move ``arm``'s tip in a straight line to ``at`` while it turns evenly
    to ``quaternion``, knot by knot from where it is (no planner: near the box
    a planned way round turns the wrist too far)."""
    session = tools._session()  # noqa: SLF001
    start = repeat.tip_of(session, arm, _q(session)[repeat.span(arm)])
    goal = np.column_stack(quat_axes(quaternion))
    # The same grip turned half a turn about the fingers: the nearer first.
    flipped = goal @ np.diag([-1.0, -1.0, 1.0])
    goals = sorted(
        (goal, flipped), key=lambda G: float(np.trace(start[:3, :3].T @ G)),
        reverse=True,
    )  # fmt: skip
    for k, G in enumerate(goals):
        try:
            rows = _glide_rows(session, arm, start, np.asarray(at, np.float64), G)
            break
        except AgentError:
            if k == len(goals) - 1:
                raise
    _play(tools, rows, speed, region, touch=touch)


def _glide_rows(
    session: Any, arm: str, start: np.ndarray, at: np.ndarray, goal: np.ndarray
) -> list[np.ndarray]:
    """The knots of :func:`_glide` (14 joints each)."""
    q = _q(session)
    turn = start[:3, :3].T @ goal
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) / 2.0)))
    axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0],
                     turn[1, 0] - turn[0, 1]])  # fmt: skip
    size = float(np.linalg.norm(axis))
    axis = axis / size if size > 1e-9 else np.array([0.0, 0.0, 1.0])
    far = float(np.linalg.norm(np.asarray(at) - start[:3, 3]))
    n = max(1, math.ceil(far / bh.KNOT_M), math.ceil(angle / bh.KNOT_RAD))
    rows = []
    for k in range(1, n + 1):
        f = k / n
        a = angle * f
        K = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
             [-axis[1], axis[0], 0.0]],
        )  # fmt: skip
        R = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)
        T = np.eye(4)
        T[:3, :3] = start[:3, :3] @ R
        T[:3, 3] = start[:3, 3] + (np.asarray(at) - start[:3, 3]) * f
        q = bh._solve(session, q, {arm: T})  # noqa: SLF001
        rows.append(q.copy())
    return rows


def _reach_line(
    tools: RobotTools,
    arm: str,
    start: np.ndarray,
    quaternion: list[float],
    way: np.ndarray,
    least: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """A posture for ``arm`` with its tip at ``start`` turned ``quaternion``
    from which a straight line along ``way`` goes at least ``least`` of the
    way (the planner's own may stop short), and that line's knots. The
    posture is solved from a few seeds; raises when none goes far enough."""
    session = tools._session()  # noqa: SLF001
    now = _q(session)
    other = repeat.span("left" if arm == "right" else "right")
    T = np.eye(4)
    T[:3, :3] = np.column_stack(quat_axes(quaternion))
    T[:3, 3] = start
    n = max(1, math.ceil(float(np.linalg.norm(way)) / bh.KNOT_M))
    best: tuple[float, np.ndarray, list[np.ndarray]] | None = None
    # The neutral seed first: its elbow stays out to the side, clear of the
    # other arm working beside it.
    for seed in (np.zeros_like(now), now):
        try:
            q = bh._solve(session, seed, {arm: T})  # noqa: SLF001
        except AgentError:
            continue
        q[other] = now[other]
        rows = bh._line(  # noqa: SLF001
            session, q, way, 0.0, np.zeros(3), (arm,), partial=True
        )
        share = len(rows) / n
        if best is None or share > best[0]:
            best = (share, q, rows)
        if share >= least:
            break
    if best is None:
        raise AgentError(f"The {arm} arm can't reach under it from here.")
    return best[1], best[2]


def _go(
    tools: RobotTools,
    arm: str,
    at: np.ndarray,
    quaternion: list[float],
    region: bh.Held,
    *,
    grip: float | None = 0.0,
) -> None:
    """Planned move of ``arm``'s tip to ``at``, at the planned speed, round the
    scene but not the box's room."""
    quaternion = _nearer(tools._session(), arm, quaternion)  # noqa: SLF001
    with bh._ignoring(tools, region, 0.0):  # noqa: SLF001
        tools.move_to(
            arm, [float(v) for v in at], quaternion, grip=grip, reach=False,
            touch=False,
        )  # fmt: skip


def _short(session: Any, arm: str, way: np.ndarray) -> float | None:
    return bh._short(session, arm, np.asarray(way, np.float64))  # noqa: SLF001


def _edge(tools: RobotTools, box: _Box) -> float | None:
    """Where the board under the box ends toward the robot (m, torso x),
    from the scene: its points just under the box's floor."""
    scene = tools._obstacles()  # noqa: SLF001
    if scene is None or not len(scene):
        return None
    p = np.asarray(scene.points, np.float64)
    near = (
        (p[:, 2] <= box.bottom - 0.002)
        & (p[:, 2] >= box.bottom - 0.04)
        & (np.abs(p[:, 1] - box.top[1]) <= box.across / 2)
        & (p[:, 0] >= box.front - 0.12)
        & (p[:, 0] <= box.front + box.deep)
    )
    if int(near.sum()) < 5:
        return None
    return float(np.percentile(p[near, 0], 2))


def _front_seen(tools: RobotTools, box: _Box, was: float) -> float | None:
    """Where the 3D scene, after two fresh frames, shows the box's front now
    (torso x): its nearest point across its width and height between ``was``
    and :data:`OVERHANG_M` past it. None without a scene."""
    try:
        tools._wait_fresh("overhead")  # noqa: SLF001
    except Exception:  # noqa: BLE001 - no camera: nothing to check by
        return None
    scene = tools._obstacles()  # noqa: SLF001
    if scene is None or not len(scene):
        return None
    p = np.asarray(scene.points, np.float64)
    slab = (
        (np.abs(p[:, 1] - box.top[1]) <= box.across / 2 - 0.02)
        & (p[:, 2] >= box.bottom + 0.01)
        & (p[:, 2] <= float(box.top[2]) - 0.005)
        & (p[:, 0] >= was - OVERHANG_M - 0.03)
        & (p[:, 0] <= was + 0.03)
    )
    if int(slab.sum()) < 5:
        return None
    return float(np.percentile(p[slab, 0], 3))


def _bent(session: Any) -> list[str]:
    """Joints this close to their limits, by arm."""
    kin = repeat.kinematics(session)
    lower = getattr(kin, "lower", None)
    upper = getattr(kin, "upper", None)
    if lower is None or upper is None:
        return []
    q = _q(session)[:14]
    out = []
    for i, (v, lo, hi) in enumerate(zip(q, lower, upper)):
        if v - lo < LIMIT_MARGIN_RAD or hi - v < LIMIT_MARGIN_RAD:
            out.append(f"{SIDES[i // 7]} joint {i % 7 + 1}")
    return out


def take_from_shelf(
    tools: RobotTools,
    top: tuple[float, float, float],
    across: float,
    deep: float,
    tall: float,
    *,
    pinch: str = "right",
    edge: float | None = None,
    out: float = OUT_M,
    base: BaseMove | None = None,
) -> dict[str, Any]:
    """Take a box out of a shelf by its front (module docs): :func:`_take`,
    with any refusal saying which step it came in."""
    doing = ["checking it"]
    try:
        return _take(
            tools, top, across, deep, tall, pinch=pinch, edge=edge, out=out,
            base=base, doing=doing,
        )  # fmt: skip
    except AgentError as exc:
        raise AgentError(f"{exc} (That was while {doing[0]}.)") from None


def _take(
    tools: RobotTools,
    top: tuple[float, float, float],
    across: float,
    deep: float,
    tall: float,
    *,
    pinch: str,
    edge: float | None,
    out: float,
    base: BaseMove | None,
    doing: list[str],
) -> dict[str, Any]:
    """Take a box out of a shelf by its front (module docs). ``top`` (m,
    torso frame) is the middle of its top; ``across``, ``deep`` and ``tall``
    its size side to side, front to back and up. ``pinch``: the arm that
    takes its front (the other goes under it). ``edge``: where the board ends
    toward the robot (torso x), when known. ``out``: how far the base backs
    away. ``base``: drives the base (None: it can't)."""
    if pinch not in SIDES:
        raise AgentError("pinch is left or right.")
    support = "left" if pinch == "right" else "right"
    t = np.array([float(v) for v in top], np.float64)
    if t.shape != (3,) or not np.all(np.isfinite(t)):
        raise AgentError("Give the middle of its top as x, y and z in cm.")
    if not 0.04 <= across <= 0.40 or not 0.04 <= deep <= 0.40:
        raise AgentError("Its width and depth are 4 to 40 cm.")
    if not 0.02 <= tall <= 0.25:
        raise AgentError("Its height is 2 to 25 cm.")
    if not 0.0 <= out <= 0.6:
        raise AgentError("out_cm is 0 to 60.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    for arm in SIDES:
        if tools.holds(arm)[0] == "yes" or bh.held(tools) is not None:
            raise AgentError(f"The {arm} gripper holds something. Put it down first.")
    stroke = tools._stroke(session) or 0.09  # noqa: SLF001
    opening = tall + PINCH_ROOM_M
    if opening > stroke:
        raise AgentError(
            f"It is too tall for the jaws to take its front ({_cm(tall)} cm; they "
            f"open {_cm(stroke - PINCH_ROOM_M)} cm round it at most)."
        )
    box = _Box(t, float(across), float(deep), float(tall))
    steps: list[str] = []
    warnings: list[str] = []
    out_info: dict[str, Any] = {}

    doing[0] = "driving the base in front of it"
    # 1. The base, so the box is where both arms work on it.
    off = np.array([box.front - FRONT_X, float(box.top[1]), 0.0])
    if abs(off[1]) <= SIDE_Y:
        off[1] = 0.0
    if base is not None and float(np.linalg.norm(off[:2])) > BASE_SLACK_M:
        if float(np.linalg.norm(off[:2])) > BASE_MOST_M:
            raise AgentError(
                f"The box is {_cm(float(np.linalg.norm(off[:2])))} cm from where the "
                "arms take it. Drive the base in front of it first."
            )
        ended, moved = base(float(off[0]), float(off[1]), 0.0)
        if ended:
            raise AgentError(f"The base didn't get in front of it: {ended}")
        d = np.array(
            [moved.get("moved_forward_cm", off[0] * 100.0) / 100.0,
             moved.get("moved_left_cm", off[1] * 100.0) / 100.0, 0.0],
        )  # fmt: skip
        box = box.shifted(-d)
        steps.append(f"the base moved {_cm(d[0])} cm forward, {_cm(d[1])} cm left")
        tools._check()  # noqa: SLF001

    sign = -1.0 if pinch == "right" else 1.0
    y_pinch = float(box.top[1]) + sign * (box.across / 2.0 - PINCH_SIDE_M)
    if edge is None:
        edge = _edge(tools, box)
        if edge is None:
            edge = box.front
            warnings.append(
                "The board's edge wasn't seen under it: taken as its front."
            )
    overhang = edge - box.front
    # Its back where it stands now: the scene keeps it there for a while.
    back_x = box.front + box.deep
    region = box.region()

    doing[0] = "hooking its front wall and sliding it out"
    # 2. Hook inside its front wall and slide it forward, unless it already
    # stands out far enough.
    hooked = overhang < OVERHANG_M - 0.005
    if hooked:
        pitch = math.radians(HOOK_PITCH_DEG)
        ahead = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
        # The jaws close in the upright plane, as they do to take its front
        # next: from the hook to the pinch the wrist only tilts.
        hook_q = _quat(ahead, np.array([math.sin(pitch), 0.0, math.cos(pitch)]))
        # In its middle, away from the boxes beside it.
        over = np.array(
            [
                box.front + HOOK_DOWN_M / math.tan(pitch) + HOOK_IN_M,
                float(box.top[1]),
                float(box.top[2]) + HOOK_OVER_M,
            ]
        )
        # A planned way there with the jaws closing across (the way from rest
        # the wrist turns least), then turned in place.
        first = over - np.array([HOOK_FRONT_M, 0.0, 0.0])
        doing[0] = "going in front of its front wall"
        _go(tools, pinch, first, _quat(ahead, np.array([0.0, 1.0, 0.0])),
            box.region(HOOK_FRONT_M, below=0.0), grip=0.0)  # fmt: skip
        doing[0] = "turning the gripper to hook its front wall"
        _glide(tools, pinch, first, hook_q, bh.PRESS_RAD_S, box.region(HOOK_FRONT_M))
        doing[0] = "hooking its front wall"
        _line(tools, (pinch,), np.array([HOOK_FRONT_M, 0.0, 0.0]), bh.CARRY_RAD_S,
              region, touch=False)  # fmt: skip
        _line(tools, (pinch,), np.array([0.0, 0.0, -(HOOK_OVER_M + HOOK_DOWN_M)]),
              bh.PRESS_RAD_S, region, touch=True)  # fmt: skip
        slide = OVERHANG_M - overhang
        doing[0] = "sliding it out by its front wall"
        bh._in_contact(tools, session)  # noqa: SLF001
        try:
            _line(tools, (pinch,), np.array([-slide, 0.0, 0.0]), bh.PRESS_RAD_S,
                  box.region(slide), touch=True)  # fmt: skip
            behind = _short(session, pinch, np.array([-1.0, 0.0, 0.0]))
        finally:
            bh._out_of_contact(tools)  # noqa: SLF001
        if behind is not None and behind > 0.01:
            warnings.append(
                f"The hook stood {_cm(behind)} cm behind where it was sent while "
                "sliding it: it may be heavy or caught."
            )
        was = box.front
        box = box.shifted(np.array([-slide, 0.0, 0.0]))
        # The scene shows it where it was for a while: both count as its room.
        region = box.swept(back_x - box.front - box.deep).region()
        steps.append(
            f"the {pinch} gripper hooked its front wall and slid it out {_cm(slide)} cm"
        )
        doing[0] = "lifting the hook out of it"
        # Up out of it, over its front wall.
        _line(tools, (pinch,), np.array([0.0, 0.0, HOOK_OVER_M + HOOK_DOWN_M + 0.01]),
              bh.CARRY_RAD_S, region, touch=True)  # fmt: skip
        # And back the way it came, clear of it.
        gone = _line(tools, (pinch,), np.array([-HOOK_FRONT_M, 0.0, 0.0]),
                     bh.CARRY_RAD_S, box.region(HOOK_FRONT_M), touch=False,
                     partial=True)  # fmt: skip
        if gone * HOOK_FRONT_M < BACK_LEAST_M:
            raise AgentError(
                f"The {pinch} arm can't draw back from its front wall from here."
            )
        # The scene can lag behind the box, so it only says where it came to
        # when it shows it moved; a hook that missed shows when the jaws close.
        seen = _front_seen(tools, box, was)
        if seen is not None and was - OVERHANG_M - 0.02 < seen < was - 0.01:
            box = box.shifted(np.array([seen - box.front, 0.0, 0.0]))
        overhang = edge - box.front
    tools._check()  # noqa: SLF001

    doing[0] = "taking its front between the jaws"
    # 3. Its front between the jaws: one over its front wall, one under its
    # floor where it stands past the edge.
    mid = (float(box.top[2]) + box.bottom) / 2.0
    pinch_q = _quat(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    reach_in = min(PINCH_IN_M, max(0.01, overhang - 0.01))
    before = np.array([box.front - 0.06, y_pinch, mid])
    # The jaws open where there is room, then a posture with the elbow out to
    # the side (the other arm comes in beside it later), planned there.
    opened = tools.grip(pinch, min(1.0, opening / stroke))
    way_in = np.array([0.06 + reach_in, 0.0, 0.0])
    posture, rows_in = _reach_line(tools, pinch, before, pinch_q, way_in, 1.0)
    with bh._ignoring(tools, box.region(0.08, below=0.0), 0.0):  # noqa: SLF001
        from .direct import _joint_move  # noqa: PLC0415

        _joint_move(tools, session, posture)
    gap = opened.get("measured_opening") or opened.get("opening")
    if gap is not None and float(gap) * stroke < tall + 0.01:
        raise AgentError(
            f"The {pinch} jaws open only {_cm(float(gap) * stroke)} cm here: too "
            "little for its front."
        )
    _play(tools, rows_in, bh.PRESS_RAD_S, region, touch=True)
    closed = tools.grip(pinch, 0.0, width=tall)
    if closed.get("holding") == "no":
        _line(tools, (pinch,), np.array([-0.08, 0.0, 0.0]), bh.CARRY_RAD_S, region,
              touch=True)  # fmt: skip
        raise AgentError(
            f"The {pinch} jaws closed on nothing at its front, so it backed out. "
            + (
                "The hook may not have caught its front wall: look at it, then "
                "measure its front and its height again."
                if hooked
                else "Measure its front and its height again."
            )
        )
    steps.append(f"the {pinch} jaws took its front wall")

    doing[0] = "drawing it out by its front"
    # 4. Out until its middle is just behind the edge.
    pull = (box.deep / 2.0 - MIDDLE_BEHIND_M) - overhang
    bh._in_contact(tools, session)  # noqa: SLF001
    try:
        if pull > 0.005:
            _line(tools, (pinch,), np.array([-pull, 0.0, 0.0]), bh.HELD_RAD_S,
                  box.region(pull), touch=True)  # fmt: skip
            box = box.shifted(np.array([-pull, 0.0, 0.0]))
            region = box.swept(back_x - box.front - box.deep).region()
            steps.append(f"it drew it out {_cm(pull)} cm, its middle at the edge")
        tools._check()  # noqa: SLF001

        doing[0] = "putting the other gripper under it"
        # 5. The support under its floor, near the edge, then up against it.
        # Fingers toward the pinch arm's side, side by side: flat under it.
        # Its fingers point across under it, turned SUPPORT_YAW_DEG so the
        # gripper behind them leans back toward the robot, away from the
        # board's front; it comes in along them.
        yaw = math.radians(SUPPORT_YAW_DEG)
        ahead = np.array([math.sin(yaw), sign * math.cos(yaw), 0.0])
        flat_q = _quat(ahead, np.cross(np.array([0.0, 0.0, 1.0]), ahead))
        side = float(box.top[1]) - sign * box.across / 2.0
        under = np.array(
            [edge - SUPPORT_EDGE_M, side + sign * SUPPORT_IN_M,
             box.bottom - SUPPORT_BELOW_M],
        )  # fmt: skip
        start = under - ahead * (SUPPORT_OUT_M + SUPPORT_IN_M) / math.cos(yaw)
        beside = bh.Held(
            centre=(start + under) / 2.0,
            half=np.abs(under - start) / 2.0 + 0.03,
            across=np.array([0.0, 1.0, 0.0]), turn_deg=0.0, pressed_m=0.0,
        )  # fmt: skip
        way = under - start
        need = (SUPPORT_OUT_M + SUPPORT_LEAST_M) / abs(float(way[1]))
        posture, rows = _reach_line(tools, support, start, flat_q, way, need)
        tools.grip(support, 0.0)
        with bh._ignoring(tools, beside, 0.0):  # noqa: SLF001
            from .direct import _joint_move  # noqa: PLC0415

            _joint_move(tools, session, posture)
        # In as far as it goes beside the jaws, at least SUPPORT_LEAST_M under.
        _play(tools, rows, bh.PRESS_RAD_S, region, touch=True)
        gone = len(rows) / max(1, math.ceil(float(np.linalg.norm(way)) / bh.KNOT_M))
        under_it = abs(float(way[1])) * gone - SUPPORT_OUT_M
        if under_it < SUPPORT_LEAST_M:
            _line(tools, (support,), -way * gone, bh.CARRY_RAD_S, region,
                  touch=True)  # fmt: skip
            raise AgentError(
                f"The {support} gripper gets only {_cm(max(0.0, under_it))} cm under "
                f"it beside the {pinch} jaws: it is too narrow for both. Take it "
                "with one gripper."
            )
        _line(tools, (support,), np.array([0.0, 0.0, SUPPORT_BELOW_M + SUPPORT_PRESS_M]),
              bh.PRESS_RAD_S, region, touch=True)  # fmt: skip
        pressed = _short(session, support, np.array([0.0, 0.0, 1.0]))
        if pressed is not None and pressed < PRESSED_M:
            warnings.append(
                f"The {support} gripper met nothing under it: its floor may be "
                "higher than given."
            )
        steps.append(f"the {support} gripper went under its floor")

        doing[0] = "lifting it with both"
        # 6. Both lift it off the board.
        tools._sleep(bh.LEARN_S)  # noqa: SLF001
        _line(tools, SIDES, np.array([0.0, 0.0, LIFT_M]), bh.HELD_RAD_S, region,
              touch=True)  # fmt: skip
        box = box.shifted(np.array([0.0, 0.0, LIFT_M]))
        region = box.swept(back_x - box.front - box.deep).region()
        steps.append(f"both lifted it {_cm(LIFT_M)} cm")
        held = tools.holds(pinch)[0]
        load = _short(session, support, np.array([0.0, 0.0, 1.0]))
        if held == "no":
            raise AgentError(
                f"The {pinch} jaws lost its front while lifting. Look before "
                "anything else."
            )
        if load is not None:
            out_info["support_pressed_mm"] = round(load * 1000.0, 1)
            if load < PRESSED_M:
                warnings.append(
                    f"The {support} gripper carries little of it: it rests mostly "
                    f"on the {pinch} jaws."
                )
        tools._check()  # noqa: SLF001

        doing[0] = "backing away from the shelf"
        # 7. Away from the shelf: the base backs off with the arms still, or the
        # arms draw back together.
        backed = False
        if base is not None and out > 0.0:
            ended, moved = base(-out, 0.0, 0.0)
            if not ended:
                backed = True
                steps.append(
                    f"the base backed away {abs(moved.get('moved_forward_cm', -out * 100.0)):.0f} cm"
                )
            else:
                warnings.append(f"The base didn't back away: {ended}")
        if not backed:
            gone = _line(tools, SIDES, np.array([-ARMS_BACK_M, 0.0, 0.0]),
                         bh.HELD_RAD_S, None, touch=True, partial=True)  # fmt: skip
            steps.append(f"both arms drew it back {_cm(ARMS_BACK_M * gone)} cm")
            box = box.shifted(np.array([-ARMS_BACK_M * gone, 0.0, 0.0]))
    except AgentError:
        bh._out_of_contact(tools)  # noqa: SLF001
        raise
    if tools.holds(pinch)[0] == "no":
        warnings.append(f"The {pinch} jaws may have let it go. Look before going on.")
    bent = _bent(session)
    if bent:
        warnings.append(
            f"These joints are bent near their limits: {', '.join(bent)}. Move the "
            "base rather than the arms from here."
        )
    result: dict[str, Any] = {
        "done": True,
        "steps": steps,
        "holding": {pinch: "its front, in the jaws", support: "under its floor"},
        "box_top_cm": [_cm(v) for v in box.top],
        **out_info,
        **bh._where(tools, session),  # noqa: SLF001
    }
    if warnings:
        result["warnings"] = warnings
    result["next"] = (
        "Both arms hold it and push to: keep the arms still and move the base to "
        "carry it. To set it down, lower both together (move_both), then open "
        f"the {pinch} jaws and draw the {support} gripper out."
    )
    return result


# -- for the chat --------------------------------------------------------------------

TOOLS = (
    (
        "take_from_shelf",
        "Take a box out of a shelf in one go, even with others close beside it: "
        "the base drives in front of it, one gripper hooks inside its front wall "
        "and slides it out, takes its front between its jaws and draws it out "
        "to its middle, the other goes under its floor, both lift it and the base "
        "backs away with the arms still. Give the middle of its top and its "
        "size, as survey gives them.",
        {
            "x_cm": {"type": "number", "description": "Its middle, forward (torso)."},
            "y_cm": {"type": "number", "description": "Its middle, left (torso)."},
            "top_cm": {"type": "number", "description": "The height of its top."},
            "width_cm": {"type": "number", "description": "Its size side to side."},
            "depth_cm": {"type": "number", "description": "Its size front to back."},
            "height_cm": {"type": "number", "description": "How tall it is."},
            "pinch": {
                "type": "string",
                "enum": list(SIDES),
                "description": "The arm that takes its front. Default right; the "
                "other goes under it.",
            },
            "edge_x_cm": {
                "type": "number",
                "description": "Where the board ends toward the robot (torso x), "
                "when known. Default: from the 3D scene.",
            },
            "out_cm": {
                "type": "number",
                "description": "How far the base backs away with it. Default 25.",
            },
        },
        ["x_cm", "y_cm", "top_cm", "width_cm", "depth_cm", "height_cm"],
    ),
)


def run(
    tools: RobotTools, name: str, args: dict[str, Any], base: BaseMove | None = None
) -> dict[str, Any]:
    if name != "take_from_shelf":
        raise AgentError(f"No tool {name}.")
    m = bh._m  # noqa: SLF001
    return take_from_shelf(
        tools,
        (m(args, "x_cm"), m(args, "y_cm"), m(args, "top_cm")),
        m(args, "width_cm"),
        m(args, "depth_cm"),
        m(args, "height_cm"),
        pinch=str(args.get("pinch", "right")),
        edge=None if args.get("edge_x_cm") is None else m(args, "edge_x_cm"),
        out=m(args, "out_cm", OUT_M * 100.0),
        base=base,
    )


def label(name: str, args: dict[str, Any]) -> str | None:
    return {"take_from_shelf": "Taking the box out of the shelf"}.get(name)


def chat_tools(chat: Any, tool: Any, schema: Any) -> list[Any]:
    """The tools, for :func:`.chat.server_tools`."""
    import asyncio  # noqa: PLC0415

    def one(name: str, text: str, props: dict[str, Any], required: list[str]) -> Any:
        @tool(name, text, schema(props, required))
        async def go(args: dict[str, Any]) -> dict[str, Any]:
            loop = asyncio.get_running_loop()

            async def drive(
                forward: float, left: float, turn: float
            ) -> tuple[str | None, dict[str, Any]]:
                blocker = await chat._base_ready()  # noqa: SLF001
                if blocker:
                    return blocker, {}
                return await chat._move_base(forward, left, turn)  # noqa: SLF001

            def base(
                forward: float, left: float, turn: float
            ) -> tuple[str | None, dict[str, Any]]:
                future = asyncio.run_coroutine_threadsafe(
                    drive(forward, left, turn), loop
                )
                return future.result()

            return await chat.steer(
                name, "both", lambda: run(chat.tools, name, args, base=base)
            )

        return go

    return [one(*spec) for spec in TOOLS]
