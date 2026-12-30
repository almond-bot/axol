"""Handling an object by its edges: small tools the agent chains.

Each tool senses what it needs (the 3D scene, the gripper's model, the arms'
own push) and says what it measured, so the agent can plan the next step with
numbers rather than guesses:

- ``clearance``: the free room round an object, from the scene: over it to the
  next surface, to its left and right, and the edge of what it stands on.
- ``hook_edge``: fingertips in behind a wall, lip or edge. It comes in level and
  tilts down where there is little room over the edge, or from above where
  there is room, whichever the room measured allows first, and ends touching.
- ``unhook``: the way back out of the last hook.
- ``drag``: slide what a gripper hooks or holds along what it stands on, a
  distance or until it stands out past an edge by an amount.
- ``pinch_edge``: take an edge between the jaws (one over it, one under it),
  opened as far as the gripper's real stroke allows.
- ``support_under``: a closed gripper, its fingers flat, slides under an
  object that stands out past an edge and rises until it carries it. Then both
  arms hold it as one (``move_both`` lifts it).
- ``carry_out``: the base backs away with the arms held still (they don't
  draw back to where they bend badly), or both arms draw back without a base.
- ``take_from_shelf``: those, chained for a box on a shelf.
- ``pull_by_wall``: one gripper pulls an open box out by its front wall and comes
  away (:mod:`.wall_pull`).

Near the object every leg is a straight line solved knot by knot
(:mod:`.both_arms`), at the planned speed while the grippers are away from it
and slowly where they may touch it. Where a line must reach far (the jaws in,
a support under it), the arm's posture before it is chosen so that line goes
all the way, solved from a neutral seed first: the elbow out to the side keeps
each arm clear of the other. The scene's points in and just round the object,
and where it stood before it was slid, don't count as in the way: the grippers
go there on purpose.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from . import both_arms as bh
from . import repeat
from .grasp import axes_quat, quat_axes
from .robot import PARALLEL, AgentError, RobotTools, _cm

TOOL_NAMES = (
    "clearance", "hook_edge", "unhook", "drag", "pinch_edge", "support_under",
    "carry_out", "take_from_shelf", "pull_by_wall",
)  # fmt: skip
# Those that move something (chat.MOVE_TOOLS): all but clearance.
MOVE_NAMES = tuple(n for n in TOOL_NAMES if n != "clearance")
SIDES = ("left", "right")
# Approach margins, from the gripper and the moves, not from any one object:
# the fingertips pass this far over an edge (m) and start this far in front
# of it (m); a line that may touch goes no faster than PRESS.
OVER_M = 0.03
FRONT_M = 0.07
# Coming in from above, the fingers point this far down from level (degrees):
# steeper, the wrist can't turn on to take the edge between the jaws.
ABOVE_PITCH_DEG = 30.0
# Coming in level, the fingers tilt down at most this far (degrees), at least
# LEVEL_LEAST_DEG; between, as far as the room over the edge lets the wrist
# rise.
LEVEL_MOST_DEG = 50.0
LEVEL_LEAST_DEG = 20.0
# An upright gripper (jaws closing up and down) needs this much room under
# its fingertips' middle (m).
UPRIGHT_ROOM_M = 0.08
# The fingers pass this far over a lip as they tilt down behind it (m).
LIP_ROOM_M = 0.005
# The wrist keeps this far under what is over it (m).
WRIST_ROOM_M = 0.03
# The jaws open this much wider than what they take (m) when they can, and at
# least ROOM_LEAST_M.
ROOM_M = 0.03
ROOM_LEAST_M = 0.01
# How far a support goes on past the floor it rises to (m): its press.
PRESS_M = 0.006
# A gripper stands this far short of where it is sent when something holds it
# back (m).
PRESSED_M = 0.003
# How far both arms draw back without a base (m), and how far the base backs
# away when there's no object to clear (m).
ARMS_BACK_M = 0.15
OUT_M = 0.25
OUT_CLEAR_M = 0.05
OUT_MOST_M = 0.6
# A joint this close to its limit (rad) is said to be bent far.
LIMIT_MARGIN_RAD = 0.15
# How fast the fingertips go on a planned way that ends near a surface (m/s).
NEAR_TIP_M_S = 0.15
# A drag refused before it starts is tried again shorter: these shares of it,
# down to DRAG_LEAST_M (m).
DRAG_SHARES = (1.0, 0.6, 0.35)
DRAG_LEAST_M = 0.02
# How often to look again for what it stands on before asking for it.
SCENE_TRIES = 10
# The most holds a slide by a hooked wall takes, hand over hand.
HOOKS_MOST = 4
# The cell of the points a guarded move is told to leave out (m).
GUARD_CELL_M = 0.01
# How a move that stopped where it touched ends (RobotTools._wait).
STOPPED_SHORT = "The move stopped before the end."
# Round the object, this much (m) of the scene doesn't count as in the way, and
# down by BELOW_M (the edge of what it stands on, where a gripper goes under).
ROUND_M = 0.015
BELOW_M = 0.04
# The jaws go this far past an edge (m; their pads' length), at most a third of
# what they take; a support goes under what stands out at this share of the way
# from its front to the edge (nearer the edge, the gripper behind its fingers
# comes too near the edge's front).
PINCH_DEPTH_M = 0.045
SUPPORT_SHARE = 0.4
# A support keeps at least this far in front of the edge (m: the gripper
# behind its fingers keeps off the edge's front), passes this far under the
# floor going in (m), and starts this far beyond the object's side (m), its
# fingers turned toward the edge by the first of these that reaches (degrees).
EDGE_ROOM_M = 0.045
# Before the jaws take an edge, it stands out past what it stands on by their
# depth and this much more (m).
EDGE_GAP_M = 0.015
UNDER_FLOOR_M = 0.015
SIDE_START_M = 0.06
SUPPORT_YAWS_DEG = (35.0, 0.0, 60.0)
# When a support's way in comes too near what stands beside the object (a box
# next to it on the shelf), it goes in this much nearer the object's front (m)
# at a time, keeping at least UNDER_FRONT_M behind it.
UNDER_STEP_M = 0.015
UNDER_FRONT_M = 0.035
# A support goes in as near the middle of what it carries as the edge it stands
# on allows: its fingers this far (m) in front of that edge at first, and the
# scene's own check decides whether that is too near.
SUPPORT_EDGE_GAP_M = 0.03
# The most ways in a support tries when the move's own checks refuse one.
SUPPORT_TRIES = 4
# The wrist camera rides on the side of the gripper the tip frame's -y points
# to (out to 10 cm from its axis; see the robot models' *_wrist_camera links).
# A support turns it off what it carries: to the side, away from what it
# stands on, with the jaws closing up and down; else flat, the camera under.
CAMERA_SIDE = np.array([0.0, -1.0, 0.0])
# A line that may touch keeps this much (m) of TOUCH_MARGIN_M: the planner's
# slack on a path's check.
LINE_SLACK_M = 0.004
# The scene shows an object's part past the edge it stands on by this many
# points at least before its size there counts; a seen size this far off what
# was given (m) replaces it.
SEEN_LEAST = 30
SEEN_OFF_M = 0.01
# Without its depth (its back hidden), it is taken as this deep (m), and said so.
DEPTH_GUESS_M = 0.15

PROMPT = """\
- To take something by its edges (a box on a shelf with others beside it, a \
tray, a printer plate, a drawer), chain the edge tools. clearance first: it says \
the room over, beside and under the object, so you plan with numbers. hook_edge \
puts fingertips behind a wall or lip (it picks a level or a top-down entry from \
the room); drag slides it toward you until it stands out past the edge \
(overhang_cm); unhook; pinch_edge takes the edge that now stands out; drag again \
with the jaws until its middle stands at least 5 cm past the edge \
(overhang_cm = half its depth + 5), so the other gripper fits under its middle \
clear of the shelf; support_under puts the other gripper under it, as near its \
middle as the edge allows (leave at_x_cm out); move_both lifts it (dz_cm 2); carry_out backs the base \
away. take_from_shelf runs that chain for a box on a shelf in one call.
- To bring an open box forward on its shelf (not off it), use pull_by_wall: one \
call measures the box, pulls it by its front wall and brings the arms to rest. If it \
stops partway, look, then call unhook.
- Another chain: a tray or a printer plate far back on a desk: hook_edge its \
near lip from above, drag it toward you until it overhangs the desk's edge by \
half its depth + 5 cm, unhook, pinch_edge the lip, support_under from the \
side, move_both up, carry_out.
- Sizes are the object's own: depth_cm is its size front to back, not how far \
to pull it. Leave depth_cm out when its back is hidden.
- When the robot stands close to what the object is on, slide it out by \
backing the base instead: carry_out with distance_cm while the hook or the jaws \
hold it. It comes out past the edge and stays where the arms reach it well. A \
drag pulls it toward the robot, where the other gripper has no room to go under \
it.
"""

# Drives the base: forward, left (m) and a turn (rad) in the robot's frame now;
# returns why it didn't get there (None when it did) and how far it moved.
BaseMove = Callable[[float, float, float], tuple[str | None, dict[str, Any]]]


@dataclass
class Thing:
    """An object (m, torso frame): the middle of its front face's top edge,
    and its size across (y), front to back (x) and up."""

    front: float
    y: float
    top: float
    across: float
    deep: float
    tall: float
    guessed_depth: bool = False

    @property
    def bottom(self) -> float:
        return self.top - self.tall

    @property
    def back(self) -> float:
        return self.front + self.deep

    def moved(self, d: np.ndarray) -> Thing:
        return Thing(
            self.front + float(d[0]), self.y + float(d[1]), self.top + float(d[2]),
            self.across, self.deep, self.tall, self.guessed_depth,
        )  # fmt: skip

    def region(
        self, *, ahead: float = 0.0, below: float = BELOW_M, behind: float = 0.0
    ) -> bh.Held:
        """Its room in the scene, grown by :data:`ROUND_M`, forward by
        ``ahead``, down by ``below`` and back by ``behind`` (where it stood
        before it was slid out)."""
        lo = np.array(
            [self.front - ROUND_M - ahead, self.y - self.across / 2 - ROUND_M,
             self.bottom - below],
        )  # fmt: skip
        hi = np.array(
            [self.back + ROUND_M + behind, self.y + self.across / 2 + ROUND_M,
             self.top + ROUND_M],
        )  # fmt: skip
        return bh.Held(
            centre=(lo + hi) / 2.0, half=(hi - lo) / 2.0,
            across=np.array([0.0, 1.0, 0.0]), turn_deg=0.0, pressed_m=0.0,
        )  # fmt: skip


@dataclass
class _Kept:
    """What the tools know between calls, per robot."""

    hooks: dict[str, tuple[list[np.ndarray], np.ndarray]] = field(default_factory=dict)
    # The pull whose jaws are round a box's wall, by arm (wall_pull.Pull).
    walls: dict[str, Any] = field(default_factory=dict)


_kept: WeakKeyDictionary[RobotTools, _Kept] = WeakKeyDictionary()


def _memory(tools: RobotTools) -> _Kept:
    return _kept.setdefault(tools, _Kept())


# -- moving ---------------------------------------------------------------------------


def _quat(ahead: np.ndarray, close: np.ndarray) -> list[float]:
    """The tip's orientation with its fingers pointing ``ahead`` and its jaws
    closing along ``close`` (the tip's +z points back up the gripper)."""
    z = -np.asarray(ahead, np.float64)
    z /= np.linalg.norm(z)
    x = np.asarray(close, np.float64)
    x = x - z * float(x @ z)
    x /= np.linalg.norm(x)
    return axes_quat(x, np.cross(z, x), z)


def _q(session: Any) -> np.ndarray:
    return np.asarray(session.current_q(), np.float64)


def _tip_T(session: Any, arm: str) -> np.ndarray:
    return repeat.tip_of(session, arm, _q(session)[repeat.span(arm)])


def _tip(session: Any, arm: str) -> np.ndarray:
    return _tip_T(session, arm)[:3, 3]


def _nearer(session: Any, arm: str, quaternion: list[float]) -> list[float]:
    """``quaternion`` or the same grip turned half a turn about the fingers,
    whichever is nearer how ``arm``'s gripper is turned now."""
    now = _tip_T(session, arm)[:3, :3]
    goal = np.column_stack(quat_axes(quaternion))
    flipped = goal @ np.diag([-1.0, -1.0, 1.0])
    if float(np.trace(now.T @ flipped)) > float(np.trace(now.T @ goal)):
        return axes_quat(flipped[:, 0], flipped[:, 1], flipped[:, 2])
    return quaternion


# A move that may touch keeps only this much (m) from what the cameras see:
# the contact guard stops it at a real touch, and the full margin refuses
# going in under a held box past the edge it stands on.
TOUCH_MARGIN_M = 0.01


def _touch_scene(scene: Any, touch: bool) -> Any:
    """``scene`` with :data:`TOUCH_MARGIN_M` for a move that may touch."""
    if not touch or scene is None or not hasattr(scene, "with_margin"):
        return scene
    if float(scene.margin) <= TOUCH_MARGIN_M:
        return scene
    return scene.with_margin(TOUCH_MARGIN_M, getattr(scene, "target_m", None))


def _play(
    tools: RobotTools,
    rows: list[np.ndarray],
    speed: float,
    region: bh.Held | None,
    *,
    touch: bool,
    scene: Any = None,
) -> bool:
    """Play joint rows for both arms, the scene in ``region`` left out (or
    against ``scene``, already prepared).
    False when a move that may touch stopped short where it touched."""
    from ..jog.session import JogError  # noqa: PLC0415

    if not rows:
        return True
    session = tools._session()  # noqa: SLF001
    play = getattr(session, "play_joints", None)
    if play is None:
        raise AgentError("This robot can't move its arms along a line.")
    if scene is None:
        scene = _touch_scene(
            bh._without(tools._obstacles(), region, 0.0),
            touch,  # noqa: SLF001
        )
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
    orientation. Returns the share of it gone (``partial``: as far as all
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


def _glide_rows(
    session: Any, arm: str, start: np.ndarray, at: np.ndarray, goal: np.ndarray
) -> list[np.ndarray]:
    """Knots (14 joints each) taking ``arm``'s tip from ``start`` (4x4) to
    ``at`` in a straight line while it turns evenly to ``goal`` (3x3)."""
    q = _q(session)
    turn = start[:3, :3].T @ goal
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) / 2.0)))
    axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0],
                     turn[1, 0] - turn[0, 1]])  # fmt: skip
    size = float(np.linalg.norm(axis))
    axis = axis / size if size > 1e-9 else np.array([0.0, 0.0, 1.0])
    far = float(np.linalg.norm(at - start[:3, 3]))
    n = max(1, math.ceil(far / bh.KNOT_M), math.ceil(angle / bh.KNOT_RAD))
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    rows = []
    for k in range(1, n + 1):
        f = k / n
        a = angle * f
        R = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)
        T = np.eye(4)
        T[:3, :3] = start[:3, :3] @ R
        T[:3, 3] = start[:3, 3] + (at - start[:3, 3]) * f
        q = bh._solve(session, q, {arm: T})  # noqa: SLF001
        rows.append(q.copy())
    return rows


def _glide(
    tools: RobotTools,
    arm: str,
    at: np.ndarray,
    quaternion: list[float],
    speed: float,
    region: bh.Held | None,
    *,
    touch: bool = False,
) -> bool:
    """Move ``arm``'s tip in a straight line to ``at`` while it turns evenly
    to ``quaternion`` (or the same grip turned half a turn, the nearer that
    reaches), knot by knot from where it is."""
    session = tools._session()  # noqa: SLF001
    start = _tip_T(session, arm)
    goal = np.column_stack(quat_axes(quaternion))
    flipped = goal @ np.diag([-1.0, -1.0, 1.0])
    goals = sorted(
        (goal, flipped), key=lambda G: float(np.trace(start[:3, :3].T @ G)),
        reverse=True,
    )  # fmt: skip
    rows: list[np.ndarray] = []
    for k, G in enumerate(goals):
        try:
            rows = _glide_rows(session, arm, start, np.asarray(at, np.float64), G)
            break
        except AgentError:
            if k == len(goals) - 1:
                raise
    return _play(tools, rows, speed, region, touch=touch)


def _reach_line(
    tools: RobotTools,
    arm: str,
    start: np.ndarray,
    quaternion: list[float],
    way: np.ndarray,
    least: float,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """A posture for ``arm`` with its tip at ``start`` turned ``quaternion``
    from which a straight line along ``way`` goes at least ``least`` of the
    way, the line's knots and the share they go. Solved from a neutral seed
    first (the elbow out to the side), then from where the arm is."""
    session = tools._session()  # noqa: SLF001
    now = _q(session)
    other = repeat.span("left" if arm == "right" else "right")
    T = np.eye(4)
    T[:3, :3] = np.column_stack(quat_axes(quaternion))
    T[:3, 3] = start
    n = max(1, math.ceil(float(np.linalg.norm(way)) / bh.KNOT_M))
    best: tuple[float, np.ndarray, list[np.ndarray]] | None = None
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
        raise AgentError(f"The {arm} arm can't get its gripper there from here.")
    return best[1], best[2], best[0]


def _inside(points: np.ndarray, region: bh.Held) -> np.ndarray:
    """Which of ``points`` (n, 3) are in ``region``."""
    local = (points - region.centre) @ bh._rot_z(region.turn_deg)  # noqa: SLF001
    return np.all(np.abs(local) <= region.half, axis=1)


def _posture(tools: RobotTools, q: np.ndarray, region: bh.Held) -> None:
    """A planned joint move of both arms to ``q``, round the scene but not
    ``region``, guarded as every move is but for ``region``'s points."""
    from ..jog.session import JogError  # noqa: PLC0415
    from .guard import MoveGuard, Watch  # noqa: PLC0415
    from .robot import _Guarded  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    go = getattr(session, "go_to_joints", None)
    if go is None:
        raise AgentError("This robot's arms can't be moved joint by joint.")
    scene = tools._obstacles()  # noqa: SLF001
    try:
        move = go(q, obstacles=bh._without(scene, region, 0.0))  # noqa: SLF001
    except JogError as exc:
        raise AgentError(str(exc)) from exc
    if move.get("id") is None:
        return
    # The region filled with points a cell apart: the guard leaves out what it
    # sees near them, whatever points its own look at the scene has.
    axes = [np.arange(-h, h + 1e-9, GUARD_CELL_M) for h in np.asarray(region.half)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    ignore = grid @ bh._rot_z(region.turn_deg).T + region.centre  # noqa: SLF001
    guard = MoveGuard(session, tools._scene, Watch(arm="both", ignore=ignore))  # noqa: SLF001
    tools._guard = guard  # noqa: SLF001
    try:
        with guard:
            tools._wait(session, int(move["id"]), reach=False, guard=guard)  # noqa: SLF001
    except _Guarded as stop:
        raise AgentError(stop.verdict.message) from None
    # A route the scene cut short ends where it could: the arm isn't there,
    # and a line played from the posture would start with the rest of the way.
    if move.get("reached") is False:
        raise AgentError(
            move.get("problem") or "The arm stopped short of where it was going."
        )


def _room(
    tools: RobotTools, arm: str, rows: list[np.ndarray], scene: Any, upto: float
) -> float:
    """``arm``'s least gap (m) to ``scene``'s points over the joint rows
    ``rows``, up to ``upto`` (``inf`` beyond it, or with no scene). The robot's
    own ghost at the arms' joints now is left out, as a plan leaves it out."""
    from ..kinematics.arm_ik import capsule_gaps, points_near_capsules  # noqa: PLC0415

    if scene is None or not len(scene):
        return math.inf
    session = tools._session()  # noqa: SLF001
    kin = repeat.kinematics(session)
    points = kin.scene_obstacles(scene, _q(session))
    if points is None or not len(points):
        return math.inf
    least = math.inf
    for q in rows:
        a, b, radius, _hand = kin.capsules(np.asarray(q)[repeat.span(arm)], arm)
        idx = points_near_capsules(points, a, b, radius, upto + points.radius)
        if len(idx):
            gaps = capsule_gaps(points.points[idx], a, b, radius) - points.radius
            least = min(least, float(gaps.min()))
    return least


def _seen(tools: RobotTools, thing: Thing, edge: float | None) -> tuple[Thing, dict]:
    """``thing`` with its front, top and width as the scene shows its part in
    front of ``edge`` (what it stands on, torso x), where that differs from
    what was given by :data:`SEEN_OFF_M` or more; and what changed, in cm.
    Only that part counts: behind the edge it stands among others. The
    robot's own ghost (a gripper over it) is left out, as a plan leaves it."""
    scene = tools._obstacles()  # noqa: SLF001
    if scene is None or not len(scene):
        return thing, {}
    session = tools._session()  # noqa: SLF001
    ready = repeat.kinematics(session).scene_obstacles(scene, _q(session))
    if ready is None or not len(ready):
        return thing, {}
    p = np.asarray(ready.points, np.float64)
    end = thing.back if edge is None else min(thing.back, edge - 0.005)
    near = (
        (p[:, 0] >= thing.front - 0.05) & (p[:, 0] <= end)
        & (np.abs(p[:, 1] - thing.y) <= thing.across / 2 + 0.04)
        & (p[:, 2] >= thing.bottom + 0.01) & (p[:, 2] <= thing.top + 0.04)
    )  # fmt: skip
    if int(near.sum()) < SEEN_LEAST:
        return thing, {}
    q = p[near]
    top = float(np.percentile(q[:, 2], 97))
    front = float(np.percentile(q[:, 0], 3))
    lo, hi = np.percentile(q[:, 1], [3, 97])
    seen: dict[str, float] = {}
    out = thing
    if abs(top - thing.top) >= SEEN_OFF_M:
        out = Thing(out.front, out.y, top, out.across, out.deep, out.tall,
                    out.guessed_depth)  # fmt: skip
        seen["top_cm"] = _cm(top)
    if abs(front - thing.front) >= SEEN_OFF_M:
        out = out.moved(np.array([front - out.front, 0.0, 0.0]))
        seen["front_x_cm"] = _cm(front)
    across = float(hi - lo)
    if abs(across - thing.across) >= SEEN_OFF_M:
        out = Thing(out.front, float(lo + hi) / 2.0, out.top, across, out.deep,
                    out.tall, out.guessed_depth)  # fmt: skip
        seen["width_cm"] = _cm(across)
        seen["y_cm"] = _cm(out.y)
    return out, seen


def _go(
    tools: RobotTools,
    arm: str,
    at: np.ndarray,
    quaternion: list[float],
    region: bh.Held,
    *,
    grip: float | None = 0.0,
) -> None:
    """Planned move of ``arm``'s tip to ``at``, round the scene but not
    ``region``."""
    quaternion = _nearer(tools._session(), arm, quaternion)  # noqa: SLF001
    with bh._ignoring(tools, region, 0.0):  # noqa: SLF001
        try:
            tools.move_to(
                arm, [float(v) for v in at], quaternion, grip=grip, reach=False,
                touch=False,
            )  # fmt: skip
        except AgentError as exc:
            # A move that touches nothing keeps well off every surface, which
            # refuses a target just over one (a desk under the gripper): planned
            # again as a move that may touch, at nearly the planned speed.
            if "too close" not in str(exc):
                raise
            tools.move_to(
                arm, [float(v) for v in at], quaternion, grip=grip, reach=False,
                touch=True, tip_speed=NEAR_TIP_M_S,
            )  # fmt: skip


def _short(session: Any, arm: str, way: np.ndarray) -> float | None:
    return bh._short(session, arm, np.asarray(way, np.float64))  # noqa: SLF001


def _stroke(tools: RobotTools) -> float:
    """How far the jaws open (m): the gripper model's full stroke."""
    return tools._stroke(tools._session()) or PARALLEL.gap_m  # noqa: SLF001


def _reach(tools: RobotTools) -> float:
    """How far the fingers stand out past the wrist (m), from the model."""
    del tools
    return PARALLEL.reach_m


# -- sensing ---------------------------------------------------------------------------


def _points(tools: RobotTools) -> np.ndarray | None:
    scene = tools._obstacles()  # noqa: SLF001
    if scene is None or not len(scene):
        return None
    return np.asarray(scene.points, np.float64)


def measure_room(tools: RobotTools, thing: Thing) -> dict[str, float | None]:
    """The free room round ``thing``, from the scene (m): ``above`` its top
    to the next surface over its front; ``left`` and ``right`` from its sides
    to the next thing at its height; ``edge`` (torso x) where what it stands on
    ends toward the robot. None where the scene shows nothing."""
    p = _points(tools)
    out: dict[str, float | None] = {
        "above": None, "left": None, "right": None, "edge": None,
    }  # fmt: skip
    if p is None:
        return out
    band = np.abs(p[:, 1] - thing.y) <= thing.across / 2
    over = (
        (p[:, 2] > thing.top + 0.01) & (p[:, 2] < thing.top + 0.6)
        & (np.abs(p[:, 1] - thing.y) <= thing.across / 2)
        & (p[:, 0] >= thing.front - 0.15) & (p[:, 0] <= thing.front + 0.10)
    )  # fmt: skip
    if int(over.sum()) >= 5:
        out["above"] = float(np.percentile(p[over, 2], 2)) - thing.top
    level = (
        (p[:, 2] > thing.bottom + 0.01) & (p[:, 2] < thing.top + 0.05)
        & (p[:, 0] >= thing.front) & (p[:, 0] <= thing.front + min(thing.deep, 0.2))
    )  # fmt: skip
    for name, sign in (("left", 1.0), ("right", -1.0)):
        off = (p[:, 1] - thing.y) * sign - thing.across / 2 - ROUND_M
        side = level & (off > 0.0) & (off < 0.5)
        if int(side.sum()) >= 3:
            out[name] = float(np.percentile(off[side], 2)) + ROUND_M
    under = (
        band & (p[:, 2] <= thing.bottom - 0.002) & (p[:, 2] >= thing.bottom - 0.04)
        & (p[:, 0] >= thing.front - 0.15) & (p[:, 0] <= thing.back)
    )  # fmt: skip
    if int(under.sum()) >= 5:
        out["edge"] = float(np.percentile(p[under, 0], 2))
    return out


def _front_seen(tools: RobotTools, thing: Thing, was: float) -> float | None:
    """Where the scene, after two fresh frames, shows its front now (torso x),
    when it shows it nearer than ``was``; None otherwise (the scene can lag)."""
    try:
        tools._wait_fresh("overhead")  # noqa: SLF001
    except Exception:  # noqa: BLE001 - no camera: nothing to check by
        return None
    p = _points(tools)
    if p is None:
        return None
    slab = (
        (np.abs(p[:, 1] - thing.y) <= thing.across / 2 - 0.02)
        & (p[:, 2] >= thing.bottom + 0.01) & (p[:, 2] <= thing.top - 0.005)
        & (p[:, 0] >= was - 0.3) & (p[:, 0] <= was + 0.03)
    )  # fmt: skip
    if int(slab.sum()) < 5:
        return None
    seen = float(np.percentile(p[slab, 0], 3))
    return seen if seen < was - 0.01 else None


def _bent(session: Any) -> list[str]:
    """Joints this close to their limits, by arm."""
    kin = repeat.kinematics(session)
    lower = getattr(kin, "lower", None)
    upper = getattr(kin, "upper", None)
    if lower is None or upper is None:
        return []
    q = _q(session)[:14]
    return [
        f"{SIDES[i // 7]} joint {i % 7 + 1}"
        for i, (v, lo, hi) in enumerate(zip(q, lower, upper))
        if v - lo < LIMIT_MARGIN_RAD or hi - v < LIMIT_MARGIN_RAD
    ]


# -- the tools ---------------------------------------------------------------------------


def clearance(tools: RobotTools, thing: Thing) -> dict[str, Any]:
    """The room round ``thing`` (see :func:`measure_room`), in cm."""
    tools._check()  # noqa: SLF001
    room = measure_room(tools, thing)
    out: dict[str, Any] = {
        f"{k}_cm": None if v is None else _cm(v) for k, v in room.items() if k != "edge"
    }
    edge = room["edge"]
    out["edge_x_cm"] = None if edge is None else _cm(edge)
    out["overhang_cm"] = None if edge is None else _cm(edge - thing.front)
    out["jaws_open_cm"] = _cm(_stroke(tools))
    out["fingers_reach_cm"] = _cm(_reach(tools))
    if all(v is None for v in room.values()):
        out["note"] = "The 3D scene shows nothing round it: look with the cameras."
    return out


def hook_edge(
    tools: RobotTools,
    arm: str,
    thing: Thing,
    *,
    y: float | None = None,
    behind: float = 0.025,
    down: float = 0.03,
    entry: str | None = None,
) -> dict[str, Any]:
    """Fingertips in behind ``thing``'s front wall (or lip), ``behind`` past
    its outside and ``down`` under its top, at ``y`` (default its middle).
    ``entry``: ``level`` (in level, then tilted down), ``above`` (down from
    above, fingers 30 degrees from level) or None: the one the room over it
    allows first, then the other if the first is refused before moving."""
    if arm not in SIDES:
        raise AgentError("Say which arm: left or right.")
    if entry not in (None, "level", "above"):
        raise AgentError("entry is level or above.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    room = measure_room(tools, thing)
    above = room["above"]
    reach = _reach(tools)
    at_y = thing.y if y is None else float(y)
    # How far down from level the fingers may tilt with the wrist staying
    # WRIST_ROOM_M under what is over it.
    if above is None:
        tilt = math.radians(LEVEL_MOST_DEG)
    else:
        rise = above + down - WRIST_ROOM_M
        tilt = math.asin(max(-1.0, min(1.0, rise / reach)))
        tilt = min(math.radians(LEVEL_MOST_DEG), tilt)
    if entry is not None:
        order = [entry]
    else:
        # Level first: tilting, its wrist rises away from what it stands on as
        # well as staying under what is over it. From above when the tilt
        # doesn't fit.
        order = ["level", "above"]
    tried: list[str] = []
    for way in order:
        if way == "level" and tilt < math.radians(LEVEL_LEAST_DEG):
            tried.append(
                f"level: only {round(math.degrees(tilt))} degrees of tilt fit under "
                "what is over it"
            )
            continue
        try:
            # The tilted fingers clear its top going down behind it only that
            # far past its outside.
            clear = (down + LIP_ROOM_M) / math.tan(max(tilt, 1e-3))
            legs = (
                _hook_level(
                    tools, session, arm, thing, at_y, max(behind, clear), down, tilt
                )
                if way == "level"
                else _hook_above(tools, session, arm, thing, at_y, behind, down)
            )
        except _NotStarted as exc:
            tried.append(f"{way}: {exc}")
            continue
        touched, back = legs
        _memory(tools).hooks[arm] = (back, _tip(session, arm))
        out: dict[str, Any] = {
            "arm": arm,
            "entry": way,
            "touched": touched,
            "tip_cm": [_cm(v) for v in _tip(session, arm)],
            "room_above_cm": None if above is None else _cm(above),
        }
        if way == "level":
            out["tilted_deg"] = round(math.degrees(tilt), 1)
        if tried:
            out["first_tried"] = tried
        if not touched:
            out["note"] = (
                "It went all the way down without touching: its fingertips may be "
                "in front of the wall, not behind it. Look before dragging."
            )
        return out
    raise AgentError("No way in fits: " + "; ".join(tried) + ".")


class _NotStarted(Exception):
    """A way in refused before anything moved."""


def _hook_level(
    tools: RobotTools,
    session: Any,
    arm: str,
    thing: Thing,
    y: float,
    behind: float,
    down: float,
    tilt: float,
) -> tuple[bool, list[np.ndarray]]:
    """In level over the front wall, then tilted down behind it."""
    # The jaws closing upright (the gripper narrow across, for things close
    # beside it), unless what it stands on runs on under the way in too close
    # for that: then flat (the gripper low).
    edge = measure_room(tools, thing)["edge"]
    under = edge is not None and edge < thing.front - FRONT_M
    room = thing.top + OVER_M - thing.bottom
    close = (
        np.array([0.0, 1.0, 0.0])
        if under and room < UPRIGHT_ROOM_M
        else np.array([0.0, 0.0, 1.0])
    )
    level = _quat(np.array([1.0, 0.0, 0.0]), close)
    start = np.array([thing.front - FRONT_M, y, thing.top + OVER_M])
    region = thing.region(ahead=FRONT_M, below=0.0)
    # Its fingertips this far past the outside before they tilt: as far again
    # as the tilt brings them back.
    over = np.array([thing.front + behind, y, thing.top + OVER_M])
    try:
        _go(tools, arm, start, level, region, grip=0.0)
    except AgentError as exc:
        if not _refused_before_moving(exc):
            raise
        raise _NotStarted(str(exc)) from None
    # Twice: the first stands for the planned way there (left out on the way
    # back), the second is the same pose, level in front of it.
    back = [_tip_T(session, arm), _tip_T(session, arm)]
    _line(tools, (arm,), over - _tip(session, arm), bh.CARRY_RAD_S, region,
          touch=True)  # fmt: skip
    back.append(_tip_T(session, arm))
    ahead = np.array([math.cos(tilt), 0.0, -math.sin(tilt)])
    tilted = close if close[1] else np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    hook = _quat(ahead, tilted)
    end = np.array([thing.front + behind, y, thing.top - down])
    touched = not _glide(tools, arm, end, hook, bh.PRESS_RAD_S, region, touch=True)
    return touched, back


def _hook_above(
    tools: RobotTools,
    session: Any,
    arm: str,
    thing: Thing,
    y: float,
    behind: float,
    down: float,
) -> tuple[bool, list[np.ndarray]]:
    """Down from above, the fingers 30 degrees from level, jaws closing in the
    upright plane (from there the wrist only tilts to take the edge)."""
    pitch = math.radians(ABOVE_PITCH_DEG)
    ahead = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    hook = _quat(ahead, np.array([math.sin(pitch), 0.0, math.cos(pitch)]))
    # Far enough in that the tilted fingers clear the wall going down.
    over = np.array(
        [thing.front + down / math.tan(pitch) + behind / 2.0, y, thing.top + OVER_M]
    )
    first = over - np.array([FRONT_M, 0.0, 0.0])
    region = thing.region(ahead=FRONT_M, below=0.0)
    try:
        # Planned there with the jaws closing across (the way from rest the
        # wrist turns least), then turned in place.
        _go(tools, arm, first, _quat(ahead, np.array([0.0, 1.0, 0.0])), region,
            grip=0.0)  # fmt: skip
    except AgentError as exc:
        if not _refused_before_moving(exc):
            raise
        raise _NotStarted(str(exc)) from None
    back = [_tip_T(session, arm)]
    _glide(tools, arm, first, hook, bh.PRESS_RAD_S, region)
    back.append(_tip_T(session, arm))
    _line(tools, (arm,), np.array([FRONT_M, 0.0, 0.0]), bh.CARRY_RAD_S,
          thing.region(), touch=False)  # fmt: skip
    back.append(_tip_T(session, arm))
    touched = not _play_line(
        tools, arm, np.array([0.0, 0.0, -(OVER_M + down)]), thing.region()
    )
    return touched, back


def _play_line(tools: RobotTools, arm: str, shift: np.ndarray, region: bh.Held) -> bool:
    """A slow straight line that may touch; False where it touched."""
    session = tools._session()  # noqa: SLF001
    rows = bh._line(session, _q(session), shift, 0.0, np.zeros(3), (arm,))  # noqa: SLF001
    return _play(tools, rows, bh.PRESS_RAD_S, region, touch=True)


def unhook(tools: RobotTools, arm: str) -> dict[str, Any]:
    """Back out of the last hook the way it went in: up out of it first. Or out
    from round a wall that :func:`~.wall_pull.pull_by_wall` stopped at."""
    if arm not in SIDES:
        raise AgentError("Say which arm: left or right.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    from . import wall_pull  # noqa: PLC0415

    pull = wall_pull.kept(tools, arm)
    if pull is not None:
        wall_pull.take_out(tools, pull)
        return {
            "arm": arm,
            "unhooked": True,
            "tip_cm": [_cm(v) for v in _tip(session, arm)],
        }
    kept = _memory(tools).hooks.pop(arm, None)
    if not kept:
        raise AgentError(f"The {arm} gripper hooks nothing.")
    back, end = kept
    # Back through the poses it came in by, the last first, moved by as far
    # as the hook has moved since (a drag): out of it the way it went in, to
    # in front of it (the first pose, turned for the planned way there, isn't
    # needed to be clear).
    moved = _tip(session, arm) - end
    for T in reversed(back[1:]):
        R = T[:3, :3]
        quaternion = axes_quat(R[:, 0], R[:, 1], R[:, 2])
        _glide(tools, arm, T[:3, 3] + moved, quaternion, bh.CARRY_RAD_S, None,
               touch=True)  # fmt: skip
    return {
        "arm": arm,
        "unhooked": True,
        "tip_cm": [_cm(v) for v in _tip(session, arm)],
    }


def _refused_before_moving(exc: AgentError) -> bool:
    """Whether a move was refused by the checks a way must pass to start."""
    text = str(exc)
    return any(
        words in text
        for words in (
            "too close to the robot's body",
            "passes too close",
            "can't reach",
            "would be too close",
            "found no clear way",
            "passes under",
        )
    )


def drag(
    tools: RobotTools,
    arm: str,
    way: np.ndarray,
    distance: float,
    thing: Thing | None = None,
    slid: float = 0.0,
) -> dict[str, Any]:
    """Slide what ``arm`` hooks or holds ``distance`` (m) along ``way`` (unit,
    torso frame), slowly, the arm allowed to push. ``thing``: what is slid
    (its room, and where it stood, don't count as in the way)."""
    if arm not in SIDES:
        raise AgentError("Say which arm: left or right.")
    if not 0.0 < distance <= 0.4:
        raise AgentError("Drag 0.5 to 40 cm at a time.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    way = np.asarray(way, np.float64)
    way = way / float(np.linalg.norm(way))
    region = (
        None if thing is None else thing.region(ahead=distance, behind=distance + slid)
    )
    bh._in_contact(tools, session)  # noqa: SLF001
    try:
        # A way the arm can't take from this posture (too near the body or the
        # other arm) is refused before anything moves: then a shorter one.
        for share in DRAG_SHARES:
            far = max(min(distance, DRAG_LEAST_M), distance * share)
            try:
                gone = _line(tools, (arm,), way * far, bh.PRESS_RAD_S, region,
                             touch=True, partial=True)  # fmt: skip
                break
            except AgentError as exc:
                if not _refused_before_moving(exc) or far <= DRAG_LEAST_M:
                    raise
        gone = gone * far / distance
        lag = _short(session, arm, way)
    finally:
        if bh.held(tools) is None:
            bh._out_of_contact(tools)  # noqa: SLF001
    out: dict[str, Any] = {"arm": arm, "dragged_cm": _cm(distance * gone)}
    if gone < 0.99:
        out["note"] = (
            f"The {arm} arm reaches only that far that way from here: take hold "
            "again further along (unhook and hook_edge again), or move the base."
        )
    if lag is not None:
        out["lag_mm"] = round(lag * 1000.0, 1)
        if lag > 0.01:
            out["warning"] = (
                f"The gripper stood {_cm(lag)} cm behind where it was sent: what it "
                "drags is heavy or caught, or it slipped off."
            )
    if thing is not None and way[0] < -0.5:
        seen = _front_seen(tools, thing.moved(way * distance * gone), thing.front)
        if seen is not None:
            out["front_x_cm_seen"] = _cm(seen)
    return out


def pinch_edge(
    tools: RobotTools,
    arm: str,
    thing: Thing,
    *,
    y: float | None = None,
    depth: float = PINCH_DEPTH_M,
    slid: float = 0.0,
) -> dict[str, Any]:
    """Take ``thing``'s front edge between ``arm``'s jaws, one over its top
    and one under its floor, ``depth`` (m) past its front, at ``y`` (default
    its middle). It must stand out past what it stands on by that much."""
    if arm not in SIDES:
        raise AgentError("Say which arm: left or right.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    stroke = _stroke(tools)
    room = min(ROOM_M, stroke - thing.tall)
    if room < ROOM_LEAST_M:
        raise AgentError(
            f"Its edge is {_cm(thing.tall)} cm tall; the jaws open "
            f"{_cm(stroke)} cm, too little round it."
        )
    at_y = thing.y if y is None else float(y)
    mid = (thing.top + thing.bottom) / 2.0
    q = _quat(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    start = np.array([thing.front - FRONT_M, at_y, mid])
    way = np.array([FRONT_M + depth, 0.0, 0.0])
    posture, rows, share = _reach_line(tools, arm, start, q, way, 1.0)
    if share < 0.99:
        raise AgentError(f"The {arm} arm can't reach in past its front from here.")
    # The jaws only go where it stands out past the edge: what is under its
    # front there doesn't count either.
    _posture(tools, posture, thing.region(ahead=FRONT_M + 0.02, below=BELOW_M))
    # Open there, in front of it, where nothing is round the jaws.
    opened = tools.grip(arm, min(1.0, (thing.tall + room) / stroke))
    gap = opened.get("measured_opening") or opened.get("opening")
    if gap is not None and float(gap) * stroke < thing.tall + ROOM_LEAST_M:
        raise AgentError(
            f"The {arm} jaws open only {_cm(float(gap) * stroke)} cm in front of it: "
            "too little for its edge. Something is close over or under it."
        )
    # Where it stood before it was slid doesn't count either: the scene shows
    # it there for a while.
    room = thing.region(behind=slid)
    _play(tools, rows, bh.PRESS_RAD_S, room, touch=True)
    closed = tools.grip(arm, 0.0, width=thing.tall)
    if closed.get("holding") == "no":
        _line(tools, (arm,), -way, bh.CARRY_RAD_S, room, touch=True)
        raise AgentError(
            f"The {arm} jaws closed on nothing at its front, so it backed out. Look "
            "where its front is, and whether it stands out past the edge."
        )
    return {
        "arm": arm, "holding": closed.get("holding"),
        "jaws_stopped_cm": closed.get("jaws_stopped_cm"),
        "tip_cm": [_cm(v) for v in _tip(session, arm)],
    }  # fmt: skip


def _support_turns(ahead: np.ndarray) -> list[list[float]]:
    """The ways a closed gripper may turn about its fingers (pointing
    ``ahead``, level) to go in under something: the jaws closing up and down
    with the wrist camera to the side away from what it stands on (+x, the
    robot faces it), then flat with the camera under the fingers. Never with
    the camera on top, where it meets the floor of what it carries first."""
    up = np.array([0.0, 0.0, 1.0])
    out = []
    for close in (up, -up):
        q = _quat(ahead, close)
        # Away from it, or straight to the side when going in from its front.
        if (np.column_stack(quat_axes(q)) @ CAMERA_SIDE)[0] < 1e-9:
            out.append(q)
            break
    flat = np.cross(up, ahead)
    for close in (flat, -flat):
        q = _quat(ahead, close)
        if (np.column_stack(quat_axes(q)) @ CAMERA_SIDE)[2] < 0.0:
            out.append(q)
            break
    return out


def _beside(start: np.ndarray, way: np.ndarray) -> bh.Held:
    """The room a gripper's way in takes, from ``start`` along ``way``."""
    end = start + way
    return bh.Held(
        centre=(start + end) / 2.0, half=np.abs(end - start) / 2.0 + ROUND_M * 2,
        across=np.array([0.0, 1.0, 0.0]), turn_deg=0.0, pressed_m=0.0,
    )  # fmt: skip


def support_under(
    tools: RobotTools,
    arm: str,
    thing: Thing,
    *,
    at_x: float | None = None,
    side: str = "side",
    under: float | None = None,
    slid: float = 0.0,
) -> dict[str, Any]:
    """``arm``'s closed gripper slides under ``thing``'s floor and rises until
    it carries it. It goes in with its jaws closing up and down and its wrist
    camera to the side, so nothing on it rises above the fingers
    (:func:`_support_turns`). ``side``: ``side`` (in across from its side away
    from the other arm, turned toward what it stands on as far as reaches) or
    ``front``. ``under``: how far under it (m; default a quarter of its width,
    or of its depth from the front). Both arms then hold it as one, for
    ``move_both``.

    Where under it: as near its middle as the edge it stands on allows (its
    weight is then shared), or at ``at_x`` (torso x) when the edge isn't seen.
    Its front, top and width are taken from the scene where it shows its part
    past the edge (the result's ``seen``). From its side, a way in whose
    posture or line comes too near the scene (a box beside it, the edge's
    front) gives way to one nearer its front, at each turn, then to one from
    its front; none clear is refused before anything moves."""
    if arm not in SIDES:
        raise AgentError("Say which arm: left or right.")
    if side not in ("side", "front"):
        raise AgentError("side is side or front.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    tools.grip(arm, 0.0)
    # Its part past the edge as the scene shows it (the size and height given
    # may be off; behind the edge it stands among others).
    edge = measure_room(tools, thing)["edge"]
    if edge is not None and not thing.front < edge <= thing.back + ROUND_M:
        edge = None  # not an edge under it: something else the scene shows
    thing, seen = _seen(tools, thing, edge)
    sign = 1.0 if arm == "left" else -1.0  # its side of the object
    below = thing.bottom - UNDER_FLOOR_M
    region = thing.region(behind=slid)
    scene = tools._obstacles()  # noqa: SLF001
    margin = float(getattr(scene, "margin", TOUCH_MARGIN_M))
    near_it = _touch_scene(bh._without(scene, region, 0.0), True)  # noqa: SLF001

    def front_ways() -> list[tuple[np.ndarray, list[float], np.ndarray, str]]:
        # In along its depth from in front of it: at its middle, then toward
        # the arm's own side and the other (the other gripper may hold the
        # front there).
        deep_in = thing.deep / 4.0 if under is None else under
        ahead = np.array([1.0, 0.0, 0.0])
        out = []
        for off in (0.0, sign * thing.across / 4.0, -sign * thing.across / 4.0):
            start = np.array([thing.front - FRONT_M, thing.y + off, below])
            for q in _support_turns(ahead):
                way = np.array([FRONT_M + deep_in, 0.0, 0.0])
                out.append((start, q, way, "front"))
        return out

    def ways(x: float) -> list[tuple[np.ndarray, list[float], np.ndarray, str]]:
        deep_in = thing.across / 4.0 if under is None else under
        edge_y = thing.y + sign * thing.across / 2.0
        end = np.array([x, edge_y - sign * deep_in, below])
        # Straight across, or turned toward what it stands on so the gripper
        # behind the fingers keeps off its front edge.
        out = []
        for yaw_deg in SUPPORT_YAWS_DEG:
            yaw = math.radians(yaw_deg)
            ahead = np.array([math.sin(yaw), -sign * math.cos(yaw), 0.0])
            reach_in = (deep_in + SIDE_START_M) / max(0.3, math.cos(yaw))
            for q in _support_turns(ahead):
                out.append((end - ahead * reach_in, q, ahead * reach_in, "side"))
        return out

    # Where under it: as near its middle as the edge allows, then nearer its
    # front a step at a time when the arm would pass too near what stands
    # beside it or the edge's front.
    nearest = thing.front + UNDER_FRONT_M
    middle = thing.front + thing.deep / 2.0
    if edge is not None:
        first = min(middle, edge - SUPPORT_EDGE_GAP_M)
    elif at_x is not None:
        first = at_x
    else:
        first = middle
    xs = [max(nearest, min(first, thing.back - UNDER_FRONT_M))]
    while xs[-1] - UNDER_STEP_M >= nearest - 1e-9:
        xs.append(xs[-1] - UNDER_STEP_M)
    # From its side (at each x), then, when none of those keeps clear, from
    # its front; or from its front only.
    groups = [ways(x) for x in xs] if side == "side" else []
    groups.append(front_ways())

    def under_by(way: np.ndarray, share: float, came: str) -> float:
        # How far in under it, across (from its side) or along (its front).
        along = abs(float(way[1])) if came == "side" else float(way[0])
        return along * share - (SIDE_START_M if came == "side" else FRONT_M)

    reached = False  # some way in reached far enough under it
    clear: list[tuple] = []  # the ways in that keep clear, in the order found
    for group in groups:
        for start, q, way, came in group:
            try:
                posture, rows, share = _reach_line(tools, arm, start, q, way, 1.0)
            except AgentError:
                continue
            if under_by(way, share, came) < ROOM_LEAST_M * 2:
                continue
            reached = True
            # The posture beside it keeps the scene's margin (a plan there
            # stops short otherwise), and the way in the margin of a touch.
            there = bh._without(scene, _beside(start, way), 0.0)  # noqa: SLF001
            short = min(
                _room(tools, arm, [posture], there, margin) - margin,
                _room(tools, arm, rows, near_it, TOUCH_MARGIN_M) - TOUCH_MARGIN_M,
            )
            if short < -LINE_SLACK_M:
                continue
            # The arm keeps off the robot's body and the other arm on the way
            # in, as the move's own check will ask.
            if not repeat.kinematics(session).keeps_floors(posture, rows):
                continue
            clear.append((share, start, way, posture, rows, came))
    # Those that go all the way first, each group's order kept: nearest the
    # middle, the camera turned to the side, then the rest.
    clear.sort(key=lambda c: c[0] < 0.99)
    if not clear and not reached:
        raise AgentError(
            f"The {arm} gripper can't get under it from here: the other arm or "
            "the reach is in the way. Back the base with carry_out while the "
            "other gripper holds it, or take it with one gripper."
        )
    if not clear:
        raise AgentError(
            f"Every way the {arm} gripper has under it passes too near something "
            "the cameras see beside it or the edge it stands on. Slide it further "
            "out: back the base with carry_out while the other gripper holds it."
        )
    # The move's own checks decide last: a way they refuse before anything
    # moves gives way to the next.
    for i, (share, start, way, posture, rows, came) in enumerate(clear[:SUPPORT_TRIES]):
        last = i == min(len(clear), SUPPORT_TRIES) - 1
        try:
            # Its way in, and the object, don't count as in the way there.
            _posture(tools, posture, _beside(start, way))
        except AgentError as exc:
            if last or not _refused_before_moving(exc):
                raise AgentError(f"{exc} (Going beside it.)") from None
            continue
        try:
            _play(tools, rows, bh.PRESS_RAD_S, region, touch=True)
        except AgentError as exc:
            if last or not _refused_before_moving(exc):
                raise AgentError(
                    f"{exc} (Going in under it. If its middle isn't at least 5 cm "
                    "past the edge it stands on, drag it further out first.)"
                ) from None
            continue
        break
    got_under = under_by(way, share, came)
    # Up to its floor and a press past it, as far as the arm reaches: the
    # press says whether it carries it.
    _line(tools, (arm,), np.array([0.0, 0.0, thing.bottom - below + PRESS_M]),
          bh.PRESS_RAD_S, region, touch=True, partial=True)  # fmt: skip
    pressed = _short(session, arm, np.array([0.0, 0.0, 1.0]))
    out: dict[str, Any] = {
        "arm": arm, "from": came, "under_cm": _cm(got_under),
        "at_x_cm": _cm(float(start[0] + way[0])),
        "tip_cm": [_cm(v) for v in _tip(session, arm)],
    }  # fmt: skip
    if seen:
        out["seen"] = seen
    if pressed is not None:
        out["pressed_mm"] = round(pressed * 1000.0, 1)
        if pressed < PRESSED_M:
            out["note"] = (
                "It met nothing under it: its floor may be higher than given, or it "
                "already rests on the other gripper."
            )
    # Both arms hold it as one from now: move_both lifts and carries it slowly,
    # and the arms may push on it.
    bh._HELD[tools] = bh.Held(  # noqa: SLF001
        centre=np.array([thing.front + thing.deep / 2.0, thing.y, thing.bottom
                         + thing.tall / 2.0]),
        half=np.array([thing.deep / 2.0, thing.across / 2.0, thing.tall / 2.0]),
        across=np.array([0.0, 1.0, 0.0]), turn_deg=0.0, pressed_m=0.0,
        q=_q(session),
    )  # fmt: skip
    bh._in_contact(tools, session)  # noqa: SLF001
    out["next"] = "Both arms hold it: lift it with move_both (dz_cm 1.5 to 2)."
    return out


def carry_out(
    tools: RobotTools,
    distance: float | None = None,
    *,
    thing: Thing | None = None,
    edge: float | None = None,
    base: BaseMove | None = None,
) -> dict[str, Any]:
    """Back away from where it stood with the arms held still: the base backs
    ``distance`` (m; default: until ``thing``'s back is clear of ``edge``, or
    :data:`OUT_M`), or, without a base that moves, both arms draw back."""
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    if distance is None:
        if thing is not None and edge is not None:
            distance = thing.back - edge + OUT_CLEAR_M
        else:
            distance = OUT_M
    distance = float(min(OUT_MOST_M, max(0.05, distance)))
    out: dict[str, Any] = {}
    moved = False
    if base is not None:
        ended, how = base(-distance, 0.0, 0.0)
        if not ended:
            moved = True
            out["base_backed_cm"] = abs(how.get("moved_forward_cm", -distance * 100.0))
        else:
            out["base"] = f"The base didn't back away: {ended}"
    if not moved:
        back = min(distance, ARMS_BACK_M)
        gone = _line(tools, SIDES, np.array([-back, 0.0, 0.0]), bh.HELD_RAD_S, None,
                     touch=True, partial=True)  # fmt: skip
        out["arms_drew_back_cm"] = _cm(back * gone)
    bent = _bent(session)
    if bent:
        out["warning"] = (
            f"These joints are bent near their limits: {', '.join(bent)}. Move the "
            "base rather than the arms from here."
        )
    out.update(bh._where(tools, session))  # noqa: SLF001
    return out


def take_from_shelf(
    tools: RobotTools,
    thing: Thing,
    *,
    pinch: str = "right",
    edge: float | None = None,
    out: float | None = None,
    base: BaseMove | None = None,
) -> dict[str, Any]:
    """The edge tools, chained for a box on a shelf (module docs). Every
    number comes from the scene, the box's size and the gripper's model."""
    if pinch not in SIDES:
        raise AgentError("pinch is left or right.")
    support = "left" if pinch == "right" else "right"
    sign = -1.0 if pinch == "right" else 1.0
    steps: list[str] = []
    doing = "measuring the room round it"
    try:
        room = measure_room(tools, thing)
        for _again in range(SCENE_TRIES):
            if edge is not None or room["edge"] is not None:
                break
            # The scene may not show it yet: two fresh frames, then again.
            try:
                tools._wait_fresh("overhead")  # noqa: SLF001
            except Exception:  # noqa: BLE001 - no camera
                break
            room = measure_room(tools, thing)
        edge = room["edge"] if edge is None else edge
        if edge is None:
            raise AgentError(
                "The scene doesn't show what it stands on. Give edge_x_cm, where "
                "the shelf ends toward the robot."
            )
        # Its edge must stand out past the shelf by what the jaws go in.
        need = PINCH_IN = min(PINCH_DEPTH_M, thing.deep / 3.0)
        # Its back where it stands now: how far it has been slid since, for
        # the tools to leave where it stood out of the way.
        at_first = thing.back
        stands_out = edge - thing.front
        if stands_out < need + EDGE_GAP_M - 0.005:
            doing = "hooking its front wall"
            # Into it by no more than most of its height.
            hooked = hook_edge(
                tools, pinch, thing, y=thing.y, down=min(0.03, 0.6 * thing.tall)
            )
            steps.append(f"hooked its front wall ({hooked['entry']})")
            doing = "sliding it out by its front wall"
            slide = need + EDGE_GAP_M - stands_out
            moved_out = 0.0
            for again in range(HOOKS_MOST):
                pulled = drag(
                    tools, pinch, np.array([-1.0, 0.0, 0.0]), slide - moved_out,
                    thing, slid=at_first - thing.back,
                )  # fmt: skip
                step = pulled["dragged_cm"] / 100.0
                thing = thing.moved(np.array([-step, 0.0, 0.0]))
                moved_out += step
                if moved_out >= slide - 0.01 or again == HOOKS_MOST - 1:
                    break
                # Hand over hand: out of it, and in behind its front again
                # where it now is.
                doing = "taking a new hold of its front wall"
                unhook(tools, pinch)
                hook_edge(
                    tools, pinch, thing, y=thing.y, down=min(0.03, 0.6 * thing.tall)
                )
                doing = "sliding it out by its front wall"
            if "front_x_cm_seen" in pulled:
                thing = thing.moved(
                    np.array([pulled["front_x_cm_seen"] / 100.0 - thing.front, 0, 0])
                )
            steps.append(f"slid it out {_cm(moved_out)} cm")
            doing = "unhooking"
            unhook(tools, pinch)
        doing = "taking its front between the jaws"
        y_pinch = thing.y + sign * max(thing.across / 4.0, thing.across / 2 - 0.03)
        pinch_edge(
            tools, pinch, thing, y=y_pinch, depth=PINCH_IN, slid=at_first - thing.back
        )
        steps.append(f"the {pinch} jaws took its front")
        doing = "drawing it out to its middle"
        # Its middle just behind the edge: it still rests on the shelf.
        pull = (thing.deep / 2.0 - ROOM_M / 2.0) - (edge - thing.front)
        if pull > 0.005:
            drag(tools, pinch, np.array([-1.0, 0.0, 0.0]), pull, thing,
                 slid=at_first - thing.back)  # fmt: skip
            thing = thing.moved(np.array([-pull, 0.0, 0.0]))
            steps.append(f"drew it out {_cm(pull)} cm")
        doing = "putting the other gripper under it"
        # Under what stands out, nearer the edge than its front: there it
        # carries most and the board's front stays clear of the gripper.
        under_x = min(
            thing.front + SUPPORT_SHARE * (edge - thing.front), edge - EDGE_ROOM_M
        )
        held = support_under(
            tools, support, thing, at_x=under_x, side="side",
            slid=at_first - thing.back,
        )  # fmt: skip
        steps.append(f"the {support} gripper went {held['under_cm']} cm under it")
        doing = "lifting it with both"
        lifted = bh.move_both(tools, (0.0, 0.0, 0.015))
        thing = thing.moved(np.array([0.0, 0.0, 0.015]))
        steps.append("both lifted it 1.5 cm")
        doing = "backing away from the shelf"
        away = carry_out(tools, out, thing=thing, edge=edge, base=base)
        steps.append(
            f"the base backed away {away['base_backed_cm']:.0f} cm"
            if "base_backed_cm" in away
            else f"both arms drew it back {away['arms_drew_back_cm']} cm"
        )
    except AgentError as exc:
        raise AgentError(f"{exc} (That was while {doing}.)") from None
    result: dict[str, Any] = {"done": True, "steps": steps, **away}
    if "squeeze_mm" in lifted:
        result["squeeze_mm"] = lifted["squeeze_mm"]
    if "pressed_mm" in held:
        result["support_pressed_mm"] = held["pressed_mm"]
    for key in ("warning", "note"):
        for part in (held, lifted, away):
            if key in part:
                result.setdefault("warnings", []).append(part[key])
    if thing.guessed_depth:
        result.setdefault("warnings", []).append(
            f"Its depth wasn't given: taken as {_cm(thing.deep)} cm."
        )
    result["next"] = (
        "Both arms hold it: move the base to carry it, or move_both. To set it "
        f"down, lower both (move_both), open the {pinch} jaws, then draw the "
        f"{support} gripper out sideways."
    )
    return result


# -- for the chat --------------------------------------------------------------------


def _m(args: dict[str, Any], key: str, default: float | None = None) -> float | None:
    value = args.get(key, default)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AgentError(f"{key} must be a number.")
    return float(value) / 100.0


def thing_of(args: dict[str, Any]) -> Thing:
    """The object an edge tool is about, from its arguments: where its front
    is (``front_x_cm``, or ``x_cm`` its middle with ``depth_cm``), ``y_cm``,
    ``top_cm`` and its size."""
    y, top = _m(args, "y_cm"), _m(args, "top_cm")
    across, tall = _m(args, "width_cm"), _m(args, "height_cm")
    if y is None or top is None or across is None or tall is None:
        raise AgentError("Give y_cm, top_cm, width_cm and height_cm.")
    deep = _m(args, "depth_cm")
    guessed = deep is None
    if deep is None:
        deep = DEPTH_GUESS_M
    if not 0.02 <= deep <= 0.6:
        raise AgentError(
            "depth_cm is its own size front to back, 2 to 60 cm (not how far to "
            "pull it). Leave it out when its back is hidden."
        )
    if not 0.02 <= across <= 0.8 or not 0.005 <= tall <= 0.5:
        raise AgentError("width_cm is 2 to 80 and height_cm 0.5 to 50.")
    front = _m(args, "front_x_cm")
    if front is None:
        middle = _m(args, "x_cm")
        if middle is None:
            raise AgentError("Give front_x_cm (where its front is) or x_cm.")
        if guessed:
            raise AgentError(
                "With its back hidden, give front_x_cm (where its front is), not "
                "x_cm: its middle isn't known."
            )
        front = middle - deep / 2.0
    return Thing(front, y, top, across, deep, tall, guessed)


_OBJECT = {
    "front_x_cm": {
        "type": "number",
        "description": "Where its front face is, forward (torso). Or give x_cm.",
    },
    "x_cm": {
        "type": "number",
        "description": "Its middle, forward (torso), as survey gives it, when its "
        "depth is known.",
    },
    "y_cm": {"type": "number", "description": "Its middle, left (torso)."},
    "top_cm": {"type": "number", "description": "The height of its top (torso)."},
    "width_cm": {"type": "number", "description": "Its own size side to side."},
    "depth_cm": {
        "type": "number",
        "description": "Its own size front to back (not how far to pull it). "
        "Leave out when its back is hidden: 15 cm is taken, and said.",
    },
    "height_cm": {"type": "number", "description": "Its own height."},
}
_ARM = {"arm": {"type": "string", "enum": list(SIDES)}}
_NEED = ["y_cm", "top_cm", "width_cm", "height_cm"]

TOOLS = (
    (
        "clearance",
        "Measure the free room round an object from the 3D scene, without moving: "
        "over its top to the next surface (above_cm), from its sides to the next "
        "thing (left_cm, right_cm), where what it stands on ends (edge_x_cm) and "
        "how far it stands out past that (overhang_cm), with how far the jaws open "
        "and the fingers reach. Plan the edge tools with these numbers.",
        _OBJECT,
        _NEED,
    ),
    (
        "hook_edge",
        "Put one gripper's fingertips in behind an object's front wall or lip, "
        "touching it, to drag it. It comes in level and tilts the fingers down "
        "where there is little room over it, or down from above where there is "
        "room (the room is measured). Then drag, then unhook.",
        {
            **_ARM,
            **_OBJECT,
            "at_y_cm": {
                "type": "number",
                "description": "Where along its front (torso y). Default: its middle.",
            },
            "behind_cm": {
                "type": "number",
                "description": "How far past its "
                "outside the fingertips go. Default 2.5.",
            },
            "down_cm": {
                "type": "number",
                "description": "How far under its top. Default 3.",
            },
            "entry": {
                "type": "string",
                "enum": ["level", "above"],
                "description": "Force a way in. Default: chosen by the room.",
            },
        },  # fmt: skip
        ["arm", *_NEED],
    ),
    (
        "unhook",
        "Take a gripper back out of the last hook_edge, or of a pull_by_wall that "
        "stopped partway, the way it went in.",
        _ARM,
        ["arm"],
    ),
    (
        "drag",
        "Slide what a gripper hooks or holds along what it stands on, slowly, "
        "pushing as needed. Give distance_cm, or overhang_cm with edge_x_cm and the "
        "object: it drags toward the robot until its front stands out past the "
        "edge by that much. lag_mm says how hard it was (a large lag: heavy, "
        "caught or slipped off).",
        {
            **_ARM,
            **_OBJECT,
            "direction": {
                "type": "string",
                "enum": ["back", "forward", "left", "right"],
                "description": "Default back (toward the robot).",
            },
            "distance_cm": {"type": "number"},
            "overhang_cm": {"type": "number"},
            "edge_x_cm": {"type": "number"},
        },  # fmt: skip
        ["arm"],
    ),
    (
        "pinch_edge",
        "Take an object's front edge between one gripper's jaws, one jaw over it "
        "and one under its floor, where it stands out past what it stands on. The "
        "jaws open as wide as the gripper does.",
        {
            **_ARM,
            **_OBJECT,
            "at_y_cm": {"type": "number", "description": "Where along its front."},
            "depth_cm": {
                "type": "number",
                "description": "How far past its front "
                "the jaws go in. Default 4.5; at most what stands out.",
            },
        },  # fmt: skip
        ["arm", *_NEED],
    ),
    (
        "support_under",
        "Slide one gripper, closed, under an object where it stands out past "
        "what it stands on, as near its middle as that edge allows, its camera "
        "turned to the side, and rise until it carries it. From its "
        "side (default, the side away from the other arm) or its front. Both arms "
        "then hold it as one: lift with move_both.",
        {
            **_ARM,
            **_OBJECT,
            "at_x_cm": {
                "type": "number",
                "description": "Where under it (torso x), only when the edge it "
                "stands on isn't seen. Left out, it goes as near its middle as "
                "the edge allows.",
            },
            "from": {"type": "string", "enum": ["side", "front"]},
            "under_cm": {"type": "number", "description": "How far in under it."},
        },  # fmt: skip
        ["arm", *_NEED],
    ),
    (
        "carry_out",
        "Back away from where an object stood with the arms held still: the base "
        "backs away (default: until the object's back is clear of edge_x_cm, or 25 "
        "cm), or both arms draw back without a base.",
        {
            **_OBJECT,
            "distance_cm": {"type": "number"},
            "edge_x_cm": {"type": "number"},
        },  # fmt: skip
        [],
    ),
    (
        "take_from_shelf",
        "Take a box out of a shelf in one call, even with others close beside it "
        "or little room over it: clearance, hook_edge, drag, unhook, pinch_edge, "
        "drag, support_under, move_both, carry_out. Give where its front is and its "
        "size; leave depth_cm out when its back is hidden.",
        {
            **_OBJECT,
            "pinch": {
                "type": "string",
                "enum": list(SIDES),
                "description": "The arm that takes its front. Default right.",
            },
            "edge_x_cm": {
                "type": "number",
                "description": "Where the shelf ends "
                "toward the robot, if the scene doesn't show it.",
            },
            "out_cm": {
                "type": "number",
                "description": "How far the base backs "
                "away. Default: until it is clear of the shelf.",
            },
        },  # fmt: skip
        _NEED,
    ),
    (
        "pull_by_wall",
        "Pull an open box toward the robot by its front wall, in one call. It stays "
        "on what it stands on. One gripper goes round the wall, one jaw inside the "
        "box and one in front, closes, pulls straight out, opens and comes away. "
        "Then the arms go to rest. It works with a shelf close over the box. The "
        "whole way in and out is checked first, and it refuses before moving if it "
        "isn't safe. It measures the box itself: give roughly where its front is and "
        "its size. The result says how far the box came out and turned.",
        {
            "arm": {
                "type": "string",
                "enum": list(SIDES),
                "description": "Which arm. Default: the one on the box's side.",
            },
            **_OBJECT,
            "distance_cm": {
                "type": "number",
                "description": "How far to pull it, 1 to 15. Default 5.",
            },
        },  # fmt: skip
        _NEED,
    ),
)

WAYS = {
    "back": np.array([-1.0, 0.0, 0.0]),
    "forward": np.array([1.0, 0.0, 0.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "right": np.array([0.0, -1.0, 0.0]),
}


def _maybe_thing(args: dict[str, Any]) -> Thing | None:
    if all(args.get(k) is None for k in ("y_cm", "top_cm")):
        return None
    return thing_of(args)


def run(
    tools: RobotTools, name: str, args: dict[str, Any], base: BaseMove | None = None
) -> dict[str, Any]:
    arm = str(args.get("arm", ""))
    if name == "clearance":
        return clearance(tools, thing_of(args))
    if name == "hook_edge":
        return hook_edge(
            tools, arm, thing_of(args), y=_m(args, "at_y_cm"),
            behind=_m(args, "behind_cm", 2.5) or 0.025,
            down=_m(args, "down_cm", 3.0) or 0.03, entry=args.get("entry"),
        )  # fmt: skip
    if name == "unhook":
        return unhook(tools, arm)
    if name == "drag":
        way = WAYS.get(str(args.get("direction", "back")))
        if way is None:
            raise AgentError("direction is back, forward, left or right.")
        thing = _maybe_thing(args)
        distance = _m(args, "distance_cm")
        if distance is None:
            over, edge = _m(args, "overhang_cm"), _m(args, "edge_x_cm")
            if over is None or edge is None or thing is None:
                raise AgentError(
                    "Give distance_cm, or overhang_cm with edge_x_cm and the object."
                )
            distance = over - (edge - thing.front)
            if distance <= 0.0:
                return {"arm": arm, "dragged_cm": 0.0,
                        "note": "It already stands out that far."}  # fmt: skip
        return drag(tools, arm, way, distance, thing)
    if name == "pinch_edge":
        return pinch_edge(
            tools, arm, thing_of(args), y=_m(args, "at_y_cm"),
            depth=_m(args, "depth_cm", 4.5) or 0.045,
        )  # fmt: skip
    if name == "support_under":
        at_x = _m(args, "at_x_cm")
        return support_under(
            tools, arm, thing_of(args), at_x=at_x, side=str(args.get("from", "side")),
            under=_m(args, "under_cm"),
        )  # fmt: skip
    if name == "carry_out":
        return carry_out(
            tools, _m(args, "distance_cm"), thing=_maybe_thing(args),
            edge=_m(args, "edge_x_cm"), base=base,
        )  # fmt: skip
    if name == "take_from_shelf":
        return take_from_shelf(
            tools, thing_of(args), pinch=str(args.get("pinch", "right")),
            edge=_m(args, "edge_x_cm"), out=_m(args, "out_cm"), base=base,
        )  # fmt: skip
    if name == "pull_by_wall":
        from . import wall_pull  # noqa: PLC0415

        far = _m(args, "distance_cm")
        return wall_pull.pull_by_wall(
            tools, thing_of(args), arm=arm or None,
            distance=wall_pull.PULL_M if far is None else far,
        )  # fmt: skip
    raise AgentError(f"No tool {name}.")


LABELS = {
    "clearance": "Measuring the room round it",
    "hook_edge": "Hooking its edge",
    "unhook": "Taking the hook out",
    "drag": "Dragging it",
    "pinch_edge": "Taking its edge between the jaws",
    "support_under": "Putting a gripper under it",
    "carry_out": "Backing away with it",
    "take_from_shelf": "Taking the box out of the shelf",
    "pull_by_wall": "Pulling the box out by its front wall",
}


def label(name: str, args: dict[str, Any]) -> str | None:
    return LABELS.get(name)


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
                return asyncio.run_coroutine_threadsafe(
                    drive(forward, left, turn), loop
                ).result()

            arm = (
                args.get("arm")
                if name not in ("take_from_shelf", "carry_out")
                else "both"
            )
            return await chat.steer(
                name, arm, lambda: run(chat.tools, name, args, base=base)
            )

        return go

    return [one(*spec) for spec in TOOLS]
