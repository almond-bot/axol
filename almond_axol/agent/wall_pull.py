"""Pulling an open box out by its front wall, one jaw on each side of it.

One call (:func:`pull_by_wall`): measure the wall (:mod:`.front_face`), choose
how to take it, check the whole way in and out, go in, close, pull, open, come
out, and measure again.

The room round the wall is a few millimetres with a board under the outer jaw
and another over the hand, so nothing here is fixed for one box:

- **How it is taken** (:func:`grasps`): how far the fingers point down, how wide
  the jaws open and where the tips go are searched for the most room between the
  gripper's own meshes and the wall, the boards and the box's floor. Its
  collision meshes don't do: they are hulls that fill the space between the jaws.
- **The way** (:func:`_plan`): level in front of the box, tilting down, in along
  the fingers, the pull, and the same way back. All of it is solved before
  anything moves. The way out matters most: with a board over the box the
  gripper can't leave upward.
- **Step by step** (:func:`_steps`): about 1 cm at a time, the arm's measured
  joints checked after each. A step that doesn't end where it was sent stops
  everything and holds.

While the jaws are round the wall the jog controller knows
(:meth:`~almond_axol.jog.controller.JogController.note_around`), so going to
rest, from here or from the page, backs them out first. :func:`take_out` is the
way out from any step, for ``unhook``.
"""

from __future__ import annotations

import contextlib
import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import both_arms as bh
from . import front_face as ff
from . import handling as hd
from . import repeat
from .front_face import WALL_M, Front
from .measure import _model_path
from .robot import AgentError, RobotTools, _cm

_logger = logging.getLogger(__name__)

SIDES = ("left", "right")
PULL_M = 0.05
PULL_MOST_M = 0.15
# The ways of taking a wall that are tried: the fingers down from level
# (degrees), the jaws' opening (m), and the middle between the tips behind the
# wall's outside and under its rim (m).
PITCHES_DEG = tuple(range(42, 61, 2))
OPENINGS_M = tuple(np.arange(0.030, 0.0651, 0.0025))
BEHIND_M = (0.0, 0.004, 0.008)
DOWN_M = (0.020, 0.025, 0.030)
# The jaw inside the box reaches at least this far under the rim (m).
HOOKED_M = 0.010
# The room round the gripper: refused under the first, enough at the second (m).
ROOM_LEAST_M = 0.003
ROOM_ENOUGH_M = 0.005
# The same for the joint nearest its limit (degrees).
JOINT_LEAST_DEG = 2.0
JOINT_ENOUGH_DEG = 5.0
# The way in: level this far in front of the wall and over its rim (m), then
# tilted, then in along the fingers by IN_M, ENTRY_DEG flatter than at the end.
LEVEL_M = (-0.12, 0.02)
IN_M = 0.05
ENTRY_DEG = 2.0
STEP_M = 0.01
STEP_DEG = 5.0
# A box's floor is about this thick (m).
FLOOR_M = 0.006
# A box pulled past the board's edge keeps its middle this far on the board (m).
KEEPS_ON_M = 0.01
# The narrowest front the gripper takes (m).
WIDTH_LEAST_M = 0.05
# After a step the joints are this near where they were sent (degrees), going
# free and pulling.
OFF_DEG = 2.0
OFF_PULLING_DEG = 4.0
# Going free, the fingertips are also this near (mm): the joints' friction leaves
# them a few millimetres off.
OFF_TIP_MM = 10.0
# The jaws' opening is this near what was asked before they go in (m).
OPENED_M = 0.004
# The arm's parts keep this far from the scene (m), and a scene point nearer the
# measured boards than this is one of them.
ARM_CLEAR_M = 0.005
SAME_M = 0.015
CELL_M = 0.01
# A gripper further than this from where its pull stopped has left it (m).
MOVED_M = 0.03
# Neighbouring joint solutions this far apart (rad) are two postures.
JUMP_RAD = 0.5
OUTLINE_M = 0.001
CLOUD_M = 0.005

ROUND_IT = (
    " The {arm} jaws are round the wall and the arm holds still. Look, then call "
    "unhook to take them out the way they came. go_to_rest also backs them out first."
)
HOLDS_IT = (
    " The {arm} jaws still hold the wall and the arm holds still. Look, then call "
    "unhook to open them and take them out."
)


# -- the gripper's shape ---------------------------------------------------------------


@dataclass(frozen=True)
class Hand:
    """The parallel gripper in its tip frame, from its visual meshes: its parts'
    outlines seen from the side (``x`` along the way the jaws open, ``z`` back up
    the gripper) and as points, and how far each moves along ``x`` per metre of
    opening."""

    outlines: tuple[tuple[np.ndarray, float], ...]
    clouds: tuple[tuple[np.ndarray, float], ...]

    def outline(self, opening: float) -> np.ndarray:
        """Both ways round (the gripper turned half a turn about its fingers)."""
        rows = [p + [s * opening, 0.0] for p, s in self.outlines]
        out = np.vstack(rows)
        return np.vstack([out, out * [-1.0, 1.0]])

    def points(self, opening: float) -> np.ndarray:
        return np.vstack([p + [s * opening, 0.0, 0.0] for p, s in self.clouds])


def _outline(points: np.ndarray) -> np.ndarray:
    """The edge of what ``points`` (n, 2) cover, about a cell apart."""
    cell = np.round(points / OUTLINE_M).astype(int)
    low = cell.min(0) - 1
    size = cell.max(0) - low + 2
    grid = np.zeros(size, bool)
    for row in np.unique(cell[:, 1]):
        x = cell[cell[:, 1] == row, 0] - low[0]
        grid[x.min() : x.max() + 1, row - low[1]] = True
    inner = grid.copy()
    for axis in (0, 1):
        for step in (1, -1):
            inner &= np.roll(grid, step, axis)
    return (np.argwhere(grid & ~inner) + low) * OUTLINE_M


@lru_cache(maxsize=4)
def hand_of(path: str, arm: str) -> Hand | None:
    """The gripper of the model at ``path``, or None when its jaws aren't the
    parallel ones."""
    import trimesh  # noqa: PLC0415

    from ..constants import GRIPPER_TIP_OFFSET  # noqa: PLC0415
    from ..kinematics.gripper_joints import gripper_joints  # noqa: PLC0415
    from ..scene.urdf_chain import UrdfChain  # noqa: PLC0415

    file = Path(path)
    joints = gripper_joints(file)
    stroke = None if joints is None else joints.max_width(arm)
    chain = UrdfChain.load(file)
    names = [f"{arm}_{n}" for n in ("finger_1", "finger_2", "gripper", "wrist_camera")]
    if not stroke or any(n not in chain.links for n in names[:3]):
        return None
    import xml.etree.ElementTree as ET  # noqa: PLC0415

    links = {e.get("name"): e for e in ET.parse(file).getroot().findall("link")}
    shut, wide = joints.values(0.0, 0.0), joints.values(1.0, 1.0)
    outlines, clouds = [], []
    for name in names:
        if name not in links:
            continue
        at = chain.relative(name, f"{arm}_gripper", shut)
        moved = chain.relative(name, f"{arm}_gripper", wide)[0, 3] - at[0, 3]
        parts = []
        for visual in links[name].findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            shape = trimesh.load(file.parent / str(mesh.get("filename")), force="mesh")
            origin = visual.find("origin")
            if origin is not None:
                numbers = [
                    [float(v) for v in (origin.get(k) or "0 0 0").split()]
                    for k in ("xyz", "rpy")
                ]
                shape.apply_transform(
                    trimesh.transformations.compose_matrix(
                        angles=numbers[1], translate=numbers[0]
                    )
                )
            shape.apply_transform(at)
            parts.append(trimesh.sample.sample_surface(shape, 40000, seed=0)[0])
        if not parts:
            continue
        points = np.vstack(parts) - np.asarray(GRIPPER_TIP_OFFSET, np.float64)
        cells = np.unique(np.round(points / CLOUD_M).astype(int), axis=0) * CLOUD_M
        outlines.append((_outline(points[:, [0, 2]]), moved / stroke))
        clouds.append((cells, moved / stroke))
    return Hand(tuple(outlines), tuple(clouds))


# -- how the wall is taken --------------------------------------------------------------


@dataclass(frozen=True)
class Spot:
    """Where the gripper is, seen from the side: its tip's middle from the
    rim's outer edge (``a`` into the box, ``h`` up, m) and its fingers' angle
    down from level (rad)."""

    a: float
    h: float
    pitch: float


@dataclass(frozen=True)
class Grasp:
    """A way of taking the wall."""

    pitch: float
    opening: float
    """How far apart the jaws are (m)."""
    behind: float
    down: float
    room: float
    """The least gap between the gripper and anything on the way in (m)."""

    @property
    def way(self) -> tuple[list[Spot], int]:
        """The spots from level in front of the wall to round it, and which of
        them the way in along the fingers starts from."""
        return _way(self.pitch, self.behind, self.down)


def _way(pitch: float, behind: float, down: float) -> tuple[list[Spot], int]:
    flat = pitch - math.radians(ENTRY_DEG)
    entry = Spot(behind - IN_M * math.cos(flat), -down + IN_M * math.sin(flat), flat)
    level = Spot(*LEVEL_M, 0.0)
    far = math.hypot(entry.a - level.a, entry.h - level.h)
    n = max(math.ceil(far / STEP_M), math.ceil(math.degrees(flat) / STEP_DEG))
    end = Spot(behind, -down, pitch)

    def between(p: Spot, q: Spot, f: float) -> Spot:
        return Spot(*(u + (v - u) * f for u, v in ((p.a, q.a), (p.h, q.h),
                                                   (p.pitch, q.pitch))))  # fmt: skip

    m = math.ceil(IN_M / STEP_M)
    tilt = [between(level, entry, k / n) for k in range(n + 1)]
    return tilt + [between(entry, end, k / m) for k in range(1, m + 1)], n


def _placed(outline: np.ndarray, spot: Spot) -> np.ndarray:
    s, c = math.sin(spot.pitch), math.cos(spot.pitch)
    x, z = outline[:, 0], outline[:, 1]
    return np.c_[spot.a + s * x - c * z, spot.h + c * x + s * z]


def _solids(front: Front) -> list[tuple[float, float, float, float]]:
    """What is round the wall, from the side, as ``(a0, a1, h0, h1)``: the
    wall, the box's floor, the board under it and what is over it."""
    big = 1.0
    board = 0.0 if front.board is None else min(0.0, front.board)
    out = [
        (0.0, WALL_M, -front.tall, 0.0),
        (0.0, big, -big, -front.tall + FLOOR_M),
        (board, big, -big, -front.tall),
    ]
    if front.over is not None:
        out.append((front.over_from, big, front.over, big))
    return out


def _room(outline: np.ndarray, spot: Spot, solids: list[Any]) -> float:
    """The least gap (m) between the gripper at ``spot`` and ``solids``; 0 when
    they meet."""
    p = _placed(outline, spot)
    least = math.inf
    for a0, a1, h0, h1 in solids:
        da = np.maximum(np.maximum(a0 - p[:, 0], p[:, 0] - a1), 0.0)
        dh = np.maximum(np.maximum(h0 - p[:, 1], p[:, 1] - h1), 0.0)
        least = min(least, float(np.sqrt(da * da + dh * dh).min()))
    return least


def grasps(front: Front, hand: Hand, stroke: float) -> list[Grasp]:
    """The best way of taking ``front`` at each pitch, the one with the most
    room first. Empty when none leaves :data:`ROOM_LEAST_M`."""
    solids = _solids(front)
    out = []
    for deg in PITCHES_DEG:
        pitch = math.radians(deg)
        best: Grasp | None = None
        for opening in OPENINGS_M:
            if opening > stroke:
                break
            outline = hand.outline(float(opening))
            for behind in BEHIND_M:
                for down in DOWN_M:
                    # The tip of the jaw inside the box, under the rim.
                    if down - opening / 2.0 * math.cos(pitch) < HOOKED_M - 0.0035:
                        continue
                    way, _ = _way(pitch, behind, down)
                    need = ROOM_LEAST_M if best is None else best.room
                    room = math.inf
                    for spot in reversed(way):  # the tightest first
                        room = min(room, _room(outline, spot, solids))
                        if room < need:
                            break
                    if room >= need and (best is None or room > best.room):
                        best = Grasp(pitch, float(opening), behind, down, room)
        if best is not None:
            out.append(best)
    return sorted(out, key=lambda g: -g.room)


# -- the whole way -----------------------------------------------------------------------


@dataclass
class Pull:
    """A pull under way: what :func:`take_out` needs from any step of it."""

    arm: str
    front: Front
    grasp: Grasp
    flip: float
    """1, or -1 with the gripper turned half a turn about its fingers."""
    region: bh.Held
    """The box's room, now and pulled out: the gripper goes there on purpose."""
    at: int = 0
    """The spot of the way the gripper is at."""
    pulled: float = 0.0
    closed: bool = False
    room_deg: float = math.inf
    out: list[np.ndarray] = field(default_factory=list)
    """The joints of the way back out from where it stands, itself first."""

    def pose(self, spot: Spot, pulled: float) -> np.ndarray:
        """``arm``'s tip (4x4, torso frame) at ``spot``, the box ``pulled``."""
        inward = self.front.inward
        up = np.array([0.0, 0.0, 1.0])
        s, c = math.sin(spot.pitch), math.cos(spot.pitch)
        back = -c * inward + s * up
        close = (s * inward + c * up) * self.flip
        T = np.eye(4)
        T[:3, :3] = np.column_stack([close, np.cross(back, close), back])
        T[:3, 3] = self.front.middle + inward * (spot.a - pulled) + up * spot.h
        return T

    @property
    def spots(self) -> list[Spot]:
        return self.grasp.way[0]

    @property
    def around(self) -> bool:
        """Whether the jaws are, or may be, on both sides of the wall."""
        return self.at > self.grasp.way[1]


def _solve(session: Any, q: np.ndarray, arm: str, T: np.ndarray) -> np.ndarray:
    out = bh._solve(session, q, {arm: T})  # noqa: SLF001
    own = repeat.span(arm)
    if float(np.abs(out[own] - q[own]).max()) > JUMP_RAD:
        raise AgentError(f"The {arm} arm would have to swing to another posture.")
    return out


def _pull_spots(distance: float) -> list[float]:
    n = max(1, math.ceil(distance / STEP_M - 1e-6))
    return [distance * k / n for k in range(1, n + 1)]


def _chain(session: Any, pull: Pull, distance: float, seed: np.ndarray) -> np.ndarray:
    """The joints (14 each) of the whole way in, the pull and the way out.
    Raises :class:`AgentError` saying which part the arm can't do."""
    arm, rows = pull.arm, []
    spots, entry = pull.spots, pull.grasp.way[1]
    now = np.asarray(session.current_q(), np.float64)
    q = seed.copy()
    other = repeat.span("left" if arm == "right" else "right")
    part = "get in front of the box"
    try:
        q = bh._solve(session, q, {arm: pull.pose(spots[0], 0.0)})  # noqa: SLF001
        q[other] = now[other]
        rows.append(q)
        for k, spot in enumerate(spots[1:], 1):
            part = "tilt its fingers down" if k <= entry else "go in round the wall"
            q = _solve(session, q, arm, pull.pose(spot, 0.0))
            rows.append(q)
        part = "pull the box that far"
        for far in _pull_spots(distance):
            q = _solve(session, q, arm, pull.pose(spots[-1], far))
            rows.append(q)
        part = "come back out afterwards"
        for spot in reversed(spots[:-1]):
            q = _solve(session, q, arm, pull.pose(spot, distance))
            rows.append(q)
    except AgentError:
        raise AgentError(f"the {arm} arm can't {part} from here") from None
    return np.array(rows)


def _joint_room(kin: Any, arm: str, rows: np.ndarray) -> float:
    """How near (degrees) a joint of ``arm`` comes to its limit over ``rows``."""
    own = repeat.span(arm)
    low = np.asarray(kin.lower, np.float64)[own]
    high = np.asarray(kin.upper, np.float64)[own]
    q = rows[:, own]
    return float(np.degrees(np.minimum(q - low, high - q).min()))


def _scene_for(
    tools: RobotTools, session: Any, pull: Pull, rows: np.ndarray
) -> tuple[Any, str | None]:
    """The scene the steps along ``rows`` are played against, and what is in
    the way (None: nothing).

    The arm is checked against it by its capsules as ever. The hand's capsules
    are far fatter than the hand between two boards 14 cm apart, so what they come
    near is checked here against its meshes instead, and left out of the scene
    the steps are played against. The boards themselves are left to
    :func:`grasps`, which has them to the millimetre."""
    from ..kinematics.arm_ik import points_near_capsules  # noqa: PLC0415

    scene = bh._without(tools._obstacles(), pull.region, 0.0)  # noqa: SLF001
    scene = hd._touch_scene(scene, True)  # noqa: SLF001
    if scene is None or not len(scene):
        return scene, None
    kin = repeat.kinematics(session)
    arm, front = pull.arm, pull.front
    grips = list(session.state().get("grip") or (0.0, 0.0))
    stroke = hd._stroke(tools)  # noqa: SLF001
    grips[SIDES.index(arm)] = pull.grasp.opening / stroke
    kin.set_gripper(*(float(g or 0.0) for g in grips))
    p = np.asarray(scene.points, np.float64)
    # What the arm's own outline left in the scene doesn't count, as in a plan.
    ready = kin.scene_obstacles(scene, rows[0])
    real = np.zeros(len(p), bool)
    if ready is not None and len(ready):
        real = scene.tree.query(ready.points)[0] < 1e-9
        ids = scene.tree.query(ready.points)[1]
        real = np.zeros(len(p), bool)
        real[ids] = True
    a = (p - front.middle) @ front.inward
    h = p[:, 2] - front.rim
    side = np.abs((p - front.middle) @ np.cross([0.0, 0.0, 1.0], front.inward))
    known = np.zeros(len(p), bool)
    for a0, _a1, h0, h1 in _solids(front)[2:]:
        known |= (a >= a0 - SAME_M) & (h >= h0 - SAME_M) & (h <= h1 + SAME_M)
    known &= side <= ff.HAND_HALF_M + 0.02
    path = _model_path(session)
    hand = None if path is None else hand_of(path, arm)
    cloud = None if hand is None else hand.points(pull.grasp.opening)
    drop = np.zeros(len(p), bool)
    for q in rows:
        ca, cb, radius, of_hand = kin.capsules(q[repeat.span(arm)], arm)
        of_hand = np.asarray(of_hand, bool)
        near = points_near_capsules(
            scene, ca[~of_hand], cb[~of_hand], radius[~of_hand],
            scene.radius + ARM_CLEAR_M,
        )  # fmt: skip
        near = np.asarray(near, int)
        if len(near) and real[near].any():
            return scene, _where(p[near[real[near]]])
        near = np.asarray(points_near_capsules(
            scene, ca[of_hand], cb[of_hand], radius[of_hand],
            scene.radius + scene.margin + STEP_M,
        ), int)  # fmt: skip
        drop[near] = True
        check = near[real[near] & ~known[near]]
        if len(check) and cloud is not None:
            T = repeat.tip_of(session, arm, q[repeat.span(arm)])
            local = (p[check] - T[:3, 3]) @ T[:3, :3]
            gaps = np.linalg.norm(local[:, None] - cloud[None], axis=2).min(1)
            if float(gaps.min()) < scene.radius:
                return scene, _where(p[check[gaps < scene.radius]])
    return scene.subset(~drop), None


def _where(points: np.ndarray) -> str:
    x, y, z = np.median(points, axis=0)
    return f"something at x {_cm(x)}, y {_cm(y)}, z {_cm(z)} cm"


def _plan(
    tools: RobotTools, arms: tuple[str, ...], front: Front, thing: hd.Thing,
    distance: float,
) -> tuple[Pull, np.ndarray, Any]:  # fmt: skip
    """The way with room round the wall and in the joints, its joints and the
    scene to play it against. Raises with why when there is none."""
    session = tools._session()  # noqa: SLF001
    kin = repeat.kinematics(session)
    path = _model_path(session)
    stroke = hd._stroke(tools)  # noqa: SLF001
    ways: list[tuple[tuple[float, float], Pull, np.ndarray]] = []
    why: list[str] = []
    found = False
    # The scene's cells show its rim up to one higher than it is.
    region = hd.Thing(
        thing.front, thing.y, thing.top + CELL_M, thing.across, thing.deep,
        thing.tall + CELL_M,
    ).region(ahead=distance + STEP_M)  # fmt: skip
    now = np.asarray(session.current_q(), np.float64)
    for arm in arms:
        hand = None if path is None else hand_of(path, arm)
        if hand is None:
            raise AgentError(
                "This tool needs the parallel gripper, and this robot has another "
                "one. Use hook_edge and drag instead."
            )
        for grasp in grasps(front, hand, stroke):
            found = True
            for flip in (1.0, -1.0):
                pull = Pull(arm, front, grasp, flip, region)
                for seed in (now, np.zeros_like(now)):
                    try:
                        rows = _chain(session, pull, distance, seed)
                    except AgentError as exc:
                        why.append(str(exc))
                        continue
                    room = _joint_room(kin, arm, rows)
                    if room < JOINT_LEAST_DEG:
                        why.append(f"a joint of the {arm} arm would reach its limit")
                        continue
                    pull.room_deg = room
                    enough = min(
                        1.0, grasp.room / ROOM_ENOUGH_M, room / JOINT_ENOUGH_DEG
                    )
                    ways.append(((enough, grasp.room), pull, rows))
                    break
        if ways:
            break  # the arm on its side first
    if not found:
        raise AgentError(_no_room(front))
    for _, pull, rows in sorted(ways, key=lambda w: w[0], reverse=True):
        scene, met = _scene_for(tools, session, pull, rows)
        if met is not None:
            why.insert(0, f"the {pull.arm} arm would come too close to {met}")
            continue
        if not kin.keeps_floors(rows[0], rows[1:]):
            why.insert(
                0, f"the {pull.arm} arm would come too close to the body or the other "
                "arm",
            )  # fmt: skip
            continue
        return pull, rows, scene
    raise AgentError(
        f"No safe way in and out was found, so nothing moved: {_most(why)}. Move the "
        "base or the lift so the box is closer to the middle of the arm's reach, then "
        "try again."
    )


def _most(why: list[str]) -> str:
    """The reason to give: the first check that got furthest, else the most
    common."""
    if not why:
        return "no arm reaches it"
    if "too close" in why[0]:
        return why[0]
    return max(dict.fromkeys(why), key=why.count)


def _no_room(front: Front) -> str:
    over = "" if front.over is None else f" and {_cm(front.over)} cm over it"
    return (
        f"The gripper doesn't fit round the front wall: it is {_cm(front.tall)} cm "
        f"high{over}, and at least {ROOM_LEAST_M * 1000:.0f} mm must stay free round "
        "the jaws. Use hook_edge and drag instead."
    )


# -- moving --------------------------------------------------------------------------------


def _note(session: Any, pull: Pull) -> None:
    """Tell the jog controller what ``pull``'s jaws are round."""
    note = getattr(getattr(session, "controller", None), "note_around", None)
    if note is not None:
        note(pull.arm, holding=pull.closed, way=pull.out)


def _steps(
    tools: RobotTools, pull: Pull, rows: Any, name: str, speed: float, scene: Any,
    done: Any = None, *, begin: Any = None, pulling: bool = False,
) -> None:  # fmt: skip
    """Play ``rows`` one at a time, checking the arm after each. ``begin(k)``
    and ``done(k)``: called before and after step ``k`` (from 1). Raises, the
    arm holding still, at the first one that didn't end where it was sent."""
    session = tools._session()  # noqa: SLF001
    arm, rows = pull.arm, list(rows)
    own = repeat.span(arm)
    for k, row in enumerate(rows, 1):
        tools._check()  # noqa: SLF001
        if begin is not None:
            begin(k)
        if pull.around:
            _note(session, pull)
        where = f"The {arm} arm stopped at step {k} of {len(rows)} {name}"
        try:
            went = hd._play(tools, [row], speed, None, touch=True, scene=scene)  # noqa: SLF001
        except AgentError as exc:
            tools._check()  # noqa: SLF001 - stopped by the operator: say just that
            raise AgentError(f"{where}. {exc}{_stands(pull)}") from None
        if done is not None:
            done(k)
        if not went:
            raise AgentError(f"{where}: it touched something.{_stands(pull)}")
        if repeat.measured_now(session) is not None:
            sent = np.asarray(session.current_q(), np.float64)[own]
            try:
                stands = repeat.settle(tools, session, arm)
            except AgentError as exc:
                tools._check()  # noqa: SLF001
                raise AgentError(f"{where}. {exc}{_stands(pull)}") from None
            off = np.degrees(np.abs(stands - sent))
            far = repeat.apart(
                repeat.tip_of(session, arm, stands), repeat.tip_of(session, arm, sent)
            )[0]
            if float(off.max()) > (OFF_PULLING_DEG if pulling else OFF_DEG):
                joint = int(off.argmax()) + 1
                raise AgentError(
                    f"{where}: joint {joint} is {off.max():.1f} degrees from where it "
                    f"was sent, so something holds the arm back.{_stands(pull)}"
                )
            if not pulling and far > OFF_TIP_MM:
                raise AgentError(
                    f"{where}: its fingertips are {far:.0f} mm from where they were "
                    f"sent, so something holds the arm back.{_stands(pull)}"
                )
        if pull.closed and tools.holds(arm)[0] == "no":
            raise AgentError(
                f"{where}: the wall slipped out of the jaws.{_stands(pull)}"
            )


def _stands(pull: Pull) -> str:
    if pull.around:
        return (HOLDS_IT if pull.closed else ROUND_IT).format(arm=pull.arm)
    return " It holds still there. Look at what is in the way before you go on."


def _open(tools: RobotTools, pull: Pull) -> None:
    """The jaws as wide as they went in. Round the wall they were that wide
    before, so what the scene shows beside them doesn't narrow it."""
    arm, opening = pull.arm, pull.grasp.opening
    stroke = hd._stroke(tools)  # noqa: SLF001
    out = tools.grip(arm, opening / stroke, checked=pull.around)
    if pull.around:
        pull.closed = False
        _note(tools._session(), pull)  # noqa: SLF001
    got = out.get("measured_opening")
    if got is None:
        got = out.get("opening")
    if got is not None and abs(float(got) * stroke - opening) > OPENED_M:
        raise AgentError(
            f"The {arm} jaws are {_cm(float(got) * stroke)} cm open instead of "
            f"{_cm(opening)} cm, too far off to go round the wall."
            + (ROUND_IT.format(arm=arm) if pull.around else "")
        )


def _way_out(session: Any, pull: Pull) -> list[np.ndarray]:
    """The joints of the way out from where ``pull``'s gripper is."""
    if pull.closed:
        # A step that stopped partway: as far as the arm was sent.
        shut = pull.pose(pull.spots[pull.at], 0.0)[:3, 3]
        gone = shut - hd._tip(session, pull.arm)  # noqa: SLF001
        pull.pulled = max(0.0, float(gone @ pull.front.inward))
    rows, q = [], np.asarray(session.current_q(), np.float64)
    for spot in reversed(pull.spots[: pull.at]):
        q = _solve(session, q, pull.arm, pull.pose(spot, pull.pulled))
        rows.append(q)
    return rows


def take_out(tools: RobotTools, pull: Pull, scene: Any = None) -> None:
    """Take ``pull``'s jaws out from round the wall, from wherever it stopped:
    open, back along the fingers, then up and level in front of the box."""
    session = tools._session()  # noqa: SLF001
    entry = pull.grasp.way[1]
    now = np.asarray(session.current_q(), np.float64)
    try:
        rows = _way_out(session, pull)
    except AgentError:
        raise AgentError(
            f"The {pull.arm} arm can't come back out the way it went in, because it or "
            "the robot has moved since. Call go_to_rest: it backs the fingers out "
            "first."
        ) from None
    if scene is None and rows:
        scene, met = _scene_for(tools, session, pull, np.array(rows))
        if met is not None:
            raise AgentError(
                f"The {pull.arm} arm would come too close to {met} on its way out."
                + _stands(pull)
            )
    pull.out = [now, *rows]
    if pull.closed:
        _open(tools, pull)
    n_in, begin = max(0, pull.at - entry), pull.at

    def at(offset: int) -> Any:
        def done(k: int) -> None:
            pull.at = begin - offset - k
            pull.out = rows[offset + k - 1 :]

        return done

    _steps(tools, pull, rows[:n_in], "coming out", bh.PRESS_RAD_S, scene, at(0))
    _steps(tools, pull, rows[n_in:], "moving away", bh.CARRY_RAD_S, scene, at(n_in))
    hd._memory(tools).walls.pop(pull.arm, None)  # noqa: SLF001


# -- the tool -------------------------------------------------------------------------------


def kept(tools: RobotTools, arm: str) -> Pull | None:
    """The pull ``arm``'s jaws are still in, or None: none, or the arm has gone
    from there since (to rest, or by hand)."""
    walls = hd._memory(tools).walls  # noqa: SLF001
    pull = walls.get(arm)
    if pull is None:
        return None
    here = hd._tip(tools._session(), arm)  # noqa: SLF001
    there = pull.pose(pull.spots[pull.at], pull.pulled)[:3, 3]
    if float(np.linalg.norm(here - there)) <= MOVED_M:
        return pull
    del walls[arm]
    return None


def _arms_for(tools: RobotTools, arm: str | None, y: float) -> tuple[str, ...]:
    """The arms that may do it: the one asked for, else those that are free, the
    one on the box's side first."""
    order = (arm,) if arm else (("left", "right") if y > 0.0 else ("right", "left"))
    for one in order:
        if kept(tools, one) is not None:
            raise AgentError(
                f"The {one} jaws are still round the wall of the last box. Call "
                "unhook first."
            )
    free = tuple(a for a in order if not _holds(tools, a))
    if not free:
        raise AgentError(
            f"The {arm} gripper holds something. Put it down first, or leave arm out."
            if arm
            else "Both grippers hold something. Put one of them down first."
        )
    return free


def _holds(tools: RobotTools, arm: str) -> bool:
    """Whether ``arm``'s jaws hold something, or may."""
    verdict, gap = tools.holds(arm)
    grip = tools.gripped(arm)
    return verdict == "yes" or (
        verdict == "unsure" and grip is not None and gap is not None
    )


def _checked_distance(front: Front, thing: hd.Thing, distance: float) -> None:
    """Refuse a pull that would tip the box off the board's edge."""
    if front.board is None:
        return
    on = -front.board + thing.deep / 2.0 - KEEPS_ON_M
    if distance > on:
        raise AgentError(
            f"Pulled {_cm(distance)} cm, the box would tip over the edge it stands on. "
            f"Pull it at most {_cm(max(0.0, on))} cm, or use take_from_shelf to take "
            "it off the shelf."
        )


def pull_by_wall(
    tools: RobotTools,
    thing: hd.Thing,
    *,
    arm: str | None = None,
    distance: float = PULL_M,
) -> dict[str, Any]:
    """Pull the open box ``thing`` out ``distance`` (m) by its front wall, one
    jaw on each side of it, and come away (module docs). ``arm`` None: the one
    on its side, else the other."""
    if arm not in (None, *SIDES):
        raise AgentError("arm is left or right, or leave it out.")
    if not STEP_M <= distance <= PULL_MOST_M:
        raise AgentError(f"Pull 1 to {PULL_MOST_M * 100:.0f} cm at a time.")
    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    arms = _arms_for(tools, arm, thing.y)
    front = ff.measure(tools, thing)
    if front.width < WIDTH_LEAST_M:
        raise AgentError(
            f"The front of the box is only {_cm(front.width)} cm wide, too narrow for "
            "the gripper. Use grasp or pinch_edge instead."
        )
    box = hd.Thing(
        float(front.middle[0]), front.y, front.rim, front.width, thing.deep,
        front.tall, thing.guessed_depth,
    )  # fmt: skip
    _checked_distance(front, box, distance)
    pull, rows, scene = _plan(tools, arms, front, box, distance)
    side, grasp = pull.arm, pull.grasp
    _logger.info(
        "agent: pull_by_wall: %s; %s; the %s arm, %.0f degrees of joint room",
        front, grasp, side, pull.room_deg,
    )  # fmt: skip
    last, entry = len(pull.spots) - 1, grasp.way[1]

    # In front of it, where nothing is round the jaws, then in.
    hd._posture(tools, rows[0], pull.region)  # noqa: SLF001
    _open(tools, pull)
    hd._memory(tools).walls[side] = pull  # noqa: SLF001

    # Each step of the way in counts from its start: stopped partway, the gripper
    # goes back to where the step before ended first.
    def into(k: int) -> None:
        pull.at = k
        pull.out = [rows[j] for j in range(k - 1, -1, -1)]

    def into_wall(k: int) -> None:
        into(entry + k)

    try:
        _steps(tools, pull, rows[1 : entry + 1], "tilting down", bh.CARRY_RAD_S,
               scene, begin=into)  # fmt: skip
    except AgentError:
        hd._memory(tools).walls.pop(side, None)  # noqa: SLF001
        raise
    _steps(tools, pull, rows[entry + 1 : last + 1], "going in", bh.PRESS_RAD_S,
           scene, begin=into_wall)  # fmt: skip
    pull.out = [rows[j] for j in range(last, -1, -1)]

    # Across the wall the jaws meet its rim and its inside, not its thickness.
    across = WALL_M * math.sin(grasp.pitch) + grasp.down * math.cos(grasp.pitch)
    # Said before they close: stopped halfway, they may hold it already.
    pull.closed = True
    _note(session, pull)
    grip = tools.grip(side, 0.0, width=across)
    _logger.info("agent: pull_by_wall: %.3f m across the wall, %s", across, grip)
    # A wall that bends or tilts into line with the jaws is hardly thicker than
    # nothing between them: "unsure" goes on, slowly, and the box is measured
    # afterwards.
    if grip.get("holding") == "no":
        take_out(tools, pull, scene)
        raise AgentError(
            f"The {side} jaws closed on nothing at the front wall, so they opened and "
            "came back out. Look at the box with the overhead camera and give where "
            "its front is again."
        )

    def pulled(k: int) -> None:
        pull.pulled = _pull_spots(distance)[k - 1]

    n = len(_pull_spots(distance))
    fresh = tools not in bh._CONTACT  # noqa: SLF001
    bh._in_contact(tools, session)  # noqa: SLF001
    try:
        _steps(tools, pull, rows[last + 1 : last + 1 + n], "pulling", bh.PRESS_RAD_S,
               scene, pulled, pulling=True)  # fmt: skip
    except AgentError:
        # Whoever opens the jaws next, going to rest then has a way out.
        with contextlib.suppress(AgentError):
            now = np.asarray(session.current_q(), np.float64)
            pull.out = [now, *_way_out(session, pull)]
            _note(session, pull)
        raise
    finally:
        if fresh:
            bh._out_of_contact(tools)  # noqa: SLF001
    take_out(tools, pull, scene)
    out: dict[str, Any] = {
        "arm": side,
        "pulled_cm": _cm(distance),
        "fingers_down_deg": round(math.degrees(grasp.pitch)),
        "jaws_open_cm": _cm(grasp.opening),
        "least_room_mm": round(grasp.room * 1000.0, 1),
    }
    notes = list(front.notes)
    _away(tools, side, out, notes)
    _after(tools, front, box, distance, out, notes)
    if notes:
        out["note"] = " ".join(notes)
    return out


def _away(tools: RobotTools, arm: str, out: dict[str, Any], notes: list[str]) -> None:
    """Both arms to rest, unless the other one holds something."""
    other = SIDES[1 - SIDES.index(arm)]
    if _holds(tools, other):
        out["at_rest"] = False
        notes.append(
            f"The {other} gripper holds something, so the arms didn't go to rest. The "
            f"{arm} gripper is clear in front of the box."
        )
        return
    try:
        rested = tools.rest()
    except AgentError as exc:
        tools._check()  # noqa: SLF001 - stopped by the operator
        rested = {"done": False, "note": str(exc)}
    out["at_rest"] = bool(rested.get("done"))
    if not out["at_rest"]:
        notes.append(str(rested.get("note")))


def _after(
    tools: RobotTools, before: Front, box: hd.Thing, distance: float,
    out: dict[str, Any], notes: list[str],
) -> None:  # fmt: skip
    """Measure the front again: how far it came out and how much it turned."""
    now = None
    for far in (distance, distance / 2.0, 0.0):
        try:
            now = ff.measure(tools, box.moved(-before.inward * far))
            break
        except AgentError:
            tools._check()  # noqa: SLF001
    if now is None:
        out["came_out_cm"] = None
        notes.append(
            "The box couldn't be measured afterwards. Look with the overhead camera to "
            "see how far it came out."
        )
        return
    came = float((before.middle - now.middle) @ before.inward)
    out["came_out_cm"] = _cm(came)
    out["turned_deg"] = round(math.degrees(now.turn - before.turn), 1)
    out["front_x_cm"], out["y_cm"] = _cm(now.middle[0]), _cm(now.y)
    out["top_cm"] = _cm(now.rim)
    if came < 0.6 * distance:
        notes.append(
            f"The box came out less than the {_cm(distance)} cm it was pulled: the "
            "wall slipped or bent. Look before you pull again."
        )
