"""IK and joint-space planning for jog moves.

A jog move names a gripper-tip pose for one arm. :class:`JogPlanner` solves
IK for it with :class:`~almond_axol.kinematics.arm_ik.ArmKinematics` (single
arm, NumPy, about a millisecond), so the result is the reachable pose
closest to the target, then plans a joint-space path to it that keeps the
arms clear of the body and of each other. The other arm stays where it is.

Given :class:`~almond_axol.kinematics.arm_ik.Obstacles` (the 3D scene's
occupied cells), IK and the path also keep the arms clear of them, except
right around each target, so a gripper can still reach a point on a
surface. A move the obstacles stop short says so (``ArmMove.blocked``).

Poses are in the torso frame IK uses (+x forward, +y left, +z up, the URDF's
``root`` link), at the gripper tips (:data:`~almond_axol.constants.GRIPPER_TIP_OFFSET`
out from the mount).
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..kinematics.arm_ik import (
    OBSTACLE_HAND_TARGET_M,
    OBSTACLE_MARGIN_M,
    OBSTACLE_SELF_M,
    OBSTACLE_TARGET_M,
    ArmKinematics,
    Obstacles,
    points_near_capsules,
    rotation_angle,
)
from ..kinematics.timing import BLEND_RAD, limits_for, retime
from .ways import (
    NO_LIMIT,
    RISES_M,
    SWING_M,
    Budget,
    Fault,
    MoveSpace,
    corridor_top,
    roadmap_way,
    segment_distances,
    strays,
    swing,
    travel,
    under_surface,
)

Arm = Literal["left", "right"]
Pose = tuple[np.ndarray, np.ndarray]

# A solution counts as reaching the target within these errors.
REACH_POS_TOLERANCE_M = 2e-3
REACH_ORI_TOLERANCE_RAD = np.radians(2.0)
# Path preview resolution: tip positions sampled along the trajectory.
_PATH_POINTS = 48
# A move counts as blocked by obstacles when, without them, it would end at
# least this much closer to its target (IkSolution.score, metres).
_BLOCKED_SCORE = 5e-3
# A pose just inside the obstacles' margin (a hand lined up over a surface
# whose cells sit a little above it) is solved again from above the target:
# from each of these heights (m) the hand comes down until the margin holds.
# Ending within _HELD_OFF_M of the target that way counts as reaching it.
_ABOVE_M = (0.05, 0.12)
_HELD_OFF_M = _BLOCKED_SCORE
# A route's straight segments are checked against obstacles this often
# (radians of the joint that moves most), before its path is built.
_CHECK_STEP_RAD = 0.03
# Going up over obstacles: the tips pass this high above the highest one
# within CORRIDOR_M of the line from each tip to its target, seen
# from above (each height in turn), rising first where they are or this
# share of the way along.
_DETOUR_SHARES = (0.25, 0.0)
# A crossing whose straight joint path dips into the obstacles (the forearm
# swings down on the way out) is also tried through this many waypoints
# along the tips' line at the crossing height.
_DETOUR_CROSS_STEPS = 4
# The way round obstacles is found at 1/_BUILD_EVERY of the rate (every
# waypoint is checked), then timed at the full rate.
_BUILD_EVERY = 4
# Leaving a place (JogPlanner.route_to): an arm whose hand (the gripper and
# its fingers) is within _RETREAT_NEAR_M of something under it first goes
# straight up, its gripper turned as it is, until the hand is that far from
# it, in steps of _RETREAT_STEP_M and at most _RETREAT_MAX_M. Under it: the
# scene's points no higher than the top of the hand where it starts, and
# within _RETREAT_SIDE_M of the hand seen from above (a desk, or the
# robot's own lift, beside a hand that hangs at rest is not).
_RETREAT_NEAR_M = 0.10
_RETREAT_STEP_M = 0.04
_RETREAT_MAX_M = 0.20
_RETREAT_SIDE_M = 0.08
# An arm whose rest pose something is in the way of hangs this far (m) above
# it instead (each in turn), close in and off the table.
_HANG_M = (0.25, 0.35, 0.15)
# How many clear routes are built before giving up, when each one's way
# stops short.
_ROUTE_TRIES = 4
# A trajectory's timing rounds each corner of its way within this much joint
# travel (rad), then within less, until the rounded way keeps the clearances
# the way was planned with. Those are checked this far apart along it (rad
# of the joint that moves most) with this much slack (m): a point between
# two of the way's waypoints may sit that much inside a clearance they keep.
_BLENDS_RAD = (BLEND_RAD, BLEND_RAD / 3.0)
_BLEND_CHECK_RAD = 0.03
_BLEND_SLACK_M = 0.002

# Before a plan with obstacles is handed out, its whole trajectory is
# checked against the scene as it is (JogPlanner.path_problem): each arm
# capsule keeps the obstacles' margin (or its gap at the start, when that is
# closer) at every step, this far apart (radians of the joint that moves
# most), with this much slack for the planner's sampled checks (m). The
# points around a target are left out only for the arm parts within the
# hand's target zone plus _END_ZONE_M of where the tip ends: parts in
# transit keep clear of them too.
_PATH_CHECK_RAD = 0.03
_PATH_SLACK_M = 0.004
_END_ZONE_M = 0.02
# A route wanders when its joints travel more than _WANDER_RATIO times the
# straight line (radians of the joint that moves most at each step, summed;
# at least _WANDER_MIN_RAD of straight line). Such a plan is refused: the
# target is out of reach from here.
_WANDER_RATIO = 4.5
_WANDER_MIN_RAD = 0.3

# What a refused plan says (the page and the robot agent show it).
PATH_TOO_CLOSE = (
    "The way there passes too close to something the cameras see. Move the "
    "target, or clear the way."
)
PATH_UNDER = (
    "The way there passes under the edge of a table or shelf. Move the "
    "target, or clear the way."
)
NEEDS_POSTURE = (
    "The {arm} arm can't get there in the posture it is in. It would have to "
    "swing round into another one. Go to rest, then line up again."
)
PATH_WANDERS = (
    "The only way there is a long detour, so the target is out of reach from "
    "here. Move the target closer."
)

# Reaching a pose in any arm posture (JogPlanner.plan_ways): how many starts
# IK gets per pose, besides where the arm is; how many of the poses found
# are solved exactly and tried, nearest first, and how many of each pose;
# and how far apart (rad) two of them are to count as different.
_WAY_SEEDS = 12
_WAY_GOALS = 10
_WAY_POSTURES = 2
_WAY_APART_RAD = 0.25
# A pose this close to clear of the scene (m) is solved again from above.
_WAY_NEAR_MISS_M = 0.012
# A solve from where the arm is that stalls short of the target starts again
# from this many of the seed table's configurations, the least travel first,
# and takes none that swings the arm over: shoulder_1 or shoulder_2 turned
# further than this from where it is (JogPlanner._solve_from_table).
_TABLE_REFINES = 4
_TABLE_MAX_SWING_RAD = math.radians(100.0)
_SWING_JOINTS = slice(0, 2)

# A move turns no joint further than this (rad): so much for any move, and so
# much more per metre the gripper goes and per radian it was asked to turn. A
# gripper a few centimetres from its target gets there by small turns of the
# joints, or the arm is in the wrong posture for it: going round by another
# posture swings the whole arm through the workspace. On a robot, an 8 cm
# move took 1040 degrees of joint travel, shoulder 2 to -180.
_TURN_BASE_RAD = 0.5
_TURN_PER_M = 4.0
_TURN_PER_RAD = 1.2
_TURN_MAX_RAD = 2.8
# ... and the gripper goes no further than straight to its target by more
# than this (m): so much, and so much per metre between the two.
_SWING_BASE_M = 0.08
_SWING_PER_M = 1.0
# A move at least this long (m) may choose the arm's posture. It takes one
# the arm can go on from: this far (m) down and back up along the way the
# fingers point, in the same posture. A posture that can't costs this much
# (rad of travel) for each; one with a joint within _ROOM_RAD of its limit
# costs up to _ROOM_COST for each such joint.
_POSTURE_M = 0.15
_ROOM_M = 0.10
_NO_ROOM_COST = 4.0
_ROOM_RAD = 0.35
_ROOM_COST = 1.0

# Reaching further (JogPlanner.reach): the lift heights tried (fractions of
# travel), the base moves tried (m, torso frame: +x forward, +y left), the
# cost of each metre of base move against a metre of lift, and how many
# candidates get a full plan before giving up.
_REACH_LIFTS = tuple(round(v, 2) for v in np.linspace(0.0, 1.0, 11))
_REACH_XS = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
_REACH_YS = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
_REACH_BASE_COST = 2.0
_REACH_PLANS = 8
# IK screens the candidates this many at a time, cheapest first, from this
# many starts each besides where the arm is.
_REACH_CHUNK = 110
_REACH_SEEDS = 3
# Farther than this from its shoulder (m), a tip can't be reached: the arm
# straight, with the gripper, and a little to spare.
_REACH_ARM_M = 0.9
# The base keeps this far from the scene (m), and ignores points this close
# above the floor under it (it drives over them).
_REACH_BASE_MARGIN_M = 0.05
_REACH_FLOOR_M = 0.04

_logger = logging.getLogger(__name__)

_plan_ids = itertools.count(1)


@dataclass(frozen=True)
class BaseBox:
    """Jelly's base in the torso frame now, for :meth:`JogPlanner.reach`:
    from the floor up to ``height``, so a base move keeps clear of what is
    low in front of it."""

    centre: tuple[float, float]
    half: tuple[float, float]
    floor: float
    """The floor's height (torso-frame z)."""
    height: float = 0.45


def base_box(kinematics: Any, raised: float | None) -> BaseBox | None:
    """Jelly's base for ``kinematics``'s robot with the lift at ``raised``,
    or None (no Jelly, or a URDF that can't be read)."""
    model = getattr(kinematics, "robot_model", None)
    if model is None:
        return None
    try:
        from ..constants import urdf_path
        from ..nav.safety import SafetyConfig
        from ..scene.urdf_chain import BASE_LINKS, LIFT_JOINT, UrdfChain

        path = urdf_path(
            model,
            gripper=getattr(kinematics, "gripper", "parallel"),
            jelly=getattr(kinematics, "jelly", "v1"),
            wrist_camera=getattr(kinematics, "wrist_camera", "zed_x_one_s"),
        )
        chain = UrdfChain.load(path)
        base = next((b for b in BASE_LINKS if b in chain.links), None)
        if base is None or "root" not in chain.links:
            return None
        travel = float(getattr(kinematics, "lift_travel", 0.0))
        lowered = (1.0 - (1.0 if raised is None else float(raised))) * travel
        T = chain.relative(base, "root", {LIFT_JOINT: lowered})
    except Exception:  # noqa: BLE001 - plan with the arms' body only
        _logger.exception("reach: placing the base failed")
        return None
    safety = SafetyConfig()
    return BaseBox(
        centre=(float(T[0, 3]), float(T[1, 3])),
        half=(float(safety.half_length), float(safety.half_width)),
        floor=float(T[2, 3]),
    )


@dataclass
class Reach:
    """Where the lift and base go before the arm moves (JogPlanner.reach)."""

    lift_raised: float | None
    """The lift height to move to (fraction of travel), or None to leave it."""
    base: tuple[float, float]
    """The base move (m) in the torso frame now: +x forward, +y left."""
    shift: np.ndarray
    """The torso's move (m) in its frame now: the base move and the lift's rise."""
    plan: JogPlan
    """The arm's plan from the moved robot (targets in its torso frame)."""


def next_move_id() -> int:
    """A fresh id for a move, from the same sequence as the plans' ids."""
    return next(_plan_ids)


@dataclass
class IkSolution:
    """The closest reachable configuration to a target tip pose."""

    q: np.ndarray
    tip: Pose
    position_error: float
    orientation_error: float
    tolerance: float = REACH_POS_TOLERANCE_M
    """How close to the target counts as reaching it (m): more for a pose
    the obstacles' margin holds just off it (:data:`_HELD_OFF_M`)."""

    @property
    def reached(self) -> bool:
        return bool(
            self.position_error <= self.tolerance
            and self.orientation_error <= REACH_ORI_TOLERANCE_RAD
        )

    @property
    def score(self) -> float:
        """Closeness to the target: a radian of orientation weighs like 5 cm."""
        return self.position_error + 0.05 * self.orientation_error


def _travel(turn: np.ndarray) -> np.ndarray:
    """How far each row of joint turns (rad, ``(n, 7)``) moves the arm: the
    largest turn, plus a little of the rest."""
    return turn.max(axis=1) + 0.15 * turn.sum(axis=1)


@dataclass
class ArmMove:
    """One arm's part of a plan: its target, where it ends and its tip's path."""

    target: Pose
    solution: IkSolution
    path: list[np.ndarray]
    blocked: bool = False
    """Obstacles stopped this arm short of where it could otherwise reach."""


@dataclass(frozen=True)
class Way:
    """One way to have the gripper at a target (:meth:`JogPlanner.plan_ways`)."""

    pose: Pose
    note: dict[str, Any] | None = None
    """How it differs from the pose asked for, or None for that pose."""
    cost: float = 0.0
    """How much less it is liked than the pose asked for (rad of travel)."""


@dataclass
class JogPlan:
    """A planned move of one arm or both, from the current configuration to
    an IK solution per arm, along one joint-space trajectory."""

    moves: dict[Arm, ArmMove]
    q_from: np.ndarray
    trajectory: list[np.ndarray]
    rate: float
    id: int = field(default_factory=lambda: next(_plan_ids))
    avoided: bool = False
    """Whether the plan kept clear of obstacles (some were within reach)."""
    problem: str | None = None
    """Why the trajectory must not run (:meth:`JogPlanner.path_problem`,
    or a route that wanders), or None. Its arms are marked blocked."""
    fault: Fault | None = None
    """What was in the way, for a plan refused because of the scene."""
    wide: bool = False
    """The gripper swings out wide on its way (:data:`SWING_M`)."""

    @property
    def arm(self) -> str:
        """``"left"``, ``"right"`` or ``"both"``."""
        return next(iter(self.moves)) if len(self.moves) == 1 else "both"

    @property
    def _first(self) -> ArmMove:
        return next(iter(self.moves.values()))

    @property
    def target(self) -> Pose:
        """The first planned arm's target (the only one for a one-arm plan)."""
        return self._first.target

    @property
    def solution(self) -> IkSolution:
        return self._first.solution

    @property
    def path(self) -> list[np.ndarray]:
        return self._first.path

    @property
    def duration(self) -> float:
        return len(self.trajectory) / self.rate


class JogPlanner:
    """IK, previews and joint-space paths on one :class:`ArmKinematics`.

    Thread-safe without a lock: the control loop, previews and plans may
    call it at once.
    """

    def __init__(self, kinematics: ArmKinematics) -> None:
        self._kin = kinematics

    @property
    def kinematics(self) -> ArmKinematics:
        return self._kin

    def indices(self, arm: Arm) -> list[int]:
        return self._kin.indices(arm)

    def tips(self, q: np.ndarray, *, blocking: bool = True) -> tuple[Pose, Pose]:
        """``(left, right)`` gripper-tip poses for a full joint vector.

        ``blocking`` is accepted for callers written against a locked
        solver; nothing here waits.
        """
        del blocking
        left, right = self._kin.tips(np.asarray(q, dtype=np.float64))
        return (
            (left[0].astype(np.float32), left[1].astype(np.float32)),
            (right[0].astype(np.float32), right[1].astype(np.float32)),
        )

    def _solution(self, q: np.ndarray, arm: Arm, target: Pose) -> IkSolution:
        tip = self._kin.tip(q, arm)
        return IkSolution(
            q=np.asarray(q, dtype=np.float32).copy(),
            tip=(tip[0].astype(np.float32), tip[1].astype(np.float32)),
            position_error=float(np.linalg.norm(tip[0] - target[0])),
            orientation_error=rotation_angle(tip[1], np.asarray(target[1], np.float64)),
        )

    def solve(
        self,
        q_now: np.ndarray,
        arm: Arm,
        target: Pose,
        lift_raised: float | None = None,
        *,
        seed: np.ndarray | None = None,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
        restart: bool = False,
    ) -> IkSolution:
        """Closest reachable configuration putting ``arm``'s tip at ``target``.

        Solves from ``seed`` (the last preview's solution, so what the page
        showed is what gets planned) when given, else from ``q_now``. A seed
        that ends short of the target is checked against a fresh solve from
        ``q_now``, and the closer one wins. The other arm stays at ``q_now``.
        With ``restart`` (and no ``obstacles``), a solve that still ends
        short starts again from the kinematics' seed table
        (:meth:`_solve_from_table`): the arm may then reach the pose in
        another posture.
        ``lift_raised`` and ``grip`` place the lift and the fingers for the
        clearance checks (see :class:`~almond_axol.kinematics.arm_ik.ArmKinematics`).
        ``obstacles`` (from :meth:`obstacles_for`) keeps every step clear of
        them too: the arm then slides around them from where it starts, or
        stops against them (see :meth:`solve_clear`).
        """
        kin = self._kin
        kin.set_lift(lift_raised)
        if grip is not None:
            kin.set_gripper(*grip)
        q_now = np.asarray(q_now, dtype=np.float64)
        position = np.asarray(target[0], dtype=np.float64)
        rotation = np.asarray(target[1], dtype=np.float64)
        own = self.indices(arm)
        starts = [q_now]
        if seed is not None:
            start = q_now.copy()
            start[own] = np.asarray(seed, dtype=np.float64)[own]
            starts.insert(0, start)
        best: IkSolution | None = None
        for start in starts:
            result = kin.solve(start, arm, (position, rotation), obstacles=obstacles)
            solution = IkSolution(
                q=result.q,
                tip=result.tip,
                position_error=result.position_error,
                orientation_error=result.orientation_error,
            )
            if best is None or solution.score < best.score - 1e-6:
                best = solution
            if best.reached:
                break
        assert best is not None
        if restart and not best.reached and obstacles is None:
            # From where the arm is, IK can stall in a local minimum short of
            # a pose it reaches from elsewhere (a hand turned to point down
            # from rest). Try the stored configurations near the pose, the
            # least travel first, refined with the clearance floors.
            again = self._solve_from_table(q_now, arm, position, rotation)
            if again is not None and again.score < best.score - 1e-6:
                best = again
        return best

    def _solve_from_table(
        self,
        q_now: np.ndarray,
        arm: Arm,
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> IkSolution | None:
        """The configuration reaching ``(position, rotation)`` with the least
        joint travel from ``q_now``, solved from the kinematics' seed table,
        or None when none reaches without turning a shoulder further than
        :data:`_TABLE_MAX_SWING_RAD` (the arm swinging over to another
        posture is the agent's choice to make, see :meth:`plan_ways`).
        Place the lift and the fingers first (:meth:`solve` does)."""
        kin = self._kin
        own = self.indices(arm)
        seeds = kin.batch.seeds(arm, position, rotation, _WAY_SEEDS)
        if not len(seeds):
            return None
        ik = kin.batch.solve(seeds, arm, position, rotation)
        near = (ik.position_error <= REACH_POS_TOLERANCE_M) & (
            ik.orientation_error <= REACH_ORI_TOLERANCE_RAD
        )
        turn = np.abs(ik.q - q_now[own])
        swing = turn[:, _SWING_JOINTS].max(axis=1)
        rows = np.flatnonzero(near & (swing <= _TABLE_MAX_SWING_RAD))
        rows = rows[np.argsort(_travel(turn[rows]), kind="stable")]
        best: IkSolution | None = None
        best_cost = math.inf
        for row in rows[:_TABLE_REFINES]:
            start = q_now.copy()
            start[own] = ik.q[row]
            result = kin.solve(start, arm, (position, rotation))
            solution = IkSolution(
                q=result.q,
                tip=result.tip,
                position_error=result.position_error,
                orientation_error=result.orientation_error,
            )
            moved = np.abs(np.asarray(solution.q, np.float64)[own] - q_now[own])
            if (
                not solution.reached
                or moved[_SWING_JOINTS].max() > _TABLE_MAX_SWING_RAD
            ):
                continue
            cost = float(_travel(moved[None])[0])
            if cost < best_cost:
                best, best_cost = solution, cost
        return best

    def solve_clear(
        self,
        q_now: np.ndarray,
        arm: Arm,
        target: Pose,
        lift_raised: float | None = None,
        *,
        seed: np.ndarray | None = None,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
        free: IkSolution | None = None,
        restart: bool = False,
    ) -> tuple[IkSolution, IkSolution]:
        """The closest configuration to ``target`` that keeps clear of
        ``obstacles`` (from :meth:`obstacles_for`), and the closest without
        them.

        The pose IK finds without obstacles is kept when it is clear of them
        (the path then finds a way there). Otherwise IK runs again with them,
        from where the arm is (not from ``seed``: IK with obstacles lets a
        start already inside them stay there): it stops where they block it.
        When that ends short of a pose the arm could reach, the pose is
        solved once more from above the target (:meth:`_from_above`): a
        hand lined up over a surface is often only millimetres inside the
        margin, and sliding there from where the arm is can end against
        the surface's edge instead.
        The two are the same object when ``obstacles`` changed nothing.
        ``free``: the pose without obstacles, when it is known already.
        ``restart``: see :meth:`solve` (for the pose without obstacles).
        """
        if free is None:
            free = self.solve(
                q_now, arm, target, lift_raised, seed=seed, grip=grip, restart=restart
            )
        if obstacles is None or self._kin.keeps_clear(q_now, free.q, obstacles):
            return free, free
        clear = self.solve(
            q_now, arm, target, lift_raised, grip=grip, obstacles=obstacles
        )
        if free.reached and not clear.reached:
            above = self._from_above(q_now, arm, target, free, obstacles)
            if above is not None:
                clear = above
        return clear, free

    def _from_above(
        self,
        q_now: np.ndarray,
        arm: Arm,
        target: Pose,
        free: IkSolution,
        obstacles: Obstacles,
    ) -> IkSolution | None:
        """The pose for ``target`` reached by coming straight down on it
        from a clear pose above, keeping the obstacles' margin all the way,
        or None when that ends further than :data:`_HELD_OFF_M` from it.
        ``free`` is the pose without obstacles. Place the lift and the
        fingers first (:meth:`solve` does)."""
        kin = self._kin
        q_now = np.asarray(q_now, dtype=np.float64)
        position = np.asarray(target[0], dtype=np.float64)
        rotation = np.asarray(target[1], dtype=np.float64)
        seed = np.asarray(free.q, dtype=np.float64)
        for rise in _ABOVE_M:
            high = kin.solve(seed, arm, (position + (0.0, 0.0, rise), rotation))
            if high.position_error > REACH_POS_TOLERANCE_M:
                continue
            if not kin.keeps_clear(q_now, high.q, obstacles):
                continue
            down = kin.solve(
                np.asarray(high.q, dtype=np.float64),
                arm,
                (position, rotation),
                obstacles=obstacles,
            )
            solution = IkSolution(
                q=down.q,
                tip=down.tip,
                position_error=down.position_error,
                orientation_error=down.orientation_error,
                tolerance=_HELD_OFF_M,
            )
            if solution.reached:
                return solution
        return None

    def obstacles_for(
        self,
        obstacles: Obstacles | None,
        q_now: np.ndarray,
        targets: list[Pose],
        lift_raised: float | None = None,
        *,
        grip: tuple[float, float] | None = None,
    ) -> Obstacles | None:
        """``obstacles`` ready for a move from ``q_now`` to ``targets``: those
        either arm can come near, without the robot's own ghost or the points
        right around each target (see
        :meth:`~almond_axol.kinematics.arm_ik.ArmKinematics.scene_obstacles`).
        None when none is left."""
        if obstacles is None:
            return None
        kin = self._kin
        kin.set_lift(lift_raised)
        if grip is not None:
            kin.set_gripper(*grip)
        return kin.scene_obstacles(
            obstacles,
            np.asarray(q_now, dtype=np.float64),
            [np.asarray(t[0], dtype=np.float64) for t in targets],
        )

    @staticmethod
    def blocked(reached: IkSolution, free: IkSolution) -> bool:
        """Whether obstacles stopped a move at ``reached`` clearly short of
        ``free``, where it would end without them."""
        return not reached.reached and free.score < reached.score - _BLOCKED_SCORE

    def joint_trajectory(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        obstacles: Obstacles | None = None,
    ) -> list[np.ndarray]:
        """Joint-space trajectory between two configurations at ``rate`` Hz.

        The way is kept clear of the body and the other arm, and of
        ``obstacles`` when given (see :meth:`ArmKinematics.path`). It is
        timed from rest to rest within the limits ``speed`` and
        ``min_duration`` give (:func:`~almond_axol.kinematics.timing.limits_for`):
        the worst joint averages at most ``speed`` and peaks at most
        ``1.5 * speed``, with its acceleration and jerk bounded, over at
        least ``min_duration``.
        """
        way = self._way(
            q_from, q_to, speed=speed, rate=rate, min_duration=min_duration,
            obstacles=obstacles,
        )  # fmt: skip
        return self._timed(
            [(np.asarray(q_from, dtype=np.float64), way)],
            obstacles,
            speed=speed,
            rate=rate,
            min_duration=min_duration,
        )

    def through(
        self,
        q_from: np.ndarray,
        points: Sequence[np.ndarray],
        *,
        speed: float,
        rate: float,
        min_duration: float,
    ) -> list[np.ndarray]:
        """The trajectory from ``q_from`` through ``points``, already known to
        be clear and close together, as one move from rest to rest."""
        rows = [np.asarray(q_from, np.float64)]
        for point in points:
            span = float(np.max(np.abs(point - rows[-1])))
            count = max(1, math.ceil(span / _CHECK_STEP_RAD))
            start = rows[-1]
            rows += [start + (point - start) * k / count for k in range(1, count + 1)]
        limits = limits_for(speed, min_duration)
        return list(retime(np.asarray(rows), rate=rate, limits=limits, blend=0.0))

    def _way(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        obstacles: Obstacles | None = None,
    ) -> list[np.ndarray]:
        """The waypoints from ``q_from`` (left out) toward ``q_to``, kept
        clear (:meth:`ArmKinematics.path`), about a tick of a move at
        ``speed`` apart. The last is ``q_to`` unless no clear way was
        found. Where they are, not when: :meth:`_timed` times them."""
        q_from = np.asarray(q_from, dtype=np.float64)
        q_to = np.asarray(q_to, dtype=np.float64)
        distance = float(np.max(np.abs(q_to - q_from))) if q_from.size else 0.0
        steps = max(2, round(max(distance / speed, min_duration) * rate))
        return self._kin.path(q_from, q_to, steps, obstacles=obstacles)

    def _timed(
        self,
        legs: list[tuple[np.ndarray, list[np.ndarray]]],
        obstacles: Obstacles | None | list[Obstacles | None],
        *,
        speed: float,
        rate: float,
        min_duration: float,
    ) -> list[np.ndarray]:
        """The trajectory along ``legs`` at ``rate`` Hz, as one move.

        Each leg is where it starts and its waypoints (:meth:`_way`), each
        starting where the one before ends. The move runs from rest to
        rest within the limits of ``speed`` and ``min_duration``, without
        stopping where two legs meet: that corner is rounded, as far as
        the rounded way still keeps the clearances each leg was found with
        (the body, the other arm, ``obstacles``: one for every leg, or a
        list with each leg's). When it can't, the corner stays sharp and
        the arm slows right down for it.
        """
        limits = limits_for(speed, min_duration)
        rows = [np.asarray(legs[0][0], dtype=np.float64)]
        starts: list[int] = []
        for _start, waypoints in legs:
            starts.append(len(rows) - 1)
            rows.extend(np.asarray(w, dtype=np.float64) for w in waypoints)
        way = np.asarray(rows)
        scenes = obstacles if isinstance(obstacles, list) else [obstacles] * len(legs)
        trajectory = None
        for blend in _BLENDS_RAD:
            timed, place = retime(
                way, rate=rate, limits=limits, blend=blend, with_place=True
            )
            if self._keeps_way(timed, place, way, starts, scenes):
                trajectory = timed
                break
        if trajectory is None:
            trajectory = retime(way, rate=rate, limits=limits, blend=0.0)
        return list(trajectory)

    def _keeps_way(
        self,
        trajectory: np.ndarray,
        place: np.ndarray,
        way: np.ndarray,
        starts: list[int],
        obstacles: list[Obstacles | None],
    ) -> bool:
        """Whether ``trajectory`` (timed along ``way``, each sample at
        ``place`` among its rows) keeps the clearances each leg of the way
        keeps from where it starts (``starts``: each leg's first row;
        ``obstacles``: each leg's)."""
        q = np.asarray(trajectory, dtype=np.float64)
        moved = np.r_[0.0, np.cumsum(np.abs(np.diff(q, axis=0)).max(axis=1))]
        marks = np.floor(moved / _BLEND_CHECK_RAD)
        picks = np.unique(np.r_[np.flatnonzero(np.diff(marks) > 0) + 1, len(q) - 1])
        ends = [*starts[1:], math.inf]
        for first, end, scene in zip(starts, ends, obstacles, strict=True):
            rows = picks[(place[picks] >= first) & (place[picks] < end)]
            if len(rows) and not self._kin.keeps_floors(
                way[first], q[rows], scene, slack=_BLEND_SLACK_M
            ):
                return False
        return True

    def plan(
        self,
        q_now: np.ndarray,
        arm: Arm,
        target: Pose,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        lift_raised: float | None = None,
        seed: np.ndarray | None = None,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
    ) -> JogPlan:
        """IK to the closest pose, then a collision-aware trajectory to it."""
        return self.plan_arms(
            q_now,
            {arm: target},
            speed=speed,
            rate=rate,
            min_duration=min_duration,
            lift_raised=lift_raised,
            seeds={arm: seed},
            grip=grip,
            obstacles=obstacles,
        )

    def plan_arms(
        self,
        q_now: np.ndarray,
        targets: dict[Arm, Pose],
        *,
        speed: float,
        rate: float,
        min_duration: float,
        lift_raised: float | None = None,
        seeds: dict[Arm, np.ndarray | None] | None = None,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
        budget: Budget | None = None,
        restart: bool = False,
    ) -> JogPlan:
        """IK for each arm's target, then one collision-aware trajectory
        that moves them together.

        The arms are solved in turn, each against the other's solution, so
        the goal pose is clear between them. Joints of an arm without a
        target hold still. With ``obstacles`` (as they are: this prepares
        them with :meth:`obstacles_for`) the goal and the path keep clear of
        them too: when the straight path runs into them, the arms go up over
        them (see :meth:`_detours`), or round them (one arm only, see
        :func:`~.ways.roadmap_way`), as far as ``budget`` allows. Each arm
        they stop short is marked ``blocked``. ``restart``: an arm whose IK
        stalls short of its pose from where it is starts again from the seed
        table (see :meth:`solve`).
        """
        if not targets:
            raise ValueError("plan_arms needs at least one target")
        q_now = np.asarray(q_now, dtype=np.float32)
        seeds = seeds or {}
        poses: dict[Arm, Pose] = {
            arm: (
                np.asarray(target[0], dtype=np.float32),
                np.asarray(target[1], dtype=np.float32),
            )
            for arm, target in targets.items()
        }
        scene = self.obstacles_for(
            obstacles, q_now, list(poses.values()), lift_raised, grip=grip
        )
        goal = q_now.copy()
        solutions: dict[Arm, IkSolution] = {}
        free: dict[Arm, IkSolution] = {}
        for arm, pose in poses.items():
            solutions[arm], free[arm] = self.solve_clear(
                goal,
                arm,
                pose,
                lift_raised,
                seed=seeds.get(arm),
                grip=grip,
                obstacles=scene,
                restart=restart,
            )
            own = self.indices(arm)
            goal[own] = solutions[arm].q[own]
        space = (
            None
            if scene is None
            else self._space(q_now, list(poses), obstacles, scene, poses)
        )

        def check(path: list[np.ndarray]) -> str | None:
            return self.wanders(path, list(targets)) or self.path_problem(
                path, list(targets), obstacles, lift_raised=lift_raised, grip=grip
            )

        trajectory, arrived = self._route(
            q_now,
            goal,
            list(poses),
            scene,
            space=space,
            check=None if scene is None else check,
            budget=budget or NO_LIMIT,
            speed=speed,
            rate=rate,
            min_duration=min_duration,
        )
        moving = [i for arm in targets for i in self.indices(arm)]
        held = [i for i in range(len(q_now)) if i not in moving]
        for q in trajectory:
            q[held] = q_now[held]
        if float(np.max(np.abs(trajectory[-1] - goal))) > 1e-4:
            # The path could not clear the body (or an obstacle) all the
            # way: the move ends where it stopped, and the plan says so.
            solutions = {
                arm: self._solution(trajectory[-1], arm, poses[arm]) for arm in targets
            }
        else:
            trajectory[-1] = goal.copy()
            for arm, solution in solutions.items():
                solution.q = goal.copy()
        problem = None
        if scene is not None and not arrived:
            problem = check(trajectory)
            if problem is not None:
                _logger.info("plan refused: %s", problem)
        tips = self._tip_path(trajectory)
        moves = {
            arm: ArmMove(
                target=poses[arm],
                solution=solutions[arm],
                path=tips[arm],
                blocked=problem is not None
                or (scene is not None and self.blocked(solutions[arm], free[arm])),
            )
            for arm in targets
        }
        return JogPlan(
            moves=moves,
            q_from=q_now.copy(),
            trajectory=trajectory,
            rate=rate,
            avoided=scene is not None,
            problem=problem,
        )

    def _tip_path(self, trajectory: list[np.ndarray]) -> dict[Arm, list[np.ndarray]]:
        """Each arm's tip positions along ``trajectory``, for the page's
        drawing of it (at most :data:`_PATH_POINTS`)."""
        picks = np.unique(
            np.linspace(0, len(trajectory) - 1, min(_PATH_POINTS, len(trajectory)))
            .round()
            .astype(int)
        )
        q = np.asarray([trajectory[i] for i in picks], dtype=np.float64)
        return {
            arm: [
                p.astype(np.float32)
                for p in self._kin.batch.frames(
                    q[:, self.indices(arm)], arm, capsules=False
                ).tip_p
            ]
            for arm in ("left", "right")
        }

    def _space(
        self,
        q_now: np.ndarray,
        arms: list[Arm],
        obstacles: Obstacles | None,
        scene: Obstacles,
        poses: dict[Arm, Pose],
    ) -> MoveSpace:
        """What a move of ``arms`` from ``q_now`` to ``poses`` may pass
        through: all that :meth:`path_problem` checks (``scene`` is
        ``obstacles`` prepared for those targets). Place the lift and the
        fingers first."""
        kin = self._kin
        assert obstacles is not None
        whole = kin.scene_obstacles(obstacles, np.asarray(q_now, np.float64))
        _target_r, hand_r = obstacles.target_m or (
            OBSTACLE_TARGET_M,
            OBSTACLE_HAND_TARGET_M,
        )
        return MoveSpace(
            kin,
            q_now,
            arms,
            whole,
            near_end={
                arm: (
                    np.asarray(poses[arm][0], np.float64),
                    hand_r + _END_ZONE_M,
                    scene,
                )
                for arm in arms
            },
            under=True,
        )

    # -- reaching a pose in any posture ---------------------------------------

    def plan_ways(
        self,
        q_now: np.ndarray,
        arm: Arm,
        ways: list[Way],
        *,
        speed: float,
        rate: float,
        min_duration: float,
        lift_raised: float | None = None,
        seed: np.ndarray | None = None,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
        budget: Budget | None = None,
    ) -> tuple[JogPlan, Way | None]:
        """A plan that takes ``arm``'s tip to the first of ``ways`` (the
        pose asked for) or, when that has no clear way, to another of them,
        and which. They share one tip position. None for the way when none
        works: the plan then doesn't move, and its ``problem`` says why.

        IK from where the arm is finds the pose in the arm's posture now,
        or stops at a wrist limit short of it (or, from rest, jammed under
        the desk in front of the arm). So the cheap questions come first:

        1. the pose asked for, from where the arm is (an ordinary move);
        2. which of ``ways`` the arm reaches in any posture, asked of all
           of them together, from :data:`_WAY_SEEDS` starts each. When none
           is, the answer is ready: no path is looked for;
        3. which of those poses are clear of the scene and the body;
        4. a way to one of them: straight, nearest first, then one search
           for a way over or round to any of them
           (:func:`~.ways.roadmap_way`).

        ``budget`` ends the search where it is.
        """
        budget = budget or NO_LIMIT
        kin = self._kin
        q_now = np.asarray(q_now, dtype=np.float32)
        timing = {"speed": speed, "rate": rate, "min_duration": min_duration}
        place = {"lift_raised": lift_raised, "grip": grip}
        asked = ways[0]
        # Each way its own: leaning the gripper takes turning its wrist.
        most = {id(w): self._bounds(q_now, arm, w.pose)[0] for w in ways}
        loose = self._bounds(q_now, arm, asked.pose)[1]
        near = loose < SWING_M
        own = self.indices(arm)

        def turns(q: np.ndarray, way: Way) -> bool:
            """Whether going to ``q`` for ``way`` turns no joint too far."""
            far = np.max(np.abs(np.asarray(q)[own] - q_now[own]))
            return bool(far <= most[id(way)])

        scene = self.obstacles_for(
            obstacles, q_now, [asked.pose], lift_raised, grip=grip
        )
        space = (
            MoveSpace(kin, q_now, [arm], None)
            if scene is None
            else self._space(q_now, [arm], obstacles, scene, {arm: asked.pose})
        )
        # The pose asked for in the arm's posture now, when that is clear.
        free = self.solve(q_now, arm, asked.pose, seed=seed, **place)
        closest = free
        here: list[tuple[IkSolution, Way]] = []
        if free.reached:
            first, _free = self.solve_clear(
                q_now, arm, asked.pose, seed=seed, obstacles=scene, free=free, **place
            )
            if first.reached and turns(first.q, asked) and space.clear(first.q)[0]:
                here = [(first, asked)]
                line = [np.asarray(q_now, np.float64), np.asarray(first.q, np.float64)]
                if (
                    swing(space, line, arm) <= loose
                    and (near or self._room(arm, asked.pose, first.q) < 1.0)
                    and space.goes_through(line)
                    and (
                        plan := self._finish(
                            q_now,
                            arm,
                            *here[0],
                            line,
                            scene,
                            obstacles,
                            **timing,
                            **place,
                        )
                    )
                    is not None
                ):
                    return plan, asked
        found, nearest, fault = self._way_goals(q_now, arm, ways, scene, space, budget)
        found = here + [f for f in found if not any(f[0] is h[0] for h in here)]
        if nearest is not None and nearest.score < closest.score:
            closest = nearest
        reached = bool(found)
        found = [f for f in found if turns(f[0].q, f[1])]
        goals = [np.asarray(g.q, dtype=np.float64) for g, _way in found]

        def finish(
            k: int, points: list[np.ndarray], wide: bool = False
        ) -> JogPlan | None:
            return self._finish(
                q_now, arm, *found[k], points, scene, obstacles,
                wide=wide, **timing, **place,
            )  # fmt: skip

        start = np.asarray(q_now, dtype=np.float64)
        wide: list[tuple[int, list[np.ndarray]]] = []
        if goals:
            straight = space.joins([(start, g) for g in goals])
            for k in np.flatnonzero(straight):
                line = [start, goals[k]]
                if swing(space, line, arm) > loose:
                    if not near:
                        wide.append((int(k), line))
                    continue
                plan = finish(int(k), line)
                if plan is not None:
                    return plan, found[k][1]
                if budget.over:
                    break
        way_round = roadmap_way(
            space, goals, budget=budget, costs=[w.cost for _g, w in found]
        )
        if way_round is not None:
            points, k = way_round
            if swing(space, points, arm) > loose:
                if not near:
                    wide.append((k, points))
            else:
                plan = finish(k, points)
                if plan is not None:
                    return plan, found[k][1]
        for k, points in sorted(wide, key=lambda w: swing(space, w[1], arm)):
            plan = finish(k, points, wide=True)
            if plan is not None:
                return plan, found[k][1]

        # Refused. Say the one thing that stopped it.
        if reached and not goals:
            problem = NEEDS_POSTURE.format(arm=arm)
        elif goals:
            closest = found[0][0]
            line = np.linspace(0.0, 1.0, 41)[1:, None]
            fault = space.fault(start + (goals[0] - start) * line)
            problem = way_blocked(arm, fault)
            if budget.over:
                problem += " The search ran out of time."
        elif fault is not None:
            problem = pose_blocked(arm, fault)
        else:
            problem = out_of_reach(arm, closest)
        _logger.info("plan refused: %s", problem)
        return (
            JogPlan(
                moves={
                    arm: ArmMove(
                        target=_pose32(asked.pose),
                        solution=closest,
                        path=[],
                        blocked=bool(goals) or fault is not None,
                    )
                },
                q_from=q_now.copy(),
                trajectory=[q_now.copy()],
                rate=rate,
                avoided=scene is not None,
                problem=problem,
                fault=fault,
            ),
            None,
        )

    def _bounds(self, q_now: np.ndarray, arm: Arm, pose: Pose) -> tuple[float, float]:
        """For a move of ``arm`` to ``pose``: how far a joint may turn (rad,
        :data:`_TURN_BASE_RAD`), and how much further than straight there the
        gripper may go (m, :data:`_SWING_BASE_M`)."""
        tip, rotation = self._kin.tip(np.asarray(q_now, np.float64), arm)
        away = float(np.linalg.norm(np.asarray(pose[0], np.float64) - tip))
        turned = rotation_angle(
            np.asarray(rotation, np.float64), np.asarray(pose[1], np.float64)
        )
        # The gripper turned half a turn is the same one for most moves.
        half = np.asarray(pose[1], np.float64) @ np.diag([-1.0, -1.0, 1.0])
        turned = min(turned, rotation_angle(np.asarray(rotation, np.float64), half))
        most = _TURN_BASE_RAD + _TURN_PER_M * away + _TURN_PER_RAD * turned
        loose = _SWING_BASE_M + _SWING_PER_M * away
        if away >= _POSTURE_M:
            loose = SWING_M
        return min(most, _TURN_MAX_RAD), min(loose, SWING_M)

    def _room(self, arm: Arm, pose: Pose, q: np.ndarray) -> float:
        """What ``arm``'s posture ``q`` at ``pose`` costs for what comes
        next (see :data:`_POSTURE_M`)."""
        return float(
            self._rooms(arm, [pose], np.asarray(q)[None, self.indices(arm)])[0]
        )

    def _rooms(self, arm: Arm, poses: list[Pose], q_arm: np.ndarray) -> np.ndarray:
        """:meth:`_room` of each of ``q_arm`` (``(n, 7)``) at its pose."""
        batch = self._kin.batch
        low, high = batch.limits(arm)
        cost = np.zeros(len(q_arm))
        tight = np.zeros_like(q_arm)
        position = np.array([p[0] for p in poses], np.float64)
        rotation = np.array([p[1] for p in poses], np.float64)
        for along in (0.0, -_ROOM_M, _ROOM_M):
            q = q_arm
            if along:
                ik = batch.solve(
                    q_arm, arm, position + along * rotation[:, :, 2], rotation
                )
                most = _TURN_BASE_RAD + _TURN_PER_M * _ROOM_M
                fails = (
                    (ik.position_error > REACH_POS_TOLERANCE_M)
                    | (ik.orientation_error > REACH_ORI_TOLERANCE_RAD)
                    | (np.abs(ik.q - q_arm).max(axis=1) > most)
                )
                cost += _NO_ROOM_COST * fails
                q = np.where(fails[:, None], q_arm, ik.q)
            left = np.minimum(q - low, high - q)
            tight = np.maximum(tight, np.clip(1.0 - left / _ROOM_RAD, 0.0, 1.0))
        return cost + _ROOM_COST * tight.sum(axis=1)

    def _finish(
        self,
        q_now: np.ndarray,
        arm: Arm,
        solution: IkSolution,
        way: Way,
        points: list[np.ndarray],
        scene: Obstacles | None,
        obstacles: Obstacles | None,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        lift_raised: float | None,
        grip: tuple[float, float] | None,
        wide: bool = False,
    ) -> JogPlan | None:
        """The plan along the way through ``points`` to ``solution``, or
        None when its trajectory doesn't pass the last checks."""
        goal = np.asarray(solution.q, dtype=np.float64)
        path = self._build(
            points,
            [scene] * (len(points) - 1),
            goal,
            speed=speed,
            rate=rate,
            min_duration=min_duration,
        )
        if path is None:
            return None
        if scene is not None and (
            self.wanders(path, [arm])
            or self.path_problem(
                path, [arm], obstacles, lift_raised=lift_raised, grip=grip
            )
        ):
            return None
        own = self.indices(arm)
        out = [q_now.copy() for _ in path]
        for row, q in zip(out, path, strict=True):
            row[own] = np.asarray(q, np.float32)[own]
        return JogPlan(
            moves={
                arm: ArmMove(
                    target=_pose32(way.pose),
                    solution=solution,
                    path=self._tip_path(out)[arm],
                )
            },
            q_from=q_now.copy(),
            trajectory=out,
            rate=rate,
            avoided=scene is not None,
            wide=wide,
        )

    def _way_goals(
        self,
        q_now: np.ndarray,
        arm: Arm,
        ways: list[Way],
        scene: Obstacles | None,
        space: MoveSpace,
        budget: Budget,
    ) -> tuple[list[tuple[IkSolution, Way]], IkSolution | None, Fault | None]:
        """The clear configurations that reach one of ``ways``, the least
        travel first; the closest one gets when none does; and what is in
        the way of the poses the arm could reach (see :meth:`plan_ways`)."""
        kin = self._kin
        start = np.asarray(q_now, dtype=np.float64)
        own = self.indices(arm)
        starts, positions, rotations, owner = [], [], [], []
        for k, way in enumerate(ways):
            position = np.asarray(way.pose[0], np.float64)
            rotation = np.asarray(way.pose[1], np.float64)
            seeds = np.vstack(
                [start[own], kin.batch.seeds(arm, position, rotation, _WAY_SEEDS)]
            )
            starts.append(seeds)
            positions.append(np.tile(position, (len(seeds), 1)))
            rotations.append(np.tile(rotation, (len(seeds), 1, 1)))
            owner.append(np.full(len(seeds), k))
        ik = kin.batch.solve(
            np.vstack(starts), arm, np.vstack(positions), np.concatenate(rotations)
        )
        which = np.concatenate(owner)
        reach = (ik.position_error <= REACH_POS_TOLERANCE_M) & (
            ik.orientation_error <= REACH_ORI_TOLERANCE_RAD
        )

        def solution(row: int, way: Way) -> IkSolution:
            q = start.copy()
            q[own] = ik.q[row]
            return self._solution(q, arm, way.pose)

        if not reach.any():
            mine = np.flatnonzero(which == 0)
            score = ik.position_error[mine] + 0.05 * ik.orientation_error[mine]
            return [], solution(int(mine[np.argmin(score)]), ways[0]), None
        rows = np.flatnonzero(reach)
        turn = np.abs(ik.q[rows] - start[own])
        cost = (
            turn.max(axis=1)
            + 0.15 * turn.sum(axis=1)
            + np.array([ways[k].cost for k in which[rows]])
        )
        tip = np.asarray(kin.tip(start, arm)[0], np.float64)
        if float(np.linalg.norm(tip - positions[0][0])) >= _POSTURE_M:
            cost += self._rooms(arm, [ways[k].pose for k in which[rows]], ik.q[rows])
        rows = rows[np.argsort(cost, kind="stable")]
        full = np.tile(start, (len(rows), 1))
        full[:, own] = ik.q[rows]
        good = space.clear(full)
        found: list[tuple[IkSolution, Way]] = []

        def keep(q: np.ndarray, way: Way, tolerance: float) -> None:
            if any(
                float(np.max(np.abs(g.q - q))) < _WAY_APART_RAD and w is way
                for g, w in found
            ):
                return
            got = self._solution(q, arm, way.pose)
            got.tolerance = tolerance
            if got.reached:
                found.append((got, way))

        for q, row in zip(full[good], rows[good], strict=True):
            if len(found) >= _WAY_GOALS or budget.over:
                break
            way = ways[which[row]]
            same = [g for g, w in found if w is way]
            if len(same) >= _WAY_POSTURES or any(
                float(np.max(np.abs(g.q - q))) < _WAY_APART_RAD for g in same
            ):
                continue
            exact = kin.solve(q, arm, way.pose, obstacles=scene)
            at = np.asarray(exact.q, np.float64)
            if space.clear(at)[0]:
                keep(at, way, REACH_POS_TOLERANCE_M)
        if found:
            return found, None, None
        # None is clear. One a few millimetres inside the margin is taken
        # from above it instead, as for an ordinary move.
        fault = space.fault(full)
        if fault is None or scene is None:
            return [], solution(int(rows[0]), ways[which[rows[0]]]), fault
        tried: set[int] = set()
        for q, row in zip(full, rows, strict=True):
            k = int(which[row])
            if k in tried or budget.over:
                continue
            here = space.fault(q)
            if here is None or here.kind != "close":
                continue
            if here.gap < scene.margin - _WAY_NEAR_MISS_M:
                continue
            tried.add(k)
            free = self._solution(q, arm, ways[k].pose)
            above = self._from_above(q_now, arm, ways[k].pose, free, scene)
            if above is not None and space.clear(above.q)[0]:
                keep(np.asarray(above.q, np.float64), ways[k], _HELD_OFF_M)
        return found, solution(int(rows[0]), ways[which[rows[0]]]), fault

    # -- checking a whole trajectory ---------------------------------------

    def wanders(self, trajectory: list[np.ndarray], arms: list[Arm]) -> str | None:
        """:data:`PATH_WANDERS` when the route's joints travel far more than
        the straight line between its ends, else None."""
        if len(trajectory) < 2:
            return None
        own = [i for arm in arms for i in self.indices(arm)]
        q = np.asarray(trajectory, dtype=np.float64)[:, own]
        straight = float(np.max(np.abs(q[-1] - q[0])))
        travelled = float(np.abs(np.diff(q, axis=0)).max(axis=1).sum())
        if travelled > _WANDER_RATIO * max(straight, _WANDER_MIN_RAD):
            return PATH_WANDERS
        return None

    def path_problem(
        self,
        trajectory: list[np.ndarray],
        arms: list[Arm],
        obstacles: Obstacles | None,
        *,
        lift_raised: float | None = None,
        grip: tuple[float, float] | None = None,
    ) -> str | None:
        """Why ``trajectory`` must not run against ``obstacles`` (the scene
        as given to a plan), or None when it keeps clear.

        Checks every step of the moving ``arms``, not only where the
        planner looked: each capsule keeps ``obstacles.margin`` from the
        scene (or its gap at the start, when that is closer), and no part
        goes under a surface it didn't start under. The robot's own ghost
        is left out, and the points around the end of the move only for
        the arm parts near it (``obstacles.target_m``, or the planner's
        target zone).
        """
        if obstacles is None or not len(obstacles) or len(trajectory) < 2:
            return None
        kin = self._kin
        kin.set_lift(lift_raised)
        if grip is not None:
            kin.set_gripper(*grip)
        traj = np.asarray(trajectory, dtype=np.float64)
        scene = kin.scene_obstacles(obstacles, traj[0])
        if scene is None:
            return None
        target_r, hand_r = obstacles.target_m or (
            OBSTACLE_TARGET_M,
            OBSTACLE_HAND_TARGET_M,
        )
        from scipy.spatial import cKDTree

        flat = cKDTree(scene.points[:, :2])
        # The steps to check: about _PATH_CHECK_RAD apart, and the last.
        moved = np.r_[0.0, np.cumsum(np.abs(np.diff(traj, axis=0)).max(axis=1))]
        marks = np.floor(moved / _PATH_CHECK_RAD)
        picks = np.r_[np.flatnonzero(np.diff(marks) > 0) + 1, len(traj) - 1]
        picks = np.unique(picks)
        batch = kin.batch
        for arm in arms:
            end_tip = kin.tip(traj[-1], arm)[0]
            near = scene.without_near(end_tip, target_r)
            near_hand = scene.without_near(end_tip, hand_r)
            end_scene = Obstacles(
                near.points,
                radius=scene.radius,
                margin=scene.margin,
                hand=near_hand if len(near_hand) else None,
            )
            zone = hand_r + _END_ZONE_M
            # The start first, then the steps.
            frames = batch.frames(traj[np.r_[0, picks]][:, self.indices(arm)], arm)
            every = batch.obstacle_gaps(arm, frames, scene, enough=scene.margin)
            floors = np.minimum(scene.margin, every[0])
            # The parts near where the move ends may ignore the points
            # around it; every other part keeps clear of them too.
            in_zone = segment_distances(end_tip, frames.cap_a, frames.cap_b) <= zone
            gaps = every.copy()
            rows = np.flatnonzero(in_zone.any(axis=1))
            if len(rows):
                near_gaps = (
                    batch.obstacle_gaps(
                        arm, frames[rows], end_scene, enough=scene.margin
                    )
                    if len(end_scene)
                    else np.full((len(rows), gaps.shape[1]), math.inf)
                )
                gaps[rows] = np.where(in_zone[rows], near_gaps, gaps[rows])
            radius = kin._cap_radius[arm]
            under0 = under_surface(
                flat, scene.points, frames.cap_a[:1], frames.cap_b[:1], radius
            )[0]
            look = ~in_zone & ~under0
            look[0] = False
            under = under_surface(
                flat, scene.points, frames.cap_a, frames.cap_b, radius, look
            ).any(axis=1)
            close = np.any(gaps < floors - _PATH_SLACK_M, axis=1)
            close[0] = False
            bad = np.flatnonzero(close | under)
            if len(bad):
                return PATH_TOO_CLOSE if close[bad[0]] else PATH_UNDER
        return None

    # -- reaching further: the lift and the base ----------------------------

    def reach(
        self,
        q_now: np.ndarray,
        arm: Arm,
        target: Pose,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        lift_raised: float | None,
        lift_travel: float,
        base: bool,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
        base_box: BaseBox | None = None,
        budget: Budget | None = None,
    ) -> Reach | None:
        """The smallest lift change and base move after which ``arm`` reaches
        ``target`` (torso frame now) clear of ``obstacles``, or None.

        Tries each lift height (:data:`_REACH_LIFTS`, when the robot has a
        lift) and, with ``base``, each base move on a grid, cheapest first
        (a metre of base move costs :data:`_REACH_BASE_COST` metres of lift).
        A candidate counts when: the arm alone can reach the moved target;
        the body (and ``base_box``, the base below it) keeps clear of the
        scene at the end of the lift change and along the base move; both arms, held as they are, keep clear of it
        through the lift change and the base move; and the arm's plan from
        the moved robot reaches it, around the scene (:meth:`plan_ways`).
        ``budget`` ends the search.
        """
        kin = self._kin
        q_now = np.asarray(q_now, dtype=np.float32)
        position = np.asarray(target[0], dtype=np.float64)
        rotation = np.asarray(target[1], dtype=np.float64)
        lifts = (
            list(_REACH_LIFTS)
            if lift_raised is not None and lift_travel > 0.0
            else [lift_raised]
        )
        moves = [(x, y) for x in _REACH_XS for y in _REACH_YS] if base else [(0.0, 0.0)]
        now = 0.0 if lift_raised is None else float(lift_raised)
        candidates = []
        for lift in lifts:
            rise = 0.0 if lift is None else (float(lift) - now) * lift_travel
            for x, y in moves:
                if abs(rise) < 1e-6 and x == 0.0 and y == 0.0:
                    continue
                cost = _REACH_BASE_COST * math.hypot(x, y) + abs(rise)
                candidates.append((cost, lift, np.array([x, y, rise])))
        candidates.sort(key=lambda c: c[0])
        own = self.indices(arm)
        shoulder = kin.frames(np.asarray(q_now, np.float64)[own], arm).origins[0]
        candidates = [
            c
            for c in candidates
            if np.linalg.norm(position - c[2] - shoulder) <= _REACH_ARM_M
        ]
        kin.set_lift(lift_raised)
        if grip is not None:
            kin.set_gripper(*grip)
        ghost = (
            set(kin.body_hits(obstacles, within=OBSTACLE_SELF_M).tolist())
            if obstacles is not None and len(obstacles)
            else set()
        )
        floor = base_box.floor if base_box is not None else kin.body_floor()
        planned = 0
        budget = budget or NO_LIMIT
        seeds = kin.batch.seeds(
            arm,
            np.array([position - c[2] for c in candidates]).reshape(-1, 3),
            rotation,
            _REACH_SEEDS,
        )
        now_q = np.asarray(q_now, np.float64)[own]
        try:
            for first in range(0, len(candidates), _REACH_CHUNK):
                if budget.over:
                    return None
                chunk = candidates[first : first + _REACH_CHUNK]
                # The arm alone, no scene: quick, and most candidates end
                # here.
                starts = np.concatenate(
                    [
                        np.broadcast_to(now_q, (len(chunk), 1, 7)),
                        seeds[first : first + len(chunk)],
                    ],
                    axis=1,
                )
                count = starts.shape[1]
                ik = kin.batch.solve(
                    starts.reshape(-1, 7),
                    arm,
                    np.repeat([position - c[2] for c in chunk], count, axis=0),
                    rotation,
                )
                there = (
                    (ik.position_error <= REACH_POS_TOLERANCE_M)
                    & (ik.orientation_error <= REACH_ORI_TOLERANCE_RAD)
                ).reshape(-1, count)
                for k in np.flatnonzero(there.any(axis=1)):
                    if budget.over:
                        return None
                    _cost, lift, shift = chunk[k]
                    moved = _pose32((position - shift, rotation))
                    scene = None
                    if obstacles is not None and len(obstacles):
                        if not self._body_clear(
                            obstacles, ghost, lift, shift, floor, base_box
                        ):
                            continue
                        if not self._arms_clear(
                            q_now, obstacles, now, lift, shift, grip
                        ):
                            continue
                        scene = Obstacles(
                            obstacles.points - shift,
                            radius=obstacles.radius,
                            margin=obstacles.margin,
                            target_m=obstacles.target_m,
                            solid=obstacles.solid,
                        )
                    planned += 1
                    plan, way = self.plan_ways(
                        q_now,
                        arm,
                        [Way(moved)],
                        speed=speed,
                        rate=rate,
                        min_duration=min_duration,
                        lift_raised=lift,
                        grip=grip,
                        obstacles=scene,
                        budget=budget,
                    )
                    if way is not None:
                        return Reach(
                            lift_raised=None
                            if lift is None or abs(shift[2]) < 1e-6
                            else float(lift),
                            base=(float(shift[0]), float(shift[1])),
                            shift=shift,
                            plan=plan,
                        )
                    if planned >= _REACH_PLANS:
                        return None
            return None
        finally:
            kin.set_lift(lift_raised)

    def _body_clear(
        self,
        obstacles: Obstacles,
        ghost: set[int],
        lift: float | None,
        shift: np.ndarray,
        floor: float,
        base_box: BaseBox | None,
    ) -> bool:
        """Whether the body keeps clear of the scene with the lift at
        ``lift`` and along the base move (``shift``). The scene's points
        inside the body to start with are its ghost, and the floor is driven
        on."""
        kin = self._kin
        kin.set_lift(lift)
        above = floor + _REACH_FLOOR_M
        points = obstacles.points
        in_base = None
        if base_box is not None:
            z = points[:, 2]
            low = (z > above) & (z < base_box.floor + base_box.height)
            cx, cy = base_box.centre
            hx, hy = base_box.half

            def gap(dx: float, dy: float) -> np.ndarray:
                """Each point's level distance to the base moved by
                ``(dx, dy)`` (0 inside it; inf for points above or below)."""
                ox = np.maximum(np.abs(points[:, 0] - cx - dx) - hx, 0.0)
                oy = np.maximum(np.abs(points[:, 1] - cy - dy) - hy, 0.0)
                return np.where(low, np.hypot(ox, oy), np.inf)

            start = gap(0.0, 0.0)
            base_ghost = start <= 0.0
            # A point already nearer than the margin blocks only a move that
            # brings the base nearer still.
            floor_gap = np.minimum(start, _REACH_BASE_MARGIN_M) - 1e-3

            def in_base(dx: float, dy: float, margin: float) -> np.ndarray:
                del margin
                return gap(dx, dy) < floor_gap

            # Points in or at the base are Jelly itself (or what it already
            # stands against): the base's check above, not the body's.
            ghost = ghost | set(np.flatnonzero(start < _REACH_BASE_MARGIN_M).tolist())

        steps = max(1, math.ceil(math.hypot(shift[0], shift[1]) / 0.05))
        for k in range(1, steps + 1):
            # The parts the lift carries move with the torso: the rise puts
            # the new frame's body back in this one.
            d = np.array([shift[0] * k / steps, shift[1] * k / steps, shift[2]])
            hits = kin.body_hits(obstacles, d, within=_REACH_BASE_MARGIN_M, above=above)
            if any(int(i) not in ghost for i in hits):
                return False
            if in_base is not None and np.any(
                in_base(d[0], d[1], _REACH_BASE_MARGIN_M) & ~base_ghost
            ):
                return False
        return True

    def _arms_clear(
        self,
        q_now: np.ndarray,
        obstacles: Obstacles,
        now: float,
        lift: float | None,
        shift: np.ndarray,
        grip: tuple[float, float] | None,
    ) -> bool:
        """Whether both arms, held as they are, keep clear of the scene while
        the lift moves and then the base drives (the arms' own ghost left
        out, as for a plan)."""
        kin = self._kin
        kin.set_lift(now)
        trimmed = kin.scene_obstacles(obstacles, np.asarray(q_now, np.float64))
        if trimmed is None:
            return True
        q = np.asarray(q_now, np.float64)
        stops = [np.array([0.0, 0.0, shift[2] * t]) for t in (0.5, 1.0)]
        stops += [np.array([shift[0] * t, shift[1] * t, shift[2]]) for t in (0.5, 1.0)]
        for d in stops:
            moved = Obstacles(
                trimmed.points - d, radius=trimmed.radius, margin=trimmed.margin
            )
            if kin.obstacle_clearance(q, moved) < 0.0:
                return False
        return True

    # -- routes around obstacles -------------------------------------------

    def route_to(
        self,
        q_now: np.ndarray,
        goal: np.ndarray,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        lift_raised: float | None = None,
        grip: tuple[float, float] | None = None,
        obstacles: Obstacles | None = None,
        arms: list[Arm] | None = None,
        rise: list[Arm] | None = None,
        settle_margin: float | None = None,
        budget: Budget | None = None,
        partial: bool = True,
    ) -> tuple[list[np.ndarray], bool]:
        """The arms from ``q_now`` to the joint configuration ``goal`` (such
        as rest), kept clear of the body and each other, and of ``obstacles``
        (as they are: prepared here as for :meth:`plan_arms`).

        ``arms`` are the arms that move (default: both, less an arm that is
        at its part of ``goal`` already); the joints of the other stay
        exactly where they are. An arm whose hand is low over
        something first goes straight up until the hand is clear of what
        is under it (:meth:`_retreat`), and stops there (``rise``: the arms
        that may, default every arm that moves; an arm that hangs at rest
        has only the robot's own deck under it). Then
        the arms go up over the obstacles when the straight way runs into
        them, and stop short when no way is clear. Returns ``(trajectory,
        avoided)``: ``avoided`` is whether any obstacle was planned around.

        ``settle_margin`` (m, less than ``obstacles.margin``): on a route up
        and over, the last leg (from above the goal down to it) keeps only
        this far from the scene. The rest pose hangs the hands beside the
        robot's own lift and deck, which the scene shows closer than a wide
        margin, so no route with that margin all the way can end there.

        ``budget`` ends the search. Without ``partial`` a move that finds no
        way to ``goal`` ends after the rise: the arms don't go part of the
        way toward it.
        """
        budget = budget or NO_LIMIT
        q_now = np.asarray(q_now, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32).copy()
        arms = list(arms) if arms is not None else ["left", "right"]
        # An arm that is there already takes no part in the route.
        arms = [
            arm
            for arm in arms
            if float(np.max(np.abs(goal[self.indices(arm)] - q_now[self.indices(arm)])))
            > 1e-6
        ]
        moving = [i for arm in arms for i in self.indices(arm)]
        held = [i for i in range(len(q_now)) if i not in moving]
        goal[held] = q_now[held]
        self._kin.set_lift(lift_raised)
        if grip is not None:
            self._kin.set_gripper(*grip)
        tips = self.tips(goal)
        scene = self.obstacles_for(
            obstacles,
            q_now,
            [tips[0 if arm == "left" else 1] for arm in arms],
            lift_raised,
            grip=grip,
        )
        timing = {"speed": speed, "rate": rate, "min_duration": min_duration}
        settle = None
        if (
            scene is not None
            and obstacles is not None
            and settle_margin is not None
            and settle_margin < obstacles.margin
        ):
            settle = self.obstacles_for(
                obstacles.with_margin(settle_margin, obstacles.target_m),
                q_now,
                [tips[0 if arm == "left" else 1] for arm in arms],
                lift_raised,
                grip=grip,
            )
        trajectory: list[np.ndarray] = []
        start = q_now
        if scene is not None:
            rising = [a for a in arms if rise is None or a in rise]
            up = self._retreat(q_now, rising, scene) if rising else []
            if up:
                # Its own move, to a stop: nothing of the way on is taken
                # while the hand is still low.
                legs = []
                at = np.asarray(q_now, dtype=np.float64)
                for point in up:
                    way = self._way(at, point, obstacles=scene, **timing)
                    legs.append((at, way))
                    at = point
                    if float(np.max(np.abs(way[-1] - point))) > 1e-4:
                        break
                trajectory = self._timed(legs, scene, **timing)
                start = trajectory[-1]
        space = None if scene is None else MoveSpace(self._kin, start, arms, scene)
        onward, _arrived = self._route(
            start,
            goal,
            arms,
            scene,
            space=space,
            settle=settle,
            budget=budget,
            partial=partial,
            round_first=True,
            **timing,
        )
        trajectory = trajectory + onward
        for q in trajectory:
            q[held] = q_now[held]
        return trajectory or [q_now.copy()], scene is not None

    def _raised(
        self, space: MoveSpace, goal: np.ndarray, rises: Sequence[float]
    ) -> list[np.ndarray]:
        """``goal`` with the tip of the one arm of ``space`` straight up from
        it by each of ``rises`` (m), where the arm gets there."""
        (arm,) = space.arms
        kin = self._kin
        goal = np.asarray(goal, dtype=np.float64)
        own = self.indices(arm)
        position, rotation = kin.tip(goal, arm)
        out = []
        for rise in rises:
            up = kin.solve(goal, arm, (position + (0.0, 0.0, rise), rotation))
            if up.position_error <= REACH_POS_TOLERANCE_M:
                q = goal.copy()
                q[own] = np.asarray(up.q, np.float64)[own]
                out.append(q)
        return out

    # -- going to rest ---------------------------------------------------------

    def without_strays(
        self, obstacles: Obstacles, goal: np.ndarray, arms: list[Arm]
    ) -> tuple[Obstacles, np.ndarray]:
        """``obstacles`` less the arms' own trace where they hang at rest
        (``goal``): the few cells floating free of everything else there
        (:func:`~.ways.strays`), and those points. Only a trace that keeps
        the arm from its rest pose, closer than
        :data:`~almond_axol.kinematics.arm_ik.OBSTACLE_MARGIN_M` to it: the
        arm goes down to rest clear of any other.
        Place the lift and the fingers first."""
        kin = self._kin
        goal = np.asarray(goal, dtype=np.float64)
        near = np.zeros(len(obstacles), dtype=bool)
        for arm in arms:
            a, b, radius, _hand = kin.capsules(goal[self.indices(arm)], arm)
            within = OBSTACLE_MARGIN_M + obstacles.radius
            near[points_near_capsules(obstacles, a, b, radius, within)] = True
        stray = strays(obstacles, near)
        return obstacles.subset(~stray), obstacles.points[stray]

    def hanging(
        self,
        q_now: np.ndarray,
        goal: np.ndarray,
        arm: Arm,
        obstacles: Obstacles,
    ) -> np.ndarray | None:
        """``arm`` a little above its rest pose (``goal``), clear of
        ``obstacles``: where it goes when something is in the way of rest
        itself. None when it isn't clear there either."""
        scene = self.obstacles_for(obstacles, q_now, [])
        space = MoveSpace(self._kin, q_now, [arm], scene)
        for q in self._raised(space, goal, _HANG_M):
            if space.clear(q)[0]:
                return q
        return None

    def in_the_way(
        self,
        q_now: np.ndarray,
        goal: np.ndarray,
        arms: list[Arm],
        obstacles: Obstacles,
    ) -> Fault | None:
        """What stops a move of ``arms`` from ``q_now`` to ``goal``: what is
        too close to the goal, else the first thing on the straight way
        there. Place the lift and the fingers first."""
        tips = self.tips(goal)
        scene = self.obstacles_for(
            obstacles, q_now, [tips[0 if arm == "left" else 1] for arm in arms]
        )
        space = MoveSpace(self._kin, q_now, arms, scene)
        goal = np.asarray(goal, dtype=np.float64)
        q_now = np.asarray(q_now, dtype=np.float64)
        line = q_now + (goal - q_now) * np.linspace(0.0, 1.0, 61)[1:, None]
        return space.fault(goal) or space.fault(line)

    def _retreat(
        self, q_now: np.ndarray, arms: list[Arm], scene: Obstacles
    ) -> list[np.ndarray]:
        """The way straight up out of a place, before a move away from it:
        joint configurations :data:`_RETREAT_STEP_M` apart, each arm's
        gripper rising as it is turned now, the last with its hand
        :data:`_RETREAT_NEAR_M` clear of what is under it in ``scene`` (or
        as high as the arm gets, at most :data:`_RETREAT_MAX_M`). Empty
        when no hand is that near something under it, or none can rise.

        Each step keeps every part of the arm as far from the scene as it
        starts (IK with the obstacles), so a hand inside a box comes up
        along its walls and not through them.
        """
        kin = self._kin
        q = np.asarray(q_now, dtype=np.float64).copy()
        # What is under each hand: the scene no higher than the hand's top,
        # below the hand seen from above.
        under: dict[Arm, Obstacles | None] = {}
        flat = scene.points[:, :2]
        for arm in arms:
            under[arm] = None
            a, b, radius, hand = kin.capsules(q[self.indices(arm)], arm)
            if not hand.any():
                continue
            top = float(max(a[hand, 2].max(), b[hand, 2].max()))
            below = np.zeros(len(flat), dtype=bool)
            for k in np.flatnonzero(hand):
                ab = b[k, :2] - a[k, :2]
                rel = flat - a[k, :2]
                t = np.clip(rel @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
                off = np.linalg.norm(rel - t[:, None] * ab, axis=1)
                below |= off <= radius[k] + _RETREAT_SIDE_M
            below &= scene.points[:, 2] <= top
            if below.any():
                under[arm] = Obstacles(
                    scene.points[below], radius=scene.radius, margin=scene.margin
                )

        def near(config: np.ndarray, arm: Arm) -> float:
            """How close ``arm``'s hand is to what is under it."""
            below = under[arm]
            if below is None:
                return math.inf
            _a, _b, _radius, hand = kin.capsules(config[self.indices(arm)], arm)
            gaps = kin.capsule_clearances(config, arm, below)[hand]
            return float(gaps.min(initial=math.inf))

        rising = [arm for arm in arms if near(q, arm) < _RETREAT_NEAR_M]
        if not rising:
            return []
        start = {arm: kin.tip(q, arm) for arm in rising}
        out: list[np.ndarray] = []
        steps = round(_RETREAT_MAX_M / _RETREAT_STEP_M)
        for k in range(1, steps + 1):
            step = q.copy()
            moved = False
            for arm in rising:
                if near(q, arm) >= _RETREAT_NEAR_M:
                    continue
                position, rotation = start[arm]
                target = (position + (0.0, 0.0, k * _RETREAT_STEP_M), rotation)
                up = kin.solve(step, arm, target, obstacles=scene)
                # As far as the arm reaches: a step that falls short of
                # straight up, or turns the gripper, ends the rise.
                if (
                    up.position_error > _HELD_OFF_M
                    or up.orientation_error > 2.0 * REACH_ORI_TOLERANCE_RAD
                ):
                    continue
                own = self.indices(arm)
                step[own] = np.asarray(up.q, dtype=np.float64)[own]
                moved = True
            if not moved or not kin.keeps_clear(q, step, scene, step=_CHECK_STEP_RAD):
                break
            out.append(step)
            q = step
        return out

    def _build(
        self,
        points: list[np.ndarray],
        scenes: list[Obstacles | None],
        goal: np.ndarray,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        partial: bool = False,
    ) -> list[np.ndarray] | None:
        """The trajectory along the way through ``points``, each leg kept
        clear of its one of ``scenes``, timed as one move that rounds its
        corners (:meth:`_timed`). None when it stops short of ``goal``,
        unless ``partial``."""
        legs: list[tuple[np.ndarray, list[np.ndarray]]] = []
        start = points[0]
        for end, scene in zip(points[1:], scenes, strict=True):
            coarse = self._way(
                start,
                end,
                speed=speed,
                rate=rate / _BUILD_EVERY,
                min_duration=min_duration / (len(points) - 1),
                obstacles=scene,
            )
            if not coarse or float(np.max(np.abs(coarse[-1] - end))) > 1e-4:
                if not partial:
                    return None
                legs.append((start, coarse or [np.asarray(start, np.float32)]))
                break
            legs.append((start, coarse))
            start = end
        trajectory = self._timed(
            legs, scenes[: len(legs)], speed=speed, rate=rate, min_duration=min_duration
        )
        arrived = float(np.max(np.abs(trajectory[-1] - goal))) <= 1e-4
        return trajectory if arrived or partial else None

    def _route(
        self,
        q_now: np.ndarray,
        goal: np.ndarray,
        arms: list[Arm],
        scene: Obstacles | None,
        *,
        speed: float,
        rate: float,
        min_duration: float,
        space: MoveSpace | None = None,
        settle: Obstacles | None = None,
        check: Callable[[list[np.ndarray]], str | None] | None = None,
        budget: Budget = NO_LIMIT,
        partial: bool = True,
        round_first: bool = False,
    ) -> tuple[list[np.ndarray], bool]:
        """The trajectory from ``q_now`` to ``goal``, and whether it gets
        there (and passes ``check``, which says what is wrong with a
        trajectory).

        Without obstacles: straight there (:meth:`joint_trajectory`).
        With them (``space``: what the move may pass through), straight
        there when that line is clear (a quick check), else up over them
        (:meth:`_detours`): the route with the least joint motion whose
        straight segments are all clear. One arm that has no way over then
        looks for a way round them (:func:`~.ways.roadmap_way`), or before
        that with ``round_first``, which also keeps the gripper from
        swinging out wide. Only the chosen route's way is built (:meth:`_build`). If no route is clear, or
        each one's way still stops short, the straight way goes as far as
        it can (``partial``), or there is no trajectory.

        ``settle``: the obstacles for the last leg of a route up and over,
        from above the goal down to it (the same scene with the margin the
        goal itself can keep, see :meth:`route_to`).
        """
        timing = {"speed": speed, "rate": rate, "min_duration": min_duration}
        if scene is None or space is None:
            path = self.joint_trajectory(q_now, goal, **timing)
            return path, float(np.max(np.abs(path[-1] - goal))) <= 1e-4
        q_now = np.asarray(q_now, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        down = (
            None if settle is None else MoveSpace(self._kin, space.start, arms, settle)
        )

        def around(points: list[np.ndarray]) -> list[Obstacles | None]:
            """Each leg's obstacles: ``settle`` for the last of a route
            up and over."""
            scenes: list[Obstacles | None] = [scene] * (len(points) - 1)
            if settle is not None and len(points) > 2:
                scenes[-1] = settle
            return scenes

        def clear(points: list[np.ndarray]) -> bool:
            if down is None or len(points) == 2:
                return space.goes_through(points)
            last = [(points[-2], points[-1])]
            return bool(down.joins(last).all()) and space.goes_through(points[:-1])

        def finish(points: list[np.ndarray]) -> list[np.ndarray] | None:
            path = self._build(points, around(points), goal, **timing)
            return path if path is None or check is None or not check(path) else None

        straight = clear([q_now, goal])
        wide = math.inf
        if straight and len(arms) == 1:
            wide = swing(space, [q_now, goal], arms[0])
        if straight and (not round_first or len(arms) > 1 or wide <= SWING_M):
            path = finish([q_now, goal])
            if path is not None:
                return path, True

        def way_round() -> list[np.ndarray] | None:
            """Over them or round them: to the goal, or to above it when
            only its last leg may come as close as the goal is."""
            if len(arms) != 1 or budget.over:
                return None
            ends, tail = [goal], []
            if down is not None:
                above = self._raised(space, goal, RISES_M)
                good = down.joins([(a, goal) for a in above])
                ends = [a for a, ok in zip(above, good, strict=True) if ok]
                tail = [goal]
            ends = [e for e in ends if space.clear(e)[0]]
            found = roadmap_way(space, ends, budget=budget) if ends else None
            if found is None or swing(space, found[0], arms[0]) >= wide:
                return None
            return finish([*found[0], *tail])

        if round_first:
            path = way_round()
            if path is None and straight:
                path = finish([q_now, goal])
            if path is not None:
                return path, True
        # Up over them: the clear route with the least joint motion. A route
        # whose way still stops short (the body, or a bend the quick check
        # missed) gives way to the next, a few times.
        built = 0
        over = round_first and len(arms) == 1  # looked for already
        for options in () if over else self._detours(q_now, goal, arms, scene):
            if budget.over:
                break
            for route in sorted(options, key=travel):
                if not clear(route):
                    continue
                path = finish(route)
                if path is not None:
                    return path, True
                built += 1
                if built >= _ROUTE_TRIES:
                    break
            if built >= _ROUTE_TRIES:
                break
        if not round_first:
            path = way_round()
            if path is not None:
                return path, True
        if not partial:
            return [], False
        # Nothing clear: go straight, as far as the obstacles let it.
        line = [q_now, goal]
        path = self._build(line, around(line), goal, partial=True, **timing)
        assert path is not None
        return path, False

    def _detours(
        self,
        q_now: np.ndarray,
        goal: np.ndarray,
        arms: list[Arm],
        scene: Obstacles,
    ) -> Iterator[list[list[np.ndarray]]]:
        """Routes up over the obstacles between the grippers and their
        targets, as joint configurations from ``q_now`` to ``goal``.

        Each moving arm's tip passes at a height above the highest obstacle
        between where it is and its target (seen from above). For each
        height (:data:`RISES_M`, lowest first), the options are to
        rise there above the target and come down to it, or first to rise
        where the tip is (or a quarter of the way along) and cross over:
        straight in joint space, or through waypoints that keep the tips at
        that height (:data:`_DETOUR_CROSS_STEPS`).
        """
        kin = self._kin
        tips = {arm: (kin.tip(q_now, arm), kin.tip(goal, arm)) for arm in arms}
        tops = {
            arm: corridor_top(scene.points, start[0], end[0])
            for arm, (start, end) in tips.items()
        }
        steps = range(1, _DETOUR_CROSS_STEPS + 1)
        for rise in RISES_M:
            above_goal = goal.copy()
            rises = {share: q_now.copy() for share in _DETOUR_SHARES}
            heights = {}
            for arm in arms:
                (start_p, _), (end_p, end_r) = tips[arm]
                height = max(start_p[2], end_p[2], tops[arm] + rise)
                heights[arm] = height
                own = self.indices(arm)
                # Straight up from the target: a small move, kept clear.
                over = kin.solve(
                    above_goal,
                    arm,
                    (np.array([end_p[0], end_p[1], height]), end_r),
                    obstacles=scene,
                )
                above_goal[own] = over.q[own]
                for share, q in rises.items():
                    xy = start_p[:2] + share * (end_p[:2] - start_p[:2])
                    up = kin.solve(q, arm, (np.array([*xy, height]), end_r))
                    q[own] = up.q[own]
            yield [
                [q_now, above_goal, goal],
                *([q_now, q, above_goal, goal] for q in rises.values()),
            ]
            # Across at that height, each waypoint solved from the one
            # before so the arm keeps its shape.
            crossings = {
                share: [q_now.copy() for _ in steps] for share in _DETOUR_SHARES
            }
            for arm in arms:
                (start_p, _), (end_p, end_r) = tips[arm]
                own = self.indices(arm)
                for share, q in rises.items():
                    xy = start_p[:2] + share * (end_p[:2] - start_p[:2])
                    seed = q
                    for k, w in zip(steps, crossings[share]):
                        f = k / (_DETOUR_CROSS_STEPS + 1)
                        at = xy + f * (end_p[:2] - xy)
                        step = kin.solve(
                            seed,
                            arm,
                            (np.array([*at, heights[arm]]), end_r),
                            obstacles=scene,
                        )
                        w[own] = step.q[own]
                        seed = w
            yield [
                [q_now, rises[share], *crossings[share], above_goal, goal]
                for share in _DETOUR_SHARES
            ]


def _pose32(pose: Pose) -> Pose:
    return (
        np.asarray(pose[0], dtype=np.float32),
        np.asarray(pose[1], dtype=np.float32),
    )


def out_of_reach(arm: Arm, closest: IkSolution) -> str:
    """Why a pose no posture of ``arm`` reaches is refused."""
    off = closest.position_error * 100.0
    how = (
        f" It gets within {off:.0f} cm."
        if off >= 1.0
        else " It gets there only with the gripper turned another way."
    )
    return f"The {arm} arm can't reach that from here.{how}"


def pose_blocked(arm: Arm, fault: Fault) -> str:
    """Why a pose ``arm`` reaches, but not clear of the scene, is refused."""
    if fault.kind == "under":
        return (
            f"The {arm} {fault.part} would have to go under something at "
            f"{fault.where()} to reach that."
        )
    return (
        f"At that target the {arm} {fault.part} would be too close to something "
        f"the cameras see at {fault.where()}."
    )


def way_blocked(arm: Arm, fault: Fault | None) -> str:
    """Why a clear pose with no clear way there is refused."""
    if fault is None:
        return f"The {arm} arm found no clear way to that target."
    return (
        f"The {arm} arm found no clear way to that target. Something the "
        f"cameras see at {fault.where()} is in the way of the {fault.part}."
    )
