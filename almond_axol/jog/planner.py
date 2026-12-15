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
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..kinematics.arm_ik import (
    OBSTACLE_HAND_TARGET_M,
    OBSTACLE_SELF_M,
    OBSTACLE_TARGET_M,
    ArmKinematics,
    Obstacles,
    rotation_angle,
)
from ..kinematics.timing import BLEND_RAD, limits_for, retime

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
# within _DETOUR_CORRIDOR_M of the line from each tip to its target, seen
# from above (each height in turn), rising first where they are or this
# share of the way along.
_DETOUR_RISES_M = (0.08, 0.12, 0.2)
_DETOUR_CORRIDOR_M = 0.15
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
# An arm part is under a surface when scene points lie over its axis,
# within _UNDER_XY_M of it seen from above (so a wall beside the part
# doesn't count) and up to its radius plus _UNDER_Z_M higher. The cameras see a table's top, not its edge or the
# frame below it, so a move may not take a part under a surface it didn't
# start under, except near its target.
_UNDER_XY_M = 0.03
_UNDER_Z_M = 0.15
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
PATH_WANDERS = (
    "The only way there is a long detour, so the target is out of reach from "
    "here. Move the target closer."
)

# Reaching further (JogPlanner.reach): the lift heights tried (fractions of
# travel), the base moves tried (m, torso frame: +x forward, +y left), the
# cost of each metre of base move against a metre of lift, and how many
# candidates get a full plan before giving up.
_REACH_LIFTS = tuple(round(v, 2) for v in np.linspace(0.0, 1.0, 11))
_REACH_XS = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
_REACH_YS = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
_REACH_BASE_COST = 2.0
_REACH_PLANS = 8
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


@dataclass
class ArmMove:
    """One arm's part of a plan: its target, where it ends and its tip's path."""

    target: Pose
    solution: IkSolution
    path: list[np.ndarray]
    blocked: bool = False
    """Obstacles stopped this arm short of where it could otherwise reach."""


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
    ) -> IkSolution:
        """Closest reachable configuration putting ``arm``'s tip at ``target``.

        Solves from ``seed`` (the last preview's solution, so what the page
        showed is what gets planned) when given, else from ``q_now``. A seed
        that ends short of the target is checked against a fresh solve from
        ``q_now``, and the closer one wins. The other arm stays at ``q_now``.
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
        """
        free = self.solve(q_now, arm, target, lift_raised, seed=seed, grip=grip)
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
    ) -> JogPlan:
        """IK for each arm's target, then one collision-aware trajectory
        that moves them together.

        The arms are solved in turn, each against the other's solution, so
        the goal pose is clear between them. Joints of an arm without a
        target hold still. With ``obstacles`` (as they are: this prepares
        them with :meth:`obstacles_for`) the goal and the path keep clear of
        them too: when the straight path runs into them, the arms go up over
        them (see :meth:`_detours`). Each arm they stop short is marked
        ``blocked``.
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
            )
            own = self.indices(arm)
            goal[own] = solutions[arm].q[own]
        trajectory = self._route(
            q_now,
            goal,
            list(poses),
            scene,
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
        picks = np.unique(
            np.linspace(0, len(trajectory) - 1, min(_PATH_POINTS, len(trajectory)))
            .round()
            .astype(int)
        )
        tips = [self.tips(trajectory[i]) for i in picks]
        problem = None
        if scene is not None:
            problem = self.wanders(trajectory, list(targets)) or self.path_problem(
                trajectory, list(targets), obstacles, lift_raised=lift_raised, grip=grip
            )
            if problem is not None:
                _logger.info("plan refused: %s", problem)
        moves = {
            arm: ArmMove(
                target=poses[arm],
                solution=solutions[arm],
                path=[t[0 if arm == "left" else 1][0] for t in tips],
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
            floors = np.minimum(
                scene.margin, kin.capsule_clearances(traj[0], arm, scene)
            )
            under0 = self._under(flat, scene.points, traj[0], arm)
            for i in picks:
                q = traj[i]
                a, b, _r, _hand = kin.capsules(q[self.indices(arm)], arm)
                # The parts near where the move ends may ignore the points
                # around it; every other part keeps clear of them too.
                in_zone = _segment_distance(end_tip, a, b) <= zone
                gaps = kin.capsule_clearances(q, arm, scene)
                if in_zone.any():
                    near_gaps = (
                        kin.capsule_clearances(q, arm, end_scene)
                        if len(end_scene)
                        else np.full(len(gaps), math.inf)
                    )
                    gaps = np.where(in_zone, near_gaps, gaps)
                if np.any(gaps < floors - _PATH_SLACK_M):
                    return PATH_TOO_CLOSE
                if np.any(self._under(flat, scene.points, q, arm) & ~under0 & ~in_zone):
                    return PATH_UNDER
        return None

    def _under(
        self, flat: Any, points: np.ndarray, q: np.ndarray, arm: Arm
    ) -> np.ndarray:
        """Which of ``arm``'s capsules have scene points over them at ``q``
        (see :data:`_UNDER_XY_M`)."""
        a, b, radius, _hand = self._kin.capsules(
            np.asarray(q, dtype=np.float64)[self.indices(arm)], arm
        )
        out = np.zeros(len(radius), dtype=bool)
        for t in (0.0, 0.5, 1.0):
            p = a + (b - a) * t
            for k, near in enumerate(flat.query_ball_point(p[:, :2], _UNDER_XY_M)):
                if out[k] or not near:
                    continue
                above = points[near]
                dz = above[:, 2] - p[k, 2]
                out[k] = bool(np.any((dz > 0.0) & (dz <= radius[k] + _UNDER_Z_M)))
        return out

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
        the moved robot reaches it, around the scene.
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
        try:
            for _cost, lift, shift in candidates:
                moved = (position - shift, rotation)
                # The arm alone, no scene: cheap, and most candidates end here.
                if not self.solve(q_now, arm, moved, lift, grip=grip).reached:
                    continue
                if obstacles is not None and len(obstacles):
                    if not self._body_clear(
                        obstacles, ghost, lift, shift, floor, base_box
                    ):
                        continue
                    if not self._arms_clear(q_now, obstacles, now, lift, shift, grip):
                        continue
                    scene = Obstacles(
                        obstacles.points - shift,
                        radius=obstacles.radius,
                        margin=obstacles.margin,
                        target_m=obstacles.target_m,
                    )
                else:
                    scene = None
                planned += 1
                plan = self.plan_arms(
                    q_now,
                    {arm: (moved[0].astype(np.float32), moved[1].astype(np.float32))},
                    speed=speed,
                    rate=rate,
                    min_duration=min_duration,
                    lift_raised=lift,
                    grip=grip,
                    obstacles=scene,
                )
                move = plan.moves[arm]
                if move.solution.reached and not move.blocked:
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
        """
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
        trajectory = trajectory + self._route(
            start, goal, arms, scene, settle=settle, **timing
        )
        for q in trajectory:
            q[held] = q_now[held]
        return trajectory, scene is not None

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
        settle: Obstacles | None = None,
    ) -> list[np.ndarray]:
        """The trajectory from ``q_now`` to ``goal``.

        Without obstacles: straight there (:meth:`joint_trajectory`).
        With them, straight there when that line is clear of them (a quick
        check), else up over them (:meth:`_detours`): the route with the
        least joint motion whose straight segments are all clear. Only the
        chosen route's way is built (at a lower rate), then timed as one
        move that rounds its corners (:meth:`_timed`). If no route is
        clear, or its way still stops short, the straight way goes as far
        as it can.

        ``settle``: the obstacles for the last leg of a route up and over,
        from above the goal down to it (the same scene with the margin the
        goal itself can keep, see :meth:`route_to`).
        """
        if scene is None:
            return self.joint_trajectory(
                q_now, goal, speed=speed, rate=rate, min_duration=min_duration
            )
        kin = self._kin
        q_now = np.asarray(q_now, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)

        def around(points: list[np.ndarray]) -> list[Obstacles | None]:
            """Each leg's obstacles: ``settle`` for the last of a route
            up and over."""
            scenes: list[Obstacles | None] = [scene] * (len(points) - 1)
            if settle is not None and len(points) > 2:
                scenes[-1] = settle
            return scenes

        def build(points: list[np.ndarray]) -> list[np.ndarray]:
            legs: list[tuple[np.ndarray, list[np.ndarray]]] = []
            scenes = around(points)
            start = points[0]
            for end, leg_scene in zip(points[1:], scenes, strict=True):
                coarse = self._way(
                    start,
                    end,
                    speed=speed,
                    rate=rate / _BUILD_EVERY,
                    min_duration=min_duration / (len(points) - 1),
                    obstacles=leg_scene,
                )
                legs.append((start, coarse))
                if float(np.max(np.abs(coarse[-1] - end))) > 1e-4:
                    break
                start = end
            return self._timed(
                legs,
                scenes[: len(legs)],
                speed=speed,
                rate=rate,
                min_duration=min_duration,
            )

        def arrives(path: list[np.ndarray]) -> bool:
            return float(np.max(np.abs(path[-1] - goal))) <= 1e-4

        def clear(points: list[np.ndarray]) -> bool:
            return all(
                kin.keeps_clear(a, b, leg_scene, step=_CHECK_STEP_RAD)
                for a, b, leg_scene in zip(
                    points[:-1], points[1:], around(points), strict=True
                )
            )

        def span(route: list[np.ndarray]) -> float:
            return sum(float(np.max(np.abs(b - a))) for a, b in zip(route, route[1:]))

        if clear([q_now, goal]):
            path = build([q_now, goal])
            if arrives(path):
                return path
        # Up over them: the clear route with the least joint motion. A route
        # whose way still stops short (the body, or a bend the quick check
        # missed) gives way to the next, a few times.
        built = 0
        for options in self._detours(q_now, goal, arms, scene):
            for route in sorted(options, key=span):
                if not clear(route):
                    continue
                path = build(route)
                if arrives(path):
                    return path
                built += 1
                if built >= _ROUTE_TRIES:
                    break
            if built >= _ROUTE_TRIES:
                break
        # Nothing clear: go straight, as far as the obstacles let it.
        return build([q_now, goal])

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
        height (:data:`_DETOUR_RISES_M`, lowest first), the options are to
        rise there above the target and come down to it, or first to rise
        where the tip is (or a quarter of the way along) and cross over:
        straight in joint space, or through waypoints that keep the tips at
        that height (:data:`_DETOUR_CROSS_STEPS`).
        """
        kin = self._kin
        tips = {arm: (kin.tip(q_now, arm), kin.tip(goal, arm)) for arm in arms}
        tops = {
            arm: _corridor_top(scene.points, start[0], end[0])
            for arm, (start, end) in tips.items()
        }
        steps = range(1, _DETOUR_CROSS_STEPS + 1)
        for rise in _DETOUR_RISES_M:
            above_goal = goal.copy()
            rises = {share: q_now.copy() for share in _DETOUR_SHARES}
            crossings = {
                share: [q_now.copy() for _ in steps] for share in _DETOUR_SHARES
            }
            for arm in arms:
                (start_p, _), (end_p, end_r) = tips[arm]
                height = max(start_p[2], end_p[2], tops[arm] + rise)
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
                    # Across at that height, each waypoint solved from the
                    # one before so the arm keeps its shape.
                    seed = q
                    for k, w in zip(steps, crossings[share]):
                        f = k / (_DETOUR_CROSS_STEPS + 1)
                        at = xy + f * (end_p[:2] - xy)
                        step = kin.solve(
                            seed, arm, (np.array([*at, height]), end_r), obstacles=scene
                        )
                        w[own] = step.q[own]
                        seed = w
            yield [
                [q_now, above_goal, goal],
                *([q_now, q, above_goal, goal] for q in rises.values()),
                *(
                    [q_now, rises[share], *crossings[share], above_goal, goal]
                    for share in _DETOUR_SHARES
                ),
            ]


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from point ``p`` to each segment ``a[i]``-``b[i]``."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(a + t[:, None] * ab - p, axis=1)


def _corridor_top(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """The highest of ``points`` within :data:`_DETOUR_CORRIDOR_M` (across)
    of the line from ``start`` to ``end`` seen from above (-inf for none)."""
    a = np.asarray(start, dtype=np.float64)[:2]
    ab = np.asarray(end, dtype=np.float64)[:2] - a
    rel = points[:, :2] - a
    t = np.clip((rel * ab).sum(1) / max(float((ab * ab).sum()), 1e-12), 0.0, 1.0)
    off = rel - t[:, None] * ab
    near = (off * off).sum(1) <= _DETOUR_CORRIDOR_M**2
    return float(points[near, 2].max()) if near.any() else -math.inf
