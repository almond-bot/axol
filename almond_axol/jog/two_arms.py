"""Two arms working at once: what a caller asks :class:`JogController` for.

The controller's own ``execute`` runs one move at a time. These run one per
arm, kept apart by :mod:`~almond_axol.jog.lanes`:

- :meth:`TwoArmMoves.plan_both` and :meth:`~TwoArmMoves.execute_both`: both
  arms to their own targets, starting together.
- :meth:`TwoArmMoves.plan_beside` and :meth:`~TwoArmMoves.execute_beside`:
  one arm, whatever the other is doing: standing still, on its way, going in
  on an object or closing its jaws. A move the other arm started with
  ``execute`` counts too.
- :meth:`TwoArmMoves.reserve`: space for one gripper at a time.
- :meth:`TwoArmMoves.move_result` and :meth:`~TwoArmMoves.wait_move`: how a
  move ended, by its id.

Two threads, one per arm, each look like this::

    with session.reserve("left", over_box, 0.15, name="white box"):
        plan = session.plan_beside("left", position, quaternion,
                                   obstacles=scene)
        if plan["problem"] is None:
            move = session.execute_beside(plan["id"])
            result = session.wait_move(move["id"])

Where the arms would come within :data:`~.lanes.TWO_ARM_M` of each other, one
slows to a stop on its path and goes on once the other is past. Neither
leaves the path it was planned on.

**Stopping.** ``cancel`` (the page's Stop, a contact on the way, the
headset taking over, the motors going off) stops both arms.
:meth:`TwoArmMoves.cancel_arm` stops one: a move that was meant to touch ends
that way, and the other arm goes on. A control loop that falls behind by more
than :data:`LATE_TICK_S` stops both.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..kinematics.arm_ik import Obstacles
from ..kinematics.timing import limits_for
from .lanes import (
    OTHER,
    START_SLACK_M,
    STOP_EARLY_S,
    TWO_ARM_LEAST_M,
    TWO_ARM_M,
    Agreement,
    Crossing,
    Gate,
    Lane,
    Zone,
    agree,
    gripper_in_zone,
    stop_time,
    zone_gate,
)
from .planner import Arm, JogPlan, Pose, next_move_id

if TYPE_CHECKING:
    from .planner import JogPlanner

_logger = logging.getLogger(__name__)

SIDES: tuple[Arm, Arm] = ("left", "right")
# The control loop ticks every 8 ms or so. A gap this long (s) while both arms
# move means its clock can't be trusted: both stop.
LATE_TICK_S = 0.15
# The longest plan_both looks for both ways (s).
BOTH_BUDGET_S = 2.5
# How many moves' results are kept.
RESULTS_KEPT = 32
# How often a wait looks again (s), and how long reserve waits by default.
POLL_S = 0.02
RESERVE_TIMEOUT_S = 60.0
# How far ahead (s) an agreement with a running move is made, so it still
# holds when it is put in place.
AHEAD_S = 0.1

STOPPED = "stopped"
TOO_CLOSE = "The arms came too close to each other, so both stopped."
LATE = "The control loop fell behind with both arms moving, so both stopped."

_zone_ids = itertools.count(1)


class Reservation:
    """Space one gripper has to itself until :meth:`release` (or the end of
    the ``with`` block)."""

    def __init__(self, owner: TwoArmMoves, zone: Zone) -> None:
        self._owner = owner
        self.zone = zone

    def release(self) -> None:
        self._owner._free_zone(self.zone.id)

    def __enter__(self) -> Reservation:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class TwoArmMoves:
    """The part of :class:`JogController` that runs a move per arm. It uses
    the controller's lock, command and planner (see there)."""

    def _init_two_arms(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._lanes: dict[str, Lane] = {}
        self._crossing: Crossing | None = None
        self._zones: dict[int, Zone] = {}
        self._beside_plans: dict[str, tuple[JogPlan, dict[Arm, float]]] = {}
        self._both_plans: dict[int, dict[str, Any]] = {}
        self._results: dict[int, dict[str, Any]] = {}
        self._tick_clock = clock
        self._ticked_at: float | None = None

    @property
    def two_moves(self) -> bool:
        """Whether the arms are moving on a move of their own each (one of
        them may have none now), rather than one move for the robot."""
        return bool(self._lanes)

    # -- planning --------------------------------------------------------------

    def plan_beside(
        self,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        """Plan a move of ``arm`` while the other arm does what it does, as
        :meth:`JogController.plan_reaching` plans it. The other arm counts
        as standing where its move ends. Blocking: run off the event loop.
        :meth:`execute_beside` runs it."""
        from .controller import JogError, _pose_from_request

        side = self._side(arm)
        openings = self._openings(grips)
        pose = _pose_from_request(position, quaternion)
        planner = self._require_planner()
        with self._planning:
            with self._lock:
                self._require_free(side)
                q_live = self._live_q_locked()
                end = self._end_locked(OTHER[side])
            q_plan = q_live.copy()
            if end is not None:
                q_plan[planner.indices(OTHER[side])] = end
            plan, relaxed = self._plan_one(
                planner, side, pose, q_live, q_plan, openings, obstacles, turn
            )
            with self._lock:
                self._beside_plans[side] = (plan, openings)
                self._last_plan = plan
            out = self._plan_dict(plan, planner)
        if relaxed is not None:
            out["relaxed"] = relaxed
        if out["problem"] is None and not out["reachable"]:
            raise JogError("The arm can't reach that from here.")
        return out

    def _plan_one(
        self,
        planner: JogPlanner,
        arm: Arm,
        pose: Pose,
        q_live: np.ndarray,
        q_plan: np.ndarray,
        openings: dict[Arm, float],
        obstacles: Obstacles | None,
        turn: bool,
        seconds: float | None = None,
    ) -> tuple[JogPlan, dict[str, Any] | None]:
        """``arm``'s plan from where the arms are (``q_live``) with the
        other arm taken to stand as in ``q_plan``."""
        grip = (
            max(self._grip[0], openings.get("left", 0.0)),
            max(self._grip[1], openings.get("right", 0.0)),
        )
        scene = obstacles
        if isinstance(scene, Obstacles) and len(scene):
            # The arms' own outline in the scene is where they are now, not
            # where the other one will be: what stands there is real.
            kin = planner.kinematics
            kin.set_lift(self.lift_raised())
            kin.set_gripper(*grip)
            live = kin.scene_obstacles(scene, np.asarray(q_live, np.float64))
            scene = None
            if live is not None:
                scene = Obstacles(
                    live.points,
                    radius=live.radius,
                    margin=live.margin,
                    target_m=obstacles.target_m,
                    solid=np.ones(len(live), dtype=bool),
                )
        plan, relaxed, _other = self._plan_ways(
            planner, arm, pose, q_plan, grip, scene,
            turn=turn, picking=False, other_too=False, seconds=seconds,
        )  # fmt: skip
        return plan, relaxed

    def plan_both(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        """Plan both arms to their own targets (``{"left": (position,
        quaternion), "right": ...}``), each on its own path and clock.
        Blocking: run off the event loop. :meth:`execute_both` runs it.

        The answer has each arm's plan under ``arms``, ``duration`` (both
        there), ``waits`` (how long each holds still on the way, s) and
        ``order``: ``"together"``, or ``"left first"`` / ``"right first"``
        when the other arm only starts once that one is there. ``problem``
        says which arm can't get there and why, or that the two targets are
        too close together.
        """
        from .controller import JogError, _pose_from_request

        if set(targets) != set(SIDES):
            raise JogError("Give a target for the left arm and the right arm.")
        openings = self._openings(grips)
        poses = {arm: _pose_from_request(*targets[arm]) for arm in SIDES}
        planner = self._require_planner()
        with self._planning:
            with self._lock:
                for arm in SIDES:
                    self._require_free(arm)
                q_now = self._live_q_locked()
            until = time.monotonic() + BOTH_BUDGET_S
            problem = None
            best: dict[str, Any] | None = None
            for first in SIDES:
                second = OTHER[first]
                plans: dict[str, JogPlan] = {}
                relaxed: dict[str, Any] = {}
                q_plan = q_now.copy()
                for k, arm in enumerate((first, second)):
                    left = max(0.2, until - time.monotonic())
                    plans[arm], relaxed[arm] = self._plan_one(
                        planner, arm, poses[arm], q_now, q_plan, openings,
                        obstacles, turn, seconds=left / (2 - k),
                    )  # fmt: skip
                    if plans[arm].problem is not None:
                        # What the first arm alone can't do is the answer;
                        # the second may only be in the first one's way.
                        if k == 0 or problem is None:
                            problem = plans[arm].problem
                        break
                    own = planner.indices(arm)
                    q_plan[own] = np.asarray(plans[arm].trajectory[-1])[own]
                if len(plans) < 2 or plans[second].problem is not None:
                    if time.monotonic() > until:
                        break
                    continue
                got = self._settle(planner, plans, first)
                got["relaxed"] = relaxed
                if best is None or got["duration"] < best["duration"]:
                    best = got
                if best["order"] == "together" or time.monotonic() > until:
                    break
            if best is None:
                return {"id": None, "problem": problem, "arms": {}}
            move = next_move_id()
            best["openings"] = openings
            with self._lock:
                self._both_plans = {move: best}
            arms = {}
            for arm in SIDES:
                arms[arm] = self._plan_dict(best["plans"][arm], planner)
                if best["relaxed"][arm] is not None:
                    arms[arm]["relaxed"] = best["relaxed"][arm]
        return {
            "id": move,
            "problem": None,
            "arms": arms,
            "duration": best["duration"],
            "waits": best["waits"],
            "order": best["order"],
        }

    def _settle(
        self, planner: JogPlanner, plans: dict[str, JogPlan], first: str
    ) -> dict[str, Any]:
        """Both ``plans`` (``first``'s was made with the other arm at its
        start, the other's with ``first`` at its end) as lanes with gates:
        together when they can, else one after the other."""
        lanes = {arm: self._lane(plans[arm], arm) for arm in SIDES}
        crossing, margin = self._cross(planner, lanes)
        found: Agreement | None = None
        if margin >= TWO_ARM_LEAST_M:
            found = agree(lanes, crossing, first=first, alongside=OTHER[first])
            if found is not None and not all(map(math.isfinite, found.finish.values())):
                found = None
        ends = {arm: lane.end for arm, lane in lanes.items()}
        after = ends[first] + ends[OTHER[first]]
        if found is None or max(found.finish.values()) >= after:
            # Each path is clear of the other arm where it then stands, so
            # one after the other is as safe as one arm alone.
            gates = {
                first: [],
                OTHER[first]: [Gate(at=0.0, past=ends[first] - 1e-6, ends=True)],
            }
            return {
                "plans": plans, "lanes": lanes, "gates": gates, "crossing": None,
                "duration": after, "order": f"{first} first",
                "waits": {first: 0.0, OTHER[first]: ends[first]},
            }  # fmt: skip
        return {
            "plans": plans, "lanes": lanes, "gates": found.gates,
            "crossing": crossing, "duration": max(found.finish.values()),
            "order": "together", "waits": found.waits,
        }  # fmt: skip

    # -- running ----------------------------------------------------------------

    def execute_both(
        self, plan_id: int, *, speed: dict[str, float] | None = None
    ) -> dict[str, Any]:
        """Start both arms on :meth:`plan_both`'s plan. ``speed`` plays an
        arm's move slower (below 1), for one that may touch something. The
        answer has each arm's move id (``left``, ``right``), for
        :meth:`wait_move`, and ``duration``."""
        from .controller import JogError

        with self._lock:
            both = self._both_plans.get(plan_id)
        if both is None:
            raise JogError("That plan is out of date. Plan the move again.")
        cancels = self._cancels
        for arm, plan in both["plans"].items():
            self._check_path(arm, plan.trajectory)
        speeds = speed or {}
        if any(value < 1.0 for value in speeds.values()):
            # Another clock for one of them: settle who waits again.
            order = both["order"].split()[0]
            first = order if order in SIDES else "left"
            both = {**both, **self._settle_slower(both, speeds, first)}
        lanes: dict[str, Lane] = both["lanes"]
        with self._lock:
            self._check_wanted(cancels)
            self._both_plans = {}
            for arm in SIDES:
                self._require_free(arm)
                self._check_start(both["plans"][arm], arm)
            for arm, lane in lanes.items():
                lane.gates = list(both["gates"][arm])
            self._lanes = dict(lanes)
            self._crossing = both["crossing"]
            self._plans = {}
            self._grip_goal.update(both["openings"])
            self._last_result = None
            self._ticked_at = None
            self._gate_zones_locked()
        return {
            "left": lanes["left"].id,
            "right": lanes["right"].id,
            "duration": both["duration"],
        }

    def _settle_slower(
        self, both: dict[str, Any], speeds: dict[str, float], first: str
    ) -> dict[str, Any]:
        from .controller import _slowed

        plans = {}
        for arm in SIDES:
            plan, factor = both["plans"][arm], float(speeds.get(arm, 1.0))
            if factor < 1.0:
                slow = _slowed(plan.trajectory, max(0.05, factor))
                plan = replace(plan, trajectory=slow)
            plans[arm] = plan
        out = self._settle(self._require_planner(), plans, first)
        for arm in SIDES:
            out["lanes"][arm].touch = float(speeds.get(arm, 1.0)) < 1.0
        return out

    def execute_beside(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        """Start the arm of :meth:`plan_beside`'s plan, whatever the other
        arm is doing. ``speed`` below 1 plays it slower, for a move that may
        touch something. Refused when the arm moved since it was planned, or
        when the arms can't be kept apart. The answer has ``id``,
        ``duration`` (with the waiting known now), ``waits`` (s) and
        ``waitsFor``: the other arm, when this one stops short until that
        arm moves on."""
        from .controller import JogError, _slowed

        with self._lock:
            found = next(
                (
                    (arm, plan, openings)
                    for arm, (plan, openings) in self._beside_plans.items()
                    if plan.id == plan_id
                ),
                None,
            )
        if found is None:
            raise JogError("That plan is out of date. Plan the move again.")
        arm, plan, openings = found
        if plan.problem is not None:
            raise JogError(plan.problem)
        cancels = self._cancels
        self._check_path(arm, plan.trajectory)
        speed = min(1.0, max(0.05, float(speed)))
        if speed < 1.0:
            plan = replace(plan, trajectory=_slowed(plan.trajectory, speed))
        planner = self._require_planner()
        lane = self._lane(plan, arm)
        lane.touch = speed < 1.0
        other = OTHER[arm]
        for _ in range(8):
            with self._lock:
                self._require_free(arm)
                self._check_start(plan, arm)
                self._adopt_locked()
                theirs = self._lanes.get(other)
                standing = self._live_q_locked()[planner.indices(other)]
                copy = None if theirs is None else replace(theirs)
                if copy is not None:
                    copy.t, copy.phase, copy.k = theirs.t, theirs.phase, theirs.k
            if copy is None:
                # The other arm stands still: where the plan took it to be,
                # or the path is looked at again against where it is.
                planned = np.asarray(plan.q_from)[planner.indices(other)]
                if float(np.max(np.abs(planned - standing))) > 0.02:
                    still = Crossing(
                        planner.kinematics,
                        *(
                            (lane.own, standing)
                            if arm == "left"
                            else (standing, lane.own)
                        ),
                        TWO_ARM_LEAST_M,
                    )
                    if still.bad.any():
                        raise JogError(
                            f"The {other} arm is in the way now. Plan the move again."
                        )
                crossing, got = None, Agreement({arm: [], other: []}, {arm: lane.end}, {arm: 0.0})  # fmt: skip
            else:
                # A moment ahead of now, so it still holds when it starts.
                copy.advance(AHEAD_S, math.inf) if copy.phase == "run" else None
                lanes = {arm: lane, other: copy}
                crossing, margin = self._cross(planner, lanes)
                got = None
                if margin >= TWO_ARM_LEAST_M:
                    got = agree(lanes, crossing, first=other, alongside=arm)
                if got is None:
                    raise JogError(
                        f"The arms would come too close together. Wait for the "
                        f"{other} arm to finish, then plan the move again."
                    )
            with self._lock:
                self._check_wanted(cancels)
                now = self._lanes.get(other)
                if (now is None) != (copy is None) or (
                    now is not None and copy is not None and now.id != copy.id
                ):
                    continue  # the other arm started or finished meanwhile
                if now is not None and not _can_take(now, got.gates[other]):
                    continue
                self._require_free(arm)
                self._check_start(plan, arm)
                if now is not None:
                    zones = [g for g in now.gates if g.zone is not None]
                    now.gates = zones + [g for g in got.gates[other] if g.zone is None]
                lane.gates = [g for g in got.gates[arm] if g.zone is None]
                self._lanes[arm] = lane
                self._crossing = crossing
                self._beside_plans.pop(arm, None)
                self._grip_goal.update(openings)
                self._plans = {}
                self._ticked_at = None
                self._gate_zones_locked()
            finish = got.finish[arm]
            out: dict[str, Any] = {
                "id": lane.id,
                "duration": finish if math.isfinite(finish) else None,
                "waits": got.waits.get(arm, 0.0),
            }
            if not math.isfinite(finish):
                out["waitsFor"] = other
            return out
        raise JogError("The arms are busy. Plan the move again.")

    def _lane(self, plan: JogPlan, arm: str) -> Lane:
        """``plan`` as a lane, the arm's start its first sample."""
        rows = [np.asarray(plan.q_from, np.float32), *plan.trajectory]
        span = slice(0, 7) if arm == "left" else slice(7, 14)
        own = np.asarray(rows, dtype=np.float64)[:, span]
        limits = limits_for(self._arm_speed, self._min_duration)
        return Lane(
            plan.id if plan.id not in self._results else next_move_id(),
            arm,
            rows,
            float(plan.rate),
            stop_time(own, float(plan.rate), limits),
        )

    def _cross(
        self, planner: JogPlanner, lanes: dict[str, Lane]
    ) -> tuple[Crossing, float]:
        """How close the two lanes come, and the margin they keep:
        :data:`TWO_ARM_M`, or less when they are closer now."""
        kin = planner.kinematics
        here = Crossing(kin, lanes["left"].joints(), lanes["right"].joints(), TWO_ARM_M)
        margin = min(TWO_ARM_M, float(here.gap.min()) - START_SLACK_M)
        return Crossing(kin, lanes["left"].own, lanes["right"].own, margin), margin

    def _adopt_locked(self) -> None:
        """Take a one-arm move started with ``execute`` as a lane, where it
        is now: same id, same path, same clock."""
        from .controller import JogError

        move = self._execution
        if move is None or move.cancelled:
            return
        if move.arm not in SIDES:
            raise JogError("Both arms are in one move. Wait for it to finish.")
        span = slice(0, 7) if move.arm == "left" else slice(7, 14)
        rows = move.trajectory
        if move.step == 0:  # not ticked yet: from where the arm is
            rows = [self._live_q_locked(), *rows]
        own = np.asarray(rows, dtype=np.float64)[:, span]
        limits = limits_for(self._arm_speed, self._min_duration)
        lane = Lane(
            move.id,
            move.arm,
            rows,
            move.rate,
            stop_time(own, move.rate, limits),
            touch=move.touch,
            settle=move.settle,
        )
        lane.t = min(move.played, lane.end)
        self._lanes = {move.arm: lane}
        self._crossing = None
        self._execution = None
        self._ticked_at = None

    # -- one gripper at a time ------------------------------------------------------

    def reserve(
        self,
        arm: str,
        centre: list[float],
        radius: float,
        *,
        floor: float | None = None,
        name: str = "",
        timeout: float = RESERVE_TIMEOUT_S,
        stop: Callable[[], bool] | None = None,
    ) -> Reservation:
        """Space for ``arm``'s gripper alone: within ``radius`` (m) of
        ``centre`` (torso frame; its height doesn't count) seen from above,
        above ``floor``. Waits until the other arm has no such space there
        and its gripper is out of it. Until it is released, the other arm's
        moves stop before going in. Blocking.

        Reserve before planning the move in, and release once the gripper
        is out again. Raises :class:`JogError` after ``timeout`` (s) or when
        ``stop()`` says so.
        """
        from .controller import JogError

        side = self._side(arm)
        zone = Zone(
            next(_zone_ids),
            side,
            (float(centre[0]), float(centre[1])),
            float(radius),
            -math.inf if floor is None else float(floor),
            name,
        )
        kin = self._require_planner().kinematics
        other = OTHER[side]
        end = time.monotonic() + float(timeout)
        while True:
            with self._lock:
                taken = any(
                    z.arm == other and z.overlaps(zone) for z in self._zones.values()
                )
                q = self._live_q_locked()
                lane = self._lanes.get(other)
                if lane is None and self._execution is not None:
                    if self._execution.arm in (other, "both"):
                        self._adopt_locked()
                        lane = self._lanes.get(other)
            if not taken:
                span = slice(0, 7) if other == "left" else slice(7, 14)
                frames = kin.batch.frames(q[None, span], other, open_fingers=True)
                inside = bool(gripper_in_zone(kin, other, frames, zone)[0])
                gate = None if lane is None else zone_gate(kin, lane, zone)
                with self._lock:
                    same = self._lanes.get(other) is lane
                    # Looked at again: the other arm may have taken it since.
                    taken = any(
                        z.arm == other and z.overlaps(zone)
                        for z in self._zones.values()
                    )
                    if same and not inside and not taken:
                        if gate is None or _can_take(lane, [gate]):
                            self._zones[zone.id] = zone
                            if gate is not None and lane is not None:
                                lane.gates.append(gate)
                            return Reservation(self, zone)
            if time.monotonic() > end:
                what = name or "that space"
                raise JogError(f"The {other} arm still has {what}.")
            if stop is not None and stop():
                raise JogError("Stopped.")
            time.sleep(POLL_S)

    def _free_zone(self, zone_id: int) -> None:
        with self._lock:
            self._zones.pop(zone_id, None)
            for lane in self._lanes.values():
                lane.gates = [g for g in lane.gates if g.zone != zone_id]

    def _gate_zones_locked(self) -> None:
        """Keep each lane out of the space the other arm has to itself."""
        planner = self._planner
        if planner is None or not self._zones:
            return
        for arm, lane in self._lanes.items():
            known = {g.zone for g in lane.gates}
            for zone in self._zones.values():
                if zone.arm != arm and zone.id not in known:
                    gate = zone_gate(planner.kinematics, lane, zone)
                    if gate is not None:
                        lane.gates.append(gate)

    # -- stopping and results ---------------------------------------------------------

    def cancel_arm(self, arm: str) -> bool:
        """Stop ``arm``'s move where it is; the other arm goes on. False when
        it had none. A move of both arms in one stops whole."""
        with self._lock:
            lane = self._lanes.get(arm)
            if lane is not None:
                lane.cancelled = True
                return True
            move = self._execution
            if move is not None and move.arm in (arm, "both"):
                move.cancelled = True
                return True
        return False

    def move_result(self, move_id: int) -> dict[str, Any] | None:
        """How the move ``move_id`` ended (``{"id", "arm", "status"}``:
        ``"done"`` or ``"stopped"``, with ``why`` when both arms were
        stopped), or None while it runs or when it isn't known."""
        with self._lock:
            found = self._results.get(move_id)
            return None if found is None else dict(found)

    def wait_move(
        self,
        move_id: int,
        timeout: float = 120.0,
        *,
        stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Wait for the move ``move_id`` to end and say how
        (:meth:`move_result`). It stops both arms and raises
        :class:`JogError` after ``timeout`` (s) or when ``stop()`` says so.
        Blocking."""
        from .controller import JogError

        end = time.monotonic() + float(timeout)
        while True:
            result = self.move_result(move_id)
            if result is not None:
                return result
            if stop is not None and stop():
                self.cancel()
                raise JogError("Stopped.")
            if time.monotonic() > end:
                self.cancel()
                raise JogError("The move took too long and was stopped.")
            time.sleep(POLL_S)

    def hold_arm(self, arm: str, joints: np.ndarray) -> None:
        """Hold ``arm`` at its seven ``joints``; the other arm is left as it
        is. Nothing happens while ``arm`` has a move (one just cancelled
        doesn't count)."""
        span = slice(0, 7) if arm == "left" else slice(7, 14)
        with self._lock:
            lane, move = self._lanes.get(arm), self._execution
            if (
                self._command is None
                or (lane is not None and not lane.cancelled)
                or (move is not None and not move.cancelled)
            ):
                return
            command = self._command.copy()
            command[span] = np.asarray(joints, dtype=np.float32)
            self._command = command

    def _record_locked(
        self, move_id: int, arm: str, status: str, why: str | None = None
    ) -> None:
        result = {"id": move_id, "arm": arm, "status": status}
        if why is not None:
            result["why"] = why
        self._last_result = result
        self._results[move_id] = result
        while len(self._results) > RESULTS_KEPT:
            self._results.pop(next(iter(self._results)))

    def _stop_lanes_locked(self, why: str | None = None) -> None:
        for arm, lane in self._lanes.items():
            self._record_locked(lane.id, arm, STOPPED, why)
        self._lanes = {}
        self._crossing = None

    # -- the tick ------------------------------------------------------------------------

    def _step_lanes_locked(self, dt: float) -> None:
        """Advance the running lanes by ``dt`` seconds."""
        now = self._tick_clock()
        before, self._ticked_at = self._ticked_at, now
        both = len(self._lanes) == 2
        gap = 0.0 if before is None else now - before
        if both and (not math.isfinite(dt) or gap > LATE_TICK_S or gap < 0.0):
            _logger.warning("jog: %.0f ms between two ticks: both arms stop", gap * 1e3)
            self._stop_lanes_locked(LATE)
            return
        for arm, lane in list(self._lanes.items()):
            if lane.cancelled or lane.done:
                del self._lanes[arm]
                self._crossing = None
                done = lane.done and not lane.cancelled
                self._record_locked(lane.id, arm, "done" if done else STOPPED)
                if done and lane.settle:
                    self._settle_after_locked(arm, lane.touch)
                for other in self._lanes.values():
                    if any(g.ends and lane.t <= g.past for g in other.gates):
                        other.cancelled = True
                    # A gate this arm got past is open for good, the others
                    # stay closed: it stands before them.
                    other.gates = [
                        g if g.zone is not None else replace(g, past=math.inf)
                        for g in other.gates
                        if g.zone is not None or lane.t <= g.past
                    ]
        at = {arm: lane.t for arm, lane in self._lanes.items()}
        for arm, lane in self._lanes.items():
            held = {z.id for z in self._zones.values() if z.arm != arm}
            step = min(max(dt, 0.0), 2.0 / lane.rate)
            lane.advance(step, lane.limit(at.get(OTHER[arm]), held))
        crossing = self._crossing
        if len(self._lanes) == 2 and crossing is not None:
            left, right = self._lanes["left"], self._lanes["right"]
            if crossing.close(left.index, right.index):
                _logger.error("jog: the arms' moves came too close: both stop")
                self._stop_lanes_locked(TOO_CLOSE)
                return
        if self._lanes:
            assert self._command is not None
            command = self._command.copy()
            for arm, lane in self._lanes.items():
                span = slice(0, 7) if arm == "left" else slice(7, 14)
                command[span] = lane.joints().astype(np.float32)
            self._command = command

    # -- small things -------------------------------------------------------------------

    def _side(self, arm: str) -> Arm:
        from .controller import JogError

        if arm not in SIDES:
            raise JogError("Choose the left or right arm.")
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        return arm  # type: ignore[return-value]

    @staticmethod
    def _openings(grips: dict[str, float] | None) -> dict[Arm, float]:
        from .controller import JogError, _opening

        out = {arm: _opening(value) for arm, value in (grips or {}).items()}
        if any(arm not in SIDES for arm in out):
            raise JogError("Choose the left or right gripper.")
        return out  # type: ignore[return-value]

    def _live_q_locked(self) -> np.ndarray:
        from .controller import JogError

        if self._command is None:
            raise JogError("The arms are still starting.")
        return self._command.copy()

    def _require_free(self, arm: str) -> None:
        """Refuse when ``arm`` has a move, or a job moves the robot."""
        from .controller import JogError

        move = self._execution
        if arm in self._lanes or (move is not None and move.arm in (arm, "both")):
            raise JogError(f"The {arm} arm is already moving. Stop it first.")
        if any(job is not None and job.running for job in (self._scan, self._reach)):
            raise JogError("A move is already running. Stop it first.")

    def _end_locked(self, arm: str) -> np.ndarray | None:
        """Where ``arm``'s move ends (its joints), or None without one."""
        span = slice(0, 7) if arm == "left" else slice(7, 14)
        lane = self._lanes.get(arm)
        if lane is not None:
            return lane.own[-1].astype(np.float32)
        move = self._execution
        if move is not None and move.arm == arm:
            return np.asarray(move.trajectory[-1], np.float32)[span]
        return None

    def _check_start(self, plan: JogPlan, arm: str) -> None:
        """Refuse a plan whose arm has moved since (the other may have)."""
        from .controller import PLAN_START_TOLERANCE_RAD, JogError

        span = slice(0, 7) if arm == "left" else slice(7, 14)
        assert self._command is not None
        off = np.abs(self._command[span] - np.asarray(plan.q_from)[span])
        if float(np.max(off)) > PLAN_START_TOLERANCE_RAD:
            raise JogError(
                "The arm moved after this plan was made. Plan the move again."
            )


def _can_take(lane: Lane | None, gates: list[Gate]) -> bool:
    """Whether ``lane`` can still stop before each of ``gates``."""
    if lane is None:
        return True
    need = lane.stop_s / 2.0 + 3.0 * STOP_EARLY_S
    if lane.phase == "start":
        need = lane.stop_s + 3.0 * STOP_EARLY_S
    elif lane.phase in ("held", "stop"):
        need = lane.stop_s / 2.0 if lane.phase == "stop" else 0.0
    return all(g.at - lane.t >= need or lane.t <= 1e-9 for g in gates)
