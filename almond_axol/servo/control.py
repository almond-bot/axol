"""The servo loop: tracker estimates in, a gripper velocity out.

Position-based visual servoing. :class:`Servo` runs at ``rate_hz`` (50) on
the caller's thread in ``axol serve`` (the agent's tool thread) and does
only light work there; the segmenter runs in the tracker process.

Each tick:

1. **Stops.** The operator's Stop (``stopped``), the arm refusing the
   command (the headset took the arms, a contact trip left them limp), each
   plugged-in guard, the contact sensor, the time limit.
2. **Frames.** When the tracker is free, the newest camera frame goes to it
   (:class:`~.worker.TrackerHandle`); frames that came meanwhile are skipped.
3. **The goal.** The first estimate is the reference. With a planned goal
   pose, later estimates move it: by how far the target moved, and by how
   far its grasp axis turned about the approach axis (only for a long
   target, whose grasp axis is well defined). Any point of the gripper may be
   what is held at a place: the goal is the tip's pose that puts it there. A
   target that rests on something (``ServoTarget.rests``, a pick's) is
   followed across the approach axis only: along it the plan stands. Without
   a planned goal, the first estimate sets
   one: ``standoff_m`` back from the target's top along the approach axis,
   the fingers closing across its narrow side. Estimates of a partly hidden
   target (its mask under ``occluded_area`` of the first) keep it in sight
   but don't move the goal: their middle is off. The goal moves smoothly
   (``goal_alpha`` per estimate).
4. **The command.** A proportional velocity toward the goal, clamped to
   ``max_lin`` / ``max_ang``, goes to the arm (:class:`ArmPort`: on Axol the
   Teleop page's gripper jog, the Cartesian IK step the control loop runs at
   120 Hz, see :mod:`.arm`). With :attr:`ServoTarget.funnel_m` it comes down
   only as far as it is centred: slower the further off, not at all past it.

**A slow tracker.** The gripper moves only while it sees: after ``blind_s``
without a usable estimate (two looks of a tracker slower than that, and
never over ``lost_s``) it holds still, and goes on with the next one. So a
model that takes 250 to 400 ms a frame slows the servo down rather than
leading it blind.

It ends with one :class:`ServoResult`:

``done``        Lined up: within ``aligned_m`` and ``aligned_rad`` of the goal
                for ``settle_s``, with the goal still for as long
                (``until="aligned"``).
``contact``     The contact sensor felt the target (``until="contact"``: after
                lining up, the gripper creeps in along the approach axis at
                ``creep_mps``, at most ``press_m`` past the goal).
``no_contact``  Went ``press_m`` past the goal and felt nothing.
``lost``        No usable estimate for ``lost_s``, or for ``lost_frames``
                looks of a slow tracker, or no answer from it for
                ``lost_max_s`` (or no estimate at all within
                ``first_estimate_s``), or the target moved more than
                ``max_shift_m`` from where it was first seen.
``blocked``     The gripper went nowhere for ``stall_s`` though it was
                asked to (``stall_m``, ``stall_rad``, :data:`STALL_ASKED`).
``guard``       A guard stopped it (the arm refused the command, contact
                while lining up, a plugged-in guard).
``timeout``     Not lined up within ``timeout_s``.
``done`` is also how ``until="follow"`` ends: the gripper stayed with the target
for ``follow_s`` from when it first saw it, wherever that went.
``stopped``     The operator pressed Stop.
``failed``      The tracker couldn't run (the segmenter failed to load).

On every end but ``done`` and ``contact`` the arm stops at once
(:meth:`ArmPort.halt`); on those two it lets go and ramps down from the
small speed it has near the goal.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

from .geometry import frame_from_axes, rodrigues, rotvec, turn_about, unit
from .types import FramePacket, Pose, Prompt, TargetEstimate

Until = Literal["aligned", "contact", "follow"]
OK_OUTCOMES = ("done", "contact")
# A stall: the gripper moved less than ``stall_m`` (and turned less than
# ``stall_rad``) for ``stall_s`` while it was asked to go this many times
# ``stall_m``. A turn counts as the gripper's way at this lever (m).
STALL_ASKED = 3.0
STALL_LEVER_M = 0.05
# How often the servo notes how far off it is, for its log (s).
TRACE_S = 0.25


@dataclass(frozen=True)
class ServoConfig:
    rate_hz: float = 50.0
    k_lin: float = 1.5
    """Proportional gain on position (1/s): 1 cm off asks 1.5 cm/s."""
    k_ang: float = 1.5
    """Proportional gain on orientation (1/s)."""
    max_lin: float = 0.04
    """Fastest the gripper moves (m/s)."""
    max_ang: float = 0.4
    """Fastest the gripper turns (rad/s)."""
    aligned_m: float = 0.005
    aligned_rad: float = math.radians(3.0)
    settle_s: float = 0.3
    lost_s: float = 1.5
    blind_s: float = 0.8
    """The gripper holds still after this long without a usable estimate."""
    lost_frames: float = 4.0
    """A slow tracker has this many looks to find the target again ..."""
    lost_max_s: float = 5.0
    """... within this long (s)."""
    first_estimate_s: float = 90.0
    """Longest to wait for the first estimate: SAM 3 loads at the first servo."""
    timeout_s: float = 30.0
    follow_s: float = 30.0
    """How long ``until="follow"`` stays with the target."""
    max_shift_m: float = 0.08
    min_confidence: float = 0.35
    occluded_area: float = 0.6
    goal_alpha: float = 0.5
    min_elongation: float = 1.3
    """A target this many times longer than wide has a grasp axis to follow."""
    creep_mps: float = 0.01
    press_m: float = 0.04
    stall_s: float = 3.0
    stall_m: float = 0.002
    stall_rad: float = math.radians(1.0)
    """Progress also counts as the gripper turning this much closer (rad)."""
    turn_deadband_rad: float = math.radians(2.0)
    """A grasp axis seen turned less than this from the one followed is noise
    (a small or round target's axis wobbles from look to look): the goal
    stays as it is."""


class ArmPort(Protocol):
    """The gripper the servo drives."""

    def tip(self) -> Pose:
        """The gripper tip's pose now (torso frame)."""
        ...

    def drive(self, linear: np.ndarray, angular: np.ndarray) -> None:
        """Move at this torso-frame velocity (m/s, rad/s) until the next call.
        Raises :class:`ArmBlocked` when the arm refuses (with the reason)."""
        ...

    def release(self) -> None:
        """Let go: the gripper ramps down to a stop."""
        ...

    def halt(self) -> None:
        """Stop now."""
        ...


class ArmBlocked(Exception):
    """The arm refused the command; the message says why."""


class FrameSource(Protocol):
    def latest(self) -> FramePacket | None:
        """The camera's newest frame, or None while there is none."""
        ...


class TrackerLink(Protocol):
    busy: bool
    error: str | None

    def begin(
        self, packet: FramePacket, prompt: Prompt, axis: np.ndarray | None = None
    ) -> None: ...
    def push(self, packet: FramePacket) -> None: ...
    def poll(self) -> TargetEstimate | None: ...


@dataclass
class ServoStatus:
    """What a guard sees each tick."""

    elapsed_s: float
    phase: str
    tip: Pose
    goal: Pose | None
    error_m: float | None
    estimate: TargetEstimate | None


Guard = Callable[[ServoStatus], str | None]
"""A plugged-in stop check: returns why to stop, or None to go on."""
ContactSensor = Callable[[], str | None]
"""Returns what touched (a short phrase) while the gripper is in contact."""


@dataclass
class ServoTarget:
    """Where the servo takes the gripper.

    ``pose`` is the planned tip pose for the target where it is first seen
    (a pick's grasp), or None to set one from the first estimate,
    ``standoff_m`` back from the target's top. ``approach`` is the unit axis
    from the target back toward the wrist (the tip's +Z at the goal).
    """

    approach: np.ndarray
    pose: Pose | None = None
    standoff_m: float = 0.0
    rests: bool = True
    """The target rests on something along ``approach``: only its moves across
    it are followed. False: those along it too."""
    funnel_m: float | None = None
    """Come down (along ``approach``) only while the gripper is within this of
    the goal across it, at full speed within half of it. None: no such limit."""


@dataclass
class ServoResult:
    outcome: str
    message: str
    error_m: float | None = None
    error_deg: float | None = None
    shift_m: float = 0.0
    turn_deg: float = 0.0
    pressed_m: float = 0.0
    frames: int = 0
    found: int = 0
    duration_s: float = 0.0
    perception_ms: float | None = None
    segment_ms: float | None = None
    estimate_hz: float | None = None
    backend: str | None = None
    goal: Pose | None = None
    target: TargetEstimate | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.outcome in OK_OUTCOMES

    def summary(self) -> dict[str, Any]:
        """The result as the agent reads it (cm, degrees)."""
        out: dict[str, Any] = {"result": self.outcome, "message": self.message}
        if self.error_m is not None:
            out["off_by_cm"] = round(self.error_m * 100.0, 1)
        if self.error_deg is not None:
            out["off_by_deg"] = round(self.error_deg, 1)
        if self.shift_m >= 0.003:
            out["target_moved_cm"] = round(self.shift_m * 100.0, 1)
        if abs(self.turn_deg) >= 2.0:
            out["target_turned_deg"] = round(self.turn_deg, 1)
        if self.pressed_m > 0:
            out["went_in_cm"] = round(self.pressed_m * 100.0, 1)
        out["seconds"] = round(self.duration_s, 1)
        if self.estimate_hz is not None:
            out["camera_updates_per_s"] = round(self.estimate_hz, 1)
        return out


def _clamp(v: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v * (limit / n) if n > limit else v


class Servo:
    """One servo run (see the module docs). :meth:`run` blocks until it ends;
    :meth:`tick` is one step of it, for tests that drive the clock."""

    def __init__(
        self,
        arm: ArmPort,
        tracker: TrackerLink,
        source: FrameSource,
        prompt: Prompt,
        target: ServoTarget,
        *,
        until: Until = "aligned",
        config: ServoConfig | None = None,
        guards: Sequence[Guard] = (),
        contact: ContactSensor | None = None,
        stopped: Callable[[], bool] = lambda: False,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if until not in ("aligned", "contact", "follow"):
            raise ValueError('until is "aligned", "contact" or "follow"')
        self.arm = arm
        self.tracker = tracker
        self.source = source
        self.prompt = prompt
        self.target = target
        self.until = until
        self.config = config or ServoConfig()
        self.guards = list(guards)
        self.contact = contact
        self.stopped = stopped
        self._clock = clock
        self._sleep = sleep
        a = unit(np.asarray(target.approach, np.float64))
        self._axis = a if a is not None else np.array([0.0, 0.0, 1.0])
        self._began: float | None = None
        self._last_key: tuple[int, int] | None = None
        self._started = False
        self._reference: TargetEstimate | None = None
        self._ref_top: np.ndarray | None = None
        self._ref_grasp: np.ndarray | None = None
        self._base_goal: Pose | None = None
        self._shift = np.zeros(3)
        self._turn = 0.0
        self._last_seen: float | None = None
        # When the last estimate came, found or not, and how long one takes.
        self._last_answer: float | None = None
        self._cycle = 0.0
        # Looks since the target was last seen that didn't show it.
        self._misses = 0
        self._last_estimate: TargetEstimate | None = None
        self._aligned_since: float | None = None
        self._phase = "align"
        self._pressed = 0.0
        self._last_tick: float | None = None
        self._frames = 0
        self._found = 0
        self._ms: list[float] = []
        self._seg_ms: list[float] = []
        self._first_found: float | None = None
        self._last_found: float | None = None
        # Where the gripper was when it last moved, since when, and how far
        # it was asked to move since (m).
        self._still_tip: Pose | None = None
        self._still_since = 0.0
        self._asked = 0.0
        # (s, mm off, degrees off, mm the gripper moved) every TRACE_S.
        self._trace: list[tuple[float, float, float, float]] = []
        self._traced_at = -math.inf
        self._traced_tip: np.ndarray | None = None
        self._error: tuple[float, float] | None = None
        self._goal_moved = -math.inf

    # -- the goal ---------------------------------------------------------------------

    def goal(self) -> Pose | None:
        """The tip pose the servo is going to now (press offset included)."""
        base = self._base_goal
        if base is None or self._ref_top is None:
            return None
        a = self._axis
        R_turn = rodrigues(a, self._turn)
        p = self._ref_top + R_turn @ (base[0] - self._ref_top) + self._shift
        R = R_turn @ base[1]
        if self._pressed > 0:
            p = p - a * self._pressed
        return p, R

    def _first_goal(self, est: TargetEstimate) -> Pose:
        if self.target.pose is not None:
            return (
                np.asarray(self.target.pose[0], np.float64),
                np.asarray(self.target.pose[1], np.float64),
            )
        top = est.array("top")
        assert top is not None
        grasp = est.array("grasp_axis")
        tip = self.arm.tip()
        x_now = np.asarray(tip[1], np.float64)[:, 0]
        x = grasp if grasp is not None else x_now
        if float(x @ x_now) < 0:
            x = -x
        R = frame_from_axes(x, self._axis)
        return top + self._axis * self.target.standoff_m, R

    def _usable(self, est: TargetEstimate) -> bool:
        cfg = self.config
        if not est.found or est.top is None:
            return False
        return est.confidence >= cfg.min_confidence

    def _take(self, est: TargetEstimate, now: float) -> ServoResult | None:
        """Use one estimate; a result when it ends the servo."""
        cfg = self.config
        self._last_estimate = est
        self._ms.append(est.total_ms)
        if self._last_answer is not None:
            took = now - self._last_answer
            self._cycle = took if not self._cycle else 0.6 * self._cycle + 0.4 * took
        self._last_answer = now
        self._misses += 1
        self._seg_ms.append(est.segment_ms)
        if not self._usable(est):
            return None
        self._found += 1
        if self._first_found is None:
            self._first_found = now
        self._last_found = now
        self._last_seen = now
        self._misses = 0
        top = est.array("top")
        assert top is not None
        if self._reference is None:
            self._reference = est
            self._ref_top = top
            self._ref_grasp = est.array("grasp_axis")
            self._base_goal = self._first_goal(est)
            return None
        ref = self._reference
        if ref.area_px and est.area_px < cfg.occluded_area * ref.area_px:
            return None  # partly hidden: seen, but its middle is off
        a = self._axis
        moved = top - self._ref_top
        if self.target.rests:
            moved = moved - a * float(moved @ a)
        alpha = cfg.goal_alpha
        step = alpha * (moved - self._shift)
        self._shift = self._shift + step
        if float(np.linalg.norm(step)) > cfg.stall_m:
            self._goal_moved = now
        grasp = est.array("grasp_axis")
        long_now = est.width_m > 0 and est.length_m / est.width_m >= cfg.min_elongation
        long_ref = ref.width_m > 0 and ref.length_m / ref.width_m >= cfg.min_elongation
        if grasp is not None and self._ref_grasp is not None and long_now and long_ref:
            turn = turn_about(a, self._ref_grasp, grasp)
            if abs(turn - self._turn) >= cfg.turn_deadband_rad:
                step_turn = alpha * (turn - self._turn)
                self._turn = self._turn + step_turn
                if abs(step_turn) > math.radians(1.0):
                    self._goal_moved = now
        shift = float(np.linalg.norm(moved))
        if shift > cfg.max_shift_m:
            return self._end(
                "lost",
                f"The object moved {shift * 100:.0f} cm from where it was first "
                "seen, too far to follow. Look again.",
                halt=True,
            )
        return None

    # -- the loop ---------------------------------------------------------------------

    def run(self) -> ServoResult:
        period = 1.0 / max(1.0, self.config.rate_hz)
        while True:
            started = self._clock()
            result = self.tick(started)
            if result is not None:
                return result
            self._sleep(max(0.0, period - (self._clock() - started)))

    def tick(self, now: float) -> ServoResult | None:
        cfg = self.config
        if self._began is None:
            self._began = now
        dt = 0.0 if self._last_tick is None else min(0.1, now - self._last_tick)
        self._last_tick = now
        elapsed = now - self._began
        if self.stopped():
            return self._end("stopped", "Stopped by the operator.", halt=True)
        error = self.tracker.error
        if error is not None:
            return self._end(
                "failed", f"The camera tracker couldn't run: {error}", halt=True
            )
        # Frames to the tracker, estimates back.
        self._feed()
        est = self.tracker.poll()
        if est is not None:
            ended = self._take(est, now)
            if ended is not None:
                return ended
        tip = self.arm.tip()
        goal = self.goal()
        err_m = None if goal is None else float(np.linalg.norm(goal[0] - tip[0]))
        status = ServoStatus(
            elapsed, self._phase, tip, goal, err_m, self._last_estimate
        )
        for guard in self.guards:
            reason = guard(status)
            if reason:
                return self._end("guard", reason, halt=True)
        if self.contact is not None:
            touched = self.contact()
            if touched:
                if self.until == "contact":
                    return self._end(
                        "contact", f"The gripper touched {touched}.", halt=False
                    )
                return self._end(
                    "guard",
                    f"The gripper touched {touched} before it lined up, so it stopped.",
                    halt=True,
                )
        if goal is None:
            if elapsed > cfg.first_estimate_s:
                return self._end(
                    "lost",
                    f"The camera didn't find {self.prompt.describe()}. Look again.",
                    halt=True,
                )
            self._hold()
            return None
        unseen = 0.0 if self._last_seen is None else now - self._last_seen
        longest = max(cfg.lost_s, cfg.lost_max_s)
        # One slow look isn't a lost target: that takes looks that miss it.
        patience = (
            longest
            if self._misses < 2
            else min(max(cfg.lost_s, cfg.lost_frames * self._cycle), longest)
        )
        if unseen > patience:
            return self._end(
                "lost",
                f"Lost sight of the object for {patience:.2g} s. Look again.",
                halt=True,
            )
        if self.until == "follow":
            if self._first_found is not None:
                if now - self._first_found >= cfg.follow_s:
                    return self._end(
                        "done", f"The gripper followed it for {cfg.follow_s:g} s."
                    )
        elif elapsed > cfg.timeout_s:
            return self._end(
                "timeout",
                f"The gripper didn't line up within {cfg.timeout_s:g} s, so it "
                "stopped.",
                halt=True,
            )
        if unseen > min(cfg.lost_s, max(cfg.blind_s, 2.0 * self._cycle)):
            # Not on blind: wait for the next look.
            self._hold()
            self._still_tip = None
            self._aligned_since = None
            return None
        # The command.
        R_err = goal[1] @ np.asarray(tip[1], np.float64).T
        turn = rotvec(R_err)
        ang_err = float(np.linalg.norm(turn))
        self._error = (err_m or 0.0, ang_err)
        aligned = (err_m or 0.0) <= cfg.aligned_m and ang_err <= cfg.aligned_rad
        self._note(now, elapsed, err_m or 0.0, ang_err, tip)
        if aligned:
            if self._aligned_since is None:
                self._aligned_since = now
        else:
            self._aligned_since = None
        # Lined up, and the goal itself has stopped moving.
        settled = (
            self._aligned_since is not None
            and now - max(self._aligned_since, self._goal_moved) >= cfg.settle_s
        )
        if settled and self._phase == "align" and self.until != "follow":
            if self.until == "aligned":
                return self._end("done", "The gripper is lined up on the object.")
            self._phase = "press"
        if self._phase == "press":
            if self._pressed >= cfg.press_m:
                if aligned:
                    return self._end(
                        "no_contact",
                        f"The gripper went {cfg.press_m * 100:.0f} cm past the "
                        "object's top and touched nothing.",
                        halt=True,
                    )
            else:
                self._pressed = min(cfg.press_m, self._pressed + cfg.creep_mps * dt)
                goal = self.goal()
                assert goal is not None
        # Asked to move and not moving: something holds the arm back. A goal
        # that wobbles from look to look (a small target's middle) keeps the
        # gripper moving after it, so that is no stall: the time limit ends
        # a servo that never settles.
        if self._phase == "align" and self.until != "follow":
            stuck = self._stuck(tip, now, aligned)
            if stuck is not None:
                return stuck
        else:
            self._still_tip = None
        linear = _clamp(
            cfg.k_lin * (goal[0] - np.asarray(tip[0], np.float64)), cfg.max_lin
        )
        if self._phase == "press":
            along = float(linear @ self._axis)
            limit = cfg.creep_mps * 1.5
            if abs(along) > limit:
                linear = linear - self._axis * (along - math.copysign(limit, along))
        if self.target.funnel_m is not None:
            linear = self._funnelled(linear, goal, tip)
        angular = _clamp(cfg.k_ang * turn, cfg.max_ang)
        self._asked += (
            float(np.linalg.norm(linear))
            + STALL_LEVER_M * float(np.linalg.norm(angular))
        ) * dt
        try:
            self.arm.drive(linear, angular)
        except ArmBlocked as exc:
            return self._end("guard", str(exc), halt=True)
        return None

    def _note(
        self, now: float, elapsed: float, err_m: float, ang: float, tip: Pose
    ) -> None:
        if now - self._traced_at < TRACE_S:
            return
        p = np.asarray(tip[0], np.float64)
        went = 0.0 if self._traced_tip is None else np.linalg.norm(p - self._traced_tip)
        self._traced_at, self._traced_tip = now, p
        self._trace.append(
            (
                round(elapsed, 2),
                round(err_m * 1000.0, 1),
                round(math.degrees(ang), 1),
                round(float(went) * 1000.0, 1),
            )
        )

    def _stuck(self, tip: Pose, now: float, aligned: bool) -> ServoResult | None:
        """``blocked`` when the gripper has gone nowhere for ``stall_s``
        though it was asked to (:data:`STALL_ASKED`), else None."""
        cfg = self.config
        p, R = np.asarray(tip[0], np.float64), np.asarray(tip[1], np.float64)
        if self._still_tip is None:
            self._still_tip, self._still_since, self._asked = (p, R), now, 0.0
            return None
        was_p, was_R = self._still_tip
        moved = float(np.linalg.norm(p - was_p))
        turned = float(np.linalg.norm(rotvec(R @ was_R.T)))
        if moved > cfg.stall_m or turned > cfg.stall_rad:
            self._still_tip, self._still_since, self._asked = (p, R), now, 0.0
            return None
        if (
            now - self._still_since > cfg.stall_s
            and self._asked > STALL_ASKED * cfg.stall_m
            and not aligned
        ):
            return self._end(
                "blocked",
                "The gripper stopped moving: something holds the arm back (a "
                "joint limit, the robot's body or the other arm).",
                halt=True,
            )
        return None

    def _funnelled(self, linear: np.ndarray, goal: Pose, tip: Pose) -> np.ndarray:
        """``linear`` with its way down cut by how far off centre the gripper
        is (:attr:`ServoTarget.funnel_m`)."""
        reach = self.target.funnel_m
        a = self._axis
        down = -float(linear @ a)
        if reach is None or down <= 0.0:
            return linear
        off = np.asarray(goal[0]) - np.asarray(tip[0])
        across = float(np.linalg.norm(off - a * float(off @ a)))
        share = min(1.0, max(0.0, 2.0 * (1.0 - across / max(reach, 1e-6))))
        return linear + a * down * (1.0 - share)

    def _feed(self) -> None:
        if self.tracker.busy:
            return
        packet = self.source.latest()
        if packet is None or packet.key == self._last_key:
            return
        self._last_key = packet.key
        self._frames += 1
        if not self._started:
            self._started = True
            self.tracker.begin(packet, self.prompt, self._axis)
        else:
            self.tracker.push(packet)

    def _hold(self) -> None:
        try:
            self.arm.drive(np.zeros(3), np.zeros(3))
        except ArmBlocked:
            pass

    def _end(self, outcome: str, message: str, *, halt: bool = False) -> ServoResult:
        if halt:
            self.arm.halt()
        else:
            self.arm.release()
        now = self._clock()
        began = self._began if self._began is not None else now
        hz = None
        if (
            self._first_found is not None
            and self._last_found is not None
            and self._found >= 2
            and self._last_found > self._first_found
        ):
            hz = (self._found - 1) / (self._last_found - self._first_found)
        error_m = error_deg = None
        if self._error is not None:
            error_m, ang = self._error
            error_deg = math.degrees(ang)
        info = getattr(self.tracker, "info", None) or {}
        return ServoResult(
            outcome=outcome,
            message=message,
            error_m=error_m,
            error_deg=error_deg,
            shift_m=float(np.linalg.norm(self._shift)),
            turn_deg=math.degrees(self._turn),
            pressed_m=self._pressed,
            frames=self._frames,
            found=self._found,
            duration_s=now - began,
            perception_ms=statistics.median(self._ms) if self._ms else None,
            segment_ms=statistics.median(self._seg_ms) if self._seg_ms else None,
            estimate_hz=hz,
            backend=info.get("backend"),
            goal=self.goal(),
            target=self._last_estimate,
            extra={"trace": list(self._trace)},
        )
