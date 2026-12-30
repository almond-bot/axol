"""Guarded moves: the robot watches each agent move while it runs.

Claude plans a move and then waits for it: a step takes it 2 to 6 s, too slow
to react while an arm moves, and the planner checks the 3D scene only when it
plans. A :class:`MoveGuard` watches the move on the robot, on a thread of its
own at :data:`GUARD_HZ`, and stops it the way **Stop move** does
(``session.cancel()``: the arm stops where it is and holds there) when:

- **Something is in the way.** The live 3D scene (read again every
  :data:`SCENE_REFRESH_S`) has a point within :data:`STOP_GAP_M` of the arm
  anywhere along the next :data:`LOOKAHEAD_S` of its path. Points near the
  arm where it is now are left out (:data:`~almond_axol.kinematics.arm_ik.OBSTACLE_SELF_M`):
  the scene keeps a smear of the arm's outline, and a point that close was
  already there when the move started. Points near the target are left out
  only as the plan left them out (:attr:`Watch.target_m`): the last few
  centimetres of a pick ignore the object and the table around it, so the
  fingers can reach them, and every other move keeps clear of them.
- **The arm itself comes close to something.** On the robot, the arm's
  measured pose (not its plan) gets within :data:`ARM_GAP_M` of the scene as
  it was when the move started. A plan between surfaces keeps only a few
  centimetres (over a desk near shoulder height, that is all there is), and
  an arm that lags or sags below its plan closes that gap with nothing on
  the planned path to see. Points near the arm where it started, and the
  target's zone, are left out as for the path. Not for a move meant to
  touch.
- **It touched something.** An arm's push (its measured torque less gravity
  and what the gripper holds) stays over the contact threshold for
  :data:`~almond_axol.robot.control.CONTACT_DEBOUNCE_S`, as in the guarded
  return to rest; or, on the robot, the arm stays more than
  :data:`TRACKING_RAD` behind its command for :data:`TRACKING_S`. A move
  that is meant to touch (:attr:`Watch.touch`, going down onto an object)
  then ends there as done, and the guard eases the arm's command back to
  where the arm is, so it stops pushing. A pick's way in also feels the push
  at the fingertips (:attr:`Watch.feel`, :class:`~.feel.Feel`), which ends it
  at a fraction of that threshold.
- **The object moved.** With a :class:`~almond_axol.agent.track.ObjectTrack`
  (a pick or line-up), the overhead camera's depth is checked at
  :data:`TRACK_HZ`. A move of :data:`FOLLOW_MIN_M` to :data:`FOLLOW_M`, seen
  twice in a row, stops the move so the agent's code plans it again to the
  object's new place (``follow``). Further, or with the object gone, the
  move stops and the agent is told.

Nothing here runs on the control loop: the guard reads the controller's
running move (a lock and a reference) and the pushes the loop already keeps.
:attr:`MoveGuard.cost` says what the checks took.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..kinematics.arm_ik import (
    OBSTACLE_HAND_TARGET_M,
    OBSTACLE_SELF_M,
    OBSTACLE_TARGET_M,
    capsule_gaps,
    points_near_capsules,
)
from ..robot.control import ContactWatchdog
from .feel import Feel, touch_force

_logger = logging.getLogger(__name__)

# How often the guard checks a running move (Hz).
GUARD_HZ = 50.0
# A point of the scene closer than this to the arm's path stops the move (m,
# from the arm's collision shapes to the point's cell). Plans keep at least
# OBSTACLE_MARGIN_M (2 cm), the agent's moves between surfaces more.
STOP_GAP_M = 0.01
# The arm's measured pose closer than this to the scene as it was at the
# start of the move stops it (m, as STOP_GAP_M).
ARM_GAP_M = 0.015
# How far ahead along the path the scene is checked (s of the move), and the
# most joint motion (rad) between two poses checked there.
LOOKAHEAD_S = 1.0
CHECK_STEP_RAD = 0.04
MAX_POSES = 12
# Live scene points this close (m) to one the plan left out are the same.
IGNORE_M = 0.015
# How often the scene is read again (s).
SCENE_REFRESH_S = 0.2
# The push (Nm) that counts as contact when the session doesn't say.
CONTACT_TORQUE_NM = 6.0
# On the robot, an arm this far behind its command (rad, any joint) for this
# long (s) has run into something.
TRACKING_RAD = 0.15
TRACKING_S = 0.2
# A measured pose older than this (s) is stale.
MEASURED_FRESH_S = 0.1
# After a contact, the command eases back to the measured pose only when it
# is this close (rad, any joint): further off, the reading is not trusted.
RELIEVE_RAD = 0.1
# Following the object: how often the overhead depth is read (Hz), the
# smallest move followed, the largest (m), and how many frames in a row must
# agree.
TRACK_HZ = 5.0
FOLLOW_MIN_M = 0.01
FOLLOW_M = 0.03
TRACK_AGREE = 2

Kind = Literal["obstacle", "contact", "follow", "moved", "gone", "wait"]


@dataclass(frozen=True)
class Verdict:
    """Why the guard stopped a move."""

    kind: Kind
    message: str
    """For the agent, in plain words."""
    shift: np.ndarray | None = None
    """``follow``: where the object is now, from where the agent chose it
    (torso frame, m)."""
    gap_m: float | None = None
    """``obstacle``: how close the point came to the path (m)."""
    tip: np.ndarray | None = None
    """``contact``: the gripper's tip where the contact began (torso frame),
    as the arm was sent when it was felt lightly, else as measured."""


@dataclass
class Watch:
    """What one agent move is, for its guard."""

    arm: str
    """The arm the agent moves (``"both"`` for rest)."""
    target: np.ndarray | None = None
    """The gripper target (torso frame at plan time), whose zone the plan
    ignored."""
    target_m: tuple[float, float] = (OBSTACLE_TARGET_M, OBSTACLE_HAND_TARGET_M)
    """The zone around ``target`` the plan ignored (m: every shape, the
    hand), see ``ArmKinematics.scene_obstacles``."""
    touch: bool = False
    """The move is meant to touch: contact ends it as done."""
    feel: np.ndarray | None = None
    """For a move meant to touch: the way back from the surface (torso
    frame, unit). A light push along it at the fingertips ends the move."""
    feel_force: float | None = None
    """The push that counts for :attr:`feel` (N); None: the usual one. One
    set in the environment goes before both."""
    feel_after: Feel | None = None
    """The feel of the descent this one goes on from."""
    track: Any = None
    """The object to follow (:class:`~almond_axol.agent.track.ObjectTrack`)."""
    ignore: Any = None
    """Scene points (torso frame, ``(n, 3)``) the plan left out as the
    arms' own trace (``go_to_rest``'s ``ignored``), or None."""
    T_scene_torso: np.ndarray | None = None
    """Where the torso was in the scene at plan time, so the target stays
    put in the scene when the lift or base moves."""


@dataclass
class Cost:
    """What the guard's checks took on its thread."""

    ticks: int = 0
    total_s: float = 0.0
    worst_s: float = 0.0
    scene_reads: int = 0
    scene_s: float = 0.0
    track_reads: int = 0
    track_s: float = 0.0
    samples: list[float] = field(default_factory=list)

    def add(self, spent: float) -> None:
        self.ticks += 1
        self.total_s += spent
        self.worst_s = max(self.worst_s, spent)
        if len(self.samples) < 10_000:
            self.samples.append(spent)

    def summary(self) -> dict[str, float]:
        mean = self.total_s / self.ticks if self.ticks else 0.0
        return {
            "ticks": self.ticks,
            "mean_ms": round(mean * 1e3, 3),
            "worst_ms": round(self.worst_s * 1e3, 3),
            "scene_reads": self.scene_reads,
            "scene_ms": round(self.scene_s * 1e3 / max(1, self.scene_reads), 3),
            "track_reads": self.track_reads,
            "track_ms": round(self.track_s * 1e3 / max(1, self.track_reads), 3),
        }


def _cm(v: float) -> float:
    return round(float(v) * 100.0, 1)


class MoveGuard:
    """Watches the moves the controller runs while it is on (module docs).

    Args:
        session: The Teleop session (``jog.session.active_session()``).
        scene:   The scene hub (``obstacles()``, ``torso_from_scene()``,
                 ``latest_cloud()``).
        watch:   What the move is.
    """

    def __init__(
        self,
        session: Any,
        scene: Any,
        watch: Watch,
        *,
        rate: float = GUARD_HZ,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session = session
        self._scene = scene
        self.watch = watch
        self._period = 1.0 / float(rate)
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.verdict: Verdict | None = None
        self.cost = Cost()
        controller = getattr(session, "controller", None)
        self._controller = controller
        # The arm whose own move this watches, when each arm may have one
        # (jog/two_arms.py).
        own = hasattr(controller, "cancel_arm") and watch.arm in ("left", "right")
        self._own: str | None = watch.arm if own else None
        planner = getattr(controller, "planner", None)
        self._kin = getattr(planner, "kinematics", None)
        threshold = getattr(session, "contact_threshold", None)
        value = threshold() if threshold is not None else None
        self._watchdog = ContactWatchdog(
            CONTACT_TORQUE_NM if value is None else float(value)
        )
        self.feel: Feel | None = None
        if (
            watch.touch
            and watch.feel is not None
            and watch.arm in ("left", "right")
            and self._kin is not None
            and self._watchdog.threshold > 0  # 0: contact sensing is off
        ):
            self.feel = Feel(
                self._kin, watch.arm, watch.feel, self._push,
                force_n=touch_force(watch.feel_force), after=watch.feel_after,
            )  # fmt: skip
        self._behind_since: float | None = None
        self._scene_at = -math.inf
        self._prepared: Any = None
        # The move's start pose, and the scene as it was then (prepared).
        self._start_q: np.ndarray | None = None
        self._at_start: Any = None
        self._track_at = -math.inf
        self._track_votes: list[tuple[str, np.ndarray | None]] = []
        self.watched = 0
        """How many ticks saw the move running."""

    # -- running ---------------------------------------------------------------

    @property
    def can_watch(self) -> bool:
        """Whether the session shows its running move (a fake doesn't)."""
        return hasattr(self._controller, "running_move")

    def start(self) -> MoveGuard:
        if self.can_watch:
            self._thread = threading.Thread(
                target=self._run, name="agent-guard", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(2.0)

    def __enter__(self) -> MoveGuard:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
        if self.cost.ticks:
            _logger.debug("agent guard: %s", self.cost.summary())

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                verdict = self.tick()
            except Exception:  # noqa: BLE001 - a failed check never stops the arm
                _logger.exception("agent guard: a check failed")
                verdict = None
            self.cost.add(time.perf_counter() - started)
            if verdict is not None:
                self._trip(verdict)
                return
            self._stop.wait(max(0.0, self._period - (time.perf_counter() - started)))

    def _trip(self, verdict: Verdict) -> None:
        self.verdict = verdict
        _logger.info(
            "agent guard: stopped the move (%s): %s", verdict.kind, verdict.message
        )
        try:
            if self._beside() and (
                verdict.kind in ("follow", "moved")
                or (verdict.kind == "contact" and self.watch.touch)
            ):
                # This arm's own business: the other arm's move goes on.
                # Anything else in the way stops both.
                self._controller.cancel_arm(self._own)
            else:
                self._session.cancel()
        except Exception:  # noqa: BLE001 - the agent still sees the verdict
            _logger.exception("agent guard: stopping the move failed")
        if verdict.kind == "contact":
            limp = getattr(self._session, "request_limp", None)
            if not self.watch.touch and limp is not None and self._on_robot():
                # A collision on the way: the arms go limp, as after a
                # contact in a return to rest, until Go to rest.
                limp(verdict.message)
            else:
                self._relieve()

    # -- one check ---------------------------------------------------------------

    def tick(self) -> Verdict | None:
        """Check the running move once; the verdict when it must stop."""
        move = self._running()
        if move is None:
            return None
        self.watched += 1
        _id, arm, trajectory, sent = move
        sides = ("left", "right") if arm == "both" else (arm,)
        now = self._clock()
        index = min(max(sent - 1, 0), len(trajectory) - 1)
        q_now = self._both_arms(trajectory[index])
        if self._start_q is None:
            self._start_q = self._both_arms(trajectory[0])
        verdict = self._contact(sides, now)
        if verdict is None:
            verdict = self._scene_check(trajectory, index, q_now, sides, now)
        if verdict is None and not self.watch.touch:
            verdict = self._arm_check(sides)
        if verdict is None and self.watch.track is not None:
            verdict = self._follow(q_now, now)
        return verdict

    def _running(self) -> Any:
        """The move this watches, while it runs."""
        if self._own is not None and self._controller.two_moves:
            return self._controller.running_move(self._own)
        return self._controller.running_move()

    def _beside(self) -> bool:
        """Whether the other arm has a move of its own now."""
        if self._own is None or not self._controller.two_moves:
            return False
        other = "right" if self._own == "left" else "left"
        return self._controller.running_move(other) is not None

    def _both_arms(self, q: Any) -> np.ndarray:
        """``q`` from the watched move's trajectory, with the other arm
        where it is now: it may have a move of its own."""
        q = np.asarray(q, np.float64).copy()
        if self._own is not None:
            other = slice(*_span("right" if self._own == "left" else "left"))
            q[other] = np.asarray(self._controller.current_q(), np.float64)[other]
        return q

    def _push(self) -> np.ndarray | None:
        """The moving arm's torque residuals now (Nm). On the robot, the raw
        ones the servo reads: the session's are smoothed for the headset's
        rumble, and take a light upward push on a half-closed gripper for a
        lighter load."""
        read = None
        if self._on_robot():
            from ..servo.contact import residuals_reader  # noqa: PLC0415

            read = residuals_reader()
        if read is None:
            read = getattr(self._session, "contact_torques", None)
        try:
            both = None if read is None else read()
        except Exception:  # noqa: BLE001 - no reading this tick
            return None
        return None if both is None else both[0 if self.watch.arm == "left" else 1]

    def _arm_q(self, side: str) -> np.ndarray:
        """``side``'s joints: measured when fresh, else as commanded."""
        q = self._measured()
        if q is None:
            q = np.asarray(self._controller.current_q(), np.float64)
        return np.asarray(q, np.float64)[slice(*_span(side))]

    def _tip_at(self, side: str, q_arm: np.ndarray | None = None) -> np.ndarray | None:
        if self._kin is None or not hasattr(self._kin, "frames"):
            return None
        q = self._arm_q(side) if q_arm is None else q_arm
        return np.asarray(self._kin.frames(q, side).tip[0], np.float64)

    def felt_tip(self) -> np.ndarray | None:
        """For a move that ended by itself: the gripper's tip where a light
        push began that was still there at the end, or None."""
        feel = self.feel
        if feel is None or not feel.pressing or feel.began_q is None:
            return None
        return self._tip_at(self.watch.arm, feel.began_q)

    def _contact(self, sides: tuple[str, ...], now: float) -> Verdict | None:
        feel = self.feel
        if feel is not None and feel.update(
            self._arm_q(sides[0]),
            now,
            np.asarray(self._controller.current_q(), np.float64)[
                slice(*_span(sides[0]))
            ],
        ):
            return self._touched(
                f"{feel.force:.1f} N at the fingertips, over {feel.threshold:.1f}",
                self._tip_at(sides[0], feel.contact_q),
            )
        read = getattr(self._session, "contact_torques", None)
        reading = read() if read is not None else None
        if reading is not None:
            left, right = reading
            residuals = (
                left if "left" in sides else None,
                right if "right" in sides else None,
            )
            tripped = self._watchdog.update(residuals, now)
            if tripped is not None:
                joint, value = tripped
                return self._touched(f"{joint} pushed {value:.1f} Nm")
        behind = self._behind(sides)
        if behind is None or behind <= TRACKING_RAD:
            self._behind_since = None
            return None
        if self._behind_since is None:
            self._behind_since = now
            return None
        if now - self._behind_since >= TRACKING_S:
            return self._touched(f"the arm stayed {behind:.2f} rad behind its command")
        return None

    def _touched(self, detail: str, tip: np.ndarray | None = None) -> Verdict:
        arm = self.watch.arm
        who = "The arms" if arm == "both" else f"The {arm} arm"
        if self.watch.touch:
            _logger.info("agent guard: touched (%s)", detail)
            return Verdict(
                "contact",
                f"{who} touched something and stopped there.",
                tip=self._tip_at(arm) if tip is None and arm != "both" else tip,
            )
        _logger.info("agent guard: contact (%s)", detail)
        if self._on_robot() and hasattr(self._session, "request_limp"):
            return Verdict(
                "contact",
                f"Stopped: {who.lower()} pushed against something on the way, "
                "and the arms went limp. Ask the operator to free them and "
                "press Go to rest, then look again.",
            )
        return Verdict(
            "contact",
            f"Stopped: {who.lower()} pushed against something on the way. "
            "Look again, then plan around it.",
        )

    def _on_robot(self) -> bool:
        robot = getattr(self._controller, "_robot", None)
        return getattr(robot, "mode", None) == "hardware"

    def _measured(self) -> np.ndarray | None:
        """The arms' measured joints ``(14,)``, on the robot, when fresh."""
        robot = getattr(self._controller, "_robot", None)
        if getattr(robot, "mode", None) != "hardware":
            return None
        from ..scene import feed  # noqa: PLC0415

        sample = feed.latest_joints()
        if sample is None or feed.now() - sample.t > MEASURED_FRESH_S:
            return None
        return np.concatenate([sample.q_left[:7], sample.q_right[:7]])

    def _behind(self, sides: tuple[str, ...]) -> float | None:
        measured = self._measured()
        if measured is None:
            return None
        command = np.asarray(self._controller.current_q(), np.float64)
        idx = [i for side in sides for i in range(*_span(side))]
        return float(np.max(np.abs(measured[idx] - command[idx])))

    def _relieve(self) -> None:
        """After a contact on the robot, hold the moving arm where it is
        (its measured pose), so it doesn't keep pushing. Skipped when the
        reading is off from the command by more than :data:`RELIEVE_RAD`."""
        measured = self._measured()
        if measured is None:
            return
        end = time.monotonic() + 0.2
        while self._running() is not None and time.monotonic() < end:
            time.sleep(0.005)
        command = np.asarray(self._controller.current_q(), np.float64)
        sides = ("left", "right") if self.watch.arm == "both" else (self.watch.arm,)
        idx = [i for side in sides for i in range(*_span(side))]
        if float(np.max(np.abs(measured[idx] - command[idx]))) > RELIEVE_RAD:
            return
        if self._own is not None:
            # Only this arm: the other one may be moving.
            self._controller.hold_arm(self._own, measured[idx])
            return
        q = command.copy()
        q[idx] = measured[idx]
        self._controller.hold_command(q.astype(np.float32))

    # -- the scene -----------------------------------------------------------------

    def _target(self) -> np.ndarray | None:
        """The target in the torso frame now."""
        target = self.watch.target
        if target is None:
            return None
        T_then = self.watch.T_scene_torso
        if T_then is None:
            return np.asarray(target, np.float64)
        T_now = self._scene.torso_from_scene()
        if T_now is None:
            return np.asarray(target, np.float64)
        p = T_then[:3, :3] @ np.asarray(target, np.float64) + T_then[:3, 3]
        T = np.asarray(T_now, np.float64)
        return T[:3, :3] @ p + T[:3, 3]

    def _refresh(self, q_now: np.ndarray) -> None:
        started = time.perf_counter()
        try:
            raw = self._scene.obstacles()
        except Exception:  # noqa: BLE001 - checked without the scene
            _logger.debug("agent guard: reading the scene failed", exc_info=True)
            raw = None
        if raw is not None and len(raw) and self.watch.ignore is not None:
            ignore = np.asarray(self.watch.ignore, np.float64).reshape(-1, 3)
            if len(ignore) and hasattr(raw, "without_near"):
                raw = raw.without_near(ignore, IGNORE_M)
        if raw is None or not len(raw):
            self._prepared = None
        else:
            target = self._target()
            near, hand = self.watch.target_m
            self._prepared = self._kin.scene_obstacles(
                raw,
                q_now,
                [] if target is None else [target],
                target_radius=near,
                hand_radius=hand,
            )
            if self._at_start is None and self._start_q is not None:
                # Ghosts are what lies on the arm where the move started;
                # anything the arm comes close to later is real.
                self._at_start = self._kin.scene_obstacles(
                    raw,
                    self._start_q,
                    [] if target is None else [target],
                    target_radius=near,
                    hand_radius=hand,
                )
        self.cost.scene_reads += 1
        self.cost.scene_s += time.perf_counter() - started

    def _scene_check(
        self,
        trajectory: list[np.ndarray],
        index: int,
        q_now: np.ndarray,
        sides: tuple[str, ...],
        now: float,
    ) -> Verdict | None:
        kin = self._kin
        if kin is None or getattr(self._scene, "obstacles", None) is None:
            return None
        if now - self._scene_at >= SCENE_REFRESH_S:
            self._scene_at = now
            self._refresh(q_now)
        prepared = self._prepared
        if prepared is None:
            return None
        rate = float(getattr(self._controller, "rate", 125.0))
        ahead = _poses_ahead(trajectory, index, round(LOOKAHEAD_S * rate))
        if not ahead:
            return None
        # Points this close to the arms where they are now are left out.
        here = [kin.capsules(q_now[kin.indices(s)], s)[:3] for s in ("left", "right")]
        here_a = np.concatenate([h[0] for h in here])
        here_b = np.concatenate([h[1] for h in here])
        here_r = np.concatenate([h[2] for h in here])
        ghost = OBSTACLE_SELF_M + prepared.radius
        within = STOP_GAP_M + prepared.radius
        for q in ahead:
            for side in sides:
                a, b, radius, hand = kin.capsules(q[kin.indices(side)], side)
                hand_points = prepared if prepared.hand is None else prepared.hand
                for which, points in ((~hand, prepared), (hand, hand_points)):
                    if not which.any() or not len(points):
                        continue
                    idx = points_near_capsules(
                        points, a[which], b[which], radius[which], within
                    )
                    if not len(idx):
                        continue
                    found = points.points[idx]
                    found = found[capsule_gaps(found, here_a, here_b, here_r) > ghost]
                    if not len(found):
                        continue
                    gaps = capsule_gaps(found, a[which], b[which], radius[which])
                    gap = float(gaps.min() - points.radius)
                    # Where it is, to tell the arm's own trace from a thing.
                    _logger.info(
                        "agent guard: scene point at %s cm (torso) is %.1f cm "
                        "from the %s arm's path",
                        np.round(found[int(np.argmin(gaps))] * 100.0, 1).tolist(),
                        gap * 100.0,
                        side,
                    )
                    return self._blocked(side, max(0.0, gap))
        return None

    def _arm_check(self, sides: tuple[str, ...]) -> Verdict | None:
        """The measured arm against the scene as it was at the start."""
        kin = self._kin
        start = self._at_start
        if kin is None or start is None or not len(start):
            return None
        measured = self._measured()
        if measured is None:
            return None
        within = ARM_GAP_M + start.radius
        for side in sides:
            a, b, radius, hand = kin.capsules(measured[slice(*_span(side))], side)
            hand_points = start if start.hand is None else start.hand
            for which, points in ((~hand, start), (hand, hand_points)):
                if not which.any() or not len(points):
                    continue
                idx = points_near_capsules(
                    points, a[which], b[which], radius[which], within
                )
                if not len(idx):
                    continue
                gap = float(
                    capsule_gaps(
                        points.points[idx], a[which], b[which], radius[which]
                    ).min()
                    - points.radius
                )
                who = f"The {side} arm"
                return Verdict(
                    "obstacle",
                    f"Stopped: {who.lower()} came {_cm(max(0.0, gap))} cm from "
                    "something in the 3D scene. Look again, then plan around "
                    "it with more room.",
                    gap_m=max(0.0, gap),
                )
        return None

    def _blocked(self, side: str, gap: float) -> Verdict:
        who = "the arms" if self.watch.arm == "both" else f"the {side} arm"
        return Verdict(
            "obstacle",
            f"Stopped: the 3D scene shows something {_cm(gap)} cm from "
            f"{who}'s path. Look again, then try another way, or ask the "
            "operator to clear it.",
            gap_m=gap,
        )

    # -- the object ------------------------------------------------------------------

    def _follow(self, q_now: np.ndarray, now: float) -> Verdict | None:
        track = self.watch.track
        if now - self._track_at < 1.0 / TRACK_HZ:
            return None
        self._track_at = now
        started = time.perf_counter()
        arms = None
        kin = self._kin
        if kin is not None:
            caps = [
                kin.capsules(q_now[kin.indices(s)], s)[:3] for s in ("left", "right")
            ]
            arms = tuple(np.concatenate([c[i] for c in caps]) for i in range(3))
        try:
            seen = track.sample(arms)
        finally:
            self.cost.track_reads += 1
            self.cost.track_s += time.perf_counter() - started
        if seen is None:
            # A camera model slower than the arm: the move waits for it.
            late = getattr(track, "late", None)
            if late is not None and late():
                return Verdict("wait", "Waiting for the camera to see the object.")
            return None
        self._track_votes.append(seen)
        self._track_votes = self._track_votes[-TRACK_AGREE:]
        if len(self._track_votes) < TRACK_AGREE:
            return None
        kinds = {kind for kind, _ in self._track_votes}
        if kinds == {"gone"}:
            return Verdict(
                "gone",
                "Stopped: the object is no longer where you chose it. Look again.",
            )
        if kinds != {"seen"}:
            return None
        shift = self._track_votes[-1][1]
        assert shift is not None
        moved = float(np.linalg.norm(shift))
        news = float(np.linalg.norm(shift - track.applied))
        if moved > FOLLOW_M:
            return Verdict(
                "moved",
                f"Stopped: the object moved {_cm(moved)} cm from where you "
                "chose it. Look again.",
                shift=shift,
            )
        if news >= FOLLOW_MIN_M:
            if self.watch.touch:
                return Verdict(
                    "moved",
                    f"Stopped: the object moved {_cm(news)} cm as the gripper "
                    "came in. Look again.",
                    shift=shift,
                )
            return Verdict("follow", f"The object moved {_cm(news)} cm.", shift=shift)
        return None


def _span(side: str) -> tuple[int, int]:
    return (0, 7) if side == "left" else (7, 14)


def _poses_ahead(
    trajectory: list[np.ndarray], index: int, count: int
) -> list[np.ndarray]:
    """Poses along the next ``count`` samples after ``index``, at most
    :data:`CHECK_STEP_RAD` apart (and at most :data:`MAX_POSES`), the last
    one included."""
    end = min(len(trajectory), index + 1 + max(1, count))
    if end <= index + 1:
        return []
    q = np.asarray(trajectory[index:end], np.float64)
    steps = np.max(np.abs(np.diff(q, axis=0)), axis=1)
    travel = np.concatenate([[0.0], np.cumsum(steps)])
    if travel[-1] < 1e-6:
        return []
    marks = np.arange(CHECK_STEP_RAD, travel[-1], CHECK_STEP_RAD)
    picks = list(np.searchsorted(travel, marks)) + [len(q) - 1]
    if len(picks) > MAX_POSES:
        keep = np.linspace(0, len(picks) - 1, MAX_POSES).round().astype(int)
        picks = [picks[i] for i in keep]
    return [q[i] for i in dict.fromkeys(int(p) for p in picks)]
