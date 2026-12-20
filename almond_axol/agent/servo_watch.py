"""What watches a gripper the servo moves: the guard of a planned move, for
a motion that has no plan.

A planned move runs under a :class:`~.guard.MoveGuard`. The servo
(:mod:`almond_axol.servo`) steers the gripper by what a camera sees, so there
is no path to look ahead along. :class:`ServoWatch` makes the same checks on
where the arm is heading: where its joints would be if they went on as they
move now, for :data:`AHEAD_M` of the gripper's way at least, and no further
than the goal. A time alone isn't enough at the servo's speed: the guard
leaves out what is within 5 cm of the arm as its own trace in the scene, more
than the servo moves in a second.

**Two zones.** The fingertips count as near the object from :data:`NEAR_M`
above its top, while the servo takes them within :data:`REACH_M` of it. A
servo that stops higher (a pick's, which ends where the fingertips begin to
hide the object) never comes near: on a robot, the push the arm feels as it
steers sideways and down over a few centimetres had reached 4.7 N there, over
the light push that ends a servo near the object.

- *Near it* they may touch. A light push along the approach at the fingertips
  ends the servo (:class:`~.feel.Feel`, with a baseline that moves along), and
  so do the guard's own limits. The arm then stops pushing.
- *Further away* nothing should be touched. Only the guard's limits count: a
  joint pushed past the session's contact threshold (6 Nm), an arm that falls
  behind its command, the scene in the way, the measured arm close to the
  scene. What friction and the gravity model leave in free air stays well
  under them (``tests/data/servo_residuals.json``). On the robot the arms go
  limp after such a contact, as after one in a planned move.

Each check runs in the servo's own loop. A check that hangs stops the arm:
the jog it drives stops without a fresh command.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from ..kinematics.arm_ik import OBSTACLE_HAND_TARGET_M, OBSTACLE_TARGET_M
from .feel import Feel, touch_force
from .guard import LOOKAHEAD_S, MoveGuard, Verdict, Watch

_logger = logging.getLogger(__name__)

# The fingertips may touch something from this far above the object's top (m).
# The feel for a light push needs about 2 cm of travel for its baseline.
NEAR_M = 0.06
# ... while the servo's goal takes them this close to it (m) or closer.
REACH_M = 0.025
# The scene is checked this far ahead of the gripper (m) at least, and as far
# as it gets in LOOKAHEAD_S when that is more, in this many steps: fewer than
# the guard reads of a plan (LOOKAHEAD_S of it), so it reads all of them.
AHEAD_M = 0.12
AHEAD_STEPS = 40
# Slower than this (m/s) the gripper isn't going anywhere.
STILL_M_S = 1e-4
# The arm's speed is taken over this long (s).
SPEED_S = 0.1


def _keep(
    kept: deque[tuple[float, np.ndarray]], now: float, value: np.ndarray
) -> tuple[float, np.ndarray]:
    """Add ``value`` at ``now`` to ``kept`` and return the one from about
    :data:`SPEED_S` before."""
    kept.append((now, value))
    while len(kept) > 2 and now - kept[1][0] >= SPEED_S:
        kept.popleft()
    return kept[0]


class ServoWatch(MoveGuard):
    """The guard of one servo (see the module docs).

    Args:
        session: The Teleop session.
        scene: The scene hub.
        arm: The arm the servo moves.
        axis: The way back from the object to the wrist (torso frame, unit).
        top: The middle of the object's top as far as it is known (torso
            frame); each look at it moves it.
        past_m: How far past the tip frame the fingertips end (m).
        free_m: The zone round the target that a move which touches nothing
            leaves out of the scene (m: every shape, the hand).
    """

    def __init__(
        self,
        session: Any,
        scene: Any,
        arm: str,
        axis: np.ndarray,
        *,
        top: np.ndarray | None = None,
        past_m: float = 0.0,
        free_m: tuple[float, float] = (0.03, 0.06),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(session, scene, Watch(arm=arm), clock=clock)
        self._axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
        self._top = None if top is None else np.asarray(top, np.float64)
        self._past = float(past_m)
        self._free = free_m
        # Where the joints and the tip were over the last SPEED_S.
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._tips: deque[tuple[float, np.ndarray]] = deque()
        self._ahead_s = 0.0
        self._over = False
        self.near = False
        """Whether the fingertips are close enough to touch the object."""
        self._checks = (
            self._kin is not None
            and hasattr(self._controller, "current_q")
            and hasattr(self._kin, "capsules")
        )

    def __call__(self, status: Any) -> str | None:
        """The servo's stop check (:data:`~almond_axol.servo.control.Guard`):
        why to stop, or None."""
        if self.verdict is not None:
            return self.verdict.message
        if not self._checks:
            return None
        self._aim(status)
        began = time.perf_counter()
        try:
            verdict = self.tick()
        except Exception:  # noqa: BLE001 - a failed check never stops the arm
            _logger.exception("agent: a check of the servo failed")
            verdict = None
        self.cost.add(time.perf_counter() - began)
        if verdict is None:
            return None
        self.verdict = verdict
        _logger.info("agent: stopped the servo (%s)", verdict.message)
        return verdict.message

    def finish(self) -> None:
        """After the servo stopped the arm: let go of what a contact pushed."""
        self._over = True
        verdict = self.verdict
        if verdict is None or verdict.kind != "contact":
            return
        limp = getattr(self._session, "request_limp", None)
        if not self.watch.touch and limp is not None and self._on_robot():
            limp(verdict.message)
        elif self._checks:
            self._relieve()

    # -- where it is, and where it is going -------------------------------------

    def _aim(self, status: Any) -> None:
        """Take where the gripper, the goal and the object are now."""
        tip = np.asarray(status.tip[0], np.float64)
        seen = status.estimate
        if seen is not None and seen.found and seen.top is not None:
            self._top = np.asarray(seen.top, np.float64)
        goal = status.goal
        point = None if goal is None else np.asarray(goal[0], np.float64)
        self.near = (
            self._top is not None
            and self._height(tip) <= NEAR_M
            and (point is None or self._height(point) <= REACH_M)
        )
        self.watch.touch = self.near
        self._ahead_s = 0.0
        if point is None:
            self.watch.target = None
            return
        self.watch.target = point
        low = self._top is not None and self._height(point) <= NEAR_M
        self.watch.target_m = (
            (OBSTACLE_TARGET_M, OBSTACLE_HAND_TARGET_M) if low else self._free
        )
        # It slows down as it comes to the goal, so it never gets past it.
        now = self._clock()
        then, before = _keep(self._tips, now, tip)
        speed = float(np.linalg.norm(tip - before)) / max(now - then, 1e-6)
        left = float(np.linalg.norm(point - tip))
        if speed > STILL_M_S:
            far = min(left, max(AHEAD_M, speed * LOOKAHEAD_S))
            self._ahead_s = far / speed

    def _height(self, tip: np.ndarray) -> float:
        """How far the fingertips of a tip there are above the object (m)."""
        assert self._top is not None
        return float((tip - self._top) @ self._axis) - self._past

    def _running(self) -> Any:
        if self._over:
            return None
        now = self._clock()
        q = np.asarray(self._controller.current_q(), np.float64).copy()
        then, before = _keep(self._recent, now, q)
        path = [q]
        if now - then > 1e-6 and self._ahead_s > 0.0:
            step = (q - before) * (self._ahead_s / (now - then) / AHEAD_STEPS)
            path += [q + step * k for k in range(1, AHEAD_STEPS + 1)]
        return 0, self.watch.arm, path, 1

    # -- contact -------------------------------------------------------------------

    def _contact(self, sides: tuple[str, ...], now: float) -> Verdict | None:
        if not self.near:
            self.feel = None
        elif self.feel is None and self._watchdog.threshold > 0:
            # A new one each time it comes near: its baseline is from here.
            self.feel = Feel(
                self._kin, self.watch.arm, self._axis, self._push,
                force_n=touch_force(),
            )  # fmt: skip
        return super()._contact(sides, now)
