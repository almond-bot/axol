"""Follow a planned path with an omni-wheel base.

Jelly can move in any direction while turning, so the follower steers the
velocity straight at a point :attr:`DriveConfig.lookahead` metres further
along the path, and turns independently. Speed is capped by
:attr:`DriveConfig.max_speed` and by a braking profile (``v = sqrt(2·a·d)``)
so the base, whose command ramps at a limited rate, stops on the goal
instead of past it.

The heading depends on the room around the path. The planner marks *tight*
stretches (see :meth:`~.planner.Planner.tight_spans`), where the base fits
only lined up with the path and has no room to turn on the spot:

- Where there is room, it faces the way it drives, like a car, and turns
  on the spot first when the path sets off in another direction. Within
  :attr:`DriveConfig.face_until` of the goal it turns to the goal heading.
- Within :attr:`DriveConfig.prepare_distance` of a tight stretch, it turns
  so the square base is lined up with the path into it. Any multiple of 90°
  to the travel direction works; it takes the one closest to its heading
  (to the goal heading if the stretch ends at the goal). It stops short of
  the stretch until it is lined up within :attr:`DriveConfig.align_tolerance`.
- In a tight stretch, it keeps lined up with the path and drives at up to
  :attr:`DriveConfig.tight_speed`.
- At a tight goal, it arrives at the lined-up heading instead of turning to
  the goal heading against a wall.

Commands come out in metres and radians per second in the base frame
(+x forward, +y left, +wz counter-clockwise); :meth:`DriveConfig.normalize`
turns them into Jelly's ``[-1, 1]`` command.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import Pose2D, wrap_angle


@dataclass
class DriveConfig:
    """Speeds and tolerances for autonomous driving.

    Attributes:
        max_speed:    Top speed while navigating (m/s).
        max_turn:     Top turn rate while navigating (rad/s).
        accel:        Braking rate the speed profile assumes (m/s²). Keep it
                      at or below what the base can do, or it overshoots.
        lookahead:    How far ahead on the path to steer toward (m).
        goal_tolerance: Distance from the goal that counts as arrived (m).
        yaw_tolerance: Heading error that counts as arrived (deg).
        heading_gain: Turn rate per radian of heading error (1/s).
        position_gain: Speed per metre of error on the final approach (1/s).
        min_speed:    Slowest useful speed before arriving (m/s).
        base_max_linear: Jelly's speed at a full command (m/s).
        base_max_angular: Jelly's turn rate at a full command (rad/s).
        tight_speed:  Top speed in a tight stretch of the path (m/s).
        tight_lookahead: Lookahead in and just before a tight stretch (m).
        align_tolerance: How closely the base lines up before it enters a
                      tight stretch, and holds it inside one (deg).
        prepare_distance: How far before a tight stretch it starts lining
                      up instead of turning toward the goal heading (m).
        hold_short:   Where it waits to line up, this far before the
                      tight stretch (m).
        face_travel:  Face the way it drives where there is room, instead
                      of sliding sideways at the goal heading.
        face_until:   How far from the goal it stops facing the way it
                      drives and turns to the goal heading (m).
        slow_turn:    Heading error (deg) from the way it drives above
                      which it slows down, and...
        turn_first:   ...at which it stops and turns on the spot. Lining up
                      for a tight stretch, it slows above
                      ``align_tolerance`` and turns on the spot from
                      ``slow_turn``.
    """

    max_speed: float = 0.3
    max_turn: float = 0.6
    accel: float = 0.12
    lookahead: float = 0.5
    goal_tolerance: float = 0.08
    yaw_tolerance: float = 5.0
    heading_gain: float = 1.5
    position_gain: float = 1.0
    min_speed: float = 0.04
    base_max_linear: float = 0.7
    base_max_angular: float = 1.5
    tight_speed: float = 0.15
    tight_lookahead: float = 0.3
    align_tolerance: float = 3.0
    prepare_distance: float = 0.8
    hold_short: float = 0.05
    face_travel: bool = True
    face_until: float = 0.5
    slow_turn: float = 15.0
    turn_first: float = 45.0

    def normalize(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        clip = lambda v: max(-1.0, min(1.0, v))  # noqa: E731
        return (
            clip(vx / self.base_max_linear),
            clip(vy / self.base_max_linear),
            clip(wz / self.base_max_angular),
        )


@dataclass
class DriveCommand:
    vx: float
    vy: float
    wz: float
    remaining: float
    arrived: bool


# Half the stretch of path that sets the direction to line up with (m), and
# half the chord each sample of it takes. The chords smooth the staircase a
# raw cell path takes through a slanted doorway.
_WINDOW = 0.3
_CHORD = 0.15
_QUARTER = math.pi / 2


def lined_up(direction: float, reference: float) -> float:
    """The heading lined up with ``direction`` (any multiple of 90° to it,
    since the base is square) closest to ``reference``."""
    k = round(wrap_angle(reference - direction) / _QUARTER)
    return wrap_angle(direction + k * _QUARTER)


class PathFollower:
    """Track one path to a final heading. Call :meth:`command` every frame.

    ``tight`` lists the stretches of the path with no room to turn, as
    ``(start, end)`` distances along it (from
    :meth:`~.planner.Planner.tight_spans`). Without it the whole path counts
    as roomy.
    """

    def __init__(
        self,
        path: list[tuple[float, float]],
        goal_yaw: float | None,
        config: DriveConfig | None = None,
        tight: list[tuple[float, float]] | None = None,
    ) -> None:
        if not path:
            raise ValueError("empty path")
        self.config = config or DriveConfig()
        self.path = np.asarray(path, float)
        if len(self.path) == 1:
            self.path = np.vstack([self.path, self.path])
        seg = np.diff(self.path, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self.goal = self.path[-1]
        self.goal_yaw = goal_yaw
        self.progress = 0.0  # arc length of the closest point (never goes back)
        self.tight = sorted(
            (max(0.0, float(a)), min(self.length, float(b)))
            for a, b in (tight or [])
            if b >= a
        )
        self.goal_tight = bool(self.tight) and self.tight[-1][1] >= self.length - 1e-6
        # The direction into each stretch, and at the end of a tight goal.
        self._entry = [
            self._square_direction(min(a + _WINDOW, b), a, b) for a, b in self.tight
        ]
        self._end = (
            self._square_direction(self.length, self.tight[-1][0], self.length)
            if self.goal_tight
            else 0.0
        )

    def _project(self, p: np.ndarray) -> float:
        best_s, best_d = self.progress, math.inf
        for i, (a, length) in enumerate(zip(self.path[:-1], self.seg_len, strict=True)):
            if self.cum[i + 1] < self.progress - 0.3:
                continue
            if length < 1e-9:
                t = 0.0
            else:
                t = float(
                    np.clip(np.dot(p - a, self.path[i + 1] - a) / length**2, 0, 1)
                )
            q = a + t * (self.path[i + 1] - a)
            d = float(np.hypot(*(p - q)))
            if d < best_d - 1e-9:
                best_d, best_s = d, float(self.cum[i] + t * length)
        return max(best_s, self.progress)

    def _point_at(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.length)
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(i, len(self.seg_len) - 1)
        length = self.seg_len[i]
        t = 0.0 if length < 1e-9 else (s - self.cum[i]) / length
        return self.path[i] + t * (self.path[i + 1] - self.path[i])

    def _direction(self, a: float, b: float) -> float:
        """Heading of the path from distance ``a`` to ``b`` along it."""
        d = self._point_at(b) - self._point_at(a)
        if float(np.hypot(*d)) < 0.05:
            # Too short to tell: widen it.
            a, b = max(0.0, a - _WINDOW), min(self.length, b + _WINDOW)
            d = self._point_at(b) - self._point_at(a)
        if float(np.hypot(*d)) < 1e-6:
            d = self.path[-1] - self.path[0]
        return math.atan2(float(d[1]), float(d[0]))

    def _square_direction(self, s: float, a: float, b: float) -> float:
        """The path's direction around ``s``, within ``[a, b]``, modulo 90°.

        Averaged over a window as angles times four, the base's symmetry: a
        square corner in the path doesn't change it, so the base slides round
        the corner instead of turning in it.
        """
        cx = cy = 0.0
        for offset in np.arange(-_WINDOW, _WINDOW + 1e-9, 0.1):
            c = min(max(s + offset, a), b)
            theta = self._direction(max(c - _CHORD, a), min(c + _CHORD, b))
            cx += math.cos(4 * theta)
            cy += math.sin(4 * theta)
        if math.hypot(cx, cy) < 1e-6:
            return self._direction(max(s - _WINDOW, a), min(s + _WINDOW, b))
        return math.atan2(cy, cx) / 4

    def _span_at(self, s: float) -> int | None:
        for i, (a, b) in enumerate(self.tight):
            if a <= s <= b:
                return i
        return None

    def _next_span(self, s: float) -> int | None:
        for i, (a, _) in enumerate(self.tight):
            if a > s:
                return i
        return None

    def command(self, pose: Pose2D, speed_limit: float | None = None) -> DriveCommand:
        cfg = self.config
        p = np.array([pose.x, pose.y])
        self.progress = self._project(p)
        s = self.progress
        to_goal = self.goal - p
        d_goal = float(np.hypot(*to_goal))
        remaining = max(self.length - s, d_goal)
        tol_yaw = math.radians(cfg.yaw_tolerance)
        tol_align = math.radians(cfg.align_tolerance)

        inside = self._span_at(s)
        ahead = self._next_span(s)
        to_next = math.inf if ahead is None else self.tight[ahead][0] - s
        preparing = inside is None and to_next <= cfg.prepare_distance

        # Where there is room, face the way the path goes.
        travel = None
        if (
            cfg.face_travel
            and inside is None
            and not preparing
            and remaining > cfg.face_until
        ):
            way = self._point_at(s + cfg.lookahead) - p
            if float(np.hypot(*way)) > 0.05:
                travel = math.atan2(way[1], way[0])

        # Which heading to hold now, and how closely.
        if inside is not None:
            a, b = self.tight[inside]
            target, tol = lined_up(self._square_direction(s, a, b), pose.yaw), tol_align
        elif preparing:
            final = self.goal_tight and ahead == len(self.tight) - 1
            ref = self.goal_yaw if final and self.goal_yaw is not None else pose.yaw
            target, tol = lined_up(self._entry[ahead], ref), tol_align
        elif travel is not None:
            target, tol = travel, tol_yaw
        else:
            target, tol = self.goal_yaw, tol_yaw
        err = 0.0 if target is None else wrap_angle(target - pose.yaw)

        # The heading to arrive at: the goal's, unless the goal is tight.
        if self.goal_yaw is None:
            arrive = None
        elif self.goal_tight:
            arrive = lined_up(self._end, pose.yaw)
        else:
            arrive = self.goal_yaw
        arrive_err = 0.0 if arrive is None else wrap_angle(arrive - pose.yaw)
        if d_goal <= cfg.goal_tolerance and abs(arrive_err) <= tol_yaw:
            return DriveCommand(0.0, 0.0, 0.0, 0.0, True)

        top = cfg.max_speed if speed_limit is None else min(cfg.max_speed, speed_limit)
        lookahead = cfg.lookahead
        if inside is not None:
            top = min(top, cfg.tight_speed)
            lookahead = cfg.tight_lookahead
        elif ahead is not None:
            # Slow down into the stretch, and don't steer into it early.
            top = min(top, math.sqrt(cfg.tight_speed**2 + 2 * cfg.accel * to_next))
            lookahead = min(max(to_next, cfg.tight_lookahead), cfg.lookahead)
        if d_goal <= cfg.goal_tolerance:
            v_world = np.zeros(2)
        else:
            if remaining <= lookahead:
                # Final approach: straight at the goal, proportional speed.
                direction = to_goal
                speed = min(
                    top, cfg.position_gain * d_goal, math.sqrt(2 * cfg.accel * d_goal)
                )
            else:
                direction = self._point_at(s + lookahead) - p
                speed = min(
                    top,
                    math.sqrt(2 * cfg.accel * max(remaining - cfg.goal_tolerance, 0.0)),
                )
            speed = max(speed, min(cfg.min_speed, top))
            if travel is not None or preparing:
                # Slow down to turn toward the way it drives, and turn on the
                # spot when that is well off its heading. Lining up for a
                # tight stretch, it turns on the spot sooner, so a turn that
                # overshoots settles before it gets there. There is room to
                # turn: it isn't in one yet.
                if preparing:
                    slow, stop = tol, math.radians(cfg.slow_turn)
                else:
                    slow = math.radians(cfg.slow_turn)
                    stop = math.radians(cfg.turn_first)
                speed *= float(np.clip((stop - abs(err)) / (stop - slow), 0.0, 1.0))
            if preparing and abs(err) > tol:
                # Line up where there is room: stop short of the stretch.
                room = max(to_next - cfg.hold_short, 0.0)
                speed = min(speed, math.sqrt(2 * cfg.accel * room))
            elif inside is not None and abs(err) > 3 * tol:
                speed = min(speed, cfg.min_speed)
            n = float(np.hypot(*direction))
            v_world = direction / max(n, 1e-9) * speed

        # Turn gently, so a turn doesn't slew the path.
        wz = 0.0
        if target is not None and abs(err) > tol * 0.5:
            wz = float(np.clip(cfg.heading_gain * err, -cfg.max_turn, cfg.max_turn))
            # Brake the turn like the translation.
            wz = math.copysign(
                min(abs(wz), math.sqrt(2 * cfg.accel * 2.0 * abs(err))), wz
            )
            wz = math.copysign(max(abs(wz), 0.08), wz)

        c, sn = math.cos(pose.yaw), math.sin(pose.yaw)
        vx = c * v_world[0] + sn * v_world[1]
        vy = -sn * v_world[0] + c * v_world[1]
        return DriveCommand(float(vx), float(vy), wz, remaining, False)
