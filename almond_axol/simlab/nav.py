"""Driving to a place, standing in for the map's navigation.

It answers the same requests as ``LidarHub.nav_request`` (drive to a point or
a waypoint, stop) and reports the same states. The base is steered through the
controller's autopilot, as ``nav/follow.py`` steers the robot's, and the pose
comes from the session's simulated localization. A drive whose straight way
runs the base into furniture is refused: there is no search for a way round.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

# The base's half length and width with a little room (m), and what counts as
# there (m, rad).
HALF = (0.29, 0.29)
THERE_M, THERE_RAD = 0.015, math.radians(1.0)
SPEED, TURN = 0.35, 0.35


class SimNav:
    """See the module docs. ``waypoints`` are the map's named places."""

    def __init__(
        self, session: Any, waypoints: dict[str, tuple[float, float, float]] | None
    ) -> None:
        self._session = session
        self._world = session.world
        self.waypoints = dict(waypoints or {})
        self._lock = threading.Lock()
        self._goals: list[tuple[float, float, float]] = []
        self._state, self._message = "idle", ""
        self._stuck = 0

    # -- what the chat asks ------------------------------------------------------------

    def request(self, message: dict[str, Any]) -> str | None:
        kind = message.get("type")
        if kind == "nav-stop":
            self.take_over("Stopped.")
            return None
        if kind != "nav-goto":
            return "The simulator's navigation only drives to a place."
        goals = []
        for target in message.get("targets") or [message]:
            name = target.get("waypoint")
            if name is not None:
                if name not in self.waypoints:
                    known = ", ".join(self.waypoints) or "none"
                    return f"There is no waypoint {name!r}. Waypoints: {known}."
                goals.append(self.waypoints[name])
                continue
            x, y = float(target["x"]), float(target["y"])
            at = goals[-1] if goals else self._session.localized()
            yaw = target.get("yaw")
            goals.append(
                (x, y, math.atan2(y - at[1], x - at[0]) if yaw is None else float(yaw))
            )
        blocked = self._in_the_way(goals[0])
        if blocked:
            return f"The {blocked} is in the way of the base there."
        with self._lock:
            self._goals = goals
            self._state, self._message, self._stuck = "driving", "", 0
        self._session.set_autopilot(self)
        return None

    def now(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "message": self._message,
            "waypoints": [{"name": n} for n in self.waypoints],
            "driveBlocker": None,
        }

    def pose(self) -> tuple[float, float, float]:
        return self._session.localized()

    # -- steering --------------------------------------------------------------------------

    def base_command(self, now: float) -> tuple[float, float, float] | None:  # noqa: ARG002
        with self._lock:
            if self._state != "driving" or not self._goals:
                return None
            x, y, yaw = self._session.localized()
            gx, gy, gyaw = self._goals[0]
            dx, dy = gx - x, gy - y
            turn = math.remainder(gyaw - yaw, 2 * math.pi)
            away = math.hypot(dx, dy)
            if away < THERE_M and abs(turn) < THERE_RAD:
                self._goals.pop(0)
                if not self._goals:
                    self._state = "arrived"
                    return 0.0, 0.0, 0.0
                return 0.0, 0.0, 0.0
            if self._world.base_blocked is not None:
                self._stuck += 1
                if self._stuck > 60:
                    self._goals = []
                    self._state = "failed"
                    self._message = (
                        f"The base can't go on: it is against the "
                        f"{self._world.base_blocked}."
                    )
                    return 0.0, 0.0, 0.0
            speed = 0.0 if away < THERE_M / 2 else min(SPEED, max(0.06, 1.6 * away))
            c, s = math.cos(yaw), math.sin(yaw)
            vx = (c * dx + s * dy) / max(away, 1e-9) * speed
            vy = (-s * dx + c * dy) / max(away, 1e-9) * speed
            wz = 0.0
            if abs(turn) >= THERE_RAD / 2:
                wz = math.copysign(min(TURN, max(0.05, 1.2 * abs(turn))), turn)
            return vx, vy, wz

    def take_over(self, message: str) -> None:
        with self._lock:
            if self._state == "driving":
                self._state, self._message = "stopped", message
            self._goals = []

    # -- the room ---------------------------------------------------------------------------------

    def _furniture(self) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """Every fixed shape low enough to meet the base or the column:
        (name, centre, axes, half sizes)."""
        w = self._world
        m, d = w.model, w.data
        out = []
        for g in np.flatnonzero(w._geom_static & ~w.robot_geoms):  # noqa: SLF001
            if m.geom_contype[g] == 0 or w.geom_names[g] == "floor":
                continue
            R = d.geom_xmat[g].reshape(3, 3)
            half = m.geom_aabb[g][3:]
            centre = d.geom_xpos[g] + R @ m.geom_aabb[g][:3]
            out.append((w._called(int(g)), centre, R, half))  # noqa: SLF001
        return out

    def _in_the_way(self, goal: tuple[float, float, float]) -> str | None:
        start = np.array(self._session.localized())
        end = np.array(goal, np.float64)
        end[2] = start[2] + math.remainder(end[2] - start[2], 2 * math.pi)
        steps = max(2, int(np.linalg.norm((end - start)[:2]) / 0.03) + 1)
        gaps = []
        for name, centre, R, half in self._furniture():
            reach = np.abs(R) @ half
            # The base and its deck are this tall; the lift's column stands
            # behind the deck's middle.
            if centre[2] - reach[2] > 0.45:
                continue
            for f in np.linspace(0.0, 1.0, steps):
                p = start + (end - start) * f
                c, s = math.cos(p[2]), math.sin(p[2])
                dx, dy = centre[0] - p[0], centre[1] - p[1]
                here = abs(c * dx + s * dy) - HALF[0] - reach[0]
                beside = abs(-s * dx + c * dy) - HALF[1] - reach[1]
                gaps.append((max(here, beside), f, name))
        hit = [g for g in gaps if g[0] < 0.0]
        if not hit:
            return None
        # Standing against a table already is no reason to refuse a drive off.
        worst = min(hit)
        first = [g[0] for g in gaps if g[1] == 0.0 and g[2] == worst[2]]
        if first and worst[0] >= min(first) - 0.005:
            return None
        return worst[2]
