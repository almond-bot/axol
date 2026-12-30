"""Navigation requests from the control panel and the headset.

The lidar socket (``/api/lidar/ws`` on the panel's port, ``/lidar/ws`` on the
headset's) hands every ``nav-*`` message here (see :mod:`.lidar_link`).
:class:`NavApi` checks it, runs it on the map's
:class:`~almond_axol.nav.session.NavSession` and builds the ``nav`` part of
the map status. The web side mirrors these types in
``web/app/src/lib/nav-protocol.ts``.

Client to server (``target`` is ``{"waypoint": name}`` or ``{"x", "y",
"yaw"?}`` in map-frame metres and radians; a point without ``yaw`` faces the
way the robot travels to it):

- ``{"type": "nav-goto", "targets": [target, ...], "loop": false}``: drive to
  each in turn, and start over after the last with ``loop``. An optional
  ``"tolerance_m"`` (0.01 to 0.3) sets how near each target counts as arrived,
  for a short exact move; without it the drive's own tolerance holds. The older
  ``{"type": "nav-goto", "x", "y"}`` and ``{"type": "nav-goto", "waypoint"}``
  still work.
- ``{"type": "nav-preview", "seq", "target", "from"?}``: plan a path without
  driving. The reply goes only to the viewer that asked::

      {"type": "nav-preview", "seq", "ok": bool, "path": [[x, y], ...],
       "length": m, "eta": s | None, "message": str | None}

  ``from`` (a target) plans a later leg of a route instead of starting
  where the robot is. This one field is an addition to the frozen contract.
- ``{"type": "nav-save-waypoint", "name", "x"?, "y"?, "yaw"?}``: save a
  waypoint there, or where the robot is without ``x`` and ``y``.
- ``{"type": "nav-update-waypoint", "name", "newName"?, "x"?, "y"?, "yaw"?}``:
  rename or move one.
- ``{"type": "nav-delete-waypoint", "name"}``. Undo saves it again.
- ``{"type": "nav-set-pose", "x", "y", "yaw"}``: tell the localizer where the
  robot is.
- ``{"type": "nav-clear-obstacles"}``: forget the remembered obstacles.
- ``{"type": "nav-find"}``: find the robot on the map again, turning in
  place to see all around and then making a few short moves if that doesn't
  find it soon (:meth:`~almond_axol.nav.session.NavSession.find`). The
  status's ``finding`` is true until it ends. It doesn't start while the
  arms move, and stops if they start.
- ``{"type": "nav-undo-map-change"}``: put back the version of the saved map
  from before its newest automatic change (see :mod:`almond_axol.nav.upkeep`).
- ``{"type": "nav-stop"}`` and ``{"type": "nav-retry"}`` (look for a way
  again, or pick up a route that failed). Stop also ends a tour.
- ``{"type": "nav-tour-start"}`` and ``{"type": "nav-tour-stop"}``: while a
  saved map is being updated, drive a tour of it (see
  :mod:`almond_axol.nav.tour`), or stop the tour. Stopping leaves the update
  open, so the operator can drive by hand and save. A tour keeps to the
  route the map was driven on by hand, this update's drives by hand
  included, and drives back to where it started at the end.
  ``{"type": "nav-tour-return"}`` drives a tour that stopped back to its
  start (the status's ``canReturn``). The lidar hub's
  ``{"type": "update-map", "update": true, "tour": true}`` opens the update
  and starts the tour once the update finds the robot
  (:meth:`NavApi.request_tour`).

A request that can't run gets ``{"type": "nav-error", "request": type,
"message"}``, to the viewer that sent it. The shared status's ``error``
also carries the last request's problem, for every viewer.

The map status's ``nav`` (see :meth:`NavApi.status`)::

    {"state", "message", "goal", "remaining", "path": [[x, y], ...],
     "waypoints": [{"name", "x", "y", "yaw"}], "obstacles": int,
     "driveBlocker": str | None, "error": str | None,
     "queue": [{"name": str | None, "x", "y"}], "loop": bool, "stop": int,
     "eta": s | None, "blockedAt": [x, y] | None, "waited": s | None,
     "localization": {"state": "ok" | "searching" | "lost",
                      "match": 0..1 | None},
     "finding": bool,
     "mapUpkeep": None | {"recording": bool,
                          "pending": {"added": int, "removed": int},
                          "last": None | {"time": unix s, "kind": "update" |
                                          "restore", "added"?: int,
                                          "removed"?: int, "canUndo": bool},
                          "busy": bool, "error": str | None},
     "tour": None | {"state": "waiting" | "planning" | "driving" |
                              "returning" | "done" | "stopped" |
                              "unavailable",
                     "message": str, "onRoute"?: bool, "canReturn"?: bool,
                     "total": int, "done": int,
                     "skipped": int, "next": int | None,
                     "viewpoints": [{"x", "y", "state": "todo" | "done" |
                                     "skipped"}],
                     "notes": [str], "coverage": 0..1 | None}}

``tour`` is None unless the map is being updated with a tour. ``waiting``:
the update is still finding the robot on the map. ``unavailable``: the tour
couldn't start (``message`` says why), and the update stays open for
driving by hand. ``returning``: driving back to where the tour started.
``next`` is the index of the viewpoint it is going to. ``onRoute``: the tour
keeps to the route the map was driven on (False: the map has none, so it
may drive anywhere on the map). ``canReturn``: the tour ended away from its
start, and ``nav-tour-return`` drives it back.

``mapUpkeep`` is None unless **Keep maps up to date** is on. ``pending``
counts confirmed changes not yet applied, and ``last`` is the newest change.

``queue`` is the whole route and ``stop`` the index of the stop it is going
to (``name`` is None for a picked point, or names a tour's viewpoint).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_logger = logging.getLogger(__name__)

# Most path points a status or preview carries.
PATH_POINTS = 400
# Most stops in one route.
MAX_TARGETS = 50
# A nav-goto's own arrival tolerance (m): at least, at most.
TOLERANCE_RANGE_M = (0.01, 0.3)

NO_MAP = "Pick a saved map to drive to goals."
NO_SESSION = "Start Teleop to drive to a goal."
NOT_ON_MAP = (
    "The robot isn't on the map yet. It keeps looking by itself. Wait until it "
    "is found, or drive it to a mapped area."
)
# Why a tour of the map didn't start. The panel adds what to do instead.
TOUR_NO_SESSION = "Start Teleop so the robot can drive."
ARMS_MOVING = "Wait for the arms to stop, then find the robot again."
ARMS_MOVED = "Stopped looking for the robot: the arms moved."
TOUR_NOT_ON_MAP = "The robot isn't on the map yet."
TOUR_NOT_FOUND = "The robot wasn't found on the map."
TOUR_NOT_UPDATING = "Press Update map to tour the map."
TOUR_NO_NAV = "This map can't be toured."
TOUR_NO_RETURN = "There's no tour to drive back from."
# Seconds an update has to find the robot before its tour gives up.
TOUR_FIND_S = 20.0

Reply = Callable[[dict[str, Any]], None]


class _BadRequest(ValueError):
    """A request the operator can fix; its text is shown as is."""


@dataclass
class Target:
    """A place to go: a saved waypoint, or a point with an optional heading."""

    waypoint: str | None = None
    x: float = 0.0
    y: float = 0.0
    yaw: float | None = None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def parse_target(raw: Any) -> Target:
    """A target from a message. Raises :class:`ValueError` with a reason to show."""
    if not isinstance(raw, dict):
        raise _BadRequest("Pick a waypoint or a spot on the map.")
    waypoint = raw.get("waypoint")
    if waypoint is not None:
        if not isinstance(waypoint, str) or not waypoint.strip():
            raise _BadRequest("Pick a waypoint or a spot on the map.")
        return Target(waypoint=waypoint)
    x, y = _number(raw.get("x")), _number(raw.get("y"))
    if x is None or y is None:
        raise _BadRequest("That spot isn't on the map. Pick another one.")
    yaw = raw.get("yaw")
    heading = None
    if yaw is not None:
        heading = _number(yaw)
        if heading is None:
            raise _BadRequest("That heading isn't a number. Drag the arrow again.")
    return Target(x=x, y=y, yaw=heading)


def parse_targets(message: dict[str, Any]) -> list[Target]:
    """The targets of a ``nav-goto``, in the new form or either older one."""
    raw = message.get("targets")
    if raw is None:
        # Older forms: one waypoint or one point, on the message itself.
        return [parse_target(message)]
    if not isinstance(raw, list) or not raw:
        raise _BadRequest("Pick at least one waypoint or spot to go to.")
    if len(raw) > MAX_TARGETS:
        raise _BadRequest(f"A route can have up to {MAX_TARGETS} stops.")
    return [parse_target(t) for t in raw]


def _name(message: dict[str, Any], key: str = "name") -> str:
    value = message.get(key)
    return value.strip() if isinstance(value, str) else ""


def _thin(path: list[tuple[float, float]]) -> list[list[float]]:
    step = max(1, -(-len(path) // PATH_POINTS))
    shown = list(path[::step])
    if path and shown[-1] != path[-1]:
        shown.append(path[-1])
    return [[round(float(x), 3), round(float(y), 3)] for x, y in shown]


def _key_message(exc: BaseException) -> str:
    return str(exc.args[0] if exc.args else exc)


def _upkeep(info: Any) -> dict[str, Any] | None:
    """The status's ``mapUpkeep`` from :meth:`NavSession.map_upkeep_status`."""
    if not isinstance(info, dict):
        return None
    last = info.get("last")
    if isinstance(last, dict):
        last = {
            k: last[k]
            for k in ("time", "kind", "added", "removed", "canUndo")
            if k in last
        }
    else:
        last = None
    pending = info.get("pending") or {}
    return {
        "recording": bool(info.get("recording")),
        "pending": {
            "added": int(pending.get("added", 0)),
            "removed": int(pending.get("removed", 0)),
        },
        "last": last,
        "busy": bool(info.get("busy")),
        "error": info.get("error"),
    }


def _upkeep_key(info: Any) -> tuple[Any, ...] | None:
    """What of the map upkeep, when changed, should reach viewers at once."""
    if not isinstance(info, dict):
        return None
    last = info.get("last") or {}
    pending = info.get("pending") or {}
    return (
        bool(info.get("busy")),
        info.get("error"),
        last.get("time"),
        bool(pending.get("added")) or bool(pending.get("removed")),
    )


def _in_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="nav-preview", daemon=True).start()


class _MapAutopilot:
    """The drive session's handle on the map's navigation (a ``BaseAutopilot``).

    Taking over also ends a tour of the map (``tour``), even one still
    planning, so it never starts driving under the operator's hands.
    ``arms_moving`` says whether the arms are moving: finding the robot
    (which moves the base on its own) stops when they start.
    """

    def __init__(self, nav: Any, arms_moving: Callable[[], bool] | None = None) -> None:
        self.nav = nav
        self.tour: Any = None
        self.arms_moving = arms_moving

    def base_command(self, now: float) -> tuple[float, float, float] | None:
        arms = self.arms_moving
        if arms is not None and getattr(self.nav, "finding", False) and arms():
            self.nav.cancel(ARMS_MOVED)
            return None
        return self.nav.drive_command(now)

    def take_over(self, message: str) -> None:
        tour = self.tour
        if tour is not None:
            tour.stop(message)
        if self.nav.navigating or getattr(self.nav, "finding", False):
            self.nav.cancel(message)


def _make_tour(nav: Any) -> Any:
    from ..nav.tour import MapTour

    return MapTour(nav)


def _tour_view(state: str, message: str) -> dict[str, Any]:
    """A tour's status with no viewpoints (waiting, or one that didn't start)."""
    return {
        "state": state,
        "message": message,
        "total": 0,
        "done": 0,
        "skipped": 0,
        "next": None,
        "viewpoints": [],
        "notes": [],
        "coverage": None,
    }


def localization(st: Any) -> dict[str, Any]:
    """How sure the robot is of where it is, in the status's words."""
    from ..nav.localization import LOST, MATCH_RATIO, OK, WEAK
    from ..nav.session import LOCALIZING, NOT_LOCALIZED

    loc = getattr(st, "localization", None)
    match = getattr(st, "match_ratio", None)
    match = None if match is None else round(float(match), 3)
    if match is not None and match < MATCH_RATIO:
        # Under the bar it isn't a match to show.
        match = None
    if loc == LOST:
        state, match = "lost", None
    elif st.state == LOCALIZING or loc in (None, LOCALIZING, "initializing"):
        state, match = "searching", None
    elif st.state == NOT_LOCALIZED or loc not in (OK, WEAK):
        # Waiting for a clear match before it drives again.
        state, match = "searching", None
    else:
        state = "ok"
    return {"state": state, "match": match}


class NavApi:
    """Runs ``nav-*`` requests and reports the drive (see the module docs).

    Args:
        session: Returns the running drive session that lets the map steer
            the base (``set_autopilot``), or None.
        run_preview: Runs a preview's planning off the caller's thread
            (tests run it in place).
        make_tour: Builds a :class:`~almond_axol.nav.tour.MapTour` for a
            session (tests swap it).
        clock: Seconds, for how long an update has to find the robot.
    """

    def __init__(
        self,
        session: Callable[[], Any],
        *,
        run_preview: Callable[[Callable[[], None]], None] = _in_thread,
        make_tour: Callable[[Any], Any] = _make_tour,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session = session
        self._run_preview = run_preview
        self._make_tour = make_tour
        self._clock = clock
        self.autopilot: _MapAutopilot | None = None
        # The last request's problem, shown to every viewer.
        self.error: str | None = None
        self._seen: tuple[Any, ...] | None = None
        # A tour asked for with Update map: when, while the update finds the
        # robot; else the tour's state and message without a tour running
        # ("unavailable" with why, or "stopped").
        self._tour_requested: float | None = None
        self._tour_idle: tuple[str, str] | None = None
        self._handlers: dict[str, Callable[[Any, dict[str, Any]], str | None]] = {
            "nav-goto": self._goto,
            "nav-stop": self._stop,
            "nav-retry": self._retry,
            "nav-save-waypoint": self._save_waypoint,
            "nav-update-waypoint": self._update_waypoint,
            "nav-delete-waypoint": self._delete_waypoint,
            "nav-set-pose": self._set_pose,
            "nav-clear-obstacles": self._clear_obstacles,
            "nav-find": self._find,
            "nav-undo-map-change": self._undo_map_change,
        }

    # -- requests ------------------------------------------------------------

    def handle(self, live: Any, message: dict[str, Any], reply: Reply | None) -> bool:
        """Run one request. Returns whether the shared status should go out again."""
        kind = message.get("type")
        if kind == "nav-preview":
            self._preview(getattr(live, "nav", None), message, reply)
            return False
        if kind in ("nav-tour-start", "nav-tour-stop", "nav-tour-return"):
            error = None
            if kind == "nav-tour-start":
                error = self._start_tour(live)
                if error is not None:
                    self._tour_idle = ("unavailable", error)
            elif kind == "nav-tour-return":
                error = self._tour_return(live)
            else:
                self.stop_tour(live, "Tour stopped.")
            self.error = error
            if error is not None and reply is not None:
                reply({"type": "nav-error", "request": kind, "message": error})
            return True
        if kind == "nav-stop":
            self.stop_tour(live, "Tour stopped.")
        elif kind == "nav-goto":
            # A goal picked by hand replaces the tour's route.
            self.stop_tour(live, "Tour stopped: you picked a place to go.")
        elif kind == "nav-set-pose" and getattr(live, "updating", False):
            error = "Cancel the update first, then set the robot's position."
            self.error = error
            if reply is not None:
                reply({"type": "nav-error", "request": kind, "message": error})
            return True
        handler = self._handlers.get(kind) if isinstance(kind, str) else None
        if handler is None:
            if reply is not None:
                reply(
                    {
                        "type": "nav-error",
                        "request": kind,
                        "message": "The robot can't do that. Update Axol on the robot.",
                    }
                )
            return False
        nav = getattr(live, "nav", None)
        if nav is None:
            error: str | None = NO_MAP
        else:
            try:
                error = handler(nav, message)
            except _BadRequest as exc:
                error = str(exc)
        self.error = error
        if error is not None and reply is not None:
            reply({"type": "nav-error", "request": kind, "message": error})
        return True

    def _arm(self, nav: Any) -> str | None:
        """Let the map steer the base through the drive session."""
        from ..jog.session import JogError

        session = self._session()
        if session is None:
            return NO_SESSION
        autopilot = self.autopilot
        if autopilot is None or autopilot.nav is not nav:
            autopilot = _MapAutopilot(nav)
        autopilot.arms_moving = getattr(session, "arms_moving", None)
        try:
            session.set_autopilot(autopilot)
        except JogError as exc:
            return str(exc)
        self.autopilot = autopilot
        # Commands go out normalized: scale them to this Jelly's top speeds.
        speed = session.base_speed()
        if speed is not None:
            nav.set_base_speed(*speed)
        return None

    @staticmethod
    def _on_map(nav: Any) -> bool:
        from ..nav.session import LOCALIZING, NOT_LOCALIZED

        st = nav.status()
        return st.state not in (LOCALIZING, NOT_LOCALIZED) and st.pose is not None

    def _goto(self, nav: Any, message: dict[str, Any]) -> str | None:
        from ..nav.geometry import Pose2D

        if self._session() is None:
            return NO_SESSION
        if not self._on_map(nav):
            return NOT_ON_MAP
        targets = parse_targets(message)
        loop = message.get("loop") is True
        here = nav.status().pose
        resolved: list[Any] = []
        prev = (here.x, here.y)
        for t in targets:
            if t.waypoint is not None:
                try:
                    wp = nav.waypoints.get(t.waypoint)
                except KeyError as exc:
                    return _key_message(exc)
                resolved.append(t.waypoint)
                prev = (wp.x, wp.y)
                continue
            yaw = t.yaw
            if yaw is None:
                # Face the way it travels there.
                yaw = math.atan2(t.y - prev[1], t.x - prev[0])
            resolved.append(Pose2D(t.x, t.y, yaw))
            prev = (t.x, t.y)
        tolerance = None
        if message.get("tolerance_m") is not None:
            tolerance = _number(message.get("tolerance_m"))
            lo, hi = TOLERANCE_RANGE_M
            if tolerance is None or not lo <= tolerance <= hi:
                raise _BadRequest(
                    f"tolerance_m is how near counts as there, {lo:g} to {hi:g} m."
                )
        error = self._arm(nav)
        if error is not None:
            return error
        if tolerance is None:
            nav.goto(resolved, loop=loop)
        else:
            nav.goto(resolved, loop=loop, tolerance=tolerance)
        return None

    def _find(self, nav: Any, message: dict[str, Any]) -> str | None:
        """Find the robot on the map, turning in place if it must."""
        if self._on_map(nav):
            return None
        session = self._session()
        arms = getattr(session, "arms_moving", None)
        if arms is not None and arms():
            return ARMS_MOVING
        # It moves only through the drive session, like a drive to a goal.
        error = self._arm(nav)
        if error is not None:
            return error
        nav.find()
        return None

    def _stop(self, nav: Any, message: dict[str, Any]) -> str | None:
        nav.cancel("Stopped.")
        return None

    def _retry(self, nav: Any, message: dict[str, Any]) -> str | None:
        retry = getattr(nav, "retry", None)
        if retry is None:
            return "There's no drive to retry."
        if not self._on_map(nav):
            return NOT_ON_MAP
        error = self._arm(nav)
        if error is not None:
            return error
        if not retry():
            return "There's no drive to retry. Pick a place to go."
        return None

    def _save_waypoint(self, nav: Any, message: dict[str, Any]) -> str | None:
        from ..nav.geometry import Pose2D

        name = _name(message)
        if not name:
            return "Name the waypoint first."
        pose = None
        if message.get("x") is not None or message.get("y") is not None:
            t = parse_target({"x": message.get("x"), "y": message.get("y")})
            yaw = message.get("yaw", 0.0)
            heading = _number(yaw)
            if heading is None:
                return "That heading isn't a number. Drag the arrow again."
            pose = Pose2D(t.x, t.y, heading)
        try:
            if pose is None:
                nav.add_waypoint(name)
            else:
                nav.add_waypoint(name, pose)
        except (RuntimeError, ValueError, OSError) as exc:
            return str(exc)
        return None

    def _update_waypoint(self, nav: Any, message: dict[str, Any]) -> str | None:
        from ..nav.geometry import Pose2D

        name = _name(message)
        if not name:
            return "Pick a waypoint first."
        new_name = None
        if message.get("newName") is not None:
            new_name = _name(message, "newName")
            if not new_name:
                return "Name the waypoint first."
        try:
            old = nav.waypoints.get(name)
        except KeyError as exc:
            return _key_message(exc)
        pose = None
        if any(message.get(k) is not None for k in ("x", "y", "yaw")):
            values = {}
            for key in ("x", "y", "yaw"):
                raw = message.get(key)
                value = getattr(old, key) if raw is None else _number(raw)
                if value is None:
                    return "That spot isn't on the map. Pick another one."
                values[key] = value
            pose = Pose2D(values["x"], values["y"], values["yaw"])
        if new_name is None and pose is None:
            return None
        try:
            nav.update_waypoint(name, new_name=new_name, pose=pose)
        except KeyError as exc:
            return _key_message(exc)
        except (ValueError, OSError) as exc:
            return str(exc)
        return None

    def _delete_waypoint(self, nav: Any, message: dict[str, Any]) -> str | None:
        name = _name(message)
        try:
            nav.delete_waypoint(name)
        except KeyError as exc:
            return _key_message(exc)
        except OSError as exc:
            return str(exc)
        return None

    def _set_pose(self, nav: Any, message: dict[str, Any]) -> str | None:
        from ..nav.geometry import Pose2D

        x, y, yaw = (_number(message.get(k)) for k in ("x", "y", "yaw"))
        if x is None or y is None or yaw is None:
            return "Click where the robot is on the map, then drag the way it faces."
        if nav.navigating:
            return "Stop the robot first, then set its position."
        nav.set_pose(Pose2D(x, y, yaw))
        return None

    def _clear_obstacles(self, nav: Any, message: dict[str, Any]) -> str | None:
        clear = getattr(nav, "clear_obstacles", None)
        if clear is None:
            return "The robot can't do that. Update Axol on the robot."
        clear()
        return None

    def _undo_map_change(self, nav: Any, message: dict[str, Any]) -> str | None:
        undo = getattr(nav, "undo_map_change", None)
        if undo is None:
            return "The robot can't do that. Update Axol on the robot."
        try:
            undo()
        except RuntimeError as exc:
            return str(exc)
        return None

    # -- touring the map while updating it ---------------------------------

    def _tour_blocker(self, nav: Any) -> str | None:
        """Why the robot can't tour the map now, or None when it can."""
        session = self._session()
        if session is None:
            return TOUR_NO_SESSION
        blocker = session.navigation_blocker()
        if blocker is not None:
            return blocker
        if nav is None:
            return TOUR_NO_NAV
        if not self._on_map(nav):
            return TOUR_NOT_ON_MAP
        return None

    def request_tour(self, live: Any) -> None:
        """Update map was pressed on ``live``'s saved map: tour the map once
        the update finds the robot (:meth:`step_tour`).

        The robot must be on the saved map now and free to drive, or the
        status says why the tour won't start.
        """
        reason = self._tour_blocker(getattr(live, "nav", None))
        if reason is None:
            self._tour_requested = self._clock()
            self._tour_idle = None
        else:
            self._tour_requested = None
            self._tour_idle = ("unavailable", reason)

    def cancel_tour(self) -> None:
        """The update ended: forget a tour asked for and why one didn't start."""
        self._tour_requested = None
        self._tour_idle = None

    def stop_tour(self, live: Any, message: str) -> None:
        """End the tour, or a tour waiting to start. The update stays open."""
        if self._tour_requested is not None:
            self._tour_requested = None
            self._tour_idle = ("stopped", message)
        tour = getattr(live, "tour", None)
        if tour is not None:
            tour.stop(message)

    def step_tour(self, live: Any) -> bool:
        """Start a tour asked for once the update has found the robot. Runs
        on the map's thread after each frame. Returns whether the status
        should go out again."""
        asked = self._tour_requested
        if asked is None or not getattr(live, "updating", False):
            return False
        nav = getattr(live, "nav", None)
        if nav is not None and self._on_map(nav):
            self._tour_requested = None
            error = self._start_tour(live)
            if error is not None:
                self._tour_idle = ("unavailable", error)
            return True
        if self._clock() - asked > TOUR_FIND_S:
            self._tour_requested = None
            self._tour_idle = ("unavailable", TOUR_NOT_FOUND)
            return True
        return False

    def _start_tour(self, live: Any) -> str | None:
        """Plan and drive a tour of the map being updated. Returns the problem."""
        if not getattr(live, "updating", False):
            return TOUR_NOT_UPDATING
        tour = getattr(live, "tour", None)
        if tour is not None and tour.active:
            return None
        nav = getattr(live, "nav", None)
        reason = self._tour_blocker(nav)
        if reason is not None:
            return reason
        error = self._arm(nav)
        if error is not None:
            return error
        tour = self._make_tour(nav)
        # Where this update was driven by hand counts as route too.
        driven = getattr(live, "driven_route", None)
        if driven is not None and hasattr(tour, "add_route"):
            tour.add_route(driven())
        try:
            tour.start()
        except RuntimeError as exc:
            return str(exc)
        live.tour = tour
        if self.autopilot is not None:
            self.autopilot.tour = tour
        self._tour_idle = None
        return None

    def _tour_return(self, live: Any) -> str | None:
        """Drive a tour that stopped back to its start. Returns the problem."""
        tour = getattr(live, "tour", None)
        if tour is None or not getattr(live, "updating", False):
            return TOUR_NO_RETURN
        reason = self._tour_blocker(getattr(live, "nav", None))
        if reason is not None:
            return reason
        if not tour.can_go_back:
            return TOUR_NO_RETURN
        error = self._arm(tour.nav)
        if error is not None:
            return error
        if self.autopilot is not None:
            self.autopilot.tour = tour
        if not tour.go_back():
            return TOUR_NO_RETURN
        self._tour_idle = None
        return None

    def _tour_status(self, live: Any) -> dict[str, Any] | None:
        if self._tour_requested is not None:
            return _tour_view("waiting", "Finding the robot on the map.")
        tour = getattr(live, "tour", None)
        if tour is not None and (tour.active or self._tour_idle is None):
            return tour.status()
        if self._tour_idle is not None and getattr(live, "updating", False):
            return _tour_view(*self._tour_idle)
        return None

    def _tour_key(self, live: Any) -> tuple[Any, ...]:
        tour = getattr(live, "tour", None)
        key = getattr(tour, "key", None)
        return (
            self._tour_requested is None,
            self._tour_idle,
            None if key is None else key(),
        )

    # -- previews ----------------------------------------------------------

    def _preview(self, nav: Any, message: dict[str, Any], reply: Reply | None) -> None:
        if reply is None:
            return
        seq = message.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, (int, float, str)):
            seq = None

        def answer(
            ok: bool,
            path: list[tuple[float, float]] | None = None,
            length: float = 0.0,
            eta: float | None = None,
            text: str | None = None,
        ) -> None:
            reply(
                {
                    "type": "nav-preview",
                    "seq": seq,
                    "ok": ok,
                    "path": _thin(path or []),
                    "length": round(float(length), 2),
                    "eta": None if eta is None else round(float(eta), 1),
                    "message": text,
                }
            )

        if nav is None:
            answer(False, text=NO_MAP)
            return
        try:
            target = self._preview_target(nav, message.get("target"))
            start = None
            if message.get("from") is not None:
                start = self._preview_target(nav, message.get("from"))
        except _BadRequest as exc:
            answer(False, text=str(exc))
            return

        def work() -> None:
            try:
                result = nav.preview(target, start)
            except KeyError as exc:
                answer(False, text=_key_message(exc))
                return
            except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
                _logger.exception("navigation preview failed")
                answer(False, text=f"Couldn't plan a path: {exc}")
                return
            answer(result.ok, result.path, result.length, result.eta, result.message)

        self._run_preview(work)

    @staticmethod
    def _preview_target(nav: Any, raw: Any) -> Any:
        from ..nav.geometry import Pose2D

        t = parse_target(raw)
        if t.waypoint is not None:
            return t.waypoint
        if t.yaw is None:
            here = nav.status().pose
            yaw = 0.0 if here is None else math.atan2(t.y - here.y, t.x - here.x)
        else:
            yaw = t.yaw
        return Pose2D(t.x, t.y, yaw)

    # -- the map going away ------------------------------------------------

    def drop(self, message: str) -> None:
        """Stop driving and let go of the drive session's base."""
        autopilot, self.autopilot = self.autopilot, None
        self.error = None
        self._seen = None
        if autopilot is None:
            return
        autopilot.take_over(message)
        session = self._session()
        if session is not None:
            session.clear_autopilot(autopilot)

    # -- status ------------------------------------------------------------

    def status(self, live: Any) -> dict[str, Any] | None:
        """The map status's ``nav`` (see the module docs), or None without one."""
        nav = getattr(live, "nav", None)
        if nav is None:
            return None
        st = nav.status()
        session = self._session()
        blocker = NO_SESSION if session is None else session.navigation_blocker()
        route = getattr(st, "route", None) or []
        blocked = getattr(st, "blocked_at", None)
        waited = getattr(st, "waited", None)
        eta = getattr(st, "eta", None)
        return {
            "state": st.state,
            "message": st.message,
            "goal": st.goal,
            "remaining": round(float(st.remaining), 2),
            "path": _thin(st.path),
            "waypoints": [w.to_json() for w in list(nav.waypoints.items)],
            "obstacles": len(getattr(nav, "obstacles", ())),
            "driveBlocker": blocker,
            "error": self.error,
            "queue": [
                {
                    "name": s.waypoint or getattr(s, "label", None),
                    "x": round(float(s.pose.x), 3),
                    "y": round(float(s.pose.y), 3),
                }
                for s in route
            ],
            "loop": bool(getattr(st, "loop", False)),
            "stop": int(getattr(st, "stop", 0)),
            "eta": None if eta is None else round(float(eta), 1),
            "blockedAt": None
            if blocked is None
            else [round(float(blocked[0]), 3), round(float(blocked[1]), 3)],
            "waited": None if waited is None else round(float(waited), 1),
            "localization": localization(st),
            "finding": bool(getattr(st, "finding", False)),
            "mapUpkeep": _upkeep(getattr(st, "map_upkeep", None)),
            "tour": self._tour_status(live),
        }

    def changed(self, live: Any) -> bool:
        """Whether the drive changed since last asked, so viewers should hear now."""
        nav = getattr(live, "nav", None)
        if nav is None:
            return False
        st = nav.status()
        blocked = getattr(st, "blocked_at", None)
        seen = (
            st.state,
            st.message,
            st.goal,
            len(st.path),
            tuple(st.path[-1:]),
            getattr(nav, "obstacle_version", None),
            getattr(st, "stop", 0),
            blocked is None,
            getattr(st, "localization", None),
            getattr(st, "finding", False),
            _upkeep_key(getattr(st, "map_upkeep", None)),
            self._tour_key(live),
        )
        if seen == self._seen:
            return False
        self._seen = seen
        return True
