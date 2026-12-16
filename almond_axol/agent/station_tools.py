"""The agent's tools for taught stations.

:class:`StationTools` is what they do with the robot: teach a point, find the
station again, go to a point, nudge, measure a held tool, and measure how well
the arm repeats. :func:`make_tools` gives the agent its tools for them, and
:func:`run_steps_of` turns a station's points into the steps of a routine
(:mod:`.routine`), which ``chat.py`` runs as it runs a skill's: one after the
other, without the model in between, each guarded and each shown on the page.

A run keeps where it is in the station's ``run.json`` after every step, so it
goes on from there after a stop.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import held_tool, locate, repeat
from . import station as st
from .held_tool import HeldTool
from .robot import AgentError, RobotTools
from .routine import Step, expand, parse

_logger = logging.getLogger(__name__)

# The ways a point can be left, by the gripper's or the torso's axes.
AWAY = ("fingers", "up", "back", "left", "right")
# A station seen this far from where it was thought to be (mm) has moved.
DRIFT_MM = 0.5
# The furthest a check between rounds may correct by itself (mm).
DRIFT_MOST_MM = 8.0
# Looks one find_station uses at most, and how often it goes back to the same
# view after a move that large (mm).
LOOKS_USED = 3
LOOK_AGAIN_MM = 3.0
# Waiting: how often a camera is asked (s), the longest wait (s), and a tap on
# the arm (Nm on one joint).
WAIT_LOOK_S = 2.0
WAIT_MOST_S = 3600.0
TAP_NM = 2.5
TAP_S = 0.1


def _mm(v: float) -> float:
    return round(float(v) * 1000.0, 2)


class StationTools:
    """What the station tools do (module docs). ``root`` is the agent's
    folder."""

    def __init__(
        self,
        tools: RobotTools,
        root: Path,
        *,
        base: Callable[[], Any] = lambda: None,
    ) -> None:
        self.tools = tools
        self.stations = st.Stations(Path(root) / "stations")
        self.held = held_tool.Tools(Path(root) / "tools.json")
        self._base = base
        # The point each arm stands at: the station, the point, the way it came
        # and the tool's slip it was aimed with.
        self.at: dict[str, tuple[str, str, int | None, repeat.Program]] = {}
        # Each arm's nudged place: what it is aimed at.
        self.aim: dict[str, repeat.Goal] = {}
        self.slips: dict[str, held_tool.Slip] = {}
        # Where each arm's tool works now, for its keep-out (torso frame).
        self._work: dict[str, np.ndarray] = {}
        # Tools without the hook (a chat started without a robot) do without.
        with contextlib.suppress(AttributeError):
            tools.equip = self._equip

    # -- what every move keeps clear of ----------------------------------------------

    def _equip(self, session: Any) -> None:
        """Have every planned move looked at for a hot or sharp tool's end."""
        controller = getattr(session, "controller", None)
        if controller is not None and hasattr(controller, "path_check"):
            controller.path_check = self._path_check

    def _hazards(self, session: Any) -> list[HeldTool]:
        """The hot and sharp tools the grippers hold now."""
        out: dict[str, HeldTool] = {}
        for tool in self.held.all():
            if tool.hazard and self._holds(session, tool):
                last = out.get(tool.arm)
                if last is None or tool.measured > last.measured:
                    out[tool.arm] = tool
        return list(out.values())

    def _holds(self, session: Any, tool: HeldTool) -> bool:
        opening = self._opening(session, tool.arm)
        if tool.opening is None or opening is None:
            return True
        return abs(opening - tool.opening) < 0.1

    def _opening(self, session: Any, arm: str) -> float | None:
        read = getattr(session, "measured_grip", None)
        value = None if read is None else read()[0 if arm == "left" else 1]
        return None if value is None or not math.isfinite(value) else float(value)

    def _path_check(self, arm: str, trajectory: Any) -> str | None:
        session = self.tools._session_fn()  # noqa: SLF001
        if session is None:
            return None
        tools = self._hazards(session)
        if not tools:
            return None
        scene = self.tools._obstacles()  # noqa: SLF001
        return held_tool.keep_out_check(
            repeat.kinematics(session), tools, scene, dict(self._work), arm, trajectory
        )

    # -- shared -------------------------------------------------------------------------

    def _ready(self, name: str) -> tuple[Any, st.Station]:
        """The session and station ``name``, taught on this robot."""
        self.tools._check()  # noqa: SLF001
        session = self.tools._session()  # noqa: SLF001
        station = self.stations.get(name)
        why = st.wrong_setup(station, self.tools)
        if why is not None:
            raise AgentError(why)
        return session, station

    def step_back(self, session: Any, arm: str) -> None:
        """Back out of the point ``arm`` stands at, the way it came in."""
        at = self.at.pop(arm, None)
        self.aim.pop(arm, None)
        if at is None:
            self._work.pop(arm, None)
            return
        way = at[3]
        here = np.asarray(session.current_q(), np.float64)[repeat.span(arm)]
        if float(np.abs(way.inward - here).max(axis=1).min()) < math.radians(3.0):
            repeat.leave(self.tools, session, arm, way)
        self._work.pop(arm, None)

    def _tool_of(self, name: str | None, arm: str) -> HeldTool | None:
        if not name:
            return None
        tool = self.held.get(name)
        if tool.arm != arm:
            raise AgentError(f"{tool.name} was measured in the {tool.arm} gripper.")
        return tool

    def _slip_of(self, point: st.Point) -> tuple[np.ndarray | None, float]:
        """How the point's tool sits in the gripper now against how it did when
        the point was taught, and what that adds to its error (mm)."""
        if point.tool is None or point.end is None:
            return None, 0.0
        tool = self._tool_of(point.tool, point.arm)
        assert tool is not None
        then = (np.linalg.inv(np.asarray(point.tip)) @ np.asarray(point.end))[:3, 3]
        S = repeat.pose(np.asarray(tool.end) - then, np.eye(3))
        sigma = tool.sigma_mm if np.linalg.norm(S[:3, 3]) > 1e-6 else 0.0
        slip = self.slips.get(tool.name)
        if slip is not None and not slip.none:
            S = slip.S @ S
            sigma = math.hypot(sigma, slip.sigma_mm)
        if np.allclose(S, np.eye(4), atol=1e-7):
            return None, 0.0
        return S, sigma

    # -- teaching ------------------------------------------------------------------------

    def teach(
        self,
        name: str,
        point: str,
        arm: str,
        *,
        how: str = "hand",
        away: str = "fingers",
        standoff_cm: float | None = None,
        speed_cm_s: float | None = None,
        tolerance_mm: float | None = None,
        do: dict[str, Any] | None = None,
        tool: str | None = None,
        about: str = "",
        check: bool = True,
        look: bool | None = None,
    ) -> dict[str, Any]:
        """Keep where ``arm`` is now as ``point`` of station ``name``. With
        ``check`` it backs out, looks at the station when it has too few looks
        (or ``look``), and comes in once to show that it lands."""
        if arm not in ("left", "right"):
            raise AgentError("Say which arm is at the point: left or right.")
        if how not in st.TAUGHT_MM or how == "pattern":
            raise AgentError("how is hand, camera, contact or nudge.")
        if away not in AWAY:
            raise AgentError(f"away is one of {', '.join(AWAY)}.")
        unknown = set(do or {}) - set(st.DO)
        if unknown:
            raise AgentError(
                f"A point can't do {', '.join(sorted(unknown))}. It can: "
                + "; ".join(f"{k}: {v}" for k, v in st.DO.items())
                + "."
            )
        label = " ".join(str(point).split())
        if not label or len(label) > st.NAME_CHARS:
            raise AgentError("Give the point a name of a few words.")
        session = self.tools._session()  # noqa: SLF001
        held = self._tool_of(tool, arm)
        aim = self.aim.get(arm)
        q = repeat.settle(self.tools, session, arm)
        sent = np.asarray(session.current_q(), np.float64)[repeat.span(arm)]
        if aim is not None and repeat.apart(
            repeat.tip_of(session, arm, aim.q), repeat.tip_of(session, arm, q)
        )[0] < 2.0:  # fmt: skip
            # Nudged here: what it was aimed at, not what chance made of it.
            q, how = aim.q, "nudge"
            offset = aim.offset
        else:
            offset = sent - q
            if float(np.abs(offset).max()) > math.radians(repeat.OFFSET_MAX_DEG):
                offset = np.zeros(7)  # the arm was moved by hand
        T = repeat.tip_of(session, arm, q)
        out_of = {
            "fingers": T[:3, 2], "up": np.array([0.0, 0.0, 1.0]),
            "back": np.array([-1.0, 0.0, 0.0]), "left": np.array([0.0, 1.0, 0.0]),
            "right": np.array([0.0, -1.0, 0.0]),
        }[away]  # fmt: skip
        station = self.stations.find(name)
        new = station is None
        if station is None:
            frame = repeat.pose(T[:3, 3], np.eye(3))
            station = st.Station(
                " ".join(str(name).split()), st._list(frame), st._list(frame),
                lift=session.lift_raised(), setup=self.tools.camera_setup(),
                base=self._base_now(), about=" ".join(about.split())[:300],
                created=held_tool.now(),
            )  # fmt: skip
            station.found = st.Found(when=held_tool.now(), mark=st.mark_of(session))
        else:
            _, station = self._ready(name)
            why = st.moved_since(station, session)
            if why is not None:
                raise AgentError(
                    f"{station.name} must be found first: {why}. Call find_station, "
                    "then teach this point."
                )
            if about:
                station.about = " ".join(about.split())[:300]
        now = np.asarray(station.now)
        tip = np.linalg.inv(now) @ T
        mm, deg = repeat.apart(np.asarray(station.frame), now)
        if mm > 0.02 or deg > 0.005:
            # Points keep their joints for where the station was taught.
            q = repeat.solve(
                session, arm, q, np.asarray(station.frame) @ tip, within=5e-5
            )
        end = None
        if held is not None:
            end = st._list(tip @ repeat.pose(held.end, np.eye(3)))
            self.slips.pop(held.name, None)
        grip = self._opening(session, arm)
        kept = st.Point(
            label, arm, st._list(q), st._list(tip),
            st._list(now[:3, :3].T @ (out_of / np.linalg.norm(out_of))),
            offset=st._list(offset),
            standoff=_within(standoff_cm, 2.0, 15.0, "standoff_cm", repeat.STANDOFF_M * 100) / 100,
            speed=_within(speed_cm_s, 0.2, 6.0, "speed_cm_s", repeat.SPEED_M_S * 100) / 100,
            tool=None if held is None else held.name, end=end, do=dict(do or {}),
            tolerance_mm=_within(tolerance_mm, 0.3, 30.0, "tolerance_mm", st.TOLERANCE_MM),
            how=how, sigma_mm=st.TAUGHT_MM[how], opening=None if grip is None else round(grip, 3),
            taught=held_tool.now(),
        )  # fmt: skip
        # A way in that can't be made is said before anything moves.
        way = repeat.program(session, arm, st.goal_of(session, station, kept))
        station.put(kept)
        self.stations.save(station)
        self.at[arm] = (station.name, label, None, way)
        self._work[arm] = T[:3, 3] + T[:3, :3] @ np.asarray(
            held.end if held is not None else (0.0, 0.0, 0.0)
        )
        out: dict[str, Any] = {
            "taught": label, "station": station.name, "arm": arm,
            "gripper_cm": [round(float(v) * 100.0, 2) for v in T[:3, 3]],
            "points": len(station.points),
        }  # fmt: skip
        if not check:
            out["note"] = (
                "Kept, not tried. The gripper is still there. go_to_point tries it."
            )
            return out
        self.step_back(session, arm)
        wants = look if look is not None else len(station.looks) < 2 or new
        if wants and f"{arm}_arm" in self.tools.cameras():
            out["look"] = self._learn_look(session, station, kept)
        out["tried"] = self.go(station.name, label)
        if out["tried"].get("ok") is False:
            out["note"] = (
                "The point is kept, but it didn't land when it was tried. See tried."
            )
        return out

    def _base_now(self) -> list[float] | None:
        try:
            base = self._base()
        except Exception:  # noqa: BLE001 - not found on a map
            return None
        return None if base is None else [round(float(v), 4) for v in base]

    def _learn_look(
        self, session: Any, station: st.Station, point: st.Point
    ) -> dict[str, Any]:
        """Keep what the wrist camera sees from where ``point``'s arm stands, to
        find the station by later, and say how well it will."""
        look = locate.take(self.tools, session, point.arm)
        tool = None if point.tool is None else self.held.find(point.tool)
        reach = 0.0 if tool is None else tool.reach
        try:
            says = locate.shape_says(look, reach)
        except AgentError as exc:
            return {"kept": False, "why": str(exc)}
        number = 1 + max((int(v["number"]) for v in station.looks), default=0)
        file = f"look-{number}.npz"
        # Looks are kept for where the station was taught.
        back = np.linalg.inv(station.moved)
        look.T, look.T_tip = back @ look.T, back @ look.T_tip
        look.save(self.stations.folder(station.name) / file)
        ids = sorted(locate.markers_in(look.gray))
        q = look.q
        if not np.allclose(back, np.eye(4), atol=1e-6):
            q = repeat.solve(session, point.arm, q, look.T_tip, within=1e-3)
        station.looks.append(
            {"number": number, "file": file, "arm": point.arm, "q": st._list(q),
             "tool": point.tool, "markers": ids, "point": point.name}
        )  # fmt: skip
        point.look = file
        for i in ids:
            station.markers.setdefault(str(i), 0.0)
        station.put(point)
        self.stations.save(station)
        T = st.target_of(station, point)
        end = T[:3, 3]
        sure = says.at(end)
        out: dict[str, Any] = {"kept": True, "finds_it_within_mm": _mm(2.0 * sure)}
        if ids:
            out["markers"] = ids
        blind = says.blind()
        if blind is not None or 2000.0 * sure > point.tolerance_mm:
            out["why"] = (
                (
                    f"What the camera sees there doesn't say where it is {blind}. "
                    if blind
                    else "That isn't sure enough for this point. "
                )
                + "Put a printed marker next to the point and teach the look again, "
                "or teach a point that shows more of the station's shape."
            )
        return out

    # -- finding it again -----------------------------------------------------------------

    def find(
        self, name: str, *, near: str | None = None, check: bool = False
    ) -> dict[str, Any]:
        """Measure where station ``name`` is now with the wrist camera, from
        where it was looked at when it was taught. ``check``: one look between
        rounds, to see that it is still where it was. ``near``: by the looks
        of that point first."""
        session, station = self._ready(name)
        if not station.looks:
            why = st.moved_since(station, session)
            if check and why is None:
                return {
                    "station": station.name,
                    "still": None,
                    "note": "It has no look.",
                }
            raise AgentError(
                f"{station.name} has no look to find it by. Teach its points again "
                "where the robot stands now, with a wrist camera in the 3D scene."
            )
        raised = session.lift_raised()
        if station.lift is not None and raised is not None:
            if abs(raised - station.lift) > st.LIFT_MOVED:
                for arm in ("left", "right"):
                    self.step_back(session, arm)
                self.tools.set_lift(station.lift * 100.0)
        why = st.moved_since(station, session)
        looks = sorted(
            station.looks,
            key=lambda v: st._key(v.get("point", "")) != st._key(near or ""),
        )
        looks = looks[: 1 if check and why is None else LOOKS_USED]
        before = station.moved
        # From where the robot parked again, or as it was found last.
        M = before if why is None or "started again" in why else np.eye(4)
        parked = (locate.PARKED_M, locate.PARKED_RAD)
        if why is None:
            parked = (0.005, math.radians(0.5))
        motions, problem = [], ""
        for entry in looks:
            try:
                motion = self._look_again(session, station, entry, M, parked)
            except AgentError as exc:
                if str(exc).startswith(("Stopped", "The arms are limp")):
                    raise
                problem = str(exc)
                continue
            motions.append(motion)
            M = motion.M
        if not motions:
            raise AgentError(f"{station.name} wasn't found. {problem}")
        motion = locate.join(motions)
        where = np.mean([np.asarray(p.tip)[:3, 3] for p in station.points], axis=0)
        was = np.asarray(station.frame) @ np.r_[where, 1.0]
        went = float(np.linalg.norm((motion.M @ was - before @ was)[:3]))
        turned = repeat.apart(motion.M, before)[1]
        sure = motion.at((motion.M @ was)[:3])
        out: dict[str, Any] = {
            "station": station.name, "found_by": motion.by,
            "moved_mm": _mm(went), "turned_deg": round(turned, 2),
            "sure_within_mm": _mm(2.0 * sure),
        }  # fmt: skip
        if check and why is None:
            still = went * 1000.0 < max(DRIFT_MM, 2000.0 * sure)
            out["still"] = still
            if still:
                return out
            if went * 1000.0 > DRIFT_MOST_MM:
                raise AgentError(
                    f"{station.name} moved {went * 1000.0:.0f} mm since it was found. "
                    "Check that it is fixed and nothing pushes it, then call "
                    "find_station."
                )
        station.now = st._list(motion.M @ np.asarray(station.frame))
        station.found = st.Found(
            "+".join(motion.by), held_tool.now(), motion.cov.tolist(),
            st._list(motion.about), st.mark_of(session),
        )  # fmt: skip
        self.stations.save(station)
        tight = []
        for p in station.points:
            expected = st.expect_mm(station, p, repeat.SAME_WAY_MM)
            if st.too_loose(station, p, expected):
                tight.append(p.name)
        if tight:
            names = ", ".join(dict.fromkeys(tight[:6]))
            out["not_good_enough_for"] = names
            blind = motion.blind()
            out["why"] = (
                f"Nothing the camera saw says where it is {blind}. "
                if blind
                else "It is less sure than these points' tolerance needs. "
            ) + "Put a printed marker next to them, or teach them again from here."
        return out

    def _look_again(
        self,
        session: Any,
        station: st.Station,
        entry: dict[str, Any],
        M: np.ndarray,
        parked: tuple[float, float],
    ) -> locate.Motion:
        """Look from where look ``entry`` was taken and compare."""
        arm = str(entry["arm"])
        was = locate.Look.load(self.stations.folder(station.name) / entry["file"])
        tool = None if not entry.get("tool") else self.held.find(entry["tool"])
        reach = 0.0 if tool is None else tool.reach
        self.step_back(session, arm)
        self._work[arm] = (M @ was.T_tip)[:3, 3]
        motion = None
        for _ in range(2):
            q = np.asarray(session.current_q(), np.float64).copy()
            own = np.asarray(entry["q"], np.float64)
            if not np.allclose(M, np.eye(4), atol=1e-5):
                own = repeat.solve(session, arm, own, M @ was.T_tip, within=3e-3)
            q[repeat.span(arm)] = own
            from .direct import _joint_move  # noqa: PLC0415

            if _joint_move(self.tools, session, q).get("reached") is False:
                raise AgentError(
                    "Something is in the way of where the station is looked at from."
                )
            now = locate.take(self.tools, session, arm)
            motion = locate.compare(was, now, start=M, tool_m=reach, parked=parked)
            # From the same view the camera's own errors are the same.
            mm, deg = repeat.apart(motion.M @ was.T_tip, now.T_tip)
            M = motion.M
            if mm < LOOK_AGAIN_MM and deg < 0.7:
                break
        assert motion is not None
        return motion

    # -- going there -----------------------------------------------------------------------

    def go(
        self,
        name: str,
        point: str,
        part: int | None = None,
        *,
        stay: bool = False,
        within_mm: float | None = None,
    ) -> dict[str, Any]:
        """Bring the arm to a point its taught way, do what the point says, and
        back out again unless ``stay``."""
        session, station = self._ready(name)
        why = st.moved_since(station, session)
        if why is not None:
            raise AgentError(f"Call find_station for {station.name} first: {why}.")
        p = station.point(point, part)
        slip, slip_mm = self._slip_of(p)
        expected = st.expect_mm(
            station, p, self.stations.repeats_mm(station.name, p.name)
        )
        if slip_mm:
            expected["tool"] = round(slip_mm, 2)
            expected["all"] = round(math.hypot(expected["all"], slip_mm), 2)
        loose = st.too_loose(station, p, expected)
        if loose is not None:
            raise AgentError(loose)
        tool = self._tool_of(p.tool, p.arm)
        if tool is not None and not self._holds(session, tool):
            raise AgentError(
                f"The {p.arm} gripper doesn't hold the {tool.name} as it did when it "
                "was measured. Put it in the gripper and measure it again."
            )
        self.step_back(session, p.arm)
        goal = st.goal_of(session, station, p, slip=slip)
        T = repeat.tip_of(session, p.arm, goal.q)
        self._work[p.arm] = T[:3, 3] + T[:3, :3] @ np.asarray(
            tool.end if tool is not None else (0.0, 0.0, 0.0)
        )
        if p.via is not None:
            self._through(session, p.arm, np.asarray(p.via))
        try:
            got = repeat.arrive(
                self.tools, session, p.arm, goal,
                within_mm=within_mm or st.within_mm(p),
            )  # fmt: skip
        except AgentError:
            self._work.pop(p.arm, None)
            raise
        self.at[p.arm] = (station.name, p.name, p.part, got.way)
        out: dict[str, Any] = {
            "station": station.name, "point": p.name, "arm": p.arm, "ok": got.good,
            **got.summary(), "expected_off_mm": expected["all"],
        }  # fmt: skip
        if p.part is not None:
            out["part"] = p.part
        self.stations.log(
            station.name, p,
            {k: out[k] for k in ("off_mm", "first_try_off_mm", "tries", "ok")}
            | ({"touched": True, "before_mm": out["touched_before_mm"]} if got.touched else {}),
        )  # fmt: skip
        if got.good:
            # What to send is learned for where the station was taught.
            p.offset = st._list(got.offset)
            station.put(p)
            self.stations.save(station)
        if not got.good:
            out["why"] = self._why_off(p, got)
        else:
            out.update(self._do(session, p))
        if not stay:
            self.step_back(session, p.arm)
            if p.via is not None:
                self._through(session, p.arm, np.asarray(p.via))
        elif got.good:
            self.aim[p.arm] = repeat.Goal(
                goal.q, goal.away, got.offset, goal.standoff, goal.speed
            )
        return out

    def _why_off(self, p: st.Point, got: repeat.Arrival) -> str:
        if got.touched:
            return (
                f"The gripper met something {got.short_mm:.1f} mm before the point. "
                "Look: something is in the way, the part isn't seated, or the tool "
                "slipped."
            )
        if p.do.get("push_n") is not None or p.do.get("beyond_mm"):
            return (
                f"The gripper went {max(0.0, -got.short_mm):.1f} mm past the point and "
                "met nothing. Look: the part may be missing."
            )
        return (
            f"The gripper stayed {got.off_mm:.1f} mm off after {got.tries} tries. "
            "Something may hold the arm, or it carries more than when it was taught."
        )

    def _through(self, session: Any, arm: str, via: np.ndarray) -> None:
        from .direct import _joint_move  # noqa: PLC0415

        q = np.asarray(session.current_q(), np.float64).copy()
        q[repeat.span(arm)] = via
        if _joint_move(self.tools, session, q).get("reached") is False:
            raise AgentError("Something is in the way of the point's way in.")

    def _do(self, session: Any, p: st.Point) -> dict[str, Any]:
        """What the point says to do there."""
        out: dict[str, Any] = {}
        opening = p.do.get("opening")
        if opening is not None:
            out["gripper"] = self.tools.grip(p.arm, float(opening))
        dwell = float(p.do.get("dwell_s") or 0.0)
        if dwell > 0.0:
            end = self.tools._clock() + min(dwell, 120.0)  # noqa: SLF001
            while self.tools._clock() < end:  # noqa: SLF001
                self.tools._check()  # noqa: SLF001
                self.tools._sleep(0.05)  # noqa: SLF001
            out["stayed_s"] = round(min(dwell, 120.0), 1)
        if p.do.get("expect_held") is not None:
            verdict, _ = self.tools.holds(p.arm)
            out["holding"] = verdict
            wanted = bool(p.do["expect_held"])
            if verdict != "unsure" and (verdict == "yes") != wanted:
                out["ok"] = False
                out["why"] = (
                    "The gripper holds nothing there."
                    if wanted
                    else "The gripper still holds something."
                )
        return out

    # -- by tenths of a millimetre --------------------------------------------------------

    def nudge(
        self, arm: str, step_mm: list[float], *, frame: str = "gripper"
    ) -> dict[str, Any]:
        """Move ``arm``'s gripper by ``step_mm``, as measured."""
        from .direct import _camera_axes, _wrist_frame  # noqa: PLC0415

        if arm not in ("left", "right"):
            raise AgentError("Say which arm: left or right.")
        session = self.tools._session()  # noqa: SLF001
        step = np.asarray(step_mm, np.float64) / 1000.0
        if step.shape != (3,) or not np.all(np.isfinite(step)):
            raise AgentError("Give dx_mm, dy_mm and dz_mm as numbers.")
        aim = self.aim.get(arm)
        q = repeat.settle(self.tools, session, arm)
        if aim is None or repeat.apart(
            repeat.tip_of(session, arm, aim.q), repeat.tip_of(session, arm, q)
        )[0] > 2.0:  # fmt: skip
            sent = np.asarray(session.current_q(), np.float64)[repeat.span(arm)]
            offset = sent - q
            if float(np.abs(offset).max()) > math.radians(repeat.OFFSET_MAX_DEG):
                offset = np.zeros(7)
            T = repeat.tip_of(session, arm, q)
            at = self.at.get(arm)
            away = T[:3, 2]
            if at is not None:
                with contextlib.suppress(AgentError):
                    station = self.stations.get(at[0])
                    taught = station.point(at[1], at[2])
                    away = np.asarray(station.now)[:3, :3] @ np.asarray(taught.away)
            aim = repeat.Goal(q, away, offset, repeat.NUDGE_BACK_M)
        R = repeat.tip_of(session, arm, aim.q)[:3, :3]
        if frame == "gripper":
            d = R @ (step * [1.0, 1.0, -1.0])
        elif frame == "torso":
            d = step
        elif frame == "wrist_camera":
            axes, _ = _wrist_frame(_camera_axes(self.tools, arm), R)
            d = axes @ step
        else:
            raise AgentError("frame is gripper, torso or wrist_camera.")
        here = self.at.pop(arm, None)
        was = repeat.tip_of(session, arm, aim.q)
        # A nudge is steered by eye, so a hot tool may come near what it works
        # at with it, a centimetre at a time.
        held = next((t for t in self._hazards(session) if t.arm == arm), None)
        if held is not None:
            self._work[arm] = (was @ np.r_[held.end, 1.0])[:3] + d
        goal, got = repeat.nudge(self.tools, session, arm, aim, d)
        self.aim[arm] = goal
        if here is not None:
            self.at[arm] = (*here[:3], got.way)
        made = repeat.tip_of(session, arm, got.q)[:3, 3] - was[:3, 3]
        out = {
            "arm": arm, "ok": got.good, "asked_mm": [_mm(v) for v in d],
            "moved_mm": [_mm(v) for v in made], **got.summary(),
        }  # fmt: skip
        if not got.good:
            out["why"] = (
                "The joints show another distance than asked. Nudge again, or check "
                "that nothing holds the gripper."
            )
        return out

    # -- held tools ----------------------------------------------------------------------

    def measure_tool(
        self,
        name: str,
        arm: str,
        by: str,
        *,
        x: float | None = None,
        y: float | None = None,
        length_mm: float | None = None,
        hazard: str | None = None,
        keep_out_cm: float | None = None,
        start_over: bool = False,
    ) -> dict[str, Any]:
        """Find where the end of what ``arm`` holds is (:mod:`.held_tool`)."""
        session = self.tools._session()  # noqa: SLF001
        label = " ".join(str(name).split())
        if not label or len(label) > st.NAME_CHARS:
            raise AgentError("Give the tool a name of a few words.")
        if hazard not in (None, "none", *held_tool.HAZARDS):
            raise AgentError("hazard is hot, sharp or none.")
        known = self.held.find(label)
        if by == "check":
            return self._check_tool(session, self.held.get(label))
        if arm not in ("left", "right"):
            raise AgentError("Say which arm holds it: left or right.")
        tool = known if known is not None and known.arm == arm else None
        if tool is None or start_over:
            kept = tool or known
            tool = HeldTool(label, arm, [0.0, 0.0, -0.05])
            if kept is not None:
                tool.hazard, tool.keep_out = kept.hazard, kept.keep_out
        if hazard is not None:
            tool.hazard = None if hazard == "none" else hazard
            tool.keep_out = held_tool.KEEP_OUT_M.get(hazard, 0.0)
        if keep_out_cm is not None:
            if tool.hazard is None:
                raise AgentError("Say whether the tool is hot or sharp too.")
            most = held_tool.KEEP_OUT_MOST_M * 100.0
            tool.keep_out = _within(keep_out_cm, 1.0, most, "keep_out_cm", 3.0) / 100.0
        grip = self._opening(session, arm)
        tool.opening = None if grip is None else round(grip, 3)
        out: dict[str, Any] = {"tool": label, "arm": arm}
        if by == "touch":
            q = repeat.settle(self.tools, session, arm)
            tool.touches.append(st._list(repeat.tip_of(session, arm, q)))
            out["touches"] = len(tool.touches)
            if len(tool.touches) < held_tool.PIVOT_MIN:
                self.held.put(tool)
                out["next"] = (
                    "Kept this touch. Touch the same spot with the tool's end again, "
                    "with the gripper turned at least 30 degrees another way, then "
                    "call this again. Three touches at least, four are better."
                )
                return out
            end, _, worst, cov = held_tool.pivot(tool.touches)
            tool.sigma_mm = round(math.sqrt(float(np.trace(cov))) * 1000.0, 2)
            tool.how = "touch"
            out["touches_disagree_mm"] = round(worst, 2)
        elif by == "camera":
            if x is None or y is None:
                raise AgentError("Give the pixel of the tool's end in the wrist image.")
            last = self.tools.last_look(f"{arm}_arm")
            fx, fy = last.to_full(float(x), float(y))
            look = locate.take(self.tools, session, arm)
            grid = look.depth.shape[1] / last.full[0]
            end = held_tool.by_camera(
                look, (fx + 0.5) * grid - 0.5, (fy + 0.5) * grid - 0.5,
                None if length_mm is None else float(length_mm) / 1000.0,
            )  # fmt: skip
            tool.sigma_mm, tool.how = held_tool.SEEN_MM, "camera"
        else:
            raise AgentError("by is touch, camera or check.")
        if float(np.linalg.norm(end)) > held_tool.REACH_MOST_M:
            raise AgentError(
                "That puts the tool's end over 35 cm from the fingertips. Start over "
                "with start_over true."
            )
        tool.end = st._list(end)
        tool.touches = []
        tool.measured = held_tool.now()
        self.slips.pop(label, None)
        if f"{arm}_arm" in self.tools.cameras():
            look = locate.take(self.tools, session, arm)
            tool.look = f"tool-{st.slug(label)}.npz"
            tool.look_q = st._list(look.q)
            path = self.held.path.parent / tool.look
            path.parent.mkdir(parents=True, exist_ok=True)
            look.save(path)
        else:
            out["note"] = "Without a wrist camera in the scene a slip can't be seen."
        self.held.put(tool)
        self._equip(session)
        out.update(
            end_mm={
                "across_the_jaws": _mm(end[0]), "sideways": _mm(end[1]),
                "past_the_fingertips": _mm(-end[2]),
            },
            sure_within_mm=round(2.0 * tool.sigma_mm, 1),
        )  # fmt: skip
        if tool.hazard:
            out["keep_out"] = (
                f"{tool.hazard}: planned moves keep its end "
                f"{tool.keep_out * 100:g} cm from everything but the point it works at. "
                "The jog buttons, the headset and servo_to don't."
            )
        return out

    def _check_tool(self, session: Any, tool: HeldTool) -> dict[str, Any]:
        """See by the wrist camera whether ``tool`` slipped, and correct for it."""
        if not self._holds(session, tool):
            raise AgentError(
                f"The {tool.arm} gripper is open wider or closed further than when the "
                f"{tool.name} was measured. Put it back and measure it again."
            )
        if tool.look is None or tool.look_q is None:
            raise AgentError(
                f"The {tool.name} has no look to compare with. Measure it again with "
                "the wrist camera in the 3D scene."
            )
        self.step_back(session, tool.arm)
        self._through(session, tool.arm, np.asarray(tool.look_q))
        was = locate.Look.load(self.held.path.parent / tool.look)
        now = locate.take(self.tools, session, tool.arm)
        slip = held_tool.slip(tool, was, now)
        self.slips[tool.name] = slip
        out: dict[str, Any] = {
            "tool": tool.name, "ok": True, "slipped_mm": round(slip.mm, 2),
            "turned_deg": round(slip.deg, 1),
        }  # fmt: skip
        if not slip.none:
            out["note"] = (
                "Its points are corrected for that. Measure it again when it slips "
                "more, or when a point needs better than "
                f"{2.0 * slip.sigma_mm:.1f} mm."
            )
        return out

    # -- patterns ------------------------------------------------------------------------

    def pattern(
        self,
        name: str,
        new: str,
        corners: list[str],
        counts: list[int],
        points: list[str] | None = None,
    ) -> dict[str, Any]:
        """A row or grid of points, or with ``points`` those on every part."""
        session, station = self._ready(name)
        taught = [station.point(c) for c in corners]
        n = tuple(int(c) for c in counts)
        if points:
            chosen = [q for p in points for q in station.group(p)]
            made = st.copies(session, station, chosen, taught, n)
            keys = {st._key(p.name) for p in chosen}
            station.points = [p for p in station.points if st._key(p.name) not in keys]
        else:
            label = " ".join(str(new).split())
            if not label:
                raise AgentError("Give the pattern a name.")
            made = st.grid(session, station, label, taught, n)
        for p in made:
            station.put(p)
        self.stations.save(station)
        gap = [
            float(np.linalg.norm(np.asarray(t.tip)[:3, 3] - np.asarray(taught[0].tip)[:3, 3]))
            for t in taught[1:]
        ]  # fmt: skip
        out: dict[str, Any] = {
            "station": station.name, "points": len(made),
            "pitch_mm": [
                round(g * 1000.0 / max(1, c - 1), 2) for g, c in zip(gap, n)
            ],
        }  # fmt: skip
        out["note"] = (
            "Check pitch_mm against the real spacing. Then try one in the middle with "
            "go_to_point and stay true."
        )
        return out

    # -- how well it repeats ---------------------------------------------------------------

    def check_repeat(self, name: str, point: str, times: int = 8) -> dict[str, Any]:
        """Measure on the robot how well the arm repeats at a point: from *out*
        of it, with nothing touched."""
        session, station = self._ready(name)
        why = st.moved_since(station, session)
        if why is not None:
            raise AgentError(f"Call find_station for {station.name} first: {why}.")
        p = station.point(point)
        goal = st.goal_of(session, station, p)
        # A little out of the point, so nothing is touched 24 times.
        there = repeat.tip_of(session, p.arm, goal.q)
        there[:3, 3] += goal.away * 0.02
        goal = repeat.Goal(
            repeat.solve(session, p.arm, goal.q, there, within=3e-4), goal.away,
            goal.offset, goal.standoff, goal.speed,
        )  # fmt: skip
        self.step_back(session, p.arm)
        self._work[p.arm] = there[:3, 3]
        first: list[locate.Look] = []
        camera = f"{p.arm}_arm" in self.tools.cameras()

        def look() -> np.ndarray | None:
            now = locate.take(self.tools, session, p.arm)
            if not first:
                first.append(now)
            was = first[0]
            # What the gripper did, with the joints' word for it taken out: the
            # fixture stands still, so what moves in the view is the gripper.
            fixed = locate.Look(
                now.depth, now.K, now.gray, was.T, was.T_tip, now.q, now.arm
            )
            M = locate.compare(was, fixed, parked=(0.005, math.radians(0.5))).M
            return np.linalg.inv(M) @ was.T_tip

        got = repeat.measure(
            self.tools, session, p.arm, goal,
            times=int(_within(times, 3, 20, "times", 8)), look=look if camera else None,
        )  # fmt: skip
        self._work.pop(p.arm, None)
        got.update(station=station.name, point=p.name, arm=p.arm, at=held_tool.now())
        with contextlib.suppress(OSError):
            with (self.stations.root / "repeat.jsonl").open("a") as f:
                f.write(json.dumps(got) + "\n")
        return got

    # -- waiting --------------------------------------------------------------------------

    def wait_for(
        self,
        *,
        seconds: float | None = None,
        camera: str | None = None,
        see: str | None = None,
        gone: bool = False,
        tap: str | None = None,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        """Wait for a time, something a camera sees (or no longer sees), or a
        tap on an arm, at most ``timeout_s``."""
        tools = self.tools
        start = tools._clock()  # noqa: SLF001
        end = start + min(max(1.0, float(timeout_s)), WAIT_MOST_S)
        if seconds is not None:
            until = start + min(max(0.0, float(seconds)), WAIT_MOST_S)
            while tools._clock() < until:  # noqa: SLF001
                tools._check()  # noqa: SLF001
                tools._sleep(0.1)  # noqa: SLF001
            return {"ok": True, "waited_s": round(until - start, 1)}
        if see:
            if not camera:
                raise AgentError("Say which camera looks for it.")
            while True:
                tools._check()  # noqa: SLF001
                try:
                    tools.find(camera, text=see)
                    found = True
                except AgentError as exc:
                    if not str(exc).startswith("I can't find"):
                        raise
                    found = False
                if found is not gone:
                    waited = round(tools._clock() - start, 1)  # noqa: SLF001
                    return {"ok": True, "waited_s": waited}
                if tools._clock() > end:  # noqa: SLF001
                    raise AgentError(
                        f"The {camera} camera still "
                        + (f"sees {see}" if gone else f"doesn't see {see}")
                        + f" after {end - start:.0f} s."
                    )
                tools._sleep(WAIT_LOOK_S)  # noqa: SLF001
        if tap:
            return self._wait_tap(tap, start, end)
        raise AgentError("Say what to wait for: seconds, see with a camera, or tap.")

    def _wait_tap(self, arm: str, start: float, end: float) -> dict[str, Any]:
        tools = self.tools
        session = tools._session()  # noqa: SLF001
        if arm not in ("left", "right"):
            raise AgentError("tap is left or right.")
        read = getattr(session, "contact_torques", None)
        usual: np.ndarray | None = None
        since: float | None = None
        while tools._clock() < end:  # noqa: SLF001
            tools._check()  # noqa: SLF001
            both = None if read is None else read()
            push = None if both is None else both[0 if arm == "left" else 1]
            if push is None:
                raise AgentError("This robot doesn't report a push on its arms.")
            push = np.asarray(push, np.float64)[:7]
            usual = push if usual is None else usual + 0.02 * (push - usual)
            now = tools._clock()  # noqa: SLF001
            if float(np.abs(push - usual).max()) < TAP_NM:
                since = None
            elif since is None:
                since = now
            elif now - since >= TAP_S:
                return {"ok": True, "waited_s": round(now - start, 1)}
            tools._sleep(0.02)  # noqa: SLF001
        raise AgentError(f"Nobody tapped the {arm} arm in {end - start:.0f} s.")

    # -- runs ----------------------------------------------------------------------------

    def _run_path(self, name: str) -> Path:
        return self.stations.folder(name) / "run.json"

    def keep_run(self, name: str, run: dict[str, Any]) -> None:
        with contextlib.suppress(OSError, AgentError):
            path = self._run_path(name)
            tmp = path.with_name(".run.json.tmp")
            tmp.write_text(json.dumps(run))
            os.replace(tmp, path)

    def last_run(self, name: str) -> dict[str, Any] | None:
        try:
            run = json.loads(self._run_path(name).read_text())
        except (OSError, ValueError):
            return None
        return (
            run if isinstance(run, dict) and isinstance(run.get("args"), dict) else None
        )


def _within(value: Any, low: float, high: float, name: str, usual: float) -> float:
    if value is None:
        return float(usual)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AgentError(f"{name} is a number.")
    if not low <= float(value) <= high:
        raise AgentError(f"{name} is {low:g} to {high:g}.")
    return float(value)


# -- a run as steps ------------------------------------------------------------------------


def run_steps_of(
    kit: StationTools, args: dict[str, Any], specs: dict[str, dict[str, Any]]
) -> tuple[Step, ...]:
    """The steps of one run over a station: every round its waits, then on
    every part every point, the station checked every ``check_every`` rounds and
    the held tools every round."""
    station = kit.stations.get(str(args.get("station") or ""))
    names = args.get("points")
    if names:
        points = [p for n in names for p in station.group(str(n))]
    else:
        points = list(station.points)
    if not points:
        raise AgentError(f"{station.name} has no points yet. Teach one first.")
    total = math.prod(station.parts["count"]) if station.parts else 1
    parts = args.get("parts") or list(range(1, total + 1))
    if any(not isinstance(k, int) or not 1 <= k <= total for k in parts):
        raise AgentError(f"{station.name} has parts 1 to {total}.")
    rounds = args.get("rounds", 1)
    every = args.get("check_every", 5)
    for key, value in (("rounds", rounds), ("check_every", every)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AgentError(f"{key} is a whole number.")
    order: list[tuple[str, int | None]] = []
    for k in parts:
        for p in points:
            if (p.part is None and k == parts[0]) or (p.part == k):
                order.append((p.name, p.part))
    order = list(dict.fromkeys(order))
    if not order:
        raise AgentError("None of those points is on those parts.")
    where = {"station": station.name}
    body: list[dict[str, Any]] = list(args.get("before_each_round") or [])
    for tool in dict.fromkeys(p.tool for p in points if p.tool):
        held = kit.held.get(tool)
        if held.look is not None:
            body.append(
                {"tool": "measure_tool", "args": {"tool": tool, "by": "check"},
                 "expect": {"ok": True}}
            )  # fmt: skip
    if station.looks and every > 0:
        body.append(
            {"tool": "find_station", "args": {**where, "check": True, "near": order[0][0]},
             "every": every}
        )  # fmt: skip
    for name, part in order:
        step: dict[str, Any] = {**where, "point": name}
        if args.get("at_each_point"):
            step["stay"] = True  # the next point backs out of this one
        if part is not None:
            step["part"] = part
        body.append({"tool": "go_to_point", "args": step, "expect": {"ok": True}})
        body.extend(args.get("at_each_point") or [])
    steps: list[dict[str, Any]] = []
    if station.looks:
        steps.append(
            {"tool": "find_station", "args": {**where, "check": True, "near": order[0][0]}}
        )  # fmt: skip
    steps.append({"repeat": max(1, rounds), "as": "round", "steps": body})
    from .routine import MAX_STEPS, RoutineProblem  # noqa: PLC0415

    try:
        if len(body) < MAX_STEPS:
            return expand(parse({"steps": steps}, specs))
        # A long round: checked in pieces, then put together.
        flat: list[Step] = list(expand(parse({"steps": steps[:-1]}, specs))) if steps[:-1] else []  # fmt: skip
        for k in range(1, max(1, rounds) + 1):
            for at in range(0, len(body), MAX_STEPS):
                piece = [
                    {i: v for i, v in s.items() if i != "every"}
                    for s in body[at : at + MAX_STEPS]
                    if k % s.get("every", 1) == 0
                ]
                if piece:
                    flat.extend(parse({"steps": piece}, specs).steps)  # type: ignore[arg-type]
        return tuple(
            Step(s.tool, s.args, s.expect, s.note) for s in flat
        )  # fmt: skip
    except RoutineProblem as exc:
        raise AgentError(str(exc)) from exc


async def run_station(
    chat: Any,
    kit: StationTools,
    args: dict[str, Any],
    handlers: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]],
    specs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run over a station's points, or go on where its last run stopped."""
    name = str(args.get("station") or "")
    resume = bool(args.get("resume"))
    first = 1
    if resume:
        last = kit.last_run(name)
        if last is None or last.get("done"):
            raise AgentError("There is no stopped run of that station to go on with.")
        args = dict(last["args"])
        first = int(last["next"])
    steps = await asyncio.to_thread(run_steps_of, kit, args, specs)
    if not 1 <= first <= len(steps):
        raise AgentError("The station's points changed since. Start the run anew.")
    session = kit.tools._session()  # noqa: SLF001
    station = kit.stations.get(name)
    if station.looks and (resume or st.moved_since(station, session) is not None):
        # Where it is, before anything goes near it.
        await asyncio.to_thread(
            lambda: kit.find(name, check=st.moved_since(station, session) is None)
        )
    run = {"args": args, "next": first, "steps": len(steps), "done": False}
    run["started"] = held_tool.now()
    kit.keep_run(name, run)
    offs: list[float] = []
    tries: list[int] = []

    def on_step(n: int, result: Any) -> None:
        run["next"] = n + 1
        if isinstance(result, dict) and isinstance(result.get("off_mm"), (int, float)):
            if not result.get("touched"):
                offs.append(float(result["off_mm"]))
            tries.append(int(result.get("tries", 1)))
        kit.keep_run(name, run)

    begun = time.monotonic()
    ran, images, stopped_at, why = await chat._run_steps(
        steps, handlers, {}, [], first=first, skill=station.name, limit=160,
        on_step=on_step,
    )  # fmt: skip
    if not chat._stopping:
        # Not left standing in the last point, or the one it stopped at.
        with contextlib.suppress(AgentError):
            for arm in tuple(kit.at):
                await asyncio.to_thread(kit.step_back, session, arm)
    run["done"] = stopped_at is None
    run["why"] = why
    kit.keep_run(name, run)
    out: dict[str, Any] = {
        "station": station.name, "finished": stopped_at is None, "steps": len(steps),
        "points_done": len(tries), "seconds": round(time.monotonic() - begun),
    }  # fmt: skip
    if offs:
        out["off_mm"] = {
            "usual": round(float(np.median(offs)), 2), "worst": round(max(offs), 2)
        }  # fmt: skip
        out["came_in_again"] = sum(t > 1 for t in tries)
    if stopped_at is not None:
        paused = bool(run["next"] > stopped_at)
        out["stopped_at"] = stopped_at
        out["why"] = why
        out["last"] = ran[-2:]
        out["next"] = (
            "Ask the operator, then go on with run_station and resume true."
            if paused
            else "Look at what stopped it and put it right. Then go on with "
            "run_station and resume true: it does that step again."
        )
    content: list[dict[str, Any]] = [*images, {"type": "text", "text": json.dumps(out)}]
    reply: dict[str, Any] = {"content": content}
    if stopped_at is not None and not bool(run["next"] > stopped_at):
        reply["is_error"] = True
    return reply


# -- the agent's tools ----------------------------------------------------------------------


_ARM = {"type": "string", "enum": ["left", "right"]}
_STATION = {"type": "string", "description": 'The station ("solder jig").'}


def make_tools(
    chat: Any,
    kit: StationTools,
    routine: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
) -> list[Any]:
    """The station tools, bound to ``chat``. ``routine`` gives the handlers and
    schemas of the tools a run's steps may call."""
    from claude_agent_sdk import tool  # noqa: PLC0415

    def schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {
            "type": "object", "properties": props, "required": required,
            "additionalProperties": False,
        }  # fmt: skip

    num = {"type": "number"}

    @tool(
        "teach_point",
        "Keep exactly where an arm is now as a point of a station (a fixture, a "
        "machine, a shelf: anything that stays put), to come back to within a "
        "millimetre as often as needed. First bring the gripper there: by camera, by "
        "touch, with nudge, or ask the operator to move the arm and say when. It backs "
        "out, looks at the station so find_station knows it again, and comes in once "
        "to show that it lands. The same name again replaces the point.",
        schema(
            {
                "station": _STATION,
                "point": {"type": "string", "description": 'The place ("joint 1").'},
                "arm": _ARM,
                "how": {
                    "type": "string",
                    "enum": ["hand", "camera", "contact", "nudge"],
                    "description": "How it was found.",
                },
                "away": {
                    "type": "string",
                    "enum": list(AWAY),
                    "description": "The way back out: fingers (against the way they point, default), up, back, left or right.",
                },
                "standoff_cm": {**num, "description": "How far out it starts its way in (default 5)."},
                "speed_cm_s": {**num, "description": "How fast it comes in (default 2)."},
                "tolerance_mm": {**num, "description": "How exact it has to be (default 2). A point that can't be that exact is refused, not tried."},
                "do": {
                    "type": "object",
                    "description": "What to do there: " + "; ".join(f"{k} ({v})" for k, v in st.DO.items()) + ".",
                    "additionalProperties": True,
                },
                "tool": {"type": "string", "description": "The held tool whose end is at the point (measure_tool first)."},
                "about": {"type": "string", "description": "What the station is, in a sentence."},
                "look": {"type": "boolean", "description": "Keep another look at the station from here."},
                "check": {"type": "boolean", "description": "false: only keep it, don't move."},
            },
            ["station", "point", "arm"],
        ),
    )  # fmt: skip
    async def teach_point(args: dict[str, Any]) -> dict[str, Any]:
        arm = str(args.get("arm"))
        more = {
            k: args[k]
            for k in ("how", "away", "standoff_cm", "speed_cm_s", "tolerance_mm", "do",
                      "tool", "about", "check", "look")
            if args.get(k) is not None
        }  # fmt: skip
        return await chat.steer(
            "teach_point", arm,
            lambda: kit.teach(str(args.get("station")), str(args.get("point")), arm, **more),
        )  # fmt: skip

    @tool(
        "teach_pattern",
        "Make the points of a row or grid from its taught corners (2 for a row, 3 for "
        "a grid: the first, the end of the first row, the end of the first column). "
        "With points: the same points on every one of a row or grid of identical "
        "parts. Then corners are one place taught on the first part, on the last part "
        "of the first row and, for a grid, on the first part of the last row.",
        schema(
            {
                "station": _STATION,
                "name": {"type": "string", "description": 'The row\'s name ("pin"): its points are "pin 1", "pin 2" ...'},
                "corners": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
                "counts": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2, "description": "How many along the row, and how many rows."},
                "points": {"type": "array", "items": {"type": "string"}, "description": "For identical parts: the points (or rows) of the first part."},
            },
            ["station", "corners", "counts"],
        ),
    )  # fmt: skip
    async def teach_pattern(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool(
            "teach_pattern",
            lambda: kit.pattern(
                str(args.get("station")), str(args.get("name") or ""),
                [str(c) for c in args.get("corners") or []],
                list(args.get("counts") or []), args.get("points"),
            ),
        )  # fmt: skip

    @tool(
        "find_station",
        "Measure where a station is now with the wrist camera, and move all its points "
        "along. Needed after the base or the lift moved, after a restart, or when "
        "something pushed the fixture. Park close to where it was taught first (within "
        "about 5 cm and 5 degrees). It goes by the station's shape and print, and by "
        "printed markers when it has them. It says how sure that is and which points "
        "that isn't good enough for. check true: one quick look, to see that it still "
        "stands where it did.",
        schema(
            {
                "station": _STATION,
                "near": {
                    "type": "string",
                    "description": "Look from this point first.",
                },
                "check": {"type": "boolean"},
            },
            ["station"],
        ),
    )
    async def find_station(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool(
            "find_station",
            lambda: kit.find(
                str(args.get("station")), near=args.get("near"),
                check=bool(args.get("check")),
            ),
        )  # fmt: skip

    @tool(
        "go_to_point",
        "Bring the arm to a taught point the same way every time, do what the point "
        "says there, and back out. off_mm is how far off the joints have it. stay "
        "true leaves the gripper there, for nudge or another tool; its next station "
        "move backs out first.",
        schema(
            {
                "station": _STATION,
                "point": {"type": "string"},
                "part": {
                    "type": "integer",
                    "description": "Which identical part (from 1).",
                },
                "stay": {"type": "boolean"},
            },
            ["station", "point"],
        ),
    )
    async def go_to_point(args: dict[str, Any]) -> dict[str, Any]:
        part = args.get("part")
        return await chat.steer(
            "go_to_point", None,
            lambda: kit.go(
                str(args.get("station")), str(args.get("point")),
                int(part) if isinstance(part, (int, float)) else None,
                stay=bool(args.get("stay")),
            ),
        )  # fmt: skip

    @tool(
        "nudge",
        "Move a gripper by 0.1 to 10 mm, really by that much: it backs out 1.5 cm and "
        "comes in again, until the measured joints have moved by what you asked. "
        "Frames as move_gripper's: gripper (dx along the line the fingers close on, dy "
        "across it, dz the way they point), torso or wrist_camera. Look at the wrist "
        "image it returns, nudge again, then teach_point. Use move_gripper to go "
        "further.",
        schema(
            {
                "arm": _ARM,
                "dx_mm": num,
                "dy_mm": num,
                "dz_mm": num,
                "frame": {"type": "string", "enum": ["gripper", "torso", "wrist_camera"]},
            },
            ["arm"],
        ),
    )  # fmt: skip
    async def nudge(args: dict[str, Any]) -> dict[str, Any]:
        arm = str(args.get("arm"))
        step = [args.get(k) or 0.0 for k in ("dx_mm", "dy_mm", "dz_mm")]
        return await chat.steer(
            "nudge", arm,
            lambda: kit.nudge(arm, step, frame=str(args.get("frame") or "gripper")),
        )  # fmt: skip

    @tool(
        "measure_tool",
        "Find where the end of a tool or part in a gripper is, so that the end goes to "
        "the points and not the fingertips. by touch (best): bring the end to one fixed "
        "small spot and call this, turn the gripper 30 degrees or more and touch the "
        "same spot again, three times at least. by camera: give the end's pixel on that "
        "arm's last wrist image. by check: see whether it slipped since, and correct "
        "for it. Declare a soldering iron hot and a blade or needle sharp: planned "
        "moves then keep its end away from the robot and everything in the scene.",
        schema(
            {
                "tool": {"type": "string", "description": 'Its name ("soldering iron").'},
                "arm": _ARM,
                "by": {"type": "string", "enum": ["touch", "camera", "check"]},
                "x": num,
                "y": num,
                "length_mm": {**num, "description": "by camera without depth: how far it sticks out past the fingertips."},
                "hazard": {"type": "string", "enum": ["hot", "sharp", "none"]},
                "keep_out_cm": {**num, "description": "How far its end keeps from everything (default 4 hot, 3 sharp)."},
                "start_over": {"type": "boolean", "description": "Forget the touches so far."},
            },
            ["tool", "by"],
        ),
    )  # fmt: skip
    async def measure_tool(args: dict[str, Any]) -> dict[str, Any]:
        more = {
            k: args[k]
            for k in ("x", "y", "length_mm", "hazard", "keep_out_cm", "start_over")
            if args.get(k) is not None
        }
        return await chat.run_tool(
            "measure_tool",
            lambda: kit.measure_tool(
                str(args.get("tool")), str(args.get("arm") or ""), str(args.get("by")),
                **more,
            ),
        )  # fmt: skip

    step = {
        "type": "object",
        "properties": {
            "tool": {"type": "string"},
            "args": {"type": "object", "additionalProperties": True},
            "expect": {"type": "object", "additionalProperties": True},
        },
        "required": ["tool"],
        "additionalProperties": False,
    }

    @tool(
        "run_station",
        "Go over a station's points again and again without you in between: each round "
        "before_each_round, then every point on every part. The station is looked at "
        "every check_every rounds and corrected when it moved a little, held tools are "
        "checked for a slip every round. It stops at the first point that doesn't land "
        "and says why; resume true goes on from there. For a task with more to it, "
        "save a skill whose routine has loops and calls go_to_point.",
        schema(
            {
                "station": _STATION,
                "points": {"type": "array", "items": {"type": "string"}, "description": "Points and rows, in order. Default: all as taught."},
                "parts": {"type": "array", "items": {"type": "integer"}},
                "rounds": {"type": "integer", "description": "How many times (default 1)."},
                "check_every": {"type": "integer", "description": "Rounds between looks at the station (default 5, 0: only at the start)."},
                "before_each_round": {"type": "array", "items": step, "description": 'Steps first, such as {"tool": "wait_for", "args": {"tap": "left"}}.'},
                "at_each_point": {
                    "type": "array",
                    "items": step,
                    "description": "Steps at every point while the gripper is there, such as a push or opening a gripper.",
                },
                "resume": {"type": "boolean"},
            },
            ["station"],
        ),
    )  # fmt: skip
    async def run_station_(args: dict[str, Any]) -> dict[str, Any]:
        handlers, specs = routine()
        try:
            return await run_station(chat, kit, args, handlers, specs)
        except AgentError as exc:
            return _problem(str(exc))

    @tool(
        "wait_for",
        "Wait for a time (seconds), for a camera to see something by name or, with "
        "gone, to no longer see it, or for the operator to tap an arm (tap). With ask, "
        "the run pauses for the operator's answer in the chat. For steps of a run.",
        schema(
            {
                "seconds": num,
                "camera": {"type": "string"},
                "see": {"type": "string", "description": "What to look for, in a few words."},
                "gone": {"type": "boolean"},
                "tap": _ARM,
                "ask": {"type": "string", "description": "What the operator should do or answer."},
                "timeout_s": {**num, "description": "Give up after (default 600)."},
            },
            [],
        ),
    )  # fmt: skip
    async def wait_for(args: dict[str, Any]) -> dict[str, Any]:
        ask = args.get("ask")
        if isinstance(ask, str) and ask.strip():
            return {
                "content": [
                    {"type": "text", "text": json.dumps({"paused": True, "ask": ask.strip()})}
                ]
            }  # fmt: skip
        more = {k: args[k] for k in ("seconds", "camera", "see", "gone", "tap", "timeout_s") if args.get(k) is not None}  # fmt: skip
        return await chat.run_tool("wait_for", lambda: kit.wait_for(**more))

    @tool(
        "stations",
        "List the taught stations, their points and whether each has to be found "
        "first. With station and forget true, delete one (or one point of it).",
        schema(
            {
                "station": _STATION,
                "point": {"type": "string"},
                "forget": {"type": "boolean"},
            },
            [],
        ),
    )
    async def stations(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            name = args.get("station")
            if args.get("forget"):
                if not name:
                    raise AgentError("Say which station to forget.")
                point = args.get("point")
                if not point:
                    if not kit.stations.delete(str(name)):
                        kit.stations.get(str(name))
                    return {"forgot": name}
                station = kit.stations.get(str(name))
                gone = {id(p) for p in station.group(str(point))}
                station.points = [p for p in station.points if id(p) not in gone]
                kit.stations.save(station)
                return {"forgot": point, "points": len(station.points)}
            session = kit.tools._session_fn()  # noqa: SLF001
            found = [kit.stations.get(str(name))] if name else kit.stations.all()
            return {
                "stations": [
                    st.summary(
                        s,
                        why=None if session is None else st.moved_since(s, session),
                    )
                    for s in found
                ],
                "tools": [
                    {"tool": t.name, "arm": t.arm, "hazard": t.hazard or "none"}
                    for t in kit.held.all()
                ],
            }

        return await chat.run_tool("stations", work)

    @tool(
        "check_repeat",
        "Measure how exactly this arm comes back to a taught point: it goes to 2 cm "
        "before it many times, the way every run does, with the joints coming from the "
        "other side, and from all sides. It takes several minutes and touches nothing. "
        "Use it once per robot and after work on an arm.",
        schema(
            {
                "station": _STATION,
                "point": {"type": "string"},
                "times": {
                    "type": "integer",
                    "description": "How often each way (default 8).",
                },
            },
            ["station", "point"],
        ),
    )
    async def check_repeat(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool(
            "check_repeat",
            lambda: kit.check_repeat(
                str(args.get("station")), str(args.get("point")), args.get("times") or 8
            ),
        )

    return [
        teach_point, teach_pattern, find_station, go_to_point, nudge, measure_tool,
        run_station_, wait_for, stations, check_repeat,
    ]  # fmt: skip


def _problem(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def label(name: str, args: dict[str, Any]) -> str | None:
    """The page's line for a station tool, or None for another tool."""
    station = str(args.get("station") or "").strip() or "a station"
    point = str(args.get("point") or "").strip() or "a point"
    arm = args.get("arm") if args.get("arm") in ("left", "right") else None
    part = f", part {args['part']}" if args.get("part") else ""
    tool = str(args.get("tool") or "a tool").strip()
    if name == "wait_for":
        if args.get("ask"):
            return "Waiting for you"
        if args.get("see"):
            gone = " to be gone" if args.get("gone") else ""
            return f"Waiting for {args['see']}{gone}"
        if args.get("tap"):
            return f"Waiting for a tap on the {args['tap']} arm"
        return "Waiting"
    return {
        "teach_point": f"Teaching {point} of {station}",
        "teach_pattern": f"Teaching a row or grid of {station}",
        "find_station": f"Checking {station}" if args.get("check") else f"Finding {station}",
        "go_to_point": f"Going to {point} of {station}{part}",
        "nudge": f"Nudging the {arm} gripper" if arm else "Nudging a gripper",
        "measure_tool": f"Checking the {tool}" if args.get("by") == "check" else f"Measuring the {tool}",
        "run_station": f"Working at {station}",
        "stations": "Reading the taught stations",
        "check_repeat": f"Measuring how well the arm repeats at {point}",
    }.get(name)  # fmt: skip
