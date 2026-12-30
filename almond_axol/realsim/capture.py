"""Looking at a region from many sides, and keeping every view.

:func:`plan_views` places camera positions on two arcs in front of and above
the region, the left wrist camera on its left half and the right one on its
right. :func:`run` takes the head camera's view, then moves each arm so its
wrist camera sits at each planned position looking at the region's middle,
and keeps the view there. Every move is the agent's own guarded move
(:meth:`~almond_axol.agent.robot.RobotTools.move_to`): planned round the 3D
scene, with the contact guard on, and stopped by the page's **Stop** like any
other. A position no arm can reach, or whose way is blocked, is left out. At
the end the arms go to rest.

A wrist camera is aimed through its gripper: the camera's pose relative to
the fingertips is measured from one image at the start (the 3D scene's
camera pose and the gripper's pose at the same time), so the aim holds with
the robot's own calibration. Each target is tried at several turns about
the camera's axis, since the same view can be had with the wrist turned.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import root
from .model import Capture, View, base_from_torso

_logger = logging.getLogger(__name__)

HEAD = "overhead"
# Camera positions: this far from the region's middle (m), at these heights
# above it (degrees) and these bearings off straight back toward the robot.
# Low arcs, since a shelf above the region leaves no room for an arm higher
# up, each arm's on its own side (in the middle the arms meet), and close to
# the region (further back the arm folds against the robot's chest).
STANDOFF_M = 0.32
ELEVATIONS_DEG = (20.0, 42.0)
AZIMUTHS_DEG = (15.0, 40.0, 65.0)
# Turns about the camera's axis tried for each view (degrees).
ROLLS_DEG = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0)
# Depth further than this is left out of a wrist view (m): it is noisy and
# the head camera sees the room.
WRIST_FAR_M = 1.2


@dataclass
class Plan:
    """A wrist camera's position and what it looks at (m, base frame)."""

    camera: str
    at: np.ndarray
    look: np.ndarray


def plan_views(
    centre: np.ndarray,
    *,
    arms: tuple[str, ...] = ("left", "right"),
    standoff: float = STANDOFF_M,
    elevations: tuple[float, ...] = ELEVATIONS_DEG,
    azimuths: tuple[float, ...] = AZIMUTHS_DEG,
) -> list[Plan]:
    """Camera positions round ``centre`` (base frame) for each arm's wrist
    camera: on the robot's side of it, the left arm's to the left."""
    centre = np.asarray(centre, np.float64)
    # Straight back from the region toward the robot.
    back = -centre[:2] / max(1e-6, float(np.linalg.norm(centre[:2])))
    heading = math.atan2(back[1], back[0])
    out: list[Plan] = []
    for arm in arms:
        side = 1.0 if arm == "left" else -1.0
        for el in elevations:
            for az in azimuths:
                # A bearing to this arm's side: left is +y, which from the
                # region looking back is a turn clockwise.
                a = heading - side * math.radians(az)
                e = math.radians(el)
                d = np.array(
                    [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]
                )
                out.append(Plan(f"{arm}_arm", centre + d * standoff, centre.copy()))
    return out


def camera_pose(at: np.ndarray, look: np.ndarray, roll: float) -> np.ndarray:
    """4x4 optical-frame pose (+z ahead, +y down) at ``at`` looking at
    ``look``, turned ``roll`` (rad) about its axis."""
    z = np.asarray(look, np.float64) - np.asarray(at, np.float64)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = math.cos(roll), math.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, at
    return T


def _pose_matrix(position: list[float], quaternion: list[float]) -> np.ndarray:
    from ..agent.grasp import quat_axes  # noqa: PLC0415

    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = quat_axes(quaternion)
    T[:3, 3] = np.asarray(position, np.float64)
    return T


def _quat(T: np.ndarray) -> list[float]:
    from ..agent.grasp import axes_quat  # noqa: PLC0415

    return axes_quat(T[:3, 0], T[:3, 1], T[:3, 2])


class Scanner:
    """One capture on the agent's tools (module docs)."""

    def __init__(self, tools: Any, *, say: Callable[[str], None] | None = None) -> None:
        self.tools = tools
        self.say = say or (lambda _m: None)
        T_torso_scene = tools._torso_now()  # noqa: SLF001
        if T_torso_scene is None:
            from ..agent.robot import AgentError  # noqa: PLC0415

            raise AgentError(
                "The 3D scene isn't running. Ask the operator to show it in Teleop."
            )
        self.T_scene_torso = np.linalg.inv(np.asarray(T_torso_scene, np.float64))
        # The base's own pose when the scene has it; else the torso's place
        # and heading on the floor.
        base = getattr(getattr(tools, "_scene", None), "scene_from_base", None)
        T = None if base is None else base()
        self.T_scene_base = (
            base_from_torso(self.T_scene_torso) if T is None
            else base_from_torso(np.asarray(T, np.float64))
        )  # fmt: skip
        self.T_base_scene = np.linalg.inv(self.T_scene_base)
        self.T_base_torso = self.T_base_scene @ self.T_scene_torso

    # -- frames ---------------------------------------------------------------

    def torso_to_base(self, p: np.ndarray) -> np.ndarray:
        return (
            self.T_base_torso[:3, :3] @ np.asarray(p, np.float64)
            + self.T_base_torso[:3, 3]
        )

    def base_to_torso(self, T: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self.T_base_torso) @ T

    # -- views ----------------------------------------------------------------

    def view(self, camera: str, *, fresh: bool = True) -> View:
        if fresh:
            self.tools._wait_fresh(camera)  # noqa: SLF001
        look, _msg = self.tools._take_look(camera)  # noqa: SLF001
        T_base_cam = self.T_base_scene @ np.asarray(look.T_scene_cam, np.float64)
        depth = np.asarray(look.depth, np.float32).copy()
        if camera != HEAD:
            depth[depth > WRIST_FAR_M] = 0.0
        return View(
            camera=camera, depth=depth, rgb=np.asarray(look.rgb, np.uint8).copy(),
            K=tuple(float(v) for v in look.K),  # type: ignore[arg-type]
            T_base_cam=T_base_cam, t=time.time(),
        )  # fmt: skip

    def tip_to_camera(self, arm: str) -> tuple[np.ndarray, View]:
        """``T_tip_cam`` of ``arm``'s wrist camera, from a view now."""
        session = self.tools._session()  # noqa: SLF001
        view = self.view(f"{arm}_arm")
        position, quaternion = self.tools._tip(session, arm)  # noqa: SLF001
        T_torso_tip = _pose_matrix(position, quaternion)
        T_base_tip = self.T_base_torso @ T_torso_tip
        return np.linalg.inv(T_base_tip) @ view.T_base_cam, view

    def aim(self, arm: str, T_tip_cam: np.ndarray, plan: Plan) -> dict[str, Any] | None:
        """Move ``arm`` so its camera is at ``plan``; the move's result, or
        None when no turn of it could be reached."""
        from ..agent.robot import AgentError  # noqa: PLC0415

        why = None
        for roll in ROLLS_DEG:
            _logger.info(
                "realsim: %s camera to %s, turned %g deg", arm,
                np.round(plan.at, 3).tolist(), roll,
            )  # fmt: skip
            T_base_cam = camera_pose(plan.at, plan.look, math.radians(roll))
            T_torso_tip = self.base_to_torso(T_base_cam @ np.linalg.inv(T_tip_cam))
            try:
                out = self.tools.move_to(
                    arm, [float(v) for v in T_torso_tip[:3, 3]], _quat(T_torso_tip),
                    reach=False,
                )  # fmt: skip
            except AgentError as exc:
                why = str(exc)
                # A push on the way or the operator's Stop ends the scan;
                # a pose out of reach or a blocked way only this turn.
                if why.startswith("Stopped") or self.tools._stop.is_set():  # noqa: SLF001
                    raise
                continue
            out["roll_deg"] = roll
            return out
        _logger.info("realsim: no way to %s at %s: %s", arm, plan.at, why)
        return None


def _sweep(
    tools: Any,
    scan: Scanner,
    plans: list[Plan],
    arms: tuple[str, ...],
    have: set[str],
    views: list[View],
    notes: list[str],
    rest_after: bool,
) -> tuple[int, int]:
    """Each arm's planned views, appended to ``views``; how many were
    reached and skipped."""
    reached = skipped = 0
    for arm in arms:
        slot = f"{arm}_arm"
        if slot not in have:
            notes.append(f"No {slot} camera: its views were left out.")
            continue
        T_tip_cam, first = scan.tip_to_camera(arm)
        views.append(first)
        for plan in (p for p in plans if p.camera == slot):
            tools._check()  # noqa: SLF001
            moved = scan.aim(arm, T_tip_cam, plan)
            if moved is None:
                skipped += 1
                continue
            reached += 1
            v = scan.view(slot)
            v.arm_pose = {"at": [round(float(x), 4) for x in plan.at],
                          "roll_deg": moved.get("roll_deg")}  # fmt: skip
            views.append(v)
        if rest_after:
            try:
                tools.rest()
            except Exception as exc:  # noqa: BLE001 - the views are kept
                notes.append(f"The arms didn't go back to rest: {exc}")
    return reached, skipped


def run(
    tools: Any,
    centre_torso: np.ndarray,
    half: np.ndarray,
    *,
    name: str | None = None,
    things: list[str] | None = None,
    arms: tuple[str, ...] = ("left", "right"),
    standoff: float = STANDOFF_M,
    elevations: tuple[float, ...] = ELEVATIONS_DEG,
    azimuths: tuple[float, ...] = AZIMUTHS_DEG,
    map_snapshot: Callable[[], dict[str, Any] | None] | None = None,
    rest_after: bool = True,
    folder: Path | None = None,
) -> dict[str, Any]:
    """Capture the region round ``centre_torso`` (m, torso frame, the way
    the agent's tools give points) of half size ``half`` (m). Saves the
    capture and returns what was kept."""
    scan = Scanner(tools)
    centre = scan.torso_to_base(centre_torso)
    name = name or time.strftime("scan-%Y%m%d-%H%M%S")
    views: list[View] = []
    notes: list[str] = []
    have = set(tools.cameras())
    if HEAD in have:
        views.append(scan.view(HEAD))
    names: dict[str, list[float]] = {}
    for thing in things or []:
        try:
            _jpeg, info = tools.find(HEAD, text=thing)
        except Exception as exc:  # noqa: BLE001 - a name is extra
            notes.append(f"{thing!r} wasn't found by the head camera: {exc}")
            continue
        top = info.get("top_cm")
        if top is None:
            notes.append(f"{thing!r} was seen but not placed (no depth on it).")
            continue
        p = scan.torso_to_base(np.asarray(top, np.float64) / 100.0)
        names[thing] = [round(float(v), 4) for v in p]
    plans = plan_views(
        centre, arms=arms, standoff=standoff, elevations=elevations, azimuths=azimuths
    )
    reached = skipped = 0
    stopped: Exception | None = None
    try:
        reached, skipped = _sweep(
            tools, scan, plans, arms, have, views, notes, rest_after
        )
    except Exception as exc:  # noqa: BLE001 - the views so far are kept
        stopped = exc
        notes.append(f"Stopped after {len(views)} views: {exc}")
    map_points = None
    if map_snapshot is not None:
        try:
            snap = map_snapshot()
            pts = None if snap is None else snap.get("points")
            if pts is not None and len(pts):
                map_points = np.asarray(pts, np.float32)
                notes.append("map.npz has the lidar map's points in the scene frame.")
        except Exception as exc:  # noqa: BLE001 - the map is extra
            notes.append(f"The lidar map couldn't be read: {exc}")
    lift = (tools.state() or {}).get("lift_percent")
    capture = Capture(
        name=name, views=views,
        region={"centre": [float(v) for v in centre],
                "half": [float(v) for v in np.asarray(half, np.float64)]},
        T_scene_base=scan.T_scene_base,
        lift=None if lift is None else float(lift) / 100.0,
        names=names, map_points=map_points, notes=notes,
    )  # fmt: skip
    where = capture.save(folder or root() / "captures" / name)
    if stopped is not None:
        from ..agent.robot import AgentError  # noqa: PLC0415

        raise AgentError(
            f"{stopped} The {len(views)} views taken before are kept as the "
            f"scan {name!r}: build_twin can use them."
        ) from stopped
    return {
        "capture": name,
        "folder": str(where),
        "views": len(views),
        "wrist_views_reached": reached,
        "wrist_views_skipped": skipped,
        "named": sorted(names),
        "notes": notes,
    }
