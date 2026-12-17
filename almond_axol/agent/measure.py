"""How far a gripper's fingertips are from the surface it goes to, from its own
wrist camera.

:mod:`.surface` finds the surface in the camera's depth, whatever it is and
whichever way the gripper comes at it, and :mod:`.corrections` knows what that
is off by. This module reads the frames, says where the camera sits
on the gripper, and keeps one way down's readings together (:class:`Under`).

Everything is told in the arm's own frame: the torso frame as the arm is sent.
The next move is aimed the same way, so however far the arm sags or its model
is off is in both and drops out.

**On the gripper.** The camera's place comes from the model the planner
loaded (with the robot's calibration in it): it is rigid. The 3D scene's pose
for the same frame wobbles by a millimetre or two with the lidar and the
joints, so it only checks that the model isn't far off.

**On the way down** the surface is read again where the arm stops anyway, as
long as the camera sees it (:func:`~.surface.sees_from`). Each reading corrects
the height, by at most :data:`MOVED_M` from the first: more says that one of
them is wrong, and the fingers then feel for the surface.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from ..constants import GRIPPER_TIP_OFFSET
from . import surface as surfaces
from .corrections import Correction
from .grasp import quat_axes

if TYPE_CHECKING:
    from .robot import RobotTools

_logger = logging.getLogger(__name__)

NO_CAMERA = "this arm's wrist camera isn't in the 3D scene"
NO_IMAGES = "the wrist camera sent no new images"
# Frames for the reading where the gripper lined up, and on the way down. The
# cameras send about five a second.
FRAMES = 4
FRAMES_DOWN = 3
# Longest to wait for them (s).
WAIT_S = 2.5
# The arm stands still when its gripper moves less than this while they come
# (m).
STILL_M = 0.001
# The model and the 3D scene put the camera within this of each other (m,
# rad).
MOUNT_M = 0.03
MOUNT_RAD = 0.10
# Readings on one way down are at most this far apart (m). On a robot they
# agree within a millimetre.
MOVED_M = 0.005
# The distance is sure enough to go in by when this many of its standard
# deviations are within the clearance the fingers keep (feel.clearance: 1.5 to
# 2.5 mm on a thin part, up to 6 mm on a thick one). Then the fingers don't
# reach the surface, and end at most twice as far from it as planned, in 19 of
# 20 picks.
SURE_SIGMAS = 2.0
# A spot to touch is bare with at most this many pixels of something where the
# fingers would land.
BARE_PX = 25
# A part's length when nothing says it: this many widths, at least this (m).
LENGTH_WIDTHS = 3.0
LENGTH_MIN_M = 0.05
# The overhead camera's learned correction is never taken over this (m).
HEAD_MOST_M = 0.04


@lru_cache(maxsize=8)
def _chain(path: str) -> Any:
    from pathlib import Path  # noqa: PLC0415

    from ..scene.urdf_chain import UrdfChain  # noqa: PLC0415

    return UrdfChain.load(Path(path))


@lru_cache(maxsize=32)
def _mounts(path: str, arm: str) -> tuple[np.ndarray, ...]:
    """Where the model at ``path`` has ``arm``'s wrist camera in its
    gripper's tip frame: the depth camera's lens, else the camera's frame."""
    from ..scene.posing import SIM_WRIST_LINKS, SLOT_LINKS  # noqa: PLC0415

    chain = _chain(path)
    out = []
    for links in (SLOT_LINKS, SIM_WRIST_LINKS):
        link = links.get(f"{arm}_arm")
        if link is not None and link in chain.links:
            T = chain.relative(link, f"{arm}_gripper")
            T[:3, 3] -= np.asarray(GRIPPER_TIP_OFFSET, np.float64)
            out.append(T)
    return tuple(out)


def _model_path(session: Any) -> str | None:
    """The URDF the planner solves with, or None (a fake)."""
    kin = getattr(
        getattr(getattr(session, "controller", None), "planner", None),
        "kinematics",
        None,
    )
    if kin is None:
        return None
    if getattr(kin, "urdf", None):
        return str(kin.urdf)
    try:
        from ..constants import urdf_path  # noqa: PLC0415

        return str(
            urdf_path(
                kin.robot_model,
                gripper=kin.gripper,
                jelly=kin.jelly,
                wrist_camera=kin.wrist_camera,
            )
        )
    except Exception:  # noqa: BLE001 - another kind of model
        return None


def camera_in_tip(
    session: Any,
    arm: str,
    T_torso_tip: np.ndarray,
    T_torso_cam: np.ndarray | None,
) -> np.ndarray | None:
    """``T_tip_cam`` of ``arm``'s wrist camera (see the module docs), or None
    when the model and the scene put it in two places. Without a model that
    has the camera, as the scene has it."""
    path = _model_path(session)
    mounts: tuple[np.ndarray, ...] = ()
    if path is not None:
        try:
            mounts = _mounts(path, arm)
        except Exception:  # noqa: BLE001 - as the scene has it
            _logger.warning("agent: reading the camera's mount failed", exc_info=True)
    seen = (
        None if T_torso_cam is None else np.linalg.inv(T_torso_tip) @ T_torso_cam
    )  # fmt: skip
    if not mounts:
        return seen
    if seen is None:
        return mounts[0]

    def off(T: np.ndarray) -> float:
        return float(np.linalg.norm(T[:3, 3] - seen[:3, 3]))

    best = min(mounts, key=off)
    if best is not mounts[0] and off(mounts[0]) < off(best) + 0.006:
        best = mounts[0]
    turn = best[:3, :3].T @ seen[:3, :3]
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) / 2.0)))
    if off(best) > MOUNT_M or angle > MOUNT_RAD:
        return None
    return best


@dataclass
class Reading:
    """The surface past a gripper at one stop (the arm's frame, m)."""

    found: surfaces.Surface
    tips: np.ndarray
    """The point between the fingertips, as the arm was sent."""
    raw: float = 0.0
    """How far the fingertips are from it, as the depth has it."""
    surface: float = 0.0
    """Where it is along the axis, corrected: the nearest of it under the
    fingers."""


def _pose(tools: RobotTools, session: Any, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """``arm``'s tip frame (torso frame, 4x4) and the point between its
    fingertips."""
    position, quaternion = tools._tip(session, arm)  # noqa: SLF001
    T = np.eye(4)
    T[:3, :3] = np.column_stack(quat_axes(quaternion))
    T[:3, 3] = position
    return T, T[:3, 3] - T[:3, 2] * past(session)


def past(session: Any) -> float:
    """How far the fingertips are past the tip frame (m)."""
    from .robot import gripper_shape  # noqa: PLC0415

    shape = gripper_shape(
        getattr(getattr(session, "controller", None), "gripper_joints", None)
    )
    return float(shape.reach_m - abs(GRIPPER_TIP_OFFSET[2]))


def frames(
    tools: RobotTools, session: Any, arm: str, count: int
) -> tuple[list[surfaces.Frame], np.ndarray, np.ndarray, str]:
    """``count`` wrist depth frames of ``arm`` taken from now with the arm
    still, its tip frame and the point between its fingertips, and why there
    are none."""
    from ..scene import clouds  # noqa: PLC0415

    T_tip, tips = _pose(tools, session, arm)
    slot = f"{arm}_arm"
    latest = getattr(tools._scene, "latest_cloud", None)  # noqa: SLF001
    msg = None if latest is None else latest(slot)
    if msg is None:
        return [], T_tip, tips, NO_CAMERA
    last = clouds.cloud_info(msg).seq
    got: list[surfaces.Frame] = []
    skipped = False
    clock, sleep = tools._clock, tools._sleep  # noqa: SLF001
    end = clock() + WAIT_S
    mount: np.ndarray | None = None
    while len(got) < count and clock() < end:
        tools._check()  # noqa: SLF001
        sleep(0.03)
        msg = latest(slot)
        if msg is None or clouds.cloud_info(msg).seq == last:
            continue
        last = clouds.cloud_info(msg).seq
        if not skipped:  # under way while the arm still moved
            skipped = True
            continue
        frame = clouds.decode_cloud(msg)
        if mount is None:
            T_scene = tools._torso_now()  # noqa: SLF001
            mount = camera_in_tip(
                session,
                arm,
                T_tip,
                None if T_scene is None else T_scene @ frame.T_scene_cam,
            )
            if mount is None:
                return [], T_tip, tips, "the wrist camera isn't where the model has it"
        got.append(surfaces.Frame(frame.depth, frame.K, mount, frame.seq))
    _, now = _pose(tools, session, arm)
    if float(np.linalg.norm(now - tips)) > STILL_M:
        return [], T_tip, tips, "the arm was still moving"
    if len(got) < surfaces.MIN_FRAMES:
        return [], T_tip, tips, NO_IMAGES
    return got, T_tip, tips, ""


def level(T_tip: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The level axes of :mod:`.surface` in the torso frame (rows), with the
    torso-frame ``axis`` back from the surface."""
    up = T_tip[:3, :3].T @ np.asarray(axis, np.float64)
    return surfaces.level_axes(up) @ T_tip[:3, :3].T


class Under:
    """The surface under a part or at a place, read as a gripper goes to it.

    Places along the axis are torso-frame points times it: heights, for a pick
    from above.

    Args:
        point:    The part's (or the place's) middle, torso frame.
        axis:     Back from the surface, the way the gripper came (unit).
        width:    The part's size across the fingers (m); 0: nothing is there,
                  the surface at the point itself counts.
        length:   Along them (m); 0: unknown.
        expected: Where the surface is along the axis as it is known
                  otherwise (m).
    """

    def __init__(
        self,
        tools: RobotTools,
        session: Any,
        arm: str,
        point: np.ndarray,
        axis: Any = (0.0, 0.0, 1.0),
        *,
        width: float = 0.0,
        length: float = 0.0,
        expected: float | None = None,
        correction: Correction | None = None,
    ) -> None:
        self._tools, self._session, self.arm = tools, session, arm
        self.point = np.asarray(point, np.float64)
        self.axis = np.asarray(axis, np.float64)
        self.width = float(width)
        self.length = float(length)
        self.expected = expected
        self.correction = correction or tools.correction(arm, "wrist")
        self.readings: list[Reading] = []
        self.why = "it wasn't read"
        """Why there is no height to use; empty when there is."""
        self.surface: float | None = None
        """Where the surface is along the axis (m): the nearest of it under
        the fingers."""
        self.sigma = math.inf
        self.part: surfaces.Part | None = None
        self._blind = False
        self.things = 0
        """Pixels on something that stands where the fingers would land."""

    def read(self) -> bool:
        """Read the surface from where the gripper is. True when there is a
        place to use. A reading that fails on the way leaves it as it was: the
        fingers hide more of the surface as they get near it."""
        first = not self.readings
        if self._blind:
            return False
        why = self._read(FRAMES if first else FRAMES_DOWN)
        if why:
            # Without a picture now there is none on the way either.
            self._blind = why in (NO_CAMERA, NO_IMAGES)
            if first:
                self.why = why
            _logger.info("agent: no surface from the wrist camera: %s", why)
            return False
        return not self.why

    def _read(self, count: int) -> str:
        tools, session, arm = self._tools, self._session, self.arm
        got, T_tip, tips, why = frames(tools, session, arm, count)
        if why:
            return why
        axes = level(T_tip, self.axis)
        at = float(tips @ self.axis)
        rel = axes @ (self.point - tips)
        target = (float(rel[0]), float(rel[1]))
        gap = tools._opening_m(  # noqa: SLF001
            session, arm, _shape(session)
        )
        size = None
        if self.width > 0:
            long = self.length or max(LENGTH_MIN_M, LENGTH_WIDTHS * self.width)
            size = (self.width, long)
        up = T_tip[:3, :3].T @ self.axis
        ahead = past(session)
        grid = (got[0].depth.shape[1], got[0].depth.shape[0])
        expected = self.surface if self.surface is not None else self.expected
        if self.readings and expected is not None:
            lowest = surfaces.sees_from(got[0].T, got[0].K, grid, gap, ahead)
            if at - expected < lowest:
                return (
                    f"under {lowest * 100:.1f} cm the fingers hide too much of the "
                    "surface"
                )
        found = surfaces.measure(
            got, up=up, past=ahead, gap=gap, target=target, part=size,
            expected=None if expected is None else at - float(expected),
        )  # fmt: skip
        if not found.ok:
            _logger.info("agent: wrist depth: %s", found.summary())
            return found.why
        add, _ = self.correction.at(found.height)
        reading = Reading(
            found=found,
            tips=tips,
            raw=found.height,
            surface=at - found.height - add,
        )
        if not self.readings:
            if self.width > 0:
                self.part = surfaces.measure_part(
                    got, found, up=up, past=ahead, width=self.width,
                    length=self.length or self.width, target=target,
                )  # fmt: skip
            self.things = _things(got, found, up, ahead, target, gap)
        self.readings.append(reading)
        self._settle()
        _logger.info(
            "agent: wrist depth: the surface is %.1f mm from the fingertips "
            "(%.1f corrected, within %.1f): %s",
            found.height * 1e3, (found.height + add) * 1e3, 2e3 * self.sigma,
            found.summary(),
        )  # fmt: skip
        return ""

    def _settle(self) -> None:
        """The height all readings give together."""
        first = self.readings[0].surface
        if any(abs(r.surface - first) > MOVED_M for r in self.readings):
            far = max(abs(r.surface - first) for r in self.readings)
            self.surface, self.sigma = None, math.inf
            self.why = (
                f"the height it gave changed by {far * 1000:.0f} mm on the way down"
            )
            return
        w = np.array([1.0 / r.found.sigma**2 for r in self.readings])
        z = np.array([r.surface for r in self.readings])
        self.surface = float(w @ z / w.sum())
        # The readings share how the depth does on this surface: several are
        # no surer than the best one.
        own = min(r.found.sigma for r in self.readings)
        _, bias = self.correction.at(self.readings[-1].raw)
        self.sigma = math.hypot(own, bias)
        self.why = ""

    def sure(self, clearance: float) -> bool:
        """Whether the fingers can stop ``clearance`` (m) from the surface by
        this alone (:data:`SURE_SIGMAS`)."""
        return self.surface is not None and SURE_SIGMAS * self.sigma <= clearance

    def samples(self, touched: float) -> tuple[list[float], list[float]]:
        """Each reading's distance and how far it was off, with the surface
        at ``touched`` along the axis (m) by a touch."""
        seen = [r.raw for r in self.readings]
        return seen, [
            float(r.tips @ self.axis) - touched - r.raw for r in self.readings
        ]

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = (
            {} if not self.readings else self.readings[-1].found.summary()
        )
        out["readings"] = len(self.readings)
        if self.why:
            out["why_not"] = self.why
        return out


def _shape(session: Any) -> Any:
    from .robot import gripper_shape  # noqa: PLC0415

    return gripper_shape(
        getattr(getattr(session, "controller", None), "gripper_joints", None)
    )


def _things(
    got: list[surfaces.Frame],
    found: surfaces.Surface,
    up: np.ndarray,
    ahead: float,
    target: tuple[float, float],
    gap: float,
) -> int:
    """Pixels a frame on something over 2.5 mm tall where open fingers, with
    5 mm to spare, would land."""
    axes = surfaces.level_axes(up)
    total = 0
    for frame in got:
        p = surfaces.points(frame, axes, ahead)
        x = np.abs(p[:, 0] - target[0])
        y = np.abs(p[:, 1] - target[1])
        under = (x < gap / 2.0 + 0.015) & (y < 0.025)
        h = p[:, 2] - found.at(p[:, 0], p[:, 1])
        total += int((under & (h > 0.0025) & (h < 0.05)).sum())
    return total // max(1, len(got))


# -- a surface the agent asks about ----------------------------------------------------------

# The overhead camera's depth is read this far (m).
HEAD_FAR_M = 2.5
APPROACHES = ("fingers", "above", "normal")


def _still(tools: RobotTools, camera: str) -> tuple[list[Any], str]:
    """New frames of ``camera`` (:data:`FRAMES`) while it stands still."""
    from ..scene import clouds  # noqa: PLC0415

    latest = getattr(tools._scene, "latest_cloud", None)  # noqa: SLF001
    got: list[Any] = []
    last = None
    end = tools._clock() + WAIT_S  # noqa: SLF001
    while len(got) < FRAMES and tools._clock() < end:  # noqa: SLF001
        tools._check()  # noqa: SLF001
        msg = None if latest is None else latest(camera)
        if msg is None:
            return [], f"the {camera} camera isn't in the 3D scene"
        seq = clouds.cloud_info(msg).seq
        if seq != last:
            last = seq
            got.append(clouds.decode_cloud(msg))
            continue
        tools._sleep(0.03)  # noqa: SLF001
    if len(got) < surfaces.MIN_FRAMES:
        return [], f"the {camera} camera sent no new images"
    return got, ""


def look_at(
    tools: RobotTools,
    camera: str,
    pixel: tuple[float, float] | None,
    *,
    approach: str = "fingers",
    part_m: float = 0.0,
) -> dict[str, Any]:
    """The surface ``camera`` shows at ``pixel`` of its last image, or for a
    wrist camera straight ahead of its fingers (None), for the agent: where,
    which way it faces, what shape it has there, how sure that is. ``approach``
    is the line it is measured along: the way the ``fingers`` point,
    straight down (``above``) or its own ``normal``. ``part_m``: something
    this far across stands at the pixel, and the surface it stands on is asked
    for."""
    from .robot import AgentError, _cm, _mm, _unit  # noqa: PLC0415

    if approach not in APPROACHES:
        raise AgentError(f"approach is one of {', '.join(APPROACHES)}.")
    session = tools._session()  # noqa: SLF001
    arm = camera.split("_")[0] if camera in ("left_arm", "right_arm") else None
    if pixel is None and arm is None:
        raise AgentError("Give a pixel of the overhead camera's image.")
    T_torso = tools._torso_now()  # noqa: SLF001
    if T_torso is None:
        raise AgentError(
            "The 3D scene isn't running. Ask the operator to show it in Teleop."
        )
    out: dict[str, Any] = {"camera": camera, "approach": approach}
    up = np.array([0.0, 0.0, 1.0])
    tips = None
    back = up
    if arm is not None:
        got, T_tip, tips, why = frames(tools, session, arm, FRAMES)
        if not why:
            depths, K, T_cam = [f.depth for f in got], got[0].K, T_tip @ got[0].T
        back = T_tip[:3, 2].copy()
        far = surfaces.FAR_M
    else:
        shots, why = _still(tools, camera)
        if not why:
            depths, K = [f.depth for f in shots], shots[-1].K
            T_cam = T_torso @ shots[-1].T_scene_cam
        if approach == "fingers":
            approach = out["approach"] = "above"
        far = HEAD_FAR_M
    if why:
        return {**out, "why_not": why}
    ray = None
    if pixel is not None:
        look = tools.last_look(camera)
        x, y = tools._prompt_pixels(look, *pixel)  # noqa: SLF001
        (gw, gh), (iw, ih) = look.grid, look.image
        col = (x + 0.5) * gw / iw - 0.5
        row = (y + 0.5) * gh / ih - 0.5
        ray = np.array([(col - K[2]) / K[0], (row - K[3]) / K[1], 1.0])
        near = np.stack(depths)[
            :,
            max(0, round(row) - 4) : round(row) + 5,
            max(0, round(col) - 4) : round(col) + 5,
        ]
        good = near[np.isfinite(near) & (near > 0)]
        if not len(good):
            return {**out, "why_not": "there is no depth at that pixel or right by it"}
        point = T_cam[:3, :3] @ (ray * float(np.median(good))) + T_cam[:3, 3]
    else:
        assert tips is not None
        ahead = surfaces.measure(
            got, up=np.array([0.0, 0.0, 1.0]), past=past(session)
        )  # fmt: skip
        if not ahead.ok:
            return {**out, "why_not": ahead.why}
        point = tips - back * ahead.height
    axis = {"fingers": back, "above": up, "normal": T_cam[:3, 3] - point}[approach]
    axis = axis / np.linalg.norm(axis)
    known = {"part": part_m, "far": far}
    found = surfaces.surface_at(depths, K, T_cam, point, axis, **known)
    if approach == "normal" and not found.why:
        axis = found.normal
        found = surfaces.surface_at(depths, K, T_cam, point, axis, **known)
    if found.why:
        return {**out, "why_not": found.why}
    at, sigma = found.point, found.sigma
    if arm is not None:
        assert tips is not None
        away = float((tips - at) @ axis)
        add, bias = tools.correction(arm, "wrist").at(away)
        sigma = math.hypot(sigma, bias)
        at = at - axis * add
        out["from_fingertips_cm"] = _cm(away + add)
    else:
        arms = {}
        for side in ("left", "right"):
            add, bias = tools.correction(side, "head").at(0.0)
            arms[side] = {
                "finds_it_higher_by_mm": _mm(add),
                "within_mm": _mm(SURE_SIGMAS * math.hypot(sigma, bias)),
            }
        out["arms"] = arms
    level_by = math.degrees(math.acos(min(1.0, abs(float(found.normal[2])))))
    out.update(
        point_cm=[_cm(v) for v in at],
        normal=_unit(found.normal),
        within_mm=_mm(SURE_SIGMAS * sigma),
        shape=found.shape,
        shape_holds_within_cm=_cm(found.reach),
        leans_from_approach_deg=round(found.lean_deg, 1),
        leans_from_level_deg=round(level_by, 1),
        seen_itself=found.seen,
        roughness_mm=round(found.spread * 1000.0, 2),
    )
    return out
