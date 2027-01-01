"""What the robot agent can do: look through a camera, move an arm to a
point it picked in an image, grip, move the lift, see its own pose, go to
rest.

Each method blocks until the robot is done (run it off the event loop) and
returns a short dict the agent reads. A problem the agent should know about
raises :class:`AgentError` with a plain sentence. Driving the base (to a
waypoint, by a relative move, or turning to face a point) lives with the
chat (:mod:`.chat`), since the map takes its requests on the event loop.

**Seeing.** :meth:`RobotTools.look` takes a camera's newest live point cloud
from the 3D scene (``serve/scene_link.py``: the image and the depth it lines
up with, and where the camera was), and keeps it. A pixel the agent picks in
that image becomes a ray from where the camera was, which the scene's pick
turns into a surface point and its normal, as an operator's click on the 3D
view does. The gripper pose then comes from :mod:`.grasp`, the page's pick.
A pick takes two pixels, where the fingers touch the object
(:meth:`RobotTools.finger_grasp`): the agent chooses how the fingers close.

**Its own pose.** :meth:`RobotTools.robot_picture` draws the robot's URDF in
the pose it is in now (:mod:`.render`), from three sides.

**The lift.** :meth:`RobotTools.set_lift` runs a
:class:`~almond_axol.jog.reach.LiftJob` where the page runs a reach, so the
page shows it and its Stop move stops it.

**Moving.** An arm move is planned as the page plans it (the scene kept
clear, the lift and base moving first when the arm can't reach from where
the robot stands: ``jog/reach.py``), refused when it ends short of the
target, and run to the end. :meth:`RobotTools.interrupt` stops what runs.
Moves between surfaces (lining up, lifting, backing off) keep
:data:`TRANSIT_MARGIN_M` from the scene, near the target too; only the
last few centimetres of a pick or place may touch (``touch``), slowly
(:data:`APPROACH_TIP_M_S`).

**Going in.** How far the surface under an object is comes from the wrist
camera's own depth, measured from the fingertips along the way they go
(:mod:`.measure`): where the gripper lined up, and again on the way. A pick
stops its planned clearance from it, without looking for contact, when that is
sure enough. A touch is the backup: the last centimetres are slow (at most
:data:`~.feel.TOUCH_SPEED_M_S`), any light push at the fingertips ends them
(:mod:`.feel`), and when the distance isn't sure the fingers feel for the
surface. Every touch also says what the cameras were off by
(:mod:`.corrections`).

**Holding.** Where the jaws stop says whether they hold something
(:mod:`.hold`): ``yes``, ``no`` or ``unsure``, checked again after the lift
and on the way to a container. An unsure hold is never taken as held: the
agent looks first.

**Opening.** Before the jaws open, and for each planned pose they open at,
the fingers' sweep is checked against the scene and the surveyed containers'
walls (:mod:`.jaws`). They open only as far as is clear.

**Guarded.** While a move runs, a :class:`~.guard.MoveGuard` watches it on
the robot: the live scene along the path ahead, the arm's push, and (for a
pick or line-up) the object in the overhead camera's depth
(:class:`~.track.ObjectTrack`). It stops the move and says why; the tool
reports that to the agent. A move meant to touch ends at the first contact
as done. An object that moved a little is followed: the move is planned
again to its new place, at most :data:`MAX_FOLLOWS` times.

**Servoing.** With a servo (:mod:`almond_axol.servo`) a camera keeps watching
the object while the gripper moves, so it lands when the object moved or was
placed a little off. A pick comes down from 10 cm away that way until the
fingers hide the object (:meth:`RobotTools.servo_on` with the wrist camera,
else the overhead one), and :meth:`RobotTools.servo_to` brings a gripper over
what a camera sees (:mod:`.servoing`). The servo moves the last centimetres
only: what is further is a planned move. A :class:`~.servo_watch.ServoWatch`
guards each one as a planned move is guarded. ``servo_guards`` are extra stop
checks every servo runs (see :data:`~almond_axol.servo.control.Guard`).
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import GRIPPER_TIP_OFFSET
from ..jog.stops import StopFlag
from . import corrections, feel, hold, jaws, measure
from .grasp import Approach, Grasp, axes_quat, closest_arm, grasp_from_hit, quat_axes
from .guard import FOLLOW_M, MoveGuard, Verdict, Watch
from .servo_watch import ServoWatch

_logger = logging.getLogger(__name__)

# The images the agent sees are at most this wide (pixels).
LOOK_WIDTH = 1280
# A zoomed look enlarges its part of the view at most this many times, and
# shows at least this many pixels of it a side.
ZOOM_MAX = 4.0
ZOOM_MIN_PX = 32
# How far back from the point the gripper lines up before going in (m).
STANDOFF_M = 0.10
# How far the gripper lifts after a pick, or backs off after a place (m).
LIFT_M = 0.10
# A pick lifts by the first of these the arm can plan (m).
LIFTS_M = (LIFT_M, 0.06, 0.04)
# How far past the picked surface a pick reaches (m), so the fingers go
# round the object rather than stopping at its top. Used by the one-point
# moves, and by a pick when the scene shows no surface under the object.
PICK_DEPTH_M = 0.01
# A pick goes down until the lowest part of the gripper is this far above
# the surface the object stands on (m), closer for a thin part
# (feel.clearance) ...
PICK_CLEAR_M = feel.CLEAR_TALL_M
# A pick from above leans back toward the arm's shoulder by the first of
# these (degrees) that puts both its poses in reach: straight down first.
# Only the gripper turns, about the fingers' line: the grasp point, its
# depth and the fingers' closing line stay those of the straight-down pick.
PICK_TILTS_DEG = (0.0, 15.0, 30.0, 45.0)
# ... but takes the fingers at most this far below the object's top (m), so
# the gripper's body stays clear of a tall object.
PICK_MAX_IN_M = 0.05
# With no surface under the object in the scene, the fingers go this far
# below its top (m).
# Fewest points a height needs, in the ring around an object, to count as
# the surface it stands on.
SUPPORT_MIN_POINTS = 20
# About this many overhead depth points are read to find that surface.
HEAD_POINTS = 150_000
# Wrist cameras whose pixels a pick may use on the real robot: none until
# their poses on the parcel grippers are measured again (they place depth
# centimetres off, and pick from a wrist image went into the table).
PICK_WRIST_SLOTS = ("left_arm", "right_arm")
# A pick leaves this gap between a fixed jaw and the object's side (m).
JAW_GAP_M = 0.005
# An empty gripper doesn't read fully closed: the jaws stop a few millimetres
# short of the calibrated stop. The closes on nothing are kept here, the last
# GRIP_CLOSED_KEPT per arm, for hold.empty; none over EMPTY_MAX_M counts.
GRIP_CLOSED_PATH = Path.home() / ".almond" / "agent" / "grip-closed.json"
GRIP_CLOSED_KEPT = 10
EMPTY_MAX_M = 0.008
# Where each arm touched the table (feel.Heights).
HEIGHTS_PATH = Path.home() / ".almond" / "agent" / "table-heights.json"
# What each arm's camera heights are off by (corrections.Corrections).
CORRECTIONS_PATH = Path.home() / ".almond" / "agent" / "height-corrections.json"
# The wrist camera's height isn't used this far (m) above where the arm touched
# the surface there: something is between them, or it is wrong.
TOUCHED_AGREE_M = 0.008
# A surface something is put down on is taken from the wrist camera when it is
# within this of where the pixel or the survey had it (m): the cameras and the
# arms were 1 to 2 cm apart.
PLACE_AGREE_M = 0.025
# After a grip command, the jaws count as stopped once their measured
# opening moves less than this ...
GRIP_STILL = 0.005
# ... for this long (s), or once this much longer than GRIP_S has passed.
GRIP_STILL_S = 0.3
GRIP_SETTLE_S = 2.0
# Letting go with no room to open: rise this far and open there (m).
RELEASE_RISE_M = 0.04
# An opening at most this is a close.
CLOSED = 0.05
# Open jaws this close to where they were sent (m) hold nothing.
OPEN_FREE_M = 0.002
# Longest to wait for a camera frame taken after a move ended (s).
FRESH_FRAME_S = 4.0
# Where a refused move leaves what the planner saw, to replay it off the
# robot, and how many of them it keeps.
FAILED_MOVES_DIR = Path.home() / ".almond" / "agent" / "failed-moves"
FAILED_MOVES_KEPT = 20
# Where every move the agent runs is kept the same way, with its planned
# trajectory and how it ended, and how many of them.
MOVES_DIR = Path.home() / ".almond" / "agent" / "moves"
MOVES_KEPT = 50
# Where each correction align made to a line-up is kept (one JSON line
# each), and how many: a steady one says the overhead camera's placement
# is off. An arm's latest OFFSETS_USED of them, when they agree within
# OFFSET_SPREAD_M and number at least OFFSETS_MIN, shift its next line-ups.
OFFSETS_PATH = Path.home() / ".almond" / "agent" / "line-up-offsets.jsonl"
OFFSETS_KEPT = 200
OFFSETS_USED = 5
OFFSETS_MIN = 3
OFFSET_SPREAD_M = 0.015
# Each kept correction is for one arm and one camera setup: the robot model,
# gripper, Jelly design and wrist camera, and this version, raised whenever
# how a wrist camera is placed or read changes. A correction from another
# setup (or from before it was stamped) is ignored.
OFFSETS_SETUP_VERSION = 2
# The guides drawn on every wrist image: the approach line from the point
# between the fingertips along the way they point, with ticks this far past
# them (cm), drawn and searched this far (m) in steps of this (m), starting
# this far past the fingertips (m) so the fingers' own depth isn't taken for
# what is ahead of them.
GUIDE_TICKS_CM = (3, 5, 10, 20)
GUIDE_LINE_M = 0.6
GUIDE_STEP_M = 0.005
GUIDE_START_M = 0.015
# The furthest one align moves a lined-up gripper across (m): further, the
# wrist camera sees something else than the line-up was for.
ALIGN_MAX_M = 0.08
# A gripper this far (m) from where line_up or align left it is no longer
# lined up: grasp asks for a new line-up.
LINED_UP_M = 0.02
# The surface under an object, as the planning scene shows it, must be
# within this of where the overhead camera's newest depth puts it (m).
SUPPORT_AGREE_M = 0.03
# Seconds a gripper takes to open or close.
GRIP_S = 1.2
# Longest one move may take (s), lift and base included.
MOVE_TIMEOUT_S = 120.0
# A plan must end this close to its target (m).
REACH_M = 0.01
# A pick opens this much wider than the object (m), when the stroke is known.
OPEN_MARGIN_M = 0.02
# Jaws this much (a share of fully open) short of what a grasp needs open more.
OPEN_SHORT = 0.02
# The two finger points of a pick must be at least this far apart (m).
MIN_WIDTH_M = 0.005
# Longest a lift move may take (s).
LIFT_TIMEOUT_S = 60.0
# Moves that touch nothing (lining up, lifting, backing off, reaching a
# point) keep this far from the scene (m; the page's plans keep 2 cm) and
# ignore only the points this close to their target (m: every part, the
# hand), so the hand doesn't skim a table on its way.
TRANSIT_MARGIN_M = 0.04
TRANSIT_TARGET_M = (0.03, 0.06)
# The last few centimetres to an object (going in, putting down) go with
# the fingertips at most this fast (m/s), so a contact is felt before the
# arm pushes far: what 0.3 of the planned speed was on a long move. A short
# move is planned slow already (a second at least), and a share of its speed
# had the last 1.2 cm of a pick take 4.4 s. When a move's speed can't be
# read, it runs at APPROACH_SPEED of the planned speed.
APPROACH_TIP_M_S = 0.035
APPROACH_SPEED = 0.3
# Rising a few millimetres from a surface: the planned speed is per joint and
# already low over so short a way. Below 1, so it counts as a move that may
# touch; the fingertips' own limit is feel.RISE_SPEED_M_S.
RISE_SHARE = 0.9
# An object a servo followed round by this much (degrees) is grasped turned as
# the servo ended. Less is the servo's own tolerance.
SERVO_TURNED_DEG = 2.0
# Most times one move is planned again to follow an object that moved.
MAX_FOLLOWS = 3
# A keep-out point (RobotTools.keep_out) counts as shown by the 3D scene
# when the scene has a point this close to it (m), and stands for a sphere
# of this radius (m) when it doesn't.
KEEP_OUT_SEEN_M = 0.02
KEEP_OUT_RADIUS_M = 0.005

NOT_RUNNING = (
    "Teleop isn't running. Ask the operator to press Start Teleop on the Teleop page."
)
STOPPED = "Stopped by the operator."
NOT_HELD = {
    "no": "The jaws no longer held the object when they opened. Look for it.",
    "unsure": "The jaws couldn't tell whether they held the object when they "
    "opened. Look whether it is there.",
}
LIMITED = (
    "The jaws opened only to {gap} cm: a finger would have pushed against "
    "something next to it."
)
NO_SUPPORT_IN_SCENE = (
    "The 3D scene doesn't show the surface under that object yet, so the arm "
    "can't keep clear of it. Wait a few seconds with the overhead camera on, "
    "then look again."
)


@dataclass(frozen=True)
class GripperShape:
    """Where a gripper's fingers are, in its tip frame (the IK's tip,
    ``GRIPPER_TIP_OFFSET`` out from the mount; +Z back toward the wrist,
    fingers closing along X). Measured from the URDF meshes (see
    tests/test_agent.py)."""

    reach_m: float
    """How far the lowest part of the fingers is past the mount (m), with the
    gripper closing (the parcel plate's sweep included)."""
    gap_m: float
    """How far apart the jaws are per unit of opening near closed (m): the
    parallel fingers' full stroke, the parcel plate's tip travel per half
    turn (its tip swings on a 96 mm radius)."""
    jaw_x_m: dict[str, float] | None = None
    """Per arm, the X of a fixed jaw's inner face, which the object is put
    against; None when both fingers move (the object goes in the middle)."""


# The parallel gripper's fingers end 150 mm past the mount and meet on the
# tip axis. The parcel gripper's fixed blade ends 138 mm past the mount, its
# inner face 22 mm off the axis where it is nearest (+X on the left arm, -X on
# the right); the plate swings in from the other side, ending 132 mm out
# against the blade.
PARALLEL = GripperShape(reach_m=0.150, gap_m=0.095)
PARCEL = GripperShape(
    reach_m=0.138, gap_m=0.096 * math.pi, jaw_x_m={"left": 0.022, "right": -0.022}
)


def gripper_shape(joints: Any) -> GripperShape:
    """The shape of the gripper whose joints are ``joints`` (the controller's
    :class:`~almond_axol.kinematics.gripper_joints.GripperJoints`)."""
    drivers = getattr(joints, "drivers", None) or ()
    if any("plate" in joint for _side, joint, *_ in drivers):
        return PARCEL
    return PARALLEL


def _holding(
    gap: float | None,
    width: float | None,
    lifted: float | None,
    at: tuple[float, float],
) -> dict[str, Any]:
    """What a pick tells the agent about its grasp: how far apart the jaws
    stopped as they closed (``gap``, m) and after the lift (``lifted``);
    None when the robot doesn't report it. ``width`` is the object's width
    between the jaws, ``at`` the empty reading (:func:`.hold.empty`)."""
    verdict, why = hold.judge(gap, width, at)
    out: dict[str, Any] = {"holding": verdict}
    if gap is None:
        out["check"] = (
            "The robot doesn't report how far apart the jaws are. Look at the "
            "wrist camera image to see whether the object is between the fingers."
        )
        return out
    out["jaws_stopped_cm"] = _cm(gap)
    if lifted is not None:
        out["jaws_after_lift_cm"] = _cm(lifted)
    wide = "" if width is None else f" The object is {_cm(width)} cm wide there."
    if verdict != "no" and hold.lost(hold.Grip(gap, width, verdict), lifted, at):
        assert lifted is not None
        out["holding"] = "no"
        out["lost"] = "during the lift"
        out["check"] = (
            f"The jaws stopped {_cm(gap)} cm apart on something, then closed to "
            f"{_cm(lifted)} cm as the arm lifted: it slipped out. Look again, "
            "and pick across a thicker, solid part of the object."
        )
    elif verdict == "no":
        out["check"] = (
            "The gripper closed as far as it closes on nothing: it missed. "
            "Look again and try with better points."
        )
    elif why == "thin":
        out["check"] = (
            f"The jaws stopped {_cm(gap)} cm apart, close to the "
            f"{_cm(at[0])} cm they stop at on nothing.{wide} They may be "
            "empty. Look at the wrist camera image: is the object between the "
            "fingers?"
        )
    elif why == "edge":
        out["check"] = (
            f"The jaws stopped {_cm(gap)} cm apart, much narrower than the "
            "object. They may hold only a thin edge, such as a rim or a lens, "
            f"or something else.{wide} Look at the wrist camera image: is the "
            "object between the fingers?"
        )
    elif why == "poor":
        out["grip"] = "poor"
        out["check"] = (
            f"The jaws stopped {_cm(gap)} cm apart, wider than the object."
            f"{wide} They are probably on a tab, a lead or a corner, and it can "
            "slip. Put it down and pick it again across its solid middle."
        )
    else:
        out["check"] = (
            f"The jaws stopped {_cm(gap)} cm apart on something.{wide} Check "
            "the wrist camera image."
        )
    return out


class AgentError(Exception):
    """A problem to tell the agent, in a sentence it can act on."""


class ServoStopped(AgentError):
    """A servo ended short; ``outcome`` is its result's
    (:mod:`almond_axol.servo.control`)."""

    def __init__(self, message: str, outcome: str) -> None:
        super().__init__(message)
        self.outcome = outcome


class _Guarded(Exception):
    """The guard stopped the move (its verdict says why)."""

    def __init__(self, verdict: Verdict) -> None:
        super().__init__(verdict.message)
        self.verdict = verdict


@dataclass(frozen=True)
class Look:
    """A camera image the agent saw, and what places its pixels."""

    camera: str
    epoch: int
    K: tuple[float, float, float, float]
    T_scene_cam: np.ndarray
    grid: tuple[int, int]
    image: tuple[int, int]
    shown: tuple[int, int]
    depth: np.ndarray
    rgb: np.ndarray
    """The image as shown to the agent (``shown`` size), RGB."""
    view: tuple[float, float, float, float] | None = None
    """For a zoomed look: the part of the whole view it shows, as ``(x0,
    y0, w, h)`` in the whole view's pixels (``whole`` size). None: all of it."""
    whole: tuple[int, int] | None = None
    """The whole view's size in shown pixels, when ``view`` is set."""

    @property
    def full(self) -> tuple[int, int]:
        """The whole view's size, in the pixels ``to_full`` returns."""
        return self.whole if self.whole is not None else self.shown

    def to_full(self, x: float, y: float) -> tuple[float, float]:
        """Pixel ``(x, y)`` of the shown image in the whole view's pixels."""
        if self.view is None:
            return x, y
        x0, y0, w, h = self.view
        sw, sh = self.shown
        return x0 + (x + 0.5) * w / sw - 0.5, y0 + (y + 0.5) * h / sh - 0.5

    def from_full(self, x: float, y: float) -> tuple[float, float]:
        """The whole view's pixel ``(x, y)`` in the shown image's pixels."""
        if self.view is None:
            return x, y
        x0, y0, w, h = self.view
        sw, sh = self.shown
        return (x + 0.5 - x0) * sw / w - 0.5, (y + 0.5 - y0) * sh / h - 0.5


def _decode_jpeg(data: bytes) -> np.ndarray:
    import cv2  # noqa: PLC0415

    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    return bgr[..., ::-1].copy()


def encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    import cv2  # noqa: PLC0415

    ok, data = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(rgb[..., ::-1]),
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not ok:
        raise AgentError("The camera image couldn't be encoded.")
    return data.tobytes()


def _zoomed(look: Look, box: tuple[float, float, float, float]) -> Look:
    """``look`` showing only ``box`` (``x1, y1, x2, y2`` in its pixels),
    enlarged to at most :data:`LOOK_WIDTH` wide and :data:`ZOOM_MAX` times."""
    import cv2  # noqa: PLC0415

    sw, sh = look.shown
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        raise AgentError("zoom is a box of four pixels: x1, y1, x2, y2.") from None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(sw), x2), min(float(sh), y2)
    if x2 - x1 < ZOOM_MIN_PX or y2 - y1 < ZOOM_MIN_PX:
        raise AgentError(
            f"That zoom box is too small or outside the {sw} x {sh} image. "
            f"Give a box at least {ZOOM_MIN_PX} pixels a side."
        )
    a, b = round(x1), round(y1)
    w, h = max(1, round(x2 - x1)), max(1, round(y2 - y1))
    crop = look.rgb[b : b + h, a : a + w]
    h, w = crop.shape[:2]
    scale = min(ZOOM_MAX, LOOK_WIDTH / w, LOOK_WIDTH / h)
    out = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgb = cv2.resize(crop, out, interpolation=cv2.INTER_CUBIC)
    return Look(
        camera=look.camera,
        epoch=look.epoch,
        K=look.K,
        T_scene_cam=look.T_scene_cam,
        grid=look.grid,
        image=look.image,
        shown=out,
        depth=look.depth,
        rgb=np.ascontiguousarray(rgb),
        view=(float(a), float(b), float(w), float(h)),
        whole=(sw, sh),
    )


def _cam_pixel(look: Look, cam: np.ndarray) -> tuple[float, float] | None:
    """Where the camera-frame point ``cam`` shows in ``look``'s shown
    image, or None when it is behind the camera or outside."""
    if cam[2] <= 1e-3:
        return None
    fx, fy, cx, cy = look.K
    gx = fx * cam[0] / cam[2] + cx
    gy = fy * cam[1] / cam[2] + cy
    (gw, gh), (iw, ih), (sw, sh) = look.grid, look.image, look.full
    u = (gx + 0.5) * iw / gw - 0.5
    v = (gy + 0.5) * ih / gh - 0.5
    x = (u + 0.5) * sw / iw - 0.5
    y = (v + 0.5) * sh / ih - 0.5
    x, y = look.from_full(x, y)
    sw, sh = look.shown
    if not (0 <= x < sw and 0 <= y < sh):
        return None
    return float(x), float(y)


def _depth_at(look: Look, cam: np.ndarray) -> float | None:
    """The depth ``look``'s camera sees (m, along its axis) where the
    camera-frame point ``cam`` shows, or None: no depth there, or outside."""
    if cam[2] <= 1e-3:
        return None
    fx, fy, cx, cy = look.K
    gw, gh = look.grid
    col = round(fx * cam[0] / cam[2] + cx)
    row = round(fy * cam[1] / cam[2] + cy)
    if not (0 <= col < gw and 0 <= row < gh):
        return None
    r = max(1, gw // 200)
    patch = look.depth[max(0, row - r) : row + r + 1, max(0, col - r) : col + r + 1]
    good = patch[np.isfinite(patch) & (patch > 0)]
    return None if good.size == 0 else float(np.median(good))


def mark(rgb: np.ndarray, x: float, y: float) -> np.ndarray:
    """A copy of ``rgb`` with a target ring at pixel ``(x, y)``."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    r = max(8, round(out.shape[1] / 80))
    c = (round(x), round(y))
    cv2.circle(out, c, r + 2, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(out, c, r, (255, 214, 0), 2, cv2.LINE_AA)
    cv2.circle(out, c, 2, (255, 214, 0), -1, cv2.LINE_AA)
    return out


def mark_pair(
    rgb: np.ndarray, x1: float, y1: float, x2: float, y2: float
) -> np.ndarray:
    """A copy of ``rgb`` with the two finger points of a pick, the line
    between them and its middle marked."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    a, b = (round(x1), round(y1)), (round(x2), round(y2))
    cv2.line(out, a, b, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(out, a, b, (255, 214, 0), 2, cv2.LINE_AA)
    r = max(6, round(out.shape[1] / 110))
    for c in (a, b):
        cv2.circle(out, c, r + 2, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(out, c, r, (255, 214, 0), 2, cv2.LINE_AA)
    m = (round((x1 + x2) / 2), round((y1 + y2) / 2))
    cv2.circle(out, m, 3, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(out, m, 2, (255, 214, 0), -1, cv2.LINE_AA)
    return out


def draw_guides(
    rgb: np.ndarray,
    line: list[tuple[float, float]],
    ticks: list[tuple[float, float, int]],
    marks: tuple[tuple[float, float], tuple[float, float]] | None,
) -> np.ndarray:
    """A copy of ``rgb`` with a wrist image's guides: the approach ``line``
    (pixels from the fingertips outward), its ``ticks`` (pixel and cm past
    the fingertips) and the two finger ``marks`` (as :func:`mark_pair`)."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    pts = [(round(x), round(y)) for x, y in line]
    if len(pts) > 1:
        poly = np.array(pts, np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [poly], False, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.polylines(out, [poly], False, (255, 214, 0), 1, cv2.LINE_AA)
    if pts:
        cv2.circle(out, pts[0], 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, pts[0], 3, (255, 214, 0), -1, cv2.LINE_AA)
    scale = max(0.45, out.shape[1] / 2400)
    for x, y, cm in ticks:
        c = (round(x), round(y))
        a, b = (c[0] - 6, c[1]), (c[0] + 6, c[1])
        cv2.line(out, a, b, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(out, a, b, (255, 214, 0), 2, cv2.LINE_AA)
        at = (c[0] + 9, c[1] + 5)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(out, str(cm), at, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, str(cm), at, font, scale, (255, 214, 0), 1, cv2.LINE_AA)
    if marks is not None:
        (x1, y1), (x2, y2) = marks
        out = mark_pair(out, x1, y1, x2, y2)
    return out


def _cm(v: float) -> float:
    return round(float(v) * 100.0, 1)


def _mm(v: float) -> float:
    return round(float(v) * 1000.0, 1)


def _unit(v: Any) -> list[float]:
    """A direction for the agent to read: two decimals, never ``-0.0``."""
    return [round(float(x), 2) + 0.0 for x in v]


@dataclass(frozen=True)
class _Chosen:
    """A pick the agent chose: the arm, the grasp, the object's width (m),
    the fingers' closing direction (torso frame), and what follows the
    object (:class:`~.track.ObjectTrack`, or None)."""

    side: str
    grasp: Grasp
    width: float
    closing: np.ndarray
    track: Any
    surface: float = 0.0
    """How far below the grasp's point the object stands (m)."""
    raised: float = 0.0
    """How far up it was moved for what the overhead camera's heights are off
    by for this arm (m)."""


@dataclass
class _Down:
    """How a pick's fingers came down (:meth:`RobotTools._touch_down`)."""

    step: str
    """For the agent."""
    touched: bool = False
    contact: np.ndarray | None = None
    """Where the fingertips touched (torso frame)."""
    known: feel.Contact | None = None
    """The earlier contact it aimed by."""
    by: str | None = None
    """What said where the surface is: ``wrist depth``, ``touch`` or ``head
    camera``."""
    surface: float = 0.0
    """Where it is along the approach axis (torso-frame point times it, m)."""
    clear: float = 0.0
    """How far from that the fingers were to close (m)."""
    sigma: float | None = None
    """One standard deviation of it (m), when it is known."""
    thick: float = 0.0
    """How thick the part is (m)."""
    why: str | None = None
    """Why the wrist camera's measurement wasn't enough."""
    under: measure.Under | None = None
    """What the wrist camera read."""
    seen: float | None = None
    """The surface's height as the overhead camera has it now (torso, m); None
    for an approach that isn't from above."""


@dataclass
class _LinedUp:
    """A gripper that :meth:`RobotTools.line_up` (and :meth:`RobotTools.align`)
    left lined up over an object, ready for :meth:`RobotTools.grasp`."""

    chosen: _Chosen
    camera: str
    """The camera whose pixels the line-up took (a surveyed item: the camera
    that placed it)."""
    pixels: tuple[float, float, float, float] | None
    """The line-up's two finger pixels; None for a surveyed item."""
    approach: Approach
    learned: np.ndarray
    """The kept correction line_up applied (torso frame, m)."""
    aligned: np.ndarray
    """What align moved it by since (torso frame, m)."""
    at: np.ndarray | None = None
    """Where the gripper's tip is when a servo brought it on from the lined-up
    pose (torso frame); None: it is at that pose."""


class RobotTools:
    """The agent's robot actions (see the module docs).

    Args:
        session: Returns the running Teleop session (``jog.session``), or None.
        scene: The scene hub (``serve/scene_link.SceneHub``).
        has_lidar: Whether the robot has a lidar. Without one, no move of
            the agent's drives the base (a reach that needs the base is
            refused).
        servo: Runs visual servos (``servo.runner.ServoRunner``). Without
            one, :meth:`servo_to` is refused and a pick's last stage is a
            planned move.
    """

    def __init__(
        self,
        session: Callable[[], Any],
        scene: Any,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        move_timeout_s: float = MOVE_TIMEOUT_S,
        grip_s: float = GRIP_S,
        has_lidar: Callable[[], bool] = lambda: False,
        servo: Any | None = None,
    ) -> None:
        self._session_fn = session
        # The servo runner (almond_axol.servo.runner.ServoRunner), or None.
        self._servo = servo
        # Extra stop checks every servo runs: each takes the servo's status
        # and returns why to stop, or None.
        self.servo_guards: list[Callable[[Any], str | None]] = []
        self._scene = scene
        self._has_lidar = has_lidar
        self._clock = clock
        self._sleep = sleep
        self._move_timeout = move_timeout_s
        self._grip_s = grip_s
        self._looks: dict[str, Look] = {}
        # Each camera's image before its last one, for a point placed from
        # two views of one camera (perceive.triangulate).
        self._earlier: dict[str, Look] = {}
        self._lock = threading.Lock()
        self._stop = StopFlag()
        # The last move's guard, for its verdict and what its checks cost.
        self._guard: MoveGuard | None = None
        # Each arm lined up by line_up or align, for grasp.
        self._lined: dict[str, _LinedUp] = {}
        # Torso-frame points every plan also keeps clear of, or None: the
        # walls of the containers the agent surveyed (workspace.py), which
        # the 3D scene may not show while an arm hides them.
        self.keep_out: Callable[[], np.ndarray | None] | None = None
        self._kept_out: tuple[Any, Any, Any] | None = None
        # Called with the session before anything uses it: the keep-out round a
        # hot or sharp tool (station_tools.py).
        self.equip: Callable[[Any], None] | None = None
        # What each arm's jaws closed on, until they open.
        self._grips: dict[str, hold.Grip] = {}
        # Whether each arm's jaws still held it when they last opened.
        self.released: dict[str, hold.Verdict] = {}
        # Which of several things a tool asked about (servoing.Asked).
        self._asked: Any = None
        # Where each arm's fingertips touched the table.
        self.touched = feel.Heights(lambda: HEIGHTS_PATH)
        # What each arm's camera heights are off by.
        self.corrections = corrections.Corrections(lambda: CORRECTIONS_PATH)

    # -- stopping --------------------------------------------------------------

    def interrupt(self) -> None:
        """Stop what runs now (the arm move, lift or base) and refuse more
        until :meth:`resume`."""
        self._stop.set()
        session = self._session_fn()
        if session is not None:
            try:
                session.cancel()
            except Exception:  # noqa: BLE001 - stopping must not fail
                _logger.exception("agent: stopping the move failed")

    def resume(self) -> None:
        """Let new work run. What :meth:`bound` tied to a turn that was
        stopped stays stopped, however long it still plans."""
        self._stop.clear()

    def bound(self) -> contextlib.AbstractContextManager[None]:
        """Tie the work inside to Stop as it is now
        (:mod:`almond_axol.jog.stops`): each tool call runs in one."""
        return self._stop.bind()

    def _check(self) -> None:
        if self._stop.is_set():
            raise AgentError(STOPPED)

    def _session(self) -> Any:
        session = self._session_fn()
        if session is None:
            raise AgentError(NOT_RUNNING)
        if self.equip is not None:
            self.equip(session)
        return session

    # -- what the robot knows ----------------------------------------------------

    def state(self) -> dict[str, Any]:
        """The arms, grippers, lift, base and cameras now."""
        session = self._session_fn()
        if session is None:
            return {"teleop": "not running", "problem": NOT_RUNNING}
        st = session.state()
        out: dict[str, Any] = {"teleop": "running", "ready": bool(st.get("ready"))}
        if st.get("solverError"):
            out["problem"] = st["solverError"]
        if st.get("hasArms"):
            tips = st.get("tips") or {}
            grip = st.get("grip") or [None, None]
            arms = {}
            for i, side in enumerate(("left", "right")):
                tip = tips.get(side) or {}
                pos = tip.get("position")
                arms[side] = {
                    "gripper_cm": None if pos is None else [_cm(v) for v in pos],
                    "gripper_opening": None
                    if grip[i] is None
                    else round(float(grip[i]), 2),
                }
            out["arms"] = arms
        else:
            out["arms"] = "not connected"
        lift = st.get("lift")
        if lift and lift.get("raised") is not None:
            out["lift_percent"] = round(float(lift["raised"]) * 100.0, 1)
        if st.get("execution"):
            out["moving"] = True
        reach = st.get("reach")
        if reach and reach.get("state") not in (None, "done", "stopped", "failed"):
            out["moving"] = True
        out["cameras"] = self.cameras()
        return out

    def cameras(self) -> list[str]:
        try:
            return list(self._scene.cloud_slots())
        except Exception:  # noqa: BLE001
            return []

    # -- seeing ------------------------------------------------------------------

    def look(
        self,
        camera: str,
        zoom: tuple[float, float, float, float] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """``camera``'s newest image (JPEG, at most :data:`LOOK_WIDTH` wide)
        and its size. Keeps it, so a later pixel refers to this image.

        ``zoom`` is a box ``(x1, y1, x2, y2)`` in the pixels of the camera's
        whole view: the image is that part alone, enlarged (at most
        :data:`ZOOM_MAX` times), and later pixels refer to the enlarged
        image.

        A wrist camera's image comes with its guides drawn (the kept image
        stays plain) and their pixels in ``guides`` (:meth:`wrist_guides`)."""
        look, _msg = self._take_look(camera)
        if zoom is not None:
            look = _zoomed(look, zoom)
        self._keep_look(look)
        sw, sh = look.shown
        info: dict[str, Any] = {"camera": camera, "width": sw, "height": sh}
        if look.view is not None:
            x0, y0, w, h = look.view
            info["zoom"] = [round(x0), round(y0), round(x0 + w), round(y0 + h)]
        rgb = look.rgb
        if camera in PICK_WRIST_SLOTS:
            try:
                guided = self.wrist_guides(look)
            except Exception:  # noqa: BLE001 - the image still counts
                _logger.warning("agent: drawing the wrist guides failed", exc_info=True)
                guided = None
            if guided is not None:
                rgb, info["guides"] = guided
        return encode_jpeg(rgb), info

    def _keep_look(self, look: Look) -> None:
        """Make ``look`` its camera's last image (what a later pixel refers
        to), keeping the one before it."""
        with self._lock:
            before = self._looks.get(look.camera)
            if before is not None:
                self._earlier[look.camera] = before
            self._looks[look.camera] = look

    def _take_look(self, camera: str) -> tuple[Look, bytes]:
        """``camera``'s newest image as a :class:`Look` (not kept), and the
        scene cloud message it came from."""
        from ..scene import clouds as live_clouds  # noqa: PLC0415

        msg = self._scene.latest_cloud(camera)
        if msg is None:
            have = self.cameras()
            if not have:
                raise AgentError(
                    "No camera image yet. Ask the operator to show the 3D scene "
                    "in the Teleop view, with the cameras on."
                )
            raise AgentError(f"No camera named {camera!r}. Cameras: {', '.join(have)}.")
        frame = live_clouds.decode_cloud(msg)
        rgb = _decode_jpeg(frame.jpeg)
        h, w = rgb.shape[:2]
        if w > LOOK_WIDTH:
            import cv2  # noqa: PLC0415

            nh = max(1, round(h * LOOK_WIDTH / w))
            rgb = cv2.resize(rgb, (LOOK_WIDTH, nh), interpolation=cv2.INTER_AREA)
        sh, sw = rgb.shape[:2]
        look = Look(
            camera=camera,
            epoch=frame.epoch,
            K=frame.K,
            T_scene_cam=np.asarray(frame.T_scene_cam, np.float64),
            grid=(frame.depth.shape[1], frame.depth.shape[0]),
            image=frame.image_size,
            shown=(sw, sh),
            depth=frame.depth,
            rgb=rgb,
        )
        return look, bytes(msg)

    def last_look(self, camera: str) -> Look:
        with self._lock:
            look = self._looks.get(camera)
        if look is None:
            raise AgentError(f"Look through the {camera} camera first.")
        return look

    def marked(self, camera: str, x: float, y: float) -> bytes:
        """The last image from ``camera`` with pixel ``(x, y)`` marked (JPEG)."""
        return encode_jpeg(mark(self.last_look(camera).rgb, x, y))

    def marked_pair(
        self, camera: str, x1: float, y1: float, x2: float, y2: float
    ) -> bytes:
        """The last image from ``camera`` with a pick's two finger points
        marked (JPEG)."""
        look = self.last_look(camera)
        sw, sh = look.shown
        for x, y in ((x1, y1), (x2, y2)):
            if not (0 <= x < sw and 0 <= y < sh):
                raise AgentError(f"({x:g}, {y:g}) is outside the {sw} x {sh} image.")
        return encode_jpeg(mark_pair(look.rgb, x1, y1, x2, y2))

    def ray(self, look: Look, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        """The scene-frame ray through pixel ``(x, y)`` of the shown image."""
        sw, sh = look.shown
        if not (0 <= x < sw and 0 <= y < sh):
            raise AgentError(f"({x:g}, {y:g}) is outside the {sw} x {sh} image.")
        x, y = look.to_full(x, y)
        sw, sh = look.full
        iw, ih = look.image
        gw, gh = look.grid
        u = (x + 0.5) * iw / sw - 0.5
        v = (y + 0.5) * ih / sh - 0.5
        gx = (u + 0.5) * gw / iw - 0.5
        gy = (v + 0.5) * gh / ih - 0.5
        fx, fy, cx, cy = look.K
        d_cam = np.array([(gx - cx) / fx, (gy - cy) / fy, 1.0])
        R = look.T_scene_cam[:3, :3]
        return look.T_scene_cam[:3, 3].copy(), R @ d_cam

    def project(self, look: Look, point: np.ndarray) -> tuple[float, float] | None:
        """Where the torso-frame ``point`` shows in the image of ``look`` (its
        shown pixels), or None when it is behind the camera or outside."""
        T = self._torso_now()
        if T is None:
            return None
        p = np.linalg.inv(T) @ np.r_[np.asarray(point, np.float64), 1.0]
        return self.project_scene(look, p[:3])

    def project_scene(
        self, look: Look, point: np.ndarray
    ) -> tuple[float, float] | None:
        """:meth:`project` for a point in the scene frame."""
        p = np.r_[np.asarray(point, np.float64), 1.0]
        return _cam_pixel(look, (np.linalg.inv(look.T_scene_cam) @ p)[:3])

    def wrist_guides(self, look: Look) -> tuple[np.ndarray, dict[str, Any]] | None:
        """``look`` (a wrist camera's image) with its arm's guides drawn,
        and their pixels: None without the gripper's pose or the scene.

        ``fingertips`` is the point between the fingertips; ``approach``
        the line from there the way the fingers point, as ``[x, y, cm]`` at
        :data:`GUIDE_TICKS_CM` past them; ``marks_at_depth`` the two finger
        marks (half the opening now either side, along the line the fingers
        close on) where that line meets the first surface the camera's own
        depth shows, ``surface_cm`` past the fingertips, or at the
        fingertips (``surface_cm`` None) when it meets none. Pixels out of
        view are None or left out."""
        session = self._session_fn()
        T = self._torso_now()
        if session is None or T is None:
            return None
        arm = look.camera.split("_")[0]
        try:
            position, quaternion = self._tip(session, arm)
        except AgentError:
            return None
        xa, _ya, za = (np.asarray(a, np.float64) for a in quat_axes(quaternion))
        controller = getattr(session, "controller", None)
        shape = gripper_shape(getattr(controller, "gripper_joints", None))
        tips = np.asarray(position, np.float64) - za * (
            shape.reach_m - abs(GRIPPER_TIP_OFFSET[2])
        )
        ahead = -za
        # Torso frame to the camera's, once.
        M = np.linalg.inv(look.T_scene_cam) @ np.linalg.inv(T)

        def cam(p: np.ndarray) -> np.ndarray:
            return M[:3, :3] @ p + M[:3, 3]

        def pixel(p: np.ndarray) -> tuple[float, float] | None:
            return _cam_pixel(look, cam(p))

        line: list[tuple[float, float]] = []
        surface: float | None = None
        before: tuple[float, float] | None = None
        steps = int(round(GUIDE_LINE_M / GUIDE_STEP_M))
        for i in range(steps + 1):
            d = i * GUIDE_STEP_M
            c = cam(tips + ahead * d)
            at = _cam_pixel(look, c)
            if at is not None:
                line.append(at)
            if surface is not None or d < GUIDE_START_M:
                continue
            z = _depth_at(look, c)
            if z is None:
                before = None
                continue
            # How far the line's point is behind what the camera sees there.
            behind = float(c[2]) - z
            if behind >= 0.0:
                surface = d
                if before is not None and behind > before[1]:
                    d0, b0 = before
                    surface = d0 + (d - d0) * (-b0) / (behind - b0)
            else:
                before = (d, behind)
        width = self._opening_m(session, arm, shape)
        centre = tips + ahead * (0.0 if surface is None else surface)
        a = pixel(centre - xa * width / 2.0)
        b = pixel(centre + xa * width / 2.0)
        marks = None if a is None or b is None else (a, b)
        ticks = []
        for cm in GUIDE_TICKS_CM:
            at = pixel(tips + ahead * cm / 100.0)
            if at is not None:
                ticks.append((at[0], at[1], cm))
        tip_px = pixel(tips)
        guides = {
            "fingertips": None if tip_px is None else [round(v) for v in tip_px],
            "approach": [[round(x), round(y), cm] for x, y, cm in ticks],
            "marks_at_depth": None
            if marks is None
            else [[round(v) for v in m] for m in marks],
            "surface_cm": None if surface is None else _cm(surface),
            "opening_cm": _cm(width),
        }
        return draw_guides(look.rgb, line, ticks, marks), guides

    def _opening_m(self, session: Any, arm: str, shape: GripperShape) -> float:
        """How far apart ``arm``'s jaws are now (m): measured when the robot
        reports it, else as commanded."""
        opening = self._measured(session, arm)
        if opening is None:
            grip = session.state().get("grip") or [None, None]
            value = grip[0 if arm == "left" else 1]
            opening = 0.0 if value is None else float(value)
        stroke = self.max_width(session, arm) or shape.gap_m
        return min(1.0, max(0.0, opening)) * float(stroke)

    def locate(
        self, camera: str, x: float, y: float, *, own_depth: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The scene point and surface normal at pixel ``(x, y)`` of the last
        image from ``camera``, and ``T_torso_scene`` now.

        ``own_depth``: the point is where the image's own depth puts it (for
        a wrist camera close to the object: placed relative to the gripper,
        not where the overhead camera's scene has it), and a wrist camera's
        pixels are allowed on the robot."""
        if camera in PICK_WRIST_SLOTS and self._on_hardware() and not own_depth:
            raise AgentError(
                "The wrist cameras' positions aren't measured well enough to "
                "move to a point in their images. Use points on the overhead "
                "camera's image, or align after line_up."
            )
        look = self.last_look(camera)
        epoch = getattr(self._scene, "epoch", look.epoch)
        if epoch != look.epoch:
            raise AgentError("The 3D scene started over. Look again.")
        origin, direction = self.ray(look, x, y)
        if own_depth:
            point = self._depth_point(look, origin, direction, x, y)
            if point is not None:
                T = self._torso_now()
                if T is None:
                    raise AgentError(
                        "The 3D scene isn't running. Ask the operator to show "
                        "it in Teleop."
                    )
                return point, -direction / np.linalg.norm(direction), T
        reply = self._scene.pick(origin, direction)
        T = np.eye(4)
        T[:3, :4] = np.asarray(reply["T_torso_scene"], np.float64).reshape(3, 4)
        hit = reply.get("hit")
        if hit is not None:
            return np.asarray(hit["point"]), np.asarray(hit["normal"]), T
        # No surface in the fused scene there: the image's own depth.
        point = self._depth_point(look, origin, direction, x, y)
        if point is None:
            raise AgentError(
                f"Nothing is seen at ({x:g}, {y:g}): no depth there. "
                "Pick a point on a surface, or look again."
            )
        normal = -direction / np.linalg.norm(direction)
        return point, normal, T

    def _on_hardware(self) -> bool:
        try:
            session = self._session()
        except AgentError:
            return False
        robot = getattr(getattr(session, "controller", None), "_robot", None)
        return getattr(robot, "mode", None) == "hardware"

    @staticmethod
    def _depth_point(
        look: Look, origin: np.ndarray, direction: np.ndarray, x: float, y: float
    ) -> np.ndarray | None:
        x, y = look.to_full(x, y)
        sw, sh = look.full
        gw, gh = look.grid
        col = min(gw - 1, max(0, int(x * gw / sw)))
        row = min(gh - 1, max(0, int(y * gh / sh)))
        r = max(1, gw // 200)
        patch = look.depth[max(0, row - r) : row + r + 1, max(0, col - r) : col + r + 1]
        good = patch[np.isfinite(patch) & (patch > 0)]
        if good.size == 0:
            return None
        z = float(np.median(good))
        return origin + direction * z

    # -- the lift ------------------------------------------------------------------

    def set_lift(self, percent: float) -> dict[str, Any]:
        """Move the lift to ``percent`` of its travel (0 lowered, 100 raised)
        and wait until it is there."""
        from ..jog.reach import LiftJob  # noqa: PLC0415
        from ..jog.session import JogError  # noqa: PLC0415

        self._check()
        session = self._session()
        if session.lift_raised() is None:
            raise AgentError("This robot has no lift the agent can move.")
        controller = session.controller
        blocker = controller.reach_blocker()
        if blocker is not None:
            raise AgentError(blocker)
        goal = min(100.0, max(0.0, float(percent))) / 100.0
        job = LiftJob(session, goal)
        try:
            controller.attach_reach(job)
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        job.start()
        end = self._clock() + LIFT_TIMEOUT_S
        while True:
            if self._stop.is_set():
                job.stop()
                raise AgentError(STOPPED)
            status = job.status()
            if status["state"] == "done":
                # It reports done just before it lets go of the lift, and a
                # move asked for in between would be refused.
                job.join(2.0)
                break
            if status["state"] in ("stopped", "failed"):
                raise AgentError(status.get("message") or "The lift stopped.")
            if self._clock() > end:
                job.stop()
                raise AgentError("The lift took too long and was stopped.")
            self._sleep(0.05)
        now = session.lift_raised()
        return {"lift_percent": None if now is None else round(float(now) * 100.0, 1)}

    # -- the robot's own pose ----------------------------------------------------------

    def robot_picture(
        self,
        *,
        joints: dict[str, list[float]] | None = None,
        lift: float | None = None,
        marks: list[tuple[np.ndarray, str]] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """The robot in its pose now, from the front, the right side and above
        (JPEG), and its numbers: each gripper's position (torso frame, cm) and
        opening, and the lift height.

        ``joints`` (an arm's seven joint values) and ``lift`` (0 to 1) draw
        it in a planned pose instead, and ``marks`` adds labelled
        torso-frame points (a plan's target)."""
        from ..constants import urdf_arm_joint_names  # noqa: PLC0415
        from .render import Marker, robot_model, robot_views  # noqa: PLC0415

        session = self._session()
        controller = getattr(session, "controller", None)
        model_path = getattr(controller, "model_path", None)
        path = None if model_path is None else model_path()
        if path is None:
            raise AgentError("The arms are still starting. Try again in a moment.")
        refresh = getattr(controller, "refresh_tips", None)
        if refresh is not None:
            refresh()
        st = session.state()
        model = robot_model(path)
        q: dict[str, float] = {}
        if st.get("hasArms"):
            names = urdf_arm_joint_names(is_left=True) + urdf_arm_joint_names(
                is_left=False
            )
            q.update(
                {n: float(v) for n, v in zip(names, session.current_q(), strict=False)}
            )
        planned = joints or {}
        for side, values in planned.items():
            names = urdf_arm_joint_names(is_left=side == "left")
            q.update({n: float(v) for n, v in zip(names, values, strict=False)})
        q.update({k: float(v) for k, v in (st.get("gripJoints") or {}).items()})
        raised = session.lift_raised() if lift is None else lift
        q.update(model.lift_q(raised))
        T_floor_torso = model.torso(q)
        info: dict[str, Any] = {}
        markers: list[Marker] = []
        tips = st.get("tips") or {}
        grip = st.get("grip") or [None, None]
        arms: dict[str, Any] = {}
        for i, side in enumerate(("left", "right")):
            tip = tips.get(side)
            if not tip or not st.get("hasArms") or side in planned:
                continue
            p = np.asarray(tip["position"], np.float64)
            on_floor = T_floor_torso[:3, :3] @ p + T_floor_torso[:3, 3]
            color = (214, 39, 40) if side == "left" else (31, 119, 180)
            markers.append(Marker(on_floor, f"{side[0].upper()} tip", color))
            arms[side] = {
                "gripper_cm": [_cm(v) for v in p],
                "gripper_height_above_floor_cm": _cm(on_floor[2])
                if model.base == "floor"
                else None,
                "gripper_opening": None
                if grip[i] is None
                else round(float(grip[i]), 2),
            }
        for point, label in marks or []:
            p = np.asarray(point, np.float64)
            on_floor = T_floor_torso[:3, :3] @ p + T_floor_torso[:3, 3]
            markers.append(Marker(on_floor, label, (255, 160, 0)))
        info["arms"] = arms if arms else "not connected"
        if raised is not None:
            info["lift_percent"] = round(float(raised) * 100.0, 1)
        points = None
        try:
            obstacles = self._scene.obstacles()
        except Exception:  # noqa: BLE001 - draw without the scene
            obstacles = None
        if obstacles is not None and len(obstacles.points):
            pts = np.asarray(obstacles.points, np.float64)
            points = pts @ T_floor_torso[:3, :3].T + T_floor_torso[:3, 3]
            info["scene_points_shown"] = len(pts)
        rgb = robot_views(model, q, markers=markers, points=points)
        info["views"] = (
            "Left to right: from the front (the robot's left arm is on the "
            "image's right), from the robot's right side (front to the right), "
            "from above (front up). Grid squares are the size of the scale bar."
        )
        return encode_jpeg(rgb), info

    # -- moving ------------------------------------------------------------------

    def _tip(self, session: Any, arm: str) -> tuple[list[float], list[float]]:
        refresh = getattr(getattr(session, "controller", None), "refresh_tips", None)
        if refresh is not None:
            refresh()
        tip = (session.state().get("tips") or {}).get(arm)
        if not tip:
            raise AgentError("The arms are still starting. Try again in a moment.")
        return list(tip["position"]), list(tip["quaternion"])

    def move_to(
        self,
        arm: str,
        position: list[float],
        quaternion: list[float],
        *,
        grip: float | None = None,
        reach: bool = True,
        touch: bool = False,
        track: Any = None,
        feel_along: np.ndarray | None = None,
        feel_after: feel.Feel | None = None,
        feel_force: float | None = None,
        tip_speed: float | None = None,
        share: float = 1.0,
    ) -> dict[str, Any]:
        """Plan ``arm``'s gripper to a torso-frame pose and run the move to
        the end, guarded (see the module docs). ``reach`` lets the lift and
        base move first. ``touch``: the move may touch (the last few
        centimetres to an object); contact ends it as done (``touched``).
        ``track`` follows the object the move goes to
        (:class:`~.track.ObjectTrack`). ``feel_along``: the way back from
        the surface a move that may touch goes to; a light push along it
        ends the move (:class:`~.feel.Feel`), ``feel_after`` the descent it
        goes on from. ``tip_speed``: how fast (m/s) the fingertips of a move
        that may touch go at most (default :data:`APPROACH_TIP_M_S`), within
        ``share`` of the planned speed. With ``grip`` the jaws open on the
        way, or only there when there is no room here, and never wider than
        is clear at either."""
        session = self._session()
        after = None
        if grip is not None:
            grip, after = self._grip_for(session, arm, position, quaternion, grip)
        T0 = self._torso_now()
        to_scene = None if T0 is None else np.linalg.inv(T0)
        out: dict[str, Any] = {"arm": arm, "done": True}
        goal = np.asarray(position, np.float64)
        for _follow in range(MAX_FOLLOWS + 1):
            try:
                moved, plan = self._move_once(
                    session, arm, [float(v) for v in goal], quaternion,
                    grip=grip, reach=reach, touch=touch, track=track,
                    T_scene_torso=to_scene, feel_along=feel_along,
                    feel_after=feel_after, feel_force=feel_force,
                    tip_speed=tip_speed, share=share,
                )  # fmt: skip
            except _Guarded as stop:
                verdict = stop.verdict
                if verdict.kind == "contact" and touch:
                    out["touched"] = True
                    break
                if verdict.kind == "follow" and track is not None:
                    track.applied = np.asarray(verdict.shift, np.float64)
                    goal = self._followed(position, to_scene, track.applied)
                    out["object_moved_cm"] = [_cm(v) for v in track.applied]
                    continue
                if verdict.kind == "wait" and track is not None:
                    # Raises when the object isn't there any more.
                    track.wait(self._sleep, self._check)
                    continue
                raise AgentError(verdict.message) from None
            info = plan.get("reach")
            if info:
                out["lift_moved_to"] = round(float(info.get("lift", 0.0)), 2)
                base = info.get("base") or [0.0, 0.0]
                out["base_moved_cm"] = [_cm(base[0]), _cm(base[1])]
            out.update(moved)
            break
        else:
            raise AgentError(
                "The object kept moving. Look again, and ask the operator to "
                "keep it still."
            )
        if after is not None:
            self.grip(arm, after)
        return out

    def _torso_now(self) -> np.ndarray | None:
        to_torso = getattr(self._scene, "torso_from_scene", None)
        try:
            T = None if to_torso is None else to_torso()
        except Exception:  # noqa: BLE001 - moves stay in the torso frame
            T = None
        return None if T is None else np.asarray(T, np.float64)

    def _followed(
        self, position: list[float], to_scene: np.ndarray | None, shift: np.ndarray
    ) -> np.ndarray:
        """``position`` (torso frame when the move started) moved by
        ``shift`` (torso frame now), in the torso frame now."""
        p = np.asarray(position, np.float64)
        T = self._torso_now()
        if to_scene is not None and T is not None:
            p = T[:3, :3] @ (to_scene[:3, :3] @ p + to_scene[:3, 3]) + T[:3, 3]
        return p + shift

    def _move_once(
        self,
        session: Any,
        arm: str,
        position: list[float],
        quaternion: list[float],
        *,
        grip: float | None,
        reach: bool,
        touch: bool,
        track: Any,
        T_scene_torso: np.ndarray | None,
        feel_along: np.ndarray | None = None,
        feel_after: feel.Feel | None = None,
        feel_force: float | None = None,
        tip_speed: float | None = None,
        share: float = 1.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Plan and run one move under its guard. Raises :class:`_Guarded`
        when the guard stops it."""
        from ..jog.session import JogError  # noqa: PLC0415
        from ..serve.reach_link import (  # noqa: PLC0415
            falls_short,
            plan_reach,
            start_reach,
        )

        self._check()
        self._check_scene()
        obstacles = self._obstacles(touch=touch)
        grips = None if grip is None else {arm: float(grip)}
        try:
            # Reach the point another way round when the pose is out of reach.
            plan = getattr(session, "plan_reaching", session.plan_arms)(
                {arm: (position, quaternion)}, grips, obstacles=obstacles
            )
            reached = plan
            # A pick the other arm reaches says so: no lift or base move.
            switch = bool(grip) and plan.get("otherArm") is not None
            searched = reach and falls_short(plan) and not switch
            if searched:
                further = plan_reach(
                    session, self._scene, arm, position, quaternion, grips, obstacles
                )
                if further is not None and self._moves_base(further):
                    raise AgentError(
                        "The arm can't reach that without moving the base, and "
                        "the base moves only on a robot with a lidar. Ask the "
                        "operator to drive closer."
                    )
                if further is not None:
                    reached = further
            result = (reached.get("arms") or {}).get(arm, reached)
            if (
                result.get("blocked")
                or not result.get("reachable", True)
                or float(result.get("positionError", 0.0)) > REACH_M
            ):
                self._save_failed_move(
                    session, arm, position, quaternion, grips, obstacles,
                    plan=plan, further=reached if reached is not plan else None,
                    reach=reach,
                )  # fmt: skip
                raise AgentError(
                    _short_message(
                        result,
                        reached.get("problem"),
                        searched=searched and reached is plan,
                    )
                )
            self._check()
            watch = Watch(
                arm=arm,
                target=np.asarray(position, np.float64),
                target_m=_zone(obstacles),
                touch=touch,
                feel=feel_along,
                feel_after=feel_after,
                feel_force=feel_force,
                track=track,
                T_scene_torso=T_scene_torso,
            )
            guard = MoveGuard(session, self._scene, watch)
            self._guard = guard
            kept = self._keep_move(
                session, arm, position, quaternion, grips, obstacles,
                plan=plan, further=reached if reached is not plan else None,
                reach=reach, touch=touch,
            )  # fmt: skip
            outcome = "failed"
            try:
                with guard:
                    started = start_reach(
                        session,
                        self._scene,
                        int(reached["id"]),
                        obstacles=lambda: self._obstacles(touch=touch),
                    )
                    if started is None:
                        if touch:
                            speed = self._share_for(
                                session, arm, int(reached["id"]),
                                APPROACH_TIP_M_S if tip_speed is None else tip_speed,
                                share,
                                unread=None if tip_speed is not None else APPROACH_SPEED,
                            )  # fmt: skip
                            session.execute(int(reached["id"]), speed=speed)
                        else:
                            session.execute(int(reached["id"]))
                    moved = self._wait(
                        session,
                        int(reached["id"]),
                        reach=started is not None,
                        guard=guard,
                    )
                outcome = "done"
            except _Guarded as stop:
                outcome = f"{stop.verdict.kind}: {stop.verdict.message}"
                raise
            except (AgentError, JogError) as exc:
                outcome = str(exc)
                raise
            finally:
                self._end_move(kept, outcome, guard)
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        return moved, reached

    @staticmethod
    def _share_for(
        session: Any,
        arm: str,
        plan_id: int,
        tip_speed: float,
        most: float,
        *,
        unread: float | None = None,
    ) -> float:
        """The share of the planned speed at which plan ``plan_id``'s
        fingertips go at most ``tip_speed`` (m/s), and never over ``most``.
        ``unread``: the share when the plan's speed can't be read (default:
        half of :data:`APPROACH_SPEED`)."""
        controller = getattr(session, "controller", None)
        kin = getattr(getattr(controller, "planner", None), "kinematics", None)
        half = min(most, APPROACH_SPEED) / 2.0 if unread is None else min(most, unread)
        try:
            path = controller.planned_trajectory(plan_id)
            rate = float(controller.rate)
            assert kin is not None and path is not None
            tips = np.array([kin.tip(q, arm)[0] for q in path[::4]])
        except Exception:  # noqa: BLE001 - slower than before, unmeasured
            return half
        if len(tips) < 2:
            return half
        steps = np.linalg.norm(np.diff(tips, axis=0), axis=1)
        fastest = float(steps.max()) * rate / 4.0
        return most if fastest <= 0.0 else min(most, tip_speed / fastest)

    def _check_scene(self) -> None:
        """Refuse an arm move the scene can't keep clear: the scene hub says
        why (the head camera stopped, the scene isn't live, the pose is
        lost)."""
        problem = getattr(self._scene, "planning_problem", None)
        if problem is None:
            return
        try:
            why = problem()
        except Exception:  # noqa: BLE001 - no answer is no scene
            _logger.exception("agent: checking the scene failed")
            why = "The 3D scene couldn't be read. Ask the operator to restart Teleop."
        if why:
            raise AgentError(why)

    def _check_support(self, chosen: _Chosen) -> None:
        """Refuse a pick or line-up whose surface the planning scene doesn't
        show where the overhead camera's newest depth does: the arm would
        plan as if nothing were there (a scene that started over and hasn't
        filled in again)."""
        if chosen.grasp.axis is None:
            return
        check = getattr(self._scene, "support_problem", None)
        if check is not None:
            # The scene hub compares its cells with the overhead depth, and
            # plans with that depth where it has no cells yet.
            why = check(chosen.grasp.point, chosen.grasp.axis, chosen.width)
            if why:
                raise AgentError(why)
            return
        head = self._head_points()
        if head is None or not len(head):
            return
        top = np.asarray(chosen.grasp.point, np.float64)
        axis = np.asarray(chosen.grasp.axis, np.float64)
        seen = self._support_in(head, top, axis, chosen.width)
        if seen is None:
            return
        points = self._scene_points()
        if points is None and not callable(
            getattr(self._scene, "planning_problem", None)
        ):
            return  # a scene that keeps no points (tests, tools)
        planned = (
            None
            if points is None
            else self._support_in(np.asarray(points), top, axis, chosen.width)
        )
        if planned is None or abs(planned - seen) > SUPPORT_AGREE_M:
            _logger.info(
                "agent: the scene has no surface under the object "
                "(overhead depth %.3f m below its top, scene %s)",
                seen,
                "none" if planned is None else f"{planned:.3f} m",
            )
            raise AgentError(NO_SUPPORT_IN_SCENE)

    def _save_failed_move(
        self,
        session: Any,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grips: dict[str, float] | None,
        obstacles: Any,
        *,
        plan: dict[str, Any],
        further: dict[str, Any] | None,
        reach: bool,
    ) -> Path | None:
        """Keep what the planner saw for a move it refused (a pickle in
        :data:`FAILED_MOVES_DIR`), so it can be replayed off the robot.
        Never raises."""
        snapshot = self._snapshot(
            session, arm, position, quaternion, grips, obstacles,
            plan=plan, further=further, reach=reach,
        )  # fmt: skip
        if snapshot is None:
            return None
        path = _keep(FAILED_MOVES_DIR, FAILED_MOVES_KEPT, arm, snapshot)
        if path is not None:
            _logger.info("agent: kept the refused %s move in %s", arm, path)
        return path

    def _keep_move(
        self,
        session: Any,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grips: dict[str, float] | None,
        obstacles: Any,
        *,
        plan: dict[str, Any],
        further: dict[str, Any] | None,
        reach: bool,
        touch: bool,
    ) -> tuple[Path, dict[str, Any]] | None:
        """Keep a move about to run (:data:`MOVES_DIR`): what a refused move
        keeps, the planned joint trajectory and its rate. Never raises."""
        snapshot = self._snapshot(
            session, arm, position, quaternion, grips, obstacles,
            plan=plan, further=further, reach=reach,
        )  # fmt: skip
        if snapshot is None:
            return None
        ran = further if further is not None else plan
        controller = getattr(session, "controller", None)
        planned = getattr(controller, "planned_trajectory", None)
        try:
            trajectory = None if planned is None else planned(int(ran["id"]))
        except Exception:  # noqa: BLE001 - kept without it
            trajectory = None
        snapshot.update(
            touch=touch,
            trajectory=trajectory,
            rate=getattr(controller, "rate", None),
            outcome="running",
        )
        path = _keep(MOVES_DIR, MOVES_KEPT, arm, snapshot)
        return None if path is None else (path, snapshot)

    @staticmethod
    def _end_move(
        kept: tuple[Path, dict[str, Any]] | None,
        outcome: str,
        guard: MoveGuard | None = None,
    ) -> None:
        """Write how a kept move ended (``done``, or why it stopped), and
        what its guard felt on the way (:attr:`.feel.Feel.log`)."""
        if kept is None:
            return
        path, snapshot = kept
        felt = getattr(guard, "feel", None)
        if felt is not None:
            snapshot["felt"] = np.asarray(felt.log, np.float32)
        snapshot["outcome"] = outcome
        snapshot["ended"] = time.time()
        _write_pickle(path, snapshot)

    def _snapshot(
        self,
        session: Any,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grips: dict[str, float] | None,
        obstacles: Any,
        *,
        plan: dict[str, Any],
        further: dict[str, Any] | None,
        reach: bool,
    ) -> dict[str, Any] | None:
        """What the planner saw for a move, to replay it off the robot."""
        try:
            controller = getattr(session, "controller", None)
            snapshot: dict[str, Any] = {
                "time": time.time(),
                "arm": arm,
                "position": list(map(float, position)),
                "quaternion": list(map(float, quaternion)),
                "grips": grips,
                "reach": reach,
                "plan": plan,
                "further": further,
                "obstacles": obstacles,
            }
            if controller is not None:
                snapshot["q"] = np.asarray(controller.current_q(), np.float32)
                snapshot["lift"] = controller.lift_raised()
                snapshot["reach_blocker"] = controller.reach_blocker()
                robot = getattr(controller, "_robot", None)
                snapshot["has_base"] = bool(getattr(robot, "has_base", False))
                snapshot["mode"] = getattr(robot, "mode", None)
            try:
                snapshot["T_torso_scene"] = np.asarray(
                    self._scene.torso_from_scene(), np.float64
                )
            except Exception:  # noqa: BLE001 - kept without it
                snapshot["T_torso_scene"] = None
            problem = getattr(self._scene, "planning_problem", None)
            try:
                snapshot["scene_problem"] = None if problem is None else problem()
            except Exception:  # noqa: BLE001 - kept without it
                snapshot["scene_problem"] = None
            return snapshot
        except Exception:  # noqa: BLE001 - a snapshot never stops the agent
            _logger.warning("agent: keeping a move failed", exc_info=True)
            return None

    def _moves_base(self, plan: dict[str, Any]) -> bool:
        """Whether a reach plan drives the base on a robot without a lidar."""
        base = (plan.get("reach") or {}).get("base") or [0.0, 0.0]
        moves = math.hypot(float(base[0]), float(base[1])) >= 0.005
        return moves and not self._has_lidar()

    def _obstacles(self, *, touch: bool = True, under_arm: bool = False) -> Any:
        """The scene for a plan: as the page plans (``touch``: the move may
        reach a surface at its target), or kept further from, target
        included, for a move that touches nothing. ``under_arm``: with what
        the scene last saw where the arm is now (``SceneHub.obstacles``)."""
        try:
            try:
                obstacles = self._scene.obstacles(under_arm=under_arm)
            except TypeError:  # a scene that doesn't keep what the arm covers
                obstacles = self._scene.obstacles()
        except Exception:  # noqa: BLE001 - plan without the scene
            _logger.exception("agent: reading the scene for planning failed")
            obstacles = None
        obstacles = self._with_keep_out(obstacles)
        if obstacles is None or touch or not hasattr(obstacles, "with_margin"):
            return obstacles
        return obstacles.with_margin(TRANSIT_MARGIN_M, TRANSIT_TARGET_M)

    def _with_keep_out(self, obstacles: Any) -> Any:
        """``obstacles`` plus the :attr:`keep_out` points the scene doesn't
        show (none of its points within :data:`KEEP_OUT_SEEN_M`): the arm
        plans round a surveyed container's walls even while the scene has
        lost them. Never raises."""
        if self.keep_out is None:
            return obstacles
        try:
            extra = self.keep_out()
            if extra is None or not len(extra):
                return obstacles
            extra = np.asarray(extra, np.float64).reshape(-1, 3)
            key = (extra.shape[0], float(extra.sum()))
            cached = self._kept_out
            if cached is not None and cached[0] == key and cached[2] is obstacles:
                return cached[1]
            from ..kinematics.arm_ik import Obstacles  # noqa: PLC0415

            tree = getattr(obstacles, "tree", None)
            if obstacles is None or tree is None:
                merged: Any = Obstacles(extra, radius=KEEP_OUT_RADIUS_M)
            else:
                far, _ = tree.query(extra, distance_upper_bound=KEEP_OUT_SEEN_M)
                unseen = extra[~np.isfinite(far)]
                if not len(unseen):
                    merged = obstacles
                else:
                    hand = getattr(obstacles, "hand", None)
                    merged = Obstacles(
                        np.concatenate([np.asarray(obstacles.points), unseen]),
                        radius=obstacles.radius,
                        margin=obstacles.margin,
                        hand=None
                        if hand is None
                        else Obstacles(
                            np.concatenate([np.asarray(hand.points), unseen]),
                            radius=hand.radius,
                            margin=hand.margin,
                        ),
                        target_m=getattr(obstacles, "target_m", None),
                    )
            self._kept_out = (key, merged, obstacles)
            return merged
        except Exception:  # noqa: BLE001 - plan with the scene alone
            _logger.warning("agent: adding the keep-out points failed", exc_info=True)
            return obstacles

    def _wait(
        self,
        session: Any,
        plan_id: int,
        *,
        reach: bool,
        guard: MoveGuard | None = None,
    ) -> dict[str, Any]:
        end = self._clock() + self._move_timeout

        def stopped(message: str) -> Exception:
            verdict = None if guard is None else guard.verdict
            if verdict is not None:
                return _Guarded(verdict)
            return AgentError(message)

        while True:
            if self._stop.is_set():
                session.cancel()
                raise AgentError(STOPPED)
            st = session.state()
            if reach:
                job = st.get("reach") or {}
                state = job.get("state")
                if state == "done":
                    return {}
                if state in ("stopped", "failed"):
                    raise stopped(job.get("message") or "The move stopped.")
            else:
                last = st.get("lastExecution")
                if last is not None and last.get("id") == plan_id:
                    if last.get("status") != "done":
                        raise stopped("The move stopped before the end.")
                    return {}
            if self._clock() > end:
                session.cancel()
                raise AgentError("The move took too long and was stopped.")
            self._sleep(0.05)

    def grip(
        self,
        arm: str,
        opening: float,
        *,
        width: float | None = None,
        wall_below: float = jaws.WALL_BELOW_M,
        checked: bool = False,
    ) -> dict[str, Any]:
        """Open (1) or close (0) ``arm``'s gripper, and wait for it.

        An opening stops where a finger would reach something
        (:meth:`_room`): ``limited`` then says so, and no room at all is
        refused. A close says whether the jaws hold something
        (:mod:`.hold`); ``width`` is how wide the object should be between
        them (m), when known. ``wall_below``: see :meth:`_room`. ``checked``:
        the caller knows the jaws have room to open that wide here."""
        from ..jog.session import JogError  # noqa: PLC0415

        self._check()
        session = self._session()
        opening = max(0.0, min(1.0, float(opening)))
        closing = opening <= CLOSED
        limited = None
        if not closing:
            full = None if checked else self._stroke(session)
            room = None
            if full is not None:
                room = self._room(session, arm, opening * full, below=wall_below)
            if full is not None and room is not None and room < opening * full - 1e-3:
                now = self._gap_now(session, arm, full)
                if room - now < 0.002:
                    raise AgentError(
                        f"The {arm} jaws can't open here: a finger would push "
                        "against something next to it. Raise the gripper, then "
                        "open it."
                    )
                limited = LIMITED.format(gap=_cm(room))
                opening = room / full
            self.released[arm] = self.holds(arm)[0]
        try:
            session.set_grip(arm, opening)
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        end = self._clock() + self._grip_s
        while self._clock() < end:
            self._check()
            self._sleep(0.05)
        grip = session.state().get("grip") or [None, None]
        now = grip[0 if arm == "left" else 1]
        out: dict[str, Any] = {
            "arm": arm,
            "opening": None if now is None else round(float(now), 2),
        }
        if limited is not None:
            out["limited"] = limited
        measured = self._settled_grip(session, arm)
        if measured is not None:
            out["measured_opening"] = round(measured, 3)
        if not closing:
            self._grips.pop(arm, None)
            return out
        gap = self._as_gap(session, measured)
        verdict, _ = hold.judge(gap, width, self._empty_at())
        self._grips[arm] = hold.Grip(gap, width, verdict)
        if gap is None:
            return out
        out["jaws_stopped_cm"] = _cm(gap)
        out["holding"] = verdict
        if verdict == "unsure":
            out["check"] = (
                "The jaws stopped close to where they stop on nothing. Look at "
                "the wrist camera image: is something between the fingers?"
            )
        if verdict == "no" or (verdict == "unsure" and width is None):
            # A part that may be held isn't an empty reading.
            _record_closed(arm, gap)
        return out

    def _empty_at(self) -> tuple[float, float]:
        """Where the jaws stop on nothing (m) and the margin over it."""
        return hold.empty(_closed_readings())

    def empty_gap(self) -> float:
        """How far apart (m) the jaws stop when they close on nothing, from
        both arms' recent closes (:func:`.hold.empty`)."""
        return self._empty_at()[0]

    @staticmethod
    def _as_gap(session: Any, measured: float | None) -> float | None:
        """A measured opening as how far apart the jaws are (m)."""
        if measured is None:
            return None
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        return max(0.0, measured) * shape.gap_m

    def holds(self, arm: str) -> tuple[hold.Verdict, float | None]:
        """Whether ``arm``'s jaws hold what they closed on, read now, and how
        far apart they are (m). ``unsure`` stays so until :meth:`seen_held`."""
        gap = self._as_gap(self._session(), self._measured(self._session(), arm))
        at = self._empty_at()
        grip = self._grips.get(arm)
        if grip is None:
            # Closed before this ran, or never: jaws standing where they
            # were sent, open, hold nothing.
            sent = (self._session().state().get("grip") or [None, None])[
                0 if arm == "left" else 1
            ]
            full = self._as_gap(self._session(), sent)
            if sent is not None and sent > CLOSED and gap is not None:
                if abs(gap - full) < OPEN_FREE_M:
                    return "no", gap
            verdict = hold.judge(gap, None, at)[0]
            if verdict == "yes":
                self._grips[arm] = hold.Grip(gap, None, verdict)
            return verdict, gap
        if grip.verdict == "no" or hold.lost(grip, gap, at):
            return "no", gap
        if gap is None and grip.gap is not None:
            return "unsure", gap  # the reading stopped coming
        return ("yes" if grip.held else "unsure"), gap

    def gripped(self, arm: str) -> hold.Grip | None:
        """What ``arm``'s jaws closed on last, None once they opened."""
        return self._grips.get(arm)

    def seen_held(self, arm: str) -> None:
        """The agent saw the object between ``arm``'s fingers."""
        grip = self._grips.get(arm)
        if grip is None:
            session = self._session()
            gap = self._as_gap(session, self._measured(session, arm))
            grip = self._grips[arm] = hold.Grip(gap, None, "unsure")
        grip.looked = True

    # -- room to open ----------------------------------------------------------------

    def _stroke(self, session: Any) -> float | None:
        """The jaws' full gap (m) on a gripper whose opening can be checked
        (:mod:`.jaws`): None for any but the parallel one."""
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        return shape.gap_m if shape is PARALLEL else None

    def _gap_now(self, session: Any, arm: str, stroke: float) -> float:
        """How far apart ``arm``'s jaws are (m), measured or as commanded."""
        value = self._measured(session, arm)
        if value is None:
            grip = session.state().get("grip") or [None, None]
            value = grip[0 if arm == "left" else 1]
        return 0.0 if value is None else max(0.0, float(value)) * stroke

    def _walls(self) -> np.ndarray | None:
        """The surveyed containers' walls (torso frame), or None."""
        if self.keep_out is None:
            return None
        try:
            points = self.keep_out()
        except Exception:  # noqa: BLE001 - checked against the scene alone
            _logger.warning("agent: reading the walls failed", exc_info=True)
            return None
        return None if points is None or not len(points) else np.asarray(points)

    def _things(self) -> np.ndarray | None:
        """The scene's points that are there for certain (torso frame). The
        others can be the gripper's own outline, smeared: a finger's sweep
        runs through it."""
        try:
            scene = self._scene.obstacles()
        except Exception:  # noqa: BLE001 - checked against the walls alone
            return None
        solid = getattr(scene, "solid", None)
        return None if solid is None else np.asarray(scene.points)[solid]

    def _room(
        self,
        session: Any,
        arm: str,
        want: float,
        pose: tuple[Any, Any] | None = None,
        *,
        now: float | None = None,
        below: float = jaws.WALL_BELOW_M,
    ) -> float:
        """The widest gap (m) up to ``want`` the jaws can open to with the
        gripper at ``pose`` (torso frame; None: where it is), from ``now``
        (None: as they are). ``below``: how far under the fingertips a
        container's wall still counts (m)."""
        stroke = self._stroke(session)
        if stroke is None:
            return want
        position, quaternion = self._tip(session, arm) if pose is None else pose
        R = np.column_stack(quat_axes(quaternion))
        p = np.asarray(position, np.float64)
        start = self._gap_now(session, arm, stroke) if now is None else now
        if want <= start:
            return want
        to_walls = jaws.room(
            p, R, stroke, start, want, self._walls(),
            clear=jaws.WALL_CLEAR_M, below=below,
        )  # fmt: skip
        return jaws.room(
            p, R, stroke, start, to_walls, self._things(),
            clear=jaws.SCENE_CLEAR_M, below=-jaws.SCENE_ABOVE_M,
        )  # fmt: skip

    def _grip_for(
        self,
        session: Any,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grip: float,
    ) -> tuple[float | None, float | None]:
        """The opening a move to a pose takes on its way, and the one to make
        after it (None: none), for a wanted ``grip``: no wider than is clear
        where the move ends, and made there when it isn't clear here."""
        stroke = self._stroke(session)
        if stroke is None or grip * stroke <= self._gap_now(session, arm, stroke):
            return grip, None
        there = self._room(session, arm, grip * stroke, (position, quaternion))
        here = self._room(session, arm, there)
        if here < there - 1e-3:
            return None, there / stroke
        return min(grip, there / stroke), None

    def _pick_opening(self, session: Any, chosen: _Chosen) -> float:
        """How far to open for ``chosen``: :data:`OPEN_MARGIN_M` wider than
        the object, less where a finger would come down on something next to
        it. Refused when one would land on a container's wall."""
        stroke = self.max_width(session, chosen.side)
        if stroke is None:
            return 1.0
        want = min(stroke, chosen.width + OPEN_MARGIN_M)
        if self._stroke(session) is None:
            return want / stroke
        least = min(want, chosen.width + jaws.PICK_MIN_M)
        position, quaternion = chosen.grasp.grasp
        if jaws.blocked(
            np.asarray(position), np.column_stack(quat_axes(quaternion)), least,
            self._walls(), below=0.0,
        ):  # fmt: skip
            raise AgentError(
                "A finger would come down on the wall of a container next to the "
                "object. Choose finger points on its other two sides, so the "
                "gripper turns, or move the object away first."
            )
        pose = chosen.grasp.grasp
        return self._room(session, chosen.side, want, pose, now=least) / stroke

    def let_go(self, arm: str, steps: list[str]) -> dict[str, Any]:
        """:meth:`release`, from :data:`RELEASE_RISE_M` higher when there is
        no room to open here. Says what it did in ``steps``."""
        try:
            opened = self.release(arm)
        except AgentError as exc:
            if str(exc) == STOPPED:
                raise
            tip, quaternion = self._tip(self._session(), arm)
            up = [tip[0], tip[1], tip[2] + RELEASE_RISE_M]
            self.move_to(arm, up, quaternion, reach=False)
            steps.append(
                f"rose {round(RELEASE_RISE_M * 100)} cm, for room to open the jaws"
            )
            opened = self.release(arm)
        steps.append("opened the gripper")
        return opened

    def release(self, arm: str, *, wall_below: float = jaws.WALL_BELOW_M) -> dict:
        """Let go of what ``arm`` holds: open :data:`~.jaws.RELEASE_M` wider
        than the jaws are now, less when something is next to them. Raises
        :class:`AgentError` when even :data:`~.jaws.RELEASE_MIN_M` doesn't
        fit: rise first."""
        session = self._session()
        stroke = self._stroke(session)
        if stroke is None:
            return self.grip(arm, 1.0)
        gap = self._gap_now(session, arm, stroke)
        want = min(stroke, gap + jaws.RELEASE_M)
        room = self._room(session, arm, want, below=wall_below)
        if room < min(want, gap + jaws.RELEASE_MIN_M) - 1e-4:
            raise AgentError(
                f"The {arm} jaws can't open wide enough here to let go: a finger "
                "would push against something next to it. Raise the gripper, "
                "then open it."
            )
        out = self.grip(arm, room / stroke, wall_below=wall_below)
        if room < want - 1e-3:
            out["limited"] = LIMITED.format(gap=_cm(room))
        return out

    def _measured(self, session: Any, arm: str) -> float | None:
        read = getattr(session, "measured_grip", None)
        if read is None:
            return None
        value = read()[0 if arm == "left" else 1]
        return None if value is None or not math.isfinite(value) else float(value)

    def _settled_grip(self, session: Any, arm: str) -> float | None:
        """``arm``'s measured opening once the jaws stop moving (at most
        :data:`GRIP_SETTLE_S`), or None when the robot doesn't report it."""
        last = self._measured(session, arm)
        if last is None:
            return None
        end = self._clock() + GRIP_SETTLE_S
        still_since = self._clock()
        while self._clock() < end:
            self._check()
            self._sleep(0.05)
            value = self._measured(session, arm)
            if value is None:
                return last
            if abs(value - last) > GRIP_STILL:
                still_since = self._clock()
                last = value
            elif self._clock() - still_since >= GRIP_STILL_S:
                break
        return last

    def rest(self, *, again: bool = True) -> dict[str, Any]:
        """Both arms to the rest pose, round the scene. When they end short
        of it and would get there with the lift higher, the lift goes up and
        they go on; when the planner ran out of time, it looks once more
        (``again``). ``done`` is False when they end short of rest, and
        ``note`` says what is in the way."""
        from ..jog.session import JogError  # noqa: PLC0415

        self._check()
        self._check_scene()
        session = self._session()
        try:
            # Going to rest touches nothing: it keeps the room of a move
            # between surfaces, from what the arm now covers too.
            scene = self._obstacles(under_arm=True)
            if hasattr(scene, "with_margin"):
                scene = scene.with_margin(TRANSIT_MARGIN_M)
            move = session.go_to_rest(obstacles=scene)
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        if move.get("id") is None:
            return {"done": True, "note": "The arms were already at rest."}
        # The arms' own trace the plan left out doesn't stop the move either.
        watch = Watch(arm="both", ignore=move.get("ignored"))
        guard = MoveGuard(session, self._scene, watch)
        self._guard = guard
        kept = None
        outcome = "failed"
        try:
            with guard:
                # The arms move already: the guard comes first.
                kept = self._keep_rest(session, scene, move)
                self._wait(session, int(move["id"]), reach=False, guard=guard)
            short = move.get("reached") is False
            outcome = f"short of rest: {move.get('problem')}" if short else "done"
        except _Guarded as stop:
            outcome = f"{stop.verdict.kind}: {stop.verdict.message}"
            raise AgentError(stop.verdict.message) from None
        except AgentError as exc:
            outcome = str(exc)
            raise
        finally:
            self._end_move(kept, outcome)
        if move.get("reached") is not False:
            return {"done": True}
        if again and move.get("lift") is not None:
            raised = self.set_lift(float(move["lift"]) * 100.0)
            return {**self.rest(again=False), **raised}
        if again and move.get("timedOut"):
            return self.rest(again=False)
        why = move.get("problem") or "Something the cameras see is in the way."
        return {"done": False, "note": f"The arms stopped short of rest. {why}"}

    def _keep_rest(
        self, session: Any, scene: Any, move: dict[str, Any]
    ) -> tuple[Path, dict[str, Any]] | None:
        """Keep a move to rest about to run, as :meth:`_keep_move` keeps a
        move to a pose: the scene, where the arms start and the trajectory.
        Never raises."""
        controller = getattr(session, "controller", None)
        running = getattr(controller, "running_move", None)
        try:
            now = None if running is None else running()
            trajectory = None if now is None else np.asarray(now[2], np.float32)
        except Exception:  # noqa: BLE001 - kept without it
            trajectory = None
        snapshot = self._snapshot(
            session, "both", [], [], None, scene, plan=dict(move), further=None,
            reach=False,
        )  # fmt: skip
        if snapshot is None:
            return None
        snapshot.update(
            rest=True,
            touch=False,
            trajectory=trajectory,
            rate=getattr(controller, "rate", None),
            outcome="running",
        )
        path = _keep(MOVES_DIR, MOVES_KEPT, "rest", snapshot)
        return None if path is None else (path, snapshot)

    def move_by(self, arm: str, dx: float, dy: float, dz: float) -> dict[str, Any]:
        """Move ``arm``'s gripper by (dx, dy, dz) m in the torso frame
        (+x forward, +y left, +z up), keeping its orientation. It may touch
        what is there: a contact ends it (``touched``), a light one when it
        goes mostly down."""
        session = self._session()
        position, quaternion = self._tip(session, arm)
        target = [position[0] + dx, position[1] + dy, position[2] + dz]
        down = -dz > 0.8 * math.sqrt(dx * dx + dy * dy + dz * dz)
        return self.move_to(
            arm, target, quaternion, reach=False, touch=True,
            feel_along=np.array([0.0, 0.0, 1.0]) if down else None,
        )  # fmt: skip

    # -- picking and placing -------------------------------------------------------

    def _grasp(
        self,
        camera: str,
        x: float,
        y: float,
        arm: str | None,
        approach: Approach,
        angle_deg: float | None,
        depth: float,
    ) -> tuple[str, Any]:
        session = self._session()
        point, normal, T = self.locate(camera, x, y)
        side = arm if arm in ("left", "right") else closest_arm(point, T)
        _, quaternion = self._tip(session, side)
        grasp = grasp_from_hit(
            point,
            normal,
            quaternion,
            T,
            approach=approach,
            standoff=STANDOFF_M,
            depth=depth,
            angle=None if angle_deg is None else math.radians(angle_deg),
        )
        return side, grasp

    def reach_point(
        self,
        camera: str,
        x: float,
        y: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
        angle_deg: float | None = None,
    ) -> dict[str, Any]:
        """Line ``arm``'s gripper up :data:`STANDOFF_M` back from pixel
        ``(x, y)``, gripper open, ready to go in."""
        side, grasp = self._grasp(camera, x, y, arm, approach, angle_deg, 0.0)
        out = self.move_to(side, *grasp.approach, grip=1.0)
        out["point_cm"] = [_cm(v) for v in grasp.point]
        return out

    def max_width(self, session: Any, arm: str) -> float | None:
        """How far ``arm``'s fingers open (m), or None when the code doesn't
        know (a gripper without sliding fingers)."""
        joints = getattr(getattr(session, "controller", None), "gripper_joints", None)
        if joints is None:
            return None
        try:
            return joints.max_width(arm)
        except Exception:  # noqa: BLE001 - open fully
            return None

    def finger_grasp(
        self,
        camera: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
    ) -> tuple[str, Grasp, float, np.ndarray]:
        """The grasp for a pick whose fingers touch the object at pixels
        ``(x1, y1)`` and ``(x2, y2)``: the arm, the poses, the width between
        the two points (m) and the closing direction (torso frame). See
        :meth:`_finger_grasp`."""
        chosen = self._finger_grasp(camera, x1, y1, x2, y2, arm=arm, approach=approach)
        return chosen.side, chosen.grasp, chosen.width, chosen.closing

    def _finger_grasp(
        self,
        camera: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
        own_depth: bool = False,
    ) -> _Chosen:
        """The grasp for a pick whose fingers touch the object at pixels
        ``(x1, y1)`` and ``(x2, y2)``, and what follows the object.
        ``own_depth``: as :meth:`locate`.

        The centre is the scene point at the midpoint pixel. The two pixels'
        rays meet the plane through the centre, across the approach axis
        (their own depth is often the background, past the object's edge),
        and the fingers close along the line between those two points. The
        fingers close along the tip frame's X axis.
        """
        session = self._session()
        look = self.last_look(camera)
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        point, normal, T = self.locate(camera, mx, my, own_depth=own_depth)
        R, t = T[:3, :3], T[:3, 3]
        p = R @ point + t
        if approach != "above":
            n = R @ np.asarray(normal, np.float64)
            norm = float(np.linalg.norm(n))
            axis = n / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
            return self._grasp_along(
                session, look, point, p, axis, T, arm, x1, y1, x2, y2
            )
        up = np.array([0.0, 0.0, 1.0])
        side = arm if arm in ("left", "right") else closest_arm(point, T)
        first = self._grasp_along(session, look, point, p, up, T, side, x1, y1, x2, y2)
        return self._lean_into_reach(session, first)

    def grasp_at(
        self,
        top: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        *,
        arm: str | None = None,
        surface: float | None = None,
    ) -> _Chosen:
        """The pick from above of an object whose place is known without a
        look (a surveyed item, :mod:`.flow`): ``top`` is the middle of its
        top and ``a`` and ``b`` where the two fingers touch it, torso frame.
        ``surface`` is how far below its top it stands (m), when known.
        Nothing follows the object: no camera's pixels chose it."""
        session = self._session()
        p = np.asarray(top, np.float64)
        up = np.array([0.0, 0.0, 1.0])
        side = arm if arm in ("left", "right") else ("left" if p[1] >= 0 else "right")
        first = self._grasp_between(
            session, None, p, up, None, side,
            np.asarray(a, np.float64), np.asarray(b, np.float64), surface=surface,
        )  # fmt: skip
        return self._lean_into_reach(session, first)

    def _lean_into_reach(self, session: Any, first: _Chosen) -> _Chosen:
        """``first`` (a pick straight down), leaned back toward the arm's
        shoulder by the first of :data:`PICK_TILTS_DEG` that puts its poses
        in reach, or ``first`` itself when it is in reach or none does."""
        up = np.array([0.0, 0.0, 1.0])
        side = first.side
        p = np.asarray(first.grasp.point, np.float64)
        if self._in_reach(session, first):
            return first
        # Lean about the fingers' line, so they stay level: toward the
        # shoulder as far as that allows.
        lean = self._toward_shoulder(session, side, p)
        if lean is None:
            return first
        lean = lean - first.closing * float(lean @ first.closing)
        lean[2] = 0.0
        norm = float(np.linalg.norm(lean))
        if norm < 0.2:
            return first
        lean = lean / norm
        # Only the gripper turns: the grasp point, the depth and what the
        # tracker watches stay those of the straight-down pick.
        position = np.asarray(first.grasp.grasp[0], np.float64)
        tip_in = float((first.grasp.point - position) @ up)
        x_axis = np.asarray(first.closing, np.float64)
        for degrees in PICK_TILTS_DEG[1:]:
            a = math.radians(degrees)
            z = up * math.cos(a) + lean * math.sin(a)
            q = axes_quat(x_axis, np.cross(z, x_axis), z)
            back = position + z * (tip_in + STANDOFF_M)
            chosen = _Chosen(
                side=first.side,
                grasp=Grasp(
                    grasp=(first.grasp.grasp[0], q),
                    approach=([float(v) for v in back], q),
                    point=first.grasp.point,
                    axis=first.grasp.axis,
                ),
                width=first.width,
                closing=first.closing,
                track=first.track,
                surface=first.surface,
                raised=first.raised,
            )
            if self._in_reach(session, chosen):
                _logger.info("agent: a pick from above leans %.0f deg", degrees)
                return chosen
        return first

    def _toward_shoulder(
        self, session: Any, side: str, p: np.ndarray
    ) -> np.ndarray | None:
        """The level unit vector from ``p`` (torso frame) toward ``side``'s
        shoulder, or None (no model, or the point under the shoulder)."""
        controller = getattr(session, "controller", None)
        kin = getattr(getattr(controller, "planner", None), "kinematics", None)
        if kin is None:
            return None
        try:
            q = np.asarray(controller.current_q(), np.float64)
            shoulder = kin.frames(q[kin.indices(side)], side).origins[0]
        except Exception:  # noqa: BLE001 - straight down only
            _logger.warning("agent: placing the shoulder failed", exc_info=True)
            return None
        d = np.asarray(shoulder, np.float64) - p
        d[2] = 0.0
        n = float(np.linalg.norm(d))
        return None if n < 0.05 else d / n

    def _in_reach(self, session: Any, chosen: _Chosen) -> bool:
        """Whether the arm, with the lift and base where they are, gets to
        the pick's lined-up pose by a path clear of the 3D scene (planned as
        the line-up move plans it), and reaches its grasp."""
        controller = getattr(session, "controller", None)
        planner = getattr(controller, "planner", None)
        if planner is None or not hasattr(planner, "solve"):
            return True
        if hasattr(planner, "plan_ways") and hasattr(controller, "reaches_clear"):
            return controller.reaches_clear(
                chosen.side,
                [chosen.grasp.approach, chosen.grasp.grasp],
                obstacles=self._obstacles(touch=False),
            )

        def pose(target: Any) -> Any:
            xa, ya, za = quat_axes(target[1])
            return (
                np.asarray(target[0], np.float32),
                np.stack([xa, ya, za], 1).astype(np.float32),
            )

        try:
            q = np.asarray(controller.current_q(), np.float32)
            lift = controller.lift_raised()
            transit = self._obstacles(touch=False)
            if transit is not None and hasattr(planner, "plan"):
                plan = planner.plan(
                    q,
                    chosen.side,
                    pose(chosen.grasp.approach),
                    speed=0.5,
                    rate=30.0,
                    min_duration=1.0,
                    lift_raised=lift,
                    grip=(1.0, 1.0),
                    obstacles=transit,
                )
                move = plan.moves[chosen.side]
                if move.blocked or not move.solution.reached:
                    return False
            elif not planner.solve(
                q, chosen.side, pose(chosen.grasp.approach), lift
            ).reached:
                return False
            return bool(
                planner.solve(q, chosen.side, pose(chosen.grasp.grasp), lift).reached
            )
        except Exception:  # noqa: BLE001 - leave it to the planned move
            _logger.warning("agent: checking a pick's reach failed", exc_info=True)
            return True

    def _grasp_along(
        self,
        session: Any,
        look: Look,
        point: np.ndarray,
        p: np.ndarray,
        axis: np.ndarray,
        T: np.ndarray,
        arm: str | None,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> _Chosen:
        """The pick at ``point`` (scene frame; ``p`` in the torso frame)
        coming in along ``axis``."""
        R, t = T[:3, :3], T[:3, 3]
        ends = []
        for x, y in ((x1, y1), (x2, y2)):
            origin, direction = self.ray(look, x, y)
            o, d = R @ origin + t, R @ direction
            across = float(d @ axis)
            if abs(across) < 1e-3:
                raise AgentError(
                    "The camera sees that side edge-on. Look from another camera, "
                    "or use the other approach."
                )
            ends.append(o + d * (float((p - o) @ axis) / across))
        side = arm if arm in ("left", "right") else closest_arm(point, T)
        return self._grasp_between(session, look, p, axis, T, side, ends[0], ends[1])

    def _grasp_between(
        self,
        session: Any,
        look: Look | None,
        p: np.ndarray,
        axis: np.ndarray,
        T: np.ndarray | None,
        side: str,
        a: np.ndarray,
        b: np.ndarray,
        *,
        surface: float | None = None,
    ) -> _Chosen:
        """The pick at ``p`` (torso frame) coming in along ``axis``, the
        fingers touching the object at ``a`` and ``b``. ``look`` and ``T``
        (``T_torso_scene``) are the image the points came from, to follow
        the object in; None: nothing follows it. ``surface``: how far below
        ``p`` the object stands (m); None: read from the depth."""
        close = b - a
        close = close - axis * float(close @ axis)
        width = float(np.linalg.norm(close))
        if width < MIN_WIDTH_M:
            raise AgentError(
                "The two finger points are too close together. Put them on "
                "either side of the object."
            )
        stroke = self.max_width(session, side)
        if stroke is not None and width > stroke:
            raise AgentError(
                f"The object is {_cm(width)} cm across there, but the gripper "
                f"opens only {_cm(stroke)} cm. Pick a narrower part."
            )
        x_axis = close / width
        _, quaternion = self._tip(session, side)
        current_x = quat_axes(quaternion)[0]
        if float(x_axis @ current_x) < 0:
            x_axis = -x_axis
        q = axes_quat(x_axis, np.cross(axis, x_axis), axis)
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        # Down the approach axis: the tip frame goes as deep as puts the
        # fingers' lowest part just above the surface under the object.
        if surface is None:
            surface = self._surface(p, axis, width)
        clear = feel.clearance(surface, width)
        fingers_in = float(min(surface - clear, PICK_MAX_IN_M))
        # The fingers end that much past the tip frame, so it stays higher.
        tip_in = fingers_in - (shape.reach_m - abs(GRIPPER_TIP_OFFSET[2]))
        # Across: the object goes against a fixed jaw, or in the middle.
        centre = 0.0
        if shape.jaw_x_m is not None:
            jaw = shape.jaw_x_m[side]
            centre = jaw - math.copysign(width / 2.0 + JAW_GAP_M, jaw)
        grasp = p - axis * tip_in - x_axis * centre
        back = grasp + axis * (tip_in + STANDOFF_M)
        return _Chosen(
            side=side,
            grasp=Grasp(
                grasp=([float(v) for v in grasp], q),
                approach=([float(v) for v in back], q),
                point=p,
                axis=axis,
            ),
            width=width,
            closing=x_axis,
            track=None
            if look is None or T is None
            else self._track(look, p, axis, width, surface, T),
            surface=float(surface),
        )

    def _track(
        self,
        look: Look,
        top: np.ndarray,
        axis: np.ndarray,
        width: float,
        surface: float,
        T_torso_scene: np.ndarray,
    ) -> Any:
        """What follows the object at ``top`` in the overhead depth, or None
        (another camera's image, or the object not found in it)."""
        from .track import ObjectTrack  # noqa: PLC0415

        try:
            return ObjectTrack.from_look(
                self._scene, look, top, axis, width, surface, T_torso_scene
            )
        except Exception:  # noqa: BLE001 - the pick goes on without it
            _logger.warning("agent: finding the object to follow failed", exc_info=True)
            return None

    def fingers_in(self, top: np.ndarray, axis: np.ndarray, width: float) -> float:
        """How far below the object's top ``top`` (torso frame, along the
        approach ``axis``) the fingers should go: to :func:`~.feel.clearance`
        above the surface the object stands on, at most :data:`PICK_MAX_IN_M`
        below its top. Negative when the top found is the surface itself
        (a thin or clear object): the fingers then stop above the surface.

        Raises :class:`AgentError` when no surface shows around the object,
        rather than guess a depth that could drive the fingers into it.
        """
        surface = self._surface(top, axis, width)
        return float(min(surface - feel.clearance(surface, width), PICK_MAX_IN_M))

    def _surface(self, top: np.ndarray, axis: np.ndarray, width: float) -> float:
        """:meth:`support_below`, or :class:`AgentError` when none shows."""
        surface = self.support_below(top, axis, width)
        if surface is None:
            raise AgentError(
                "I can't see the surface under that object, so I don't know how "
                "far down to go. Look through the overhead camera and pick with "
                "points on its image."
            )
        return float(surface)

    def support_below(
        self, top: np.ndarray, axis: np.ndarray, width: float
    ) -> float | None:
        """How far below ``top`` (m, along ``-axis``) the surface the object
        stands on is, or None when none shows.

        Looks at the points in a ring just outside the object's ``width``:
        first the overhead camera's newest depth (one exposure, placed by the
        head camera's calibration), then the fused scene. The surface is the
        lowest height that many of them share (the table, not the object's
        own top or a cable on it); the floor and walls are outside the band.
        """
        for points in (self._head_points(), self._scene_points()):
            if points is None or not len(points):
                continue
            found = self._support_in(np.asarray(points), top, axis, width)
            if found is not None:
                return found
        return None

    @staticmethod
    def _support_in(
        points: np.ndarray, top: np.ndarray, axis: np.ndarray, width: float
    ) -> float | None:
        """:meth:`support_below` in one set of torso-frame points."""
        inner = max(width / 2.0 + 0.02, 0.03)
        rel = np.asarray(points, np.float64) - top
        h = rel @ axis
        r = np.linalg.norm(rel - np.outer(h, axis), axis=1)
        near = (r >= inner) & (r <= inner + 0.12) & (h > -0.25) & (h < 0.03)
        if int(near.sum()) < SUPPORT_MIN_POINTS:
            return None
        hn = h[near]
        bins = np.floor(hn / 0.005).astype(int)
        values, counts = np.unique(bins, return_counts=True)
        common = values[counts >= max(SUPPORT_MIN_POINTS, 0.2 * counts.max())]
        lowest = common.min()
        return -float(np.median(hn[bins == lowest]))

    def _head_points(self) -> np.ndarray | None:
        """The overhead camera's newest depth as torso-frame points, or None."""
        from ..scene import clouds as live_clouds  # noqa: PLC0415
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        latest = getattr(self._scene, "latest_cloud", None)
        to_torso = getattr(self._scene, "torso_from_scene", None)
        if latest is None or to_torso is None:
            return None
        try:
            msg = latest(HEAD_SLOT)
            if msg is None:
                return None
            frame = live_clouds.decode_cloud(msg)
            depth = np.asarray(frame.depth, np.float32)
            step = max(1, int(math.sqrt(depth.size / HEAD_POINTS)))
            d = depth[::step, ::step]
            v, u = np.nonzero(np.isfinite(d) & (d > 0.05))
            z = d[v, u].astype(np.float64)
            fx, fy, cx, cy = (float(k) for k in frame.K)
            cam = np.c_[
                (u * step - cx) / fx * z, (v * step - cy) / fy * z, z, np.ones(len(z))
            ]
            T = np.asarray(to_torso(), np.float64) @ np.asarray(
                frame.T_scene_cam, np.float64
            )
            return (cam @ T.T)[:, :3]
        except Exception:  # noqa: BLE001 - the fused scene then
            _logger.debug("agent: reading the overhead depth failed", exc_info=True)
            return None

    def _scene_points(self) -> np.ndarray | None:
        obstacles = self._scene.obstacles() if self._scene is not None else None
        return getattr(obstacles, "points", None)

    def pick(
        self,
        camera: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
    ) -> dict[str, Any]:
        """Pick the object whose sides are at pixels ``(x1, y1)`` and
        ``(x2, y2)`` (where the fingers should touch it): turn the gripper so
        the fingers close along that line, open a little wider than the
        object, line up, go in, close and lift it :data:`LIFT_M`.

        It runs as one checked sequence, with no round trip to the agent
        between steps: each move is guarded (the module docs), the object
        is followed in the overhead depth while the gripper comes, going in
        ends at the first contact, and the jaws' measured opening says
        whether it holds something. A check that fails stops the pick and
        says where the gripper is."""
        chosen = self._finger_grasp(camera, x1, y1, x2, y2, arm=arm, approach=approach)
        self._check_support(chosen)
        chosen = self._raised(chosen)
        side, grasp, track = chosen.side, chosen.grasp, chosen.track
        session = self._session()
        T0 = self._torso_now()
        to_scene = None if T0 is None else np.linalg.inv(T0)
        opening = self._pick_opening(session, chosen)
        steps: list[str] = []
        first = self.move_to(side, *grasp.approach, grip=opening, track=track)
        steps.append(
            f"lined up {round(STANDOFF_M * 100)} cm away, fingers turned to the "
            f"two points, gripper open {round(opening * 100)}%"
        )
        shift = np.zeros(3) if track is None else np.asarray(track.applied)
        if "object_moved_cm" in first:
            steps.append(
                f"followed the object, which moved {_cm(np.linalg.norm(shift))} cm"
            )
        return self._go_in(
            chosen,
            first,
            steps,
            to_scene,
            servo=self._overhead_servo(camera, (x1 + x2) / 2, (y1 + y2) / 2),
        )

    def _overhead_servo(self, camera: str, x: float, y: float) -> tuple[str, Any]:
        """The camera and prompt of a servo that watches the object at pixel
        ``(x, y)`` of the last image from ``camera``."""
        from ..servo.types import Prompt  # noqa: PLC0415

        look = self.last_look(camera)
        return camera, Prompt(point=self._prompt_pixels(look, x, y))

    def _go_in(
        self,
        chosen: _Chosen,
        first: dict[str, Any],
        steps: list[str],
        to_scene: np.ndarray | None,
        *,
        servo: tuple[str, Any] | None,
        also_width: float | None = None,
    ) -> dict[str, Any]:
        """A pick's second half, from where the gripper lined up: go in (with
        a servo watching the object most of the way when one can run,
        ``servo``: the camera and what it follows; then down gently, ending at
        the first touch), close, lift, and say whether it holds the object."""
        side, grasp, width, track = (
            chosen.side,
            chosen.grasp,
            chosen.width,
            chosen.track,
        )
        session = self._session()
        shift = np.zeros(3) if track is None else np.asarray(track.applied)
        # A servo watching the object to just above it, when one can run.
        servoed = None
        if servo is not None:
            servoed, chosen = self._servo_in(
                session, side, *servo, chosen, to_scene, shift
            )
            grasp, track = chosen.grasp, chosen.track
            shift = np.zeros(3) if track is None else np.asarray(track.applied)
        # Then the guarded move in, ending at the first touch.
        down = self._touch_down(session, chosen, to_scene, shift)
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        tip, _ = self._tip(session, side)
        point = self._followed(list(grasp.point), to_scene, shift)
        tip_in = float((point - np.asarray(tip)) @ grasp.axis)
        fingers_in = tip_in + (shape.reach_m - abs(GRIPPER_TIP_OFFSET[2]))
        if down.under is not None and down.under.part is not None:
            # Its top as the wrist camera has it, from the same surface.
            fingers_in += down.surface + down.thick - float(point @ grasp.axis)
        if servoed is not None:
            moved = servoed.get("target_moved_cm")
            steps.append(
                f"came in watching the {servo[0] if servo else 'overhead'} camera"
                + (f", following the object {moved} cm" if moved else "")
            )
        steps.append(f"{down.step}, fingers {_cm(fingers_in)} cm below the top")
        across = max(width, also_width or 0.0)
        closed = self.grip(side, 0.0, width=across)
        steps.append("closed the gripper")
        lifted = None
        for height in LIFTS_M:
            lift = (np.asarray(tip) + grasp.axis * height).tolist()
            before = self._guard
            try:
                self.move_to(side, lift, grasp.grasp[1], reach=False)
            except AgentError as exc:
                started = self._guard is not before
                if started or str(exc) == STOPPED or height == LIFTS_M[-1]:
                    steps.append(f"couldn't lift it: {exc}")
                    break
                # Nothing moved: out of the arm's reach that high. Less is
                # enough to see whether it holds the object.
                continue
            steps.append(f"lifted it {round(height * 100)} cm")
            # An object held by a thin edge can slip out as it comes up.
            lifted = self._as_gap(session, self._measured(self._session(), side))
            break
        out = {
            "arm": side,
            "steps": steps,
            "width_cm": _cm(width),
            "closing_direction": [round(float(v), 2) for v in chosen.closing],
            "gripper_opening": closed["opening"],
            "point_cm": [_cm(v) for v in point],
        }
        if down.touched:
            out["touched"] = True
        out.update(_height_out(down))
        grip = self._grips[side]
        out.update(_holding(grip.gap, across, lifted, self._empty_at()))
        if out["holding"] == "no":
            grip.verdict = "no"
        self._learn_height(side, chosen, point, down, out["holding"], out)
        if servoed is not None:
            out["servo"] = servoed
        for key in ("lift_moved_to", "base_moved_cm", "object_moved_cm"):
            if key in first:
                out[key] = first[key]
        return out

    def _can_feel(self, session: Any) -> bool:
        """Whether a light touch can be felt: the arm's push is reported, its
        model is loaded, and the operator hasn't turned contact sensing off."""
        controller = getattr(session, "controller", None)
        kin = getattr(getattr(controller, "planner", None), "kinematics", None)
        read = getattr(session, "contact_torques", None)
        limit = getattr(session, "contact_threshold", None)
        if kin is None or read is None or not hasattr(controller, "running_move"):
            return False
        value = None if limit is None else limit()
        if value is not None and value <= 0:
            return False
        return read() is not None

    def _surface_here(
        self, side: str, point: np.ndarray, surface: float
    ) -> feel.Contact | None:
        """Where ``side`` last touched the surface ``surface`` (m) under
        torso-frame ``point``, or None."""
        T = self._torso_now()
        if T is None:
            return None
        to_scene = np.linalg.inv(T)
        seen = to_scene[:3, :3] @ (point - [0.0, 0.0, surface]) + to_scene[:3, 3]
        epoch = getattr(self._scene, "epoch", None)
        return self.touched.near(side, seen, float(seen[2]), epoch, self.camera_setup())

    # -- where a surface is -----------------------------------------------------------

    def correction(self, arm: str, kind: str) -> corrections.Correction:
        """What ``arm``'s ``wrist`` or ``head`` camera heights are off by
        (:mod:`.corrections`), on this camera setup."""
        return self.corrections.get(arm, kind, self.camera_setup())

    def head_offset(self, arm: str) -> float:
        """How far above where the overhead camera has it ``arm`` finds a
        surface (m); 0 until something measured it."""
        found = self.correction(arm, "head")
        if not found.samples or not found.agrees:
            return 0.0
        most = measure.HEAD_MOST_M
        return min(most, max(-most, found.offset))

    def _raised(self, chosen: _Chosen) -> _Chosen:
        """``chosen``, placed by the overhead camera, at the height ``arm``
        finds things at (:meth:`head_offset`)."""
        axis = chosen.grasp.axis
        up = self.head_offset(chosen.side)
        if up == 0.0 or axis is None or axis[2] <= 0.9:
            return chosen
        return replace(
            _shifted(chosen, np.array([0.0, 0.0, up])), raised=chosen.raised + up
        )

    def _head_height(self, point: np.ndarray, width: float) -> float | None:
        """The height (torso frame, m) the overhead camera has the surface at
        round ``point`` now, or None when it doesn't show there."""
        try:
            head = self._head_points()
            if head is None or not len(head):
                return None
            found = self._support_in(head, point, np.array([0.0, 0.0, 1.0]), width)
        except Exception:  # noqa: BLE001 - only to learn from
            return None
        return None if found is None else float(point[2] - found)

    def _lowest_here(
        self, side: str, point: np.ndarray, surface: float
    ) -> float | None:
        """The lowest (torso frame, m) ``side`` touched the surface
        ``surface`` (m) under torso-frame ``point``, right there, in this
        scene; or None."""
        T = self._torso_now()
        if T is None:
            return None
        to_scene = np.linalg.inv(T)
        at = to_scene[:3, :3] @ (point - [0.0, 0.0, surface]) + to_scene[:3, 3]
        epoch = getattr(self._scene, "epoch", None)
        setup = self.camera_setup()
        low = self.touched.lowest(side, at, float(at[2]), epoch, setup)
        if low is None:
            return None
        return float((T[:3, :3] @ np.array([at[0], at[1], low]) + T[:3, 3])[2])

    def surface_under(
        self, arm: str, point: np.ndarray, axis: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Where the surface at torso-frame ``point`` is, along ``axis`` (up
        when None) from it, as ``arm``'s wrist camera has it from where it is
        now, and what to tell the agent. It is the surface of whatever is
        there: a table, a tray, another object. None when the camera doesn't
        show it, or has it more than :data:`PLACE_AGREE_M` from ``point``."""
        session = self._session()
        axis = np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis)
        at = float(np.asarray(point) @ axis)
        under = measure.Under(self, session, arm, point, axis, expected=at)
        why = ""
        if not under.read() or under.surface is None:
            why = under.why
        elif abs(under.surface - at) > PLACE_AGREE_M:
            why = "it shows another surface there"
        if why:
            return None, {"surface_by": "head camera", "why_not_wrist": why}
        assert under.surface is not None
        out = {
            "surface_by": "wrist depth",
            "surface_within_mm": _mm(measure.SURE_SIGMAS * under.sigma),
        }
        return np.asarray(point) + axis * (under.surface - at), out

    def surface(
        self,
        camera: str,
        pixel: tuple[float, float] | None = None,
        *,
        approach: str = "fingers",
        part_m: float = 0.0,
    ) -> dict[str, Any]:
        """The surface at a pixel of the last image from ``camera``, or ahead
        of a wrist camera's fingers (:func:`.measure.look_at`)."""
        return measure.look_at(self, camera, pixel, approach=approach, part_m=part_m)

    def _touch_down(
        self,
        session: Any,
        chosen: _Chosen,
        to_scene: np.ndarray | None,
        shift: np.ndarray,
        *,
        check: bool = False,
    ) -> _Down:
        """Bring a lined-up gripper's open fingers in to where they close.

        Heights are along the approach axis from the grasp's point, of the
        fingertips, whichever way that is. They should close
        :func:`~.feel.clearance` from the surface the object stands on (or
        against). Where that is comes from the wrist camera
        (:class:`~.measure.Under`), read here and again at each stop on the
        way. When it is sure enough for that clearance, the fingers stop
        there.

        They feel for the surface instead when the part is thin and the
        measurement isn't sure, when it would take them below where this arm
        last touched it there, when the last pick by it missed, or with
        ``check`` (a deliberate touch). They go to where it was touched
        before, then on to :data:`~.feel.SEEK_M` past where the cameras have
        it. A thick part is taken at the best height there is.

        Either way the last centimetres are slow, from the nearest place the
        surface may be at, and any touch ends it: the arm stops pushing, backs
        off by the clearance and the fingers close there."""
        side, grasp, width = chosen.side, chosen.grasp, chosen.width
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        past = shape.reach_m - abs(GRIPPER_TIP_OFFSET[2])
        axis = np.asarray(grasp.axis, np.float64)
        q = grasp.grasp[1]
        goal = self._followed(grasp.grasp[0], to_scene, shift)
        point = self._followed(list(grasp.point), to_scene, shift)
        feels = self._can_feel(session)
        seen = -chosen.surface
        at_goal = float((goal - point) @ axis) - past
        base = float(point @ axis)
        known: feel.Contact | None = None
        before: float | None = None  # where it touched it before
        lowest: float | None = None
        head: float | None = None
        thick = chosen.surface
        if axis[2] > 0.9:
            head = self._head_height(point, width)
            known = self._surface_here(side, point, chosen.surface + chosen.raised)
            lowest = self._lowest_here(side, point, chosen.surface + chosen.raised)
            if lowest is not None:
                lowest -= float(point[2])
        under = measure.Under(
            self, session, side, point, axis, expected=base + seen,
            width=0.0 if check else width,
        )  # fmt: skip
        under.read()
        if check and under.things > measure.BARE_PX:
            raise AgentError("Something small lies where the fingers would land.")
        if under.part is not None:
            thick = under.part.height
        if known is not None:
            T = self._torso_now()
            assert T is not None
            there = T[:3, :3] @ np.asarray(known.point) + T[:3, 3]
            before = float(there[2] - point[2])
        clear = feel.clearance(thick, width)
        doubted = side in self.corrections.doubted
        seeks = feels and (check or doubted or feel.is_thin(thick, width))
        # Where the fingers close, by the overhead camera.
        planned = at_goal
        if thick != chosen.surface:
            planned = max(seen + clear, seen + thick - PICK_MAX_IN_M)
        why: list[str | None] = [None]

        def plan() -> tuple[list[float], float, str, bool]:
            """Where to take the fingertips, one after the other, the surface
            that comes from and what said so, and whether it is sure."""
            deep = planned - feel.SEEK_M if seeks else planned
            targets, surface, by = [deep], seen, "head camera"
            if before is not None:
                surface, by = before, "touch"
                if seeks:
                    # Never below the contact by its own word: on from there
                    # only as the cameras say.
                    targets = [before, *(t for t in targets if t < before - 0.001)]
                else:
                    targets = [max(before + clear, before + thick - PICK_MAX_IN_M)]
            if under.surface is None:
                why[0] = under.why
                return targets, surface, by, False
            z = under.surface - base
            to = max(z + clear, z + thick - PICK_MAX_IN_M)
            if lowest is not None and z + clear < lowest:
                why[0] = "it is lower than where this arm touched it there"
                return targets, surface, by, False
            if lowest is not None and z > lowest + TOUCHED_AGREE_M:
                why[0] = "it is higher than where this arm touched it there"
                return targets, surface, by, False
            if check:
                why[0] = "a deliberate touch"
            elif doubted:
                why[0] = "the last pick by the wrist camera's measurement missed"
            elif not under.sure(clear):
                within = _mm(measure.SURE_SIGMAS * under.sigma)
                why[0] = f"the wrist camera's measurement is only good to {within} mm"
            else:
                why[0] = None
                return [to], z, "wrist depth", True
            if seeks:
                targets[-1] = min(targets[-1], z + clear - feel.SEEK_M)
                if before is None:
                    surface, by = z, "wrist depth"
            elif before is None:
                targets, surface, by = [to], z, "wrist depth"
            return targets, surface, by, False

        start = np.asarray(self._tip(session, side)[0], np.float64)
        line = start - goal
        along = float(line @ axis)
        line = axis if along < 0.005 else line / along

        def at(height: float) -> np.ndarray:
            return goal + line * (height - at_goal)

        felt: list[np.ndarray | None] = [None]
        last: list[feel.Feel | None] = [None]

        def tip_now() -> np.ndarray:
            return np.asarray(self._tip(session, side)[0], np.float64)

        # As fast as a camera that follows the object keeps up with.
        pace = getattr(chosen.track, "pace", None)

        def go(height: float, speed: float | None) -> dict[str, Any]:
            out = self.move_to(
                side, [float(v) for v in at(height)], q, reach=False, touch=True,
                track=chosen.track, feel_along=axis if feels else None,
                feel_after=last[0],
                feel_force=None if speed is None else feel.SLOW_FORCE_N,
                tip_speed=pace() if speed is None and pace is not None else speed,
            )  # fmt: skip
            guard = self._guard
            if guard is not None:
                last[0] = guard.feel
                verdict = guard.verdict
                felt[0] = None if verdict is None else verdict.tip
                if verdict is None and speed is not None:
                    felt[0] = guard.felt_tip()
                if felt[0] is not None:
                    out["touched"] = True
            return out

        def highest() -> float:
            """The nearest the surface, or the first stop, may be at: a
            camera that has it too far still has the fingers slow when they
            meet it."""
            tops = [surface, targets[0], seen if before is None else before]
            return max(tops)

        went: dict[str, Any] = {}
        targets, surface, by, sure = plan()
        try:
            if feels:
                # Without a feel for contact, going slower changes nothing.
                early = feel.SLOW_UNKNOWN_M if known is None else feel.SLOW_M
                slow_at = highest() + early
                if along + at_goal > slow_at + 0.005:
                    went = go(slow_at, None)
                    last[0] = None  # the slow part takes its own baseline
                    if not went.get("touched"):
                        under.read()
                        targets, surface, by, sure = plan()
                near = feel.LAST_UNKNOWN_M if known is None else feel.LAST_M
                last_at = highest() + near
                if not went.get("touched") and slow_at > last_at + 0.003:
                    if float((tip_now() - point) @ axis) - past > last_at + 0.003:
                        went = go(last_at, feel.TOUCH_SPEED_M_S)
                        if not went.get("touched"):
                            under.read()
                            targets, surface, by, sure = plan()
            for target in targets:
                if went.get("touched"):
                    break
                went = go(target, feel.LAST_SPEED_M_S if feels else None)
        except AgentError as exc:
            raise AgentError(
                f"{exc} The gripper stopped on its way in, open, and holds nothing."
            ) from None
        said: dict[str, Any] = {
            "known": None if sure else known, "thick": thick, "why": why[0],
            "under": under, "seen": head,
        }  # fmt: skip
        if not went.get("touched"):
            if seeks and not sure:
                return _Down("went in and felt no surface", **said)
            step = "went in"
            over = targets[-1] - surface
            if sure:
                step = f"went in to {_mm(over)} mm from the surface, as measured"
            return _Down(
                step, by=by, surface=base + surface, clear=over,
                sigma=under.sigma if by == "wrist depth" else None,
                **said,
            )  # fmt: skip
        tip = np.asarray(self._tip(session, side)[0], np.float64)
        began = tip if felt[0] is None else felt[0]
        contact = began - axis * past
        # The arm has stopped pushing: let the fingers straighten, then rise
        # clear of the surface so they can close square.
        self._sleep(feel.RELAX_S)
        up = float((began - tip) @ axis) + clear
        try:
            self.move_to(
                side, [float(v) for v in tip + axis * up], q, reach=False, touch=True,
                tip_speed=feel.RISE_SPEED_M_S, share=RISE_SHARE,
            )  # fmt: skip
        except AgentError as exc:
            raise AgentError(
                f"{exc} The fingers touched something and couldn't rise from it. "
                "The gripper is open and holds nothing."
            ) from None
        return _Down(
            f"went in until the fingers touched something and rose {_mm(clear)} mm "
            "from it",
            touched=True,
            contact=contact,
            by="touch",
            surface=float(contact @ axis),
            clear=clear,
            **said,
        )

    def _learn_height(
        self,
        side: str,
        chosen: _Chosen,
        point: np.ndarray,
        down: _Down,
        holding: hold.Verdict,
        out: dict[str, Any],
    ) -> None:
        """Keep where the fingers touched the surface under the object, and
        drop an earlier contact that led a pick to miss without touching.
        What the cameras' heights were off by is kept too
        (:mod:`.corrections`).

        A touch counts as the surface when the object was thin, when the jaws
        then held it (so the fingers were round it, not on top of it), or
        when it is where the arm touched it before. Never raises."""
        try:
            axis = np.asarray(chosen.grasp.axis, np.float64)
            if down.contact is not None and axis[2] <= 0.9:
                # Not from above: heights don't say where it is again, but
                # the camera's distance to it was right or wrong all the same.
                if holding == "yes":
                    self.corrections.doubted.discard(side)
                    self.learn_touch(side, down)
                return
            if down.contact is None:
                if down.known is not None and holding == "no":
                    self.touched.forget(down.known)
                if down.by == "wrist depth" and holding == "no":
                    # It may be off now: the next pick feels for the surface.
                    self.corrections.doubted.add(side)
                elif down.under is not None and down.under.surface is not None:
                    self._learn_head(side, down, down.under.surface, "wrist")
                return
            T = self._torso_now()
            if T is None:
                return
            to_scene = np.linalg.inv(T)
            touched = to_scene[:3, :3] @ down.contact + to_scene[:3, 3]
            below = np.asarray(point) - [0.0, 0.0, chosen.surface + chosen.raised]
            seen = float((to_scene[:3, :3] @ below + to_scene[:3, 3])[2])
            known = down.known
            again = known is not None and abs(known.point[2] - touched[2]) < 0.01
            if not (
                again or holding == "yes" or feel.is_thin(chosen.surface, chosen.width)
            ):
                return
            kept = feel.Contact(
                arm=side,
                point=[float(v) for v in touched],
                seen=seen,
                epoch=getattr(self._scene, "epoch", None),
                setup=self.camera_setup(),
            )
            self.touched.add(kept)
            self.corrections.doubted.discard(side)
            out["surface_off_cm"] = _cm(kept.error)
            self.learn_touch(side, down)
        except Exception:  # noqa: BLE001 - the pick itself is done
            _logger.warning("agent: keeping a table height failed", exc_info=True)

    def learn_touch(self, side: str, down: _Down) -> None:
        """Keep where ``side``'s cameras had the surface before its fingers
        touched it."""
        assert down.contact is not None
        z = down.surface
        under = down.under
        if under is not None and under.readings:
            seen, off = under.samples(z)
            self.corrections.add(
                corrections.Sample(side, "wrist", self.camera_setup(), seen, off)
            )
            _logger.info(
                "agent: the %s wrist camera's distance was %.1f mm off the touch",
                side,
                off[-1] * 1000.0,
            )
        self._learn_head(side, down, z, "touch")

    def _learn_head(self, side: str, down: _Down, z: float, by: str) -> None:
        """Keep how far above where the overhead camera has it ``side`` found
        a surface, at ``z`` (torso frame, m)."""
        if down.seen is None or abs(z - down.seen) > measure.HEAD_MOST_M:
            return
        self.corrections.add(
            corrections.Sample(
                side, "head", self.camera_setup(), [0.0], [z - down.seen], by=by
            )
        )

    # -- servoing ------------------------------------------------------------------

    def _servo_ready(self) -> str | None:
        """Why no servo can run now, or None when one can."""
        if self._servo is None:
            return "This robot has no visual servo."
        return self._servo.unavailable(sim=not self._on_hardware())

    def _prompt_pixels(self, look: Look, x: float, y: float) -> tuple[float, float]:
        """A pixel of the shown image in the camera image's pixels."""
        sw, sh = look.shown
        if not (0 <= x < sw and 0 <= y < sh):
            raise AgentError(f"({x:g}, {y:g}) is outside the {sw} x {sh} image.")
        x, y = look.to_full(x, y)
        sw, sh = look.full
        iw, ih = look.image
        return (x + 0.5) * iw / sw - 0.5, (y + 0.5) * ih / sh - 0.5

    def _run_servo(
        self,
        session: Any,
        arm: str,
        camera: str,
        prompt: Any,
        target: Any,
        *,
        top: np.ndarray | None = None,
        until: str = "aligned",
        past_m: float | None = None,
        **limits: Any,
    ) -> Any:
        """One servo, watched as a planned move is (:mod:`.servo_watch`).
        ``top``: the object's near face as far as it is known. ``past_m``: how
        far past the tip frame the gripper, or what it holds, ends (m); None:
        the fingertips. ``limits`` change the servo's own
        (:class:`~almond_axol.servo.control.ServoConfig`)."""
        from ..servo.control import ServoConfig  # noqa: PLC0415

        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        watch = ServoWatch(
            session, self._scene, arm, target.approach, top=top,
            past_m=shape.reach_m - abs(GRIPPER_TIP_OFFSET[2])
            if past_m is None
            else past_m,
            free_m=TRANSIT_TARGET_M, clock=self._clock,
        )  # fmt: skip
        config = getattr(self._servo, "config", None) or ServoConfig()
        config = replace(config, **limits)
        self._guard = watch
        try:
            result = self._servo.run(
                session,
                arm,
                camera,
                prompt,
                target,
                until=until,
                sim=not self._on_hardware(),
                stopped=self._stop.is_set,
                guards=[watch, *self.servo_guards],
                config=config,
            )
        finally:
            watch.finish()
        if result.outcome == "stopped":
            raise AgentError(STOPPED)
        return result

    def _servo_in(
        self,
        session: Any,
        arm: str,
        camera: str,
        prompt: Any,
        chosen: _Chosen,
        to_scene: np.ndarray | None,
        shift: np.ndarray,
        *,
        hover_m: float | None = None,
    ) -> tuple[dict[str, Any] | None, _Chosen]:
        """Bring a lined-up gripper down to just above ``chosen``'s grasp,
        with ``camera`` watching the object ``prompt`` names. The overhead
        camera watches to :data:`~.feel.SLOW_UNKNOWN_M` above the grasp, where
        the way down is slow. A wrist camera watches until the fingertips
        begin to hide the object, :data:`~.servoing.HIDES_M` above its top,
        and the gripper comes down only as far as it is centred. ``hover_m``:
        stay that far above the object instead.

        Returns what the servo did and the pick moved and turned as it
        followed the object. ``(None, chosen)`` when no servo can run (the
        pick then goes in as planned); raises :class:`ServoStopped` when the
        servo ends short."""
        from ..servo.control import ServoTarget  # noqa: PLC0415
        from .servoing import (  # noqa: PLC0415
            CENTRED_M,
            FUNNEL_M,
            HIDES_M,
            WRIST_GAIN,
            WRIST_SPEED_M_S,
        )

        if self._servo_ready() is not None:
            return None, chosen
        self._check()
        grasp = chosen.grasp
        axis = np.asarray(grasp.axis, np.float64)
        wrist = camera in PICK_WRIST_SLOTS
        goal = self._followed(grasp.grasp[0], to_scene, shift)
        point = self._followed(list(grasp.point), to_scene, shift)
        tip = np.asarray(self._tip(session, arm)[0], np.float64)
        fingers = np.asarray(quat_axes(grasp.grasp[1])[2], np.float64)
        if wrist or hover_m is not None:
            # Back along the fingers, which lean when the arm can't reach.
            past = gripper_shape(
                getattr(getattr(session, "controller", None), "gripper_joints", None)
            ).reach_m - abs(GRIPPER_TIP_OFFSET[2])
            high = HIDES_M + past if hover_m is None else hover_m
            over = float((point + axis * high - goal) @ axis) / float(fingers @ axis)
            above = goal + fingers * max(0.0, over)
        else:
            # Never up, when the gripper is that low already.
            above = goal + axis * min(
                feel.SLOW_UNKNOWN_M, max(0.0, float((tip - goal) @ axis))
            )
        target = ServoTarget(
            approach=axis,
            pose=(above, np.column_stack(quat_axes(grasp.grasp[1]))),
            funnel_m=FUNNEL_M if wrist else None,
        )
        limits = (
            {"aligned_m": CENTRED_M, "k_lin": WRIST_GAIN, "max_lin": WRIST_SPEED_M_S}
            if wrist
            else {}
        )
        result = self._run_servo(
            session, arm, camera, prompt, target, top=point, **limits
        )
        if result.outcome == "failed":
            _logger.warning("agent: no servo for the pick: %s", result.message)
            return None, chosen
        if not result.ok:
            raise ServoStopped(
                "The gripper stopped on its way in, open, near the object: "
                f"{result.message}",
                result.outcome,
            )
        # Down from where the object is now: across as the servo followed it.
        # The height stays as planned, for the touch to settle.
        tip, quaternion = self._tip(session, arm)
        off = np.asarray(tip, np.float64) - above
        moved = shift + off - axis * float(off @ axis)
        track = chosen.track
        if track is not None and float(np.linalg.norm(moved)) <= FOLLOW_M:
            # The overhead track saw the object move too: count it once.
            track.applied = moved
        else:
            chosen = replace(_shifted(chosen, moved), track=None)
        if abs(result.turn_deg) >= SERVO_TURNED_DEG:
            turned = (chosen.grasp.grasp[0], [float(v) for v in quaternion])
            chosen = replace(
                chosen,
                grasp=replace(chosen.grasp, grasp=turned),
                closing=np.asarray(quat_axes(quaternion)[0], np.float64),
            )
        return result.summary(), chosen

    def servo_on(
        self,
        arm: str,
        chosen: _Chosen,
        prompt: Any,
        *,
        aligned: np.ndarray,
        learned: np.ndarray,
        hover: bool = False,
    ) -> tuple[dict[str, Any] | None, _Chosen]:
        """From where ``arm`` is lined up, centre on ``chosen`` and come down
        with that arm's wrist camera following ``prompt``'s object until the
        fingers begin to hide it (``hover``: stay where lined up). The gripper
        stays lined up for :meth:`grasp`, from there. ``(None, chosen)``:
        no servo ran."""
        lined = self._lined.pop(arm)
        self._still_lined(arm, lined)
        session = self._session()
        if self.max_width(session, arm) is not None:
            # As wide as this grasp needs: the line-up's may have been less.
            self.open_for(arm, self._pick_opening(session, chosen))
        did, after = self._servo_in(
            session, arm, f"{arm}_arm", prompt, chosen, None, np.zeros(3),
            hover_m=STANDOFF_M if hover else None,
        )  # fmt: skip
        if did is None:
            self._lined[arm] = lined
            return None, chosen
        self._lined[arm] = replace(
            lined,
            chosen=after,
            aligned=aligned,
            learned=learned,
            at=np.asarray(self._tip(session, arm)[0], np.float64),
        )
        return did, after

    def open_for(self, arm: str, opening: float) -> None:
        """Open ``arm``'s jaws to ``opening`` when they are well short of it."""
        grips = self._session().state().get("grip") or [None, None]
        now = grips[0 if arm == "left" else 1]
        if now is not None and float(now) < opening - OPEN_SHORT:
            self.grip(arm, opening)

    def servo_to(self, camera: str, **how: Any) -> dict[str, Any]:
        """Hold a point of a gripper at a place relative to what ``camera``
        sees, while it moves (:func:`.servoing.servo_to`)."""
        from .servoing import servo_to  # noqa: PLC0415

        return servo_to(self, camera, **how)

    def line_up(
        self,
        camera: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Hold the gripper :data:`STANDOFF_M` back from the object between
        pixels ``(x1, y1)`` and ``(x2, y2)``, turned and open as a pick
        would, and return that arm's wrist camera image taken there (None
        when it has none), with where the fingers will close marked on it.

        A steady correction that earlier aligned picks needed
        (:meth:`learned_offset`) shifts the line-up first. :meth:`align`
        then corrects it on the wrist image, and :meth:`grasp` finishes the
        pick from there."""
        chosen = self._finger_grasp(camera, x1, y1, x2, y2, arm=arm, approach=approach)
        self._check_support(chosen)
        chosen = self._raised(chosen)
        learned = self.learned_offset(chosen.side)
        if learned is not None:
            chosen = _shifted(chosen, learned)
        return self._line_up_to(
            chosen,
            camera,
            (x1, y1, x2, y2),
            approach,
            learned=np.zeros(3) if learned is None else learned,
            aligned=np.zeros(3),
        )

    def _line_up_to(
        self,
        chosen: _Chosen,
        camera: str,
        pixels: tuple[float, float, float, float] | None,
        approach: Approach,
        *,
        learned: np.ndarray,
        aligned: np.ndarray,
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Move to ``chosen``'s lined-up pose, keep it for :meth:`grasp`, and
        return the wrist camera's view from there with the fingers marked."""
        side, grasp = chosen.side, chosen.grasp
        session = self._session()
        opening = self._pick_opening(session, chosen)
        self._lined.pop(side, None)
        moved = self.move_to(side, *grasp.approach, grip=opening, track=chosen.track)
        lined = self._lined[side] = _LinedUp(
            chosen=chosen,
            camera=camera,
            pixels=pixels,
            approach=approach,
            learned=learned,
            aligned=aligned,
        )
        return self._lined_up_view(side, lined, moved)

    def _lined_up_view(
        self, side: str, lined: _LinedUp, moved: dict[str, Any]
    ) -> tuple[bytes | None, dict[str, Any]]:
        """What to say of a gripper lined up as ``lined`` by the move
        ``moved``, with its wrist camera's view and the fingers marked."""
        chosen, width = lined.chosen, lined.chosen.width
        learned, aligned = lined.learned, lined.aligned
        out: dict[str, Any] = {
            "arm": side,
            "step": f"lined up {round(STANDOFF_M * 100)} cm away, turned and open",
            "width_cm": _cm(width),
        }
        if np.linalg.norm(learned) > 0:
            out["kept_correction_cm"] = [_cm(v) for v in learned]
        if np.linalg.norm(aligned) > 0:
            out["aligned_by_cm"] = [_cm(v) for v in aligned]
        for key in ("lift_moved_to", "base_moved_cm", "object_moved_cm"):
            if key in moved:
                out[key] = moved[key]
        wrist = f"{side}_arm"
        if wrist not in self.cameras():
            out["wrist_camera"] = None
            out["next"] = (
                "This arm's wrist camera isn't in the scene. Call grasp to "
                "finish the pick from here."
            )
            return None, out
        self._wait_fresh(wrist)
        _, info = self.look(wrist)
        look = self.last_look(wrist)
        marked = self._finger_marks(look, chosen)
        out.update(camera=wrist, width=info["width"], height=info["height"])
        if info.get("guides") is not None:
            out["guides"] = info["guides"]
        if marked is None:
            out["marks"] = None
            out["next"] = (
                f"This is the {wrist} camera from there. Where the fingers "
                "close is outside this view. Check the object is under the "
                "gripper, then call grasp, or align with the two finger points "
                "on this image."
            )
            return encode_jpeg(look.rgb), out
        jpeg, (a, b) = marked
        out["marks"] = [[round(v) for v in a], [round(v) for v in b]]
        out["next"] = (
            f"This is the {wrist} camera from there. The yellow marks are where "
            "the two fingers will close if you call grasp now. If they sit on "
            "the object's two edges, call grasp. If they don't, call align with "
            "the two finger points on this image, then check again. Pixels on "
            "this image only work with align and measure."
        )
        return jpeg, out

    def _finger_marks(
        self, look: Look, chosen: _Chosen
    ) -> tuple[bytes, tuple[tuple[float, float], tuple[float, float]]] | None:
        """``look``'s image with where ``chosen``'s fingers close marked, and
        those two pixels; None when they are out of view."""
        half = chosen.closing * (chosen.width / 2.0)
        top = np.asarray(chosen.grasp.point, np.float64)
        a = self.project(look, top - half)
        b = self.project(look, top + half)
        if a is None or b is None:
            return None
        return encode_jpeg(mark_pair(look.rgb, *a, *b)), (a, b)

    def align(
        self, arm: str, x1: float, y1: float, x2: float, y2: float
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Correct a lined-up gripper from its wrist camera's image: the two
        finger points on the last image from ``arm``'s wrist camera become
        the pick, placed by that camera's own depth (relative to the
        gripper), and the gripper moves across to line up on them."""
        lined = self._lined.get(arm)
        if lined is None:
            raise AgentError(
                f"The {arm} gripper isn't lined up. Call line_up first, then "
                "align with points on the wrist image it returns."
            )
        self._still_lined(arm, lined)
        wrist = f"{arm}_arm"
        from .servoing import within_servo  # noqa: PLC0415

        chosen = self._finger_grasp(
            wrist, x1, y1, x2, y2, arm=arm, approach=lined.approach, own_depth=True
        )
        self._check_support(chosen)
        axis = np.asarray(lined.chosen.grasp.axis, np.float64)
        move = np.asarray(chosen.grasp.point) - np.asarray(lined.chosen.grasp.point)
        across = move - axis * float(move @ axis)
        if float(np.linalg.norm(across)) > ALIGN_MAX_M:
            raise AgentError(
                f"Those points are {_cm(np.linalg.norm(across))} cm across from "
                "where the gripper lined up, more than align moves. Check they "
                "are on the object, or line up again with overhead points."
            )
        how = {"learned": lined.learned, "aligned": lined.aligned + across}
        watched = None
        if within_servo(chosen, lined.chosen):
            servo = self._wrist_servo(arm, chosen)
            if servo is not None:
                watched, chosen = self.servo_on(
                    arm, chosen, servo[1], hover=True, **how
                )
        if watched is None:
            jpeg, out = self._line_up_to(
                chosen, lined.camera, lined.pixels, lined.approach, **how
            )
        else:
            self._lined[arm].at = None
            jpeg, out = self._lined_up_view(arm, self._lined[arm], {})
            out["servo"] = watched
        out["step"] = f"moved {_cm(np.linalg.norm(across))} cm across to line up"
        return jpeg, out

    def _still_lined(self, arm: str, lined: _LinedUp) -> None:
        """Refuse when ``arm``'s gripper left where it lined up."""
        position, _ = self._tip(self._session(), arm)
        at = lined.chosen.grasp.approach[0] if lined.at is None else lined.at
        off = np.asarray(position) - np.asarray(at)
        if float(np.linalg.norm(off)) > LINED_UP_M:
            self._lined.pop(arm, None)
            raise AgentError(
                f"The {arm} gripper moved since it lined up. Call line_up again."
            )

    def grasp(self, arm: str, *, width: float | None = None) -> dict[str, Any]:
        """Finish a pick from where :meth:`line_up` or :meth:`align` left
        ``arm``'s gripper: go in, close, lift and check, as :meth:`pick`
        does. An aligned pick keeps its whole correction (the kept one it
        started from plus every align) for later line-ups when its jaws
        closed on the object, even if it slipped out on the lift
        (:func:`_closed_on_something`, :meth:`learned_offset`). ``width``:
        what else says how wide the object is there (m), such as the survey:
        the wider counts when the jaws' gap is judged."""
        lined = self._lined.get(arm)
        if lined is None:
            raise AgentError(f"The {arm} gripper isn't lined up. Call line_up first.")
        self._still_lined(arm, lined)
        self._lined.pop(arm, None)
        T0 = self._torso_now()
        to_scene = None if T0 is None else np.linalg.inv(T0)
        corrected = lined.learned + lined.aligned
        steps = ["went on from where it lined up"]
        servo = None
        if lined.at is None and float(np.linalg.norm(lined.aligned)) > 0.0:
            # On points of the wrist image: that camera follows what is there.
            servo = self._wrist_servo(arm, lined.chosen)
        elif float(np.linalg.norm(corrected)) == 0.0 and lined.pixels is not None:
            # A servo watches the overhead pixel, which a correction moved off.
            x1, y1, x2, y2 = lined.pixels
            servo = self._overhead_servo(lined.camera, (x1 + x2) / 2, (y1 + y2) / 2)
        out = self._go_in(
            lined.chosen, {}, steps, to_scene, servo=servo, also_width=width
        )
        if float(np.linalg.norm(lined.aligned)) > 0.0:
            out["aligned_by_cm"] = [_cm(v) for v in lined.aligned]
        if float(np.linalg.norm(corrected)) > 0.0 and _closed_on_something(out):
            _record_offset(arm, lined.camera, corrected, self.camera_setup())
        return out

    def _wrist_servo(self, arm: str, chosen: _Chosen) -> tuple[str, Any] | None:
        """The camera and prompt of a servo that watches the object under
        ``chosen``'s grasp in ``arm``'s wrist camera, or None when that
        camera doesn't single it out there."""
        from .servoing import at_point  # noqa: PLC0415

        prompt = at_point(self, arm, chosen.grasp.point, chosen.width)
        return None if prompt is None else (f"{arm}_arm", prompt)

    def learned_offset(self, arm: str) -> np.ndarray | None:
        """The correction (torso frame, m) the latest aligned picks by
        ``arm`` that held their object agree on, on this camera setup
        (:meth:`camera_setup`), or None: fewer than :data:`OFFSETS_MIN` of
        them, or spread wider than :data:`OFFSET_SPREAD_M`."""
        return _learned_offset(arm, self.camera_setup())

    def camera_setup(self) -> str:
        """What a kept line-up correction holds for: the robot model, the
        gripper, the Jelly design and the wrist camera the planner loaded,
        and :data:`OFFSETS_SETUP_VERSION` ("unknown" parts without them)."""
        session = self._session_fn()
        controller = getattr(session, "controller", None)
        kin = getattr(getattr(controller, "planner", None), "kinematics", None)
        model = getattr(kin, "robot_model", None)
        parts = [
            getattr(model, "value", model),
            getattr(kin, "gripper", None),
            getattr(kin, "jelly", None),
            getattr(kin, "wrist_camera", None),
        ]
        named = "/".join("unknown" if p is None else str(p) for p in parts)
        if str(parts[1]).startswith("parcel") and parts[2] == "v2":
            named += "/cad-lens"  # wrist lenses moved: earlier ones don't hold
        urdf = getattr(kin, "urdf", None)
        if urdf:  # a calibrated model places the arms anew: its own corrections
            named += "/" + str(urdf).rsplit(".cal-", 1)[-1].removesuffix(".urdf")
        return f"v{OFFSETS_SETUP_VERSION}/{named}"

    def measure(
        self, camera: str, points: list[tuple[float, float]]
    ) -> tuple[bytes, dict[str, Any]]:
        """Where pixels of the last image from ``camera`` are: each one's
        torso-frame point, the distance between each pixel and the next,
        and for a wrist camera, where each is from the point between that
        gripper's fingertips. The image comes back with the pixels marked."""
        if not points:
            raise AgentError("Give at least one pixel to measure.")
        look = self.last_look(camera)
        wrist = camera in PICK_WRIST_SLOTS
        session = self._session_fn()
        out: dict[str, Any] = {"camera": camera, "points": []}
        placed: list[np.ndarray] = []
        rgb = look.rgb
        for x, y in points:
            point, _, T = self.locate(camera, x, y, own_depth=wrist)
            p = T[:3, :3] @ np.asarray(point, np.float64) + T[:3, 3]
            placed.append(p)
            item: dict[str, Any] = {"pixel": [x, y], "point_cm": [_cm(v) for v in p]}
            if wrist and session is not None:
                item.update(self._from_fingers(session, camera.split("_")[0], p))
            out["points"].append(item)
            rgb = mark(rgb, x, y)
        if len(placed) > 1:
            out["distances_cm"] = [
                _cm(np.linalg.norm(b - a)) for a, b in zip(placed, placed[1:])
            ]
        if wrist:
            out["note"] = (
                "Wrist camera points are placed by its own depth, relative to "
                "the gripper. To line up on them, use align."
            )
        return encode_jpeg(rgb), out

    # -- finding, the depth's numbers, two views, raw readings (perceive.py) ----------

    def find(
        self,
        camera: str,
        *,
        text: str | None = None,
        point: tuple[float, float] | None = None,
        box: tuple[float, float, float, float] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Find one object in ``camera``'s newest image by a few words, a
        pixel on it or a box around it (:func:`.perceive.find`)."""
        from . import perceive  # noqa: PLC0415

        return perceive.find(self, camera, text=text, point=point, box=box)

    def fingers_for(
        self, camera: str, text: str
    ) -> tuple[bytes, tuple[float, float, float, float], dict[str, Any]]:
        """The two finger pixels to pick the object ``text`` names
        (:func:`.perceive.fingers_for`)."""
        from . import perceive  # noqa: PLC0415

        return perceive.fingers_for(self, camera, text)

    def point_for(
        self, camera: str, text: str
    ) -> tuple[bytes, tuple[float, float], dict[str, Any]]:
        """The pixel in the middle of the object ``text`` names
        (:func:`.perceive.point_for`)."""
        from . import perceive  # noqa: PLC0415

        return perceive.point_for(self, camera, text)

    def heights(
        self,
        camera: str,
        box: tuple[float, float, float, float],
        *,
        rows: int = 8,
        cols: int = 8,
    ) -> tuple[bytes, dict[str, Any]]:
        """The depth's own heights over a box of the last image from
        ``camera`` (:func:`.perceive.heights`)."""
        from . import perceive  # noqa: PLC0415

        return perceive.heights(self, camera, box, rows=rows, cols=cols)

    def triangulate(
        self,
        camera_a: str,
        a: tuple[float, float],
        camera_b: str,
        b: tuple[float, float],
    ) -> dict[str, Any]:
        """A point placed from two views, without depth
        (:func:`.perceive.triangulate`)."""
        from . import perceive  # noqa: PLC0415

        return perceive.triangulate(self, camera_a, a, camera_b, b)

    def sensors(self) -> dict[str, Any]:
        """The robot's own readings now (:func:`.perceive.sensors`)."""
        from . import perceive  # noqa: PLC0415

        return perceive.sensors(self)

    def check_heights(
        self,
        space: Any,
        arm: str,
        box: tuple[float, float, float, float],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Touch a bare surface at a few spots to set what ``arm``'s cameras
        are off by (:func:`.heightcheck.check_heights`)."""
        from . import heightcheck  # noqa: PLC0415

        return heightcheck.check_heights(self, space, arm, box, **kwargs)

    # -- direct control and watching (direct.py) -------------------------------------

    def move_gripper(self, arm: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Move and turn ``arm``'s gripper in a frame
        (:func:`.direct.move_gripper`)."""
        from . import direct  # noqa: PLC0415

        return direct.move_gripper(self, arm, *args, **kwargs)

    def move_gripper_to(
        self, arm: str, position: tuple[float, float, float], **kwargs: Any
    ) -> dict[str, Any]:
        """Move ``arm``'s gripper to a pose (:func:`.direct.move_gripper_to`)."""
        from . import direct  # noqa: PLC0415

        return direct.move_gripper_to(self, arm, position, **kwargs)

    def move_joints(
        self, arm: str, joints_deg: dict[int, float], *, relative: bool = False
    ) -> dict[str, Any]:
        """Turn ``arm``'s joints (:func:`.direct.move_joints`)."""
        from . import direct  # noqa: PLC0415

        return direct.move_joints(self, arm, joints_deg, relative=relative)

    def read_pose(self) -> dict[str, Any]:
        """Both arms' joints, the grippers and the lift now
        (:func:`.direct.read_pose`)."""
        from . import direct  # noqa: PLC0415

        return direct.read_pose(self)

    def go_to_pose(self, pose: dict[str, Any], *, arms: str = "both") -> dict[str, Any]:
        """Go back to a pose :meth:`read_pose` read
        (:func:`.direct.go_to_pose`)."""
        from . import direct  # noqa: PLC0415

        return direct.go_to_pose(self, pose, arms=arms)

    def watch(
        self, *, seconds: float = 60.0, still_s: float = 6.0
    ) -> tuple[list[bytes], dict[str, Any]]:
        """Watch the operator move the arms (:func:`.direct.watch`)."""
        from . import direct  # noqa: PLC0415

        return direct.watch(self, seconds=seconds, still_s=still_s)

    # -- planning without moving -----------------------------------------------------

    def preview_pick(
        self,
        camera: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Plan a pick (or line-up) at two finger pixels without moving: can
        the arm line up and go in, would the lift or base move, and a
        drawing of the robot lined up."""
        chosen = self._finger_grasp(camera, x1, y1, x2, y2, arm=arm, approach=approach)
        self._check_support(chosen)
        learned = self.learned_offset(chosen.side)
        if learned is not None:
            chosen = _shifted(chosen, learned)
        stages = [
            ("line up", chosen.grasp.approach, False),
            ("go in", chosen.grasp.grasp, True),
        ]
        # Refused when a finger would come down on a container's wall.
        self._pick_opening(self._session(), chosen)
        info = {"width_cm": _cm(chosen.width)}
        if learned is not None:
            info["kept_correction_cm"] = [_cm(v) for v in learned]
        return self._preview(chosen.side, stages, chosen.grasp.point, info)

    def preview_point(
        self,
        camera: str,
        x: float,
        y: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Plan reach_point at a pixel without moving."""
        side, grasp = self._grasp(camera, x, y, arm, approach, None, 0.0)
        return self._preview(side, [("reach", grasp.approach, False)], grasp.point, {})

    def preview_move(
        self, arm: str, dx: float, dy: float, dz: float
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Plan move_gripper without moving."""
        position, quaternion = self._tip(self._session(), arm)
        target = [position[0] + dx, position[1] + dy, position[2] + dz]
        return self._preview(
            arm, [("move", (target, quaternion), True)], np.asarray(target), {}
        )

    def _preview(
        self,
        side: str,
        stages: list[tuple[str, Any, bool]],
        target: np.ndarray,
        info: dict[str, Any],
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Plan each of ``stages`` (a label, a pose, whether it may touch)
        from where the arm is now, and draw the robot at the first stage's
        planned pose. Nothing moves."""
        from ..serve.reach_link import falls_short, plan_reach  # noqa: PLC0415

        self._check()
        self._check_scene()
        session = self._session()
        out: dict[str, Any] = {"arm": side, "moves": "nothing moved", **info}
        results = []
        drawn: tuple[list[float], float | None] | None = None
        for label, (position, quaternion), touch in stages:
            obstacles = self._obstacles(touch=touch)
            try:
                plan = getattr(session, "plan_reaching", session.plan_arms)(
                    {side: (list(position), list(quaternion))},
                    None,
                    obstacles=obstacles,
                )
                reached = plan
                searched = falls_short(plan)
                if searched:
                    further = plan_reach(
                        session, self._scene, side, list(position),
                        list(quaternion), None, obstacles,
                    )  # fmt: skip
                    if further is not None:
                        reached = further
            except Exception as exc:  # noqa: BLE001 - the agent reads it
                results.append({"stage": label, "ok": False, "why": str(exc)})
                break
            result = (reached.get("arms") or {}).get(side, reached)
            ok = not (
                result.get("blocked")
                or not result.get("reachable", True)
                or float(result.get("positionError", 0.0)) > REACH_M
            )
            stage: dict[str, Any] = {"stage": label, "ok": ok}
            if not ok:
                stage["why"] = _short_message(
                    result,
                    reached.get("problem"),
                    searched=searched and reached is plan,
                )
            reach = reached.get("reach") or {}
            if reach:
                base = reach.get("base") or [0.0, 0.0]
                stage["lift_moves_to"] = round(float(reach.get("lift", 0.0)), 2)
                stage["base_moves_cm"] = [_cm(base[0]), _cm(base[1])]
                if self._moves_base(reached):
                    stage["ok"] = False
                    stage["why"] = (
                        "It needs the base to move, and the base moves only on "
                        "a robot with a lidar."
                    )
            results.append(stage)
            if drawn is None and result.get("joints"):
                drawn = (list(result["joints"]), reach.get("lift") if reach else None)
            # Each later stage is planned from where the arm is now, so a
            # stage after one that fails says little.
            if not stage["ok"]:
                break
        out["stages"] = results
        out["ok"] = all(r["ok"] for r in results) and len(results) == len(stages)
        try:
            if drawn is None:
                jpeg, picture = self.robot_picture(marks=[(target, "target")])
                out["drawing"] = "The robot as it stands now, with the target marked."
            else:
                joints, lift = drawn
                jpeg, picture = self.robot_picture(
                    joints={side: joints}, lift=lift, marks=[(target, "target")]
                )
                out["drawing"] = (
                    f"The robot with the {side} arm where the first stage ends. "
                    + picture.get("views", "")
                )
        except AgentError:
            jpeg = None
        return jpeg, out

    def _from_fingers(self, session: Any, arm: str, p: np.ndarray) -> dict[str, Any]:
        """Where torso-frame ``p`` is from the point between ``arm``'s
        fingertips: along the fingers' closing line, across it, and below
        the fingertips."""
        position, quaternion = self._tip(session, arm)
        x_axis, y_axis, z_axis = (np.asarray(a) for a in quat_axes(quaternion))
        shape = gripper_shape(
            getattr(getattr(session, "controller", None), "gripper_joints", None)
        )
        tips = np.asarray(position) - z_axis * (
            shape.reach_m - abs(GRIPPER_TIP_OFFSET[2])
        )
        r = p - tips
        across = r - z_axis * float(r @ z_axis)
        return {
            "from_fingers_cm": {
                "along_closing_line": _cm(r @ x_axis),
                "across_the_fingers": _cm(r @ y_axis),
                "below_fingertips": _cm(-(r @ z_axis)),
            },
            "move_to_center_it_cm": [_cm(v) for v in across],
        }

    def wrist_view(self, arm: str) -> tuple[bytes, dict[str, Any]] | None:
        """``arm``'s wrist camera image taken now, or None without one: the
        view to check a grasp in, since the arm hides its gripper from the
        head camera."""
        wrist = f"{arm}_arm"
        if wrist not in self.cameras():
            return None
        self._wait_fresh(wrist)
        return self.look(wrist)

    def _wait_fresh(self, camera: str) -> None:
        """Wait for ``camera``'s image to be one taken after now: two new
        frames, since the first may have been under way during the move."""
        from ..scene import clouds as live_clouds  # noqa: PLC0415

        def seq() -> int | None:
            msg = self._scene.latest_cloud(camera)
            return None if msg is None else live_clouds.decode_cloud(msg).seq

        last, seen = seq(), 0
        end = self._clock() + FRESH_FRAME_S
        while self._clock() < end and seen < 2:
            self._check()
            self._sleep(0.05)
            now = seq()
            if now is not None and now != last:
                seen += 1
                last = now

    def bearing(self, point: np.ndarray) -> float:
        """How far (degrees, + to the left) the robot must turn to have the
        scene point ``point`` straight ahead, from its pose now."""
        T = self._scene.torso_from_scene()
        if T is None:
            raise AgentError(
                "The 3D scene isn't running. Ask the operator to show it in Teleop."
            )
        T = np.asarray(T, np.float64)
        p = T[:3, :3] @ np.asarray(point, np.float64) + T[:3, 3]
        return math.degrees(math.atan2(float(p[1]), float(p[0])))

    def place(
        self,
        camera: str,
        x: float,
        y: float,
        *,
        arm: str,
        height_cm: float = 2.0,
    ) -> dict[str, Any]:
        """Put down what ``arm`` holds on the surface at pixel ``(x, y)``:
        come in from above, stop ``height_cm`` over the surface, open, back
        off :data:`LIFT_M`."""
        session = self._session()
        point, _normal, T = self.locate(camera, x, y)
        _, quaternion = self._tip(session, arm)
        # From above, `height_cm` over the surface: both poses go up by it.
        up_by = max(0.0, float(height_cm)) / 100.0
        grasp = grasp_from_hit(
            point,
            np.array([0.0, 0.0, 1.0]),
            quaternion,
            T,
            approach="above",
            standoff=STANDOFF_M,
        )
        above = [
            grasp.approach[0][0],
            grasp.approach[0][1],
            grasp.approach[0][2] + up_by,
        ]
        at = [grasp.grasp[0][0], grasp.grasp[0][1], grasp.grasp[0][2] + up_by]
        grasp = type(grasp)(
            grasp=(at, grasp.grasp[1]),
            approach=(above, grasp.approach[1]),
            point=grasp.point,
            axis=grasp.axis,
        )
        steps: list[str] = []
        T0 = self._torso_now()
        to_scene = None if T0 is None else np.linalg.inv(T0)
        first = self.move_to(arm, *grasp.approach)
        steps.append("lined up above the spot")
        down = self._followed(grasp.grasp[0], to_scene, np.zeros(3))
        # How high it is there, from the wrist camera; else from the overhead
        # one, with what that is off by for this arm.
        spot = self._followed(list(grasp.point), to_scene, np.zeros(3))
        spot[2] += self.head_offset(arm)
        surface, height = self.surface_under(arm, spot)
        down[2] += (spot[2] if surface is None else float(surface[2])) - float(
            self._followed(list(grasp.point), to_scene, np.zeros(3))[2]
        )
        try:
            went = self.move_to(
                arm, list(down), grasp.grasp[1], reach=False, touch=True,
                feel_along=np.array([0.0, 0.0, 1.0]),
            )  # fmt: skip
        except AgentError as exc:
            raise AgentError(
                f"{exc} The gripper stopped on its way down and still holds the object."
            ) from None
        steps.append(
            "went down until what it holds touched something"
            if went.get("touched")
            else "went down"
        )
        self.let_go(arm, steps)
        still = self.released[arm]
        tip, _ = self._tip(session, arm)
        up = [tip[0], tip[1], tip[2] + LIFT_M]
        try:
            self.move_to(arm, up, grasp.grasp[1], reach=False)
            steps.append(f"backed off {round(LIFT_M * 100)} cm")
        except AgentError as exc:
            steps.append(f"couldn't back off: {exc}")
        out: dict[str, Any] = {"arm": arm, "steps": steps, **height}
        if still != "yes":
            out["held_when_opened"] = still
            out["check"] = NOT_HELD[still]
        for key in ("lift_moved_to", "base_moved_cm"):
            if key in first:
                out[key] = first[key]
        return out


def _zone(obstacles: Any) -> tuple[float, float]:
    """The zone around the target the plan ignored (m)."""
    from ..kinematics.arm_ik import (  # noqa: PLC0415
        OBSTACLE_HAND_TARGET_M,
        OBSTACLE_TARGET_M,
    )

    zone = getattr(obstacles, "target_m", None)
    return zone if zone is not None else (OBSTACLE_TARGET_M, OBSTACLE_HAND_TARGET_M)


def _short_message(
    result: dict[str, Any], problem: str | None = None, *, searched: bool = False
) -> str:
    """Why a planned move was refused. ``problem``: what the planner said
    about the path; ``searched``: a lift and base move was looked for and
    none gave a short, clear way round what blocks the arm."""
    if problem:
        # With a lift and base move looked for too, and none found.
        more = " Moving the lift and base doesn't help." if searched else ""
        return problem + more
    error = result.get("positionError")
    far = "" if error is None else f" It gets within {_cm(error)} cm."
    if searched and result.get("blocked"):
        return (
            "That is out of reach from here: no short way there keeps clear "
            "of the scene, even moving the lift and base." + far
        )
    if result.get("blocked"):
        return "Something in the scene is in the way of that move." + far
    return "The arm can't reach that, even moving the lift and base." + far


def _height_out(down: _Down) -> dict[str, Any]:
    """What a pick tells the agent about how far down it went."""
    out: dict[str, Any] = {}
    if down.by is not None:
        out["surface_by"] = down.by
        out["clearance_mm"] = _mm(down.clear)
    if down.sigma is not None:
        out["surface_within_mm"] = _mm(measure.SURE_SIGMAS * down.sigma)
    if down.why is not None and down.by != "wrist depth":
        out["why_not_wrist"] = down.why
    if down.under is not None and down.under.part is not None:
        out["thickness_cm"] = _cm(down.thick)
    return out


def _shifted(chosen: _Chosen, by: np.ndarray) -> _Chosen:
    """``chosen`` with its poses and point moved by ``by`` (torso frame, m)."""
    by = np.asarray(by, np.float64)
    grasp = chosen.grasp

    def moved(pose: Any) -> Any:
        return ([float(v) for v in np.asarray(pose[0]) + by], pose[1])

    return _Chosen(
        side=chosen.side,
        grasp=Grasp(
            grasp=moved(grasp.grasp),
            approach=moved(grasp.approach),
            point=np.asarray(grasp.point, np.float64) + by,
            axis=grasp.axis,
        ),
        width=chosen.width,
        closing=chosen.closing,
        track=chosen.track,
        surface=chosen.surface,
        raised=chosen.raised,
    )


def _closed_on_something(out: dict[str, Any]) -> bool:
    """Whether a pick's jaws closed on the object (:func:`_holding`'s
    verdict): it holds it, or they stopped on it and it slipped out on the
    lift. A miss or an "unsure" close doesn't say the fingers were round
    the object."""
    return out.get("holding") == "yes" or "lost" in out


def _record_offset(arm: str, camera: str, offset: np.ndarray, setup: str) -> None:
    """Keep the correction (torso frame, m) an aligned pick by ``arm`` that
    held its object needed, on camera ``setup`` (:data:`OFFSETS_PATH`).
    Never raises."""
    import json  # noqa: PLC0415

    line = json.dumps(
        {
            "time": time.time(),
            "arm": arm,
            "camera": camera,
            "setup": setup,
            "offset_m": [round(float(v), 4) for v in offset],
        }
    )
    try:
        OFFSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        lines = OFFSETS_PATH.read_text().splitlines() if OFFSETS_PATH.exists() else []
        lines = (lines + [line])[-OFFSETS_KEPT:]
        tmp = OFFSETS_PATH.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(OFFSETS_PATH)
    except OSError:
        _logger.warning("agent: keeping a line-up correction failed", exc_info=True)


def _learned_offset(arm: str, setup: str) -> np.ndarray | None:
    """See :meth:`RobotTools.learned_offset`. Only ``arm``'s corrections
    stamped with ``setup`` count; older lines without a stamp never do."""
    import json  # noqa: PLC0415

    try:
        lines = OFFSETS_PATH.read_text().splitlines()
    except OSError:
        return None
    kept: list[np.ndarray] = []
    for line in reversed(lines):
        try:
            entry = json.loads(line)
            if entry.get("arm") != arm or entry.get("setup") != setup:
                continue
            v = np.asarray(entry["offset_m"], np.float64)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if v.shape == (3,) and np.all(np.isfinite(v)):
            kept.append(v)
            if len(kept) == OFFSETS_USED:
                break
    if len(kept) < OFFSETS_MIN:
        return None
    mean = np.mean(kept, axis=0)
    if max(float(np.linalg.norm(v - mean)) for v in kept) > OFFSET_SPREAD_M:
        return None
    return mean


def _read_json(path: Path) -> Any:
    """``path``'s JSON, or None when it is missing or unreadable."""
    import json  # noqa: PLC0415

    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data: Any) -> None:
    """Write ``data`` to ``path`` as JSON, atomically. Never raises."""
    import json  # noqa: PLC0415

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
    except OSError:
        _logger.warning("agent: writing %s failed", path, exc_info=True)


def _record_closed(arm: str, gap: float) -> None:
    """Keep a close of ``arm``'s jaws that stopped ``gap`` (m) apart, when
    it could have been on nothing (:data:`GRIP_CLOSED_PATH`)."""
    if not (0.0 <= gap <= EMPTY_MAX_M):
        return
    data = _read_json(GRIP_CLOSED_PATH)
    data = data if isinstance(data, dict) else {}
    kept = [float(v) for v in data.get(arm) or [] if isinstance(v, (int, float))]
    data[arm] = (kept + [round(float(gap), 5)])[-GRIP_CLOSED_KEPT:]
    _write_json(GRIP_CLOSED_PATH, data)


def _closed_readings() -> list[float]:
    """Both arms' kept closes on nothing (m)."""
    data = _read_json(GRIP_CLOSED_PATH)
    kept = data if isinstance(data, dict) else {}
    return [
        float(v)
        for arm in ("left", "right")
        for v in kept.get(arm) or []
        if isinstance(v, (int, float))
    ]


def _write_pickle(path: Path, snapshot: dict[str, Any]) -> bool:
    """Write ``snapshot`` to ``path`` (a pickle). Never raises."""
    import pickle  # noqa: PLC0415

    try:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(snapshot, f)
        tmp.replace(path)
        return True
    except Exception:  # noqa: BLE001 - a snapshot never stops the agent
        _logger.warning("agent: keeping a move failed", exc_info=True)
        return False


def _keep(folder: Path, kept: int, arm: str, snapshot: dict[str, Any]) -> Path | None:
    """Write ``snapshot`` into ``folder`` (a pickle named by the time and
    ``arm``), keeping the newest ``kept`` there. Never raises."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for old in sorted(folder.glob("*.pkl"))[: -kept + 1]:
            old.unlink(missing_ok=True)
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(now * 1000) % 1000:03d}"
        path = folder / f"{stamp}-{arm}.pkl"
    except Exception:  # noqa: BLE001 - a snapshot never stops the agent
        _logger.warning("agent: keeping a move failed", exc_info=True)
        return None
    return path if _write_pickle(path, snapshot) else None
