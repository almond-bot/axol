"""A tool or part in a gripper: where its end is, and what keeps clear of it.

A soldering iron, a probe or a wire held in the jaws has its own end, and that
is what has to be at a taught point. :class:`HeldTool` keeps where the end is
in the gripper's tip frame, how sure that is, and how the tool was held then.

**Measuring it.** :func:`pivot` works it out from touching one fixed spot with
the end from at least three different directions: the spot stays, the gripper
turns round it, and only one place in the gripper fits. Or the arm's own wrist
camera sees the end (:func:`by_camera`), less exactly.

**A grip can slip.** The wrist camera rides on the gripper, so a tool that
hasn't slipped is in the same place of its image every time. :func:`slip`
finds how far it moved there, from a look kept when the tool was measured. It
is taken from one joint pose, so the background is the same too. A slip along
the camera's line of sight can't be seen: :data:`UNSEEN_SHARE` of the slip that is
seen is added to the uncertainty for it, and the jaws' opening is compared.

**Hot or sharp.** A tool declared ``hot`` or ``sharp`` has a keep-out round
its end: :func:`keep_out_check` looks at every planned move of that arm before it starts
(``JogController.path_check``) and refuses one that brings the end near the
robot's body, the other arm or anything in the 3D scene, except within
:data:`WORK_M` of the point it works at. It doesn't watch the page's jog
buttons, the headset or the visual servo: those have no path to look at.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from ..kinematics.arm_ik import Obstacles, capsule_gaps, exp_rotation
from . import repeat
from .locate import Look
from .robot import AgentError

_logger = logging.getLogger(__name__)

HAZARDS = ("hot", "sharp")
# How far the end of one stays from everything, unless said otherwise (m), and
# the most that can be said.
KEEP_OUT_M = {"hot": 0.04, "sharp": 0.03}
KEEP_OUT_MOST_M = 0.15
# What is this near the point it works at (m) may come near its end there.
WORK_M = 0.12
# What the 3D scene shows this near the tool where a move starts (m) is taken
# for the tool itself, as it is for the arms (OBSTACLE_SELF_M).
OWN_M = 0.05
# A pivot needs touches this many degrees apart, and the end this well (mm).
PIVOT_MIN = 3
PIVOT_SPREAD_DEG = 20.0
PIVOT_GOOD_MM = 2.5
# The end, seen by the arm's own camera (mm, one standard deviation).
SEEN_MM = 1.5
# The furthest an end may be from the fingertips (m).
REACH_MOST_M = 0.35
# A slip under this (mm, degrees) is none: the camera's own noise. Over SLIP_MOST_MM or SLIP_MOST_DEG the tool
# is measured again instead of corrected.
SLIP_MM, SLIP_DEG = 0.5, 1.0
# The fewest pixels with the tool's depth for the comparison to keep to them.
TOOL_PX = 150
SLIP_MOST_MM = 4.0
SLIP_MOST_DEG = 8.0
# What a slip along the line of sight may be, as a share of the one seen.
UNSEEN_SHARE = 0.6
# The jaws' opening changed by more than this share of their stroke: another
# grip.
OPENING_MOVED = 0.03
# Half the width of the image strip round the tool that is compared (m).
STRIP_M = 0.010
# The tool is within this of the middle of its ends' distance to the camera (m).
DEEP_M = 0.035
# A path is looked at this often (rad).
CHECK_RAD = 0.03


@dataclass
class HeldTool:
    """A tool in a gripper (see the module docs). Lengths are metres in the
    gripper's tip frame: x the way the jaws close, z back to the wrist."""

    name: str
    arm: str
    end: list[float]
    """Where its end is."""
    grip: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Where the jaws hold it."""
    sigma_mm: float = SEEN_MM
    how: str = "touch"
    hazard: str | None = None
    keep_out: float = 0.0
    opening: float | None = None
    look: str | None = None
    """The file with how it looked in the gripper."""
    look_q: list[float] | None = None
    """The arm's joints at that look."""
    touches: list[list[list[float]]] = field(default_factory=list)
    """The gripper's poses at each touch of the fixed spot so far."""
    measured: float = 0.0

    @property
    def reach(self) -> float:
        """How far its end is past the gripper's tip (m)."""
        return max(0.0, -float(self.end[2]))


class Tools:
    """The measured tools, in ``path`` (JSON)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def all(self) -> list[HeldTool]:
        with self._lock:
            try:
                data = json.loads(self.path.read_text())
            except (OSError, ValueError):
                return []
        known = {f.name for f in fields(HeldTool)}
        out = []
        for d in data if isinstance(data, list) else []:
            try:
                out.append(HeldTool(**{k: v for k, v in d.items() if k in known}))
            except (TypeError, AttributeError):
                continue
        return out

    def find(self, name: str) -> HeldTool | None:
        key = " ".join(str(name).lower().split())
        for t in self.all():
            if " ".join(t.name.lower().split()) == key:
                return t
        return None

    def get(self, name: str) -> HeldTool:
        tool = self.find(name)
        if tool is None:
            names = ", ".join(t.name for t in self.all()) or "none yet"
            raise AgentError(
                f"No tool called {name!r} is measured. Tools: {names}. Measure it "
                "with measure_tool first."
            )
        return tool

    def put(self, tool: HeldTool) -> None:
        with self._lock:
            rest = [t for t in self.all() if t.name.lower() != tool.name.lower()]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.tmp")
            tmp.write_text(json.dumps([asdict(t) for t in [*rest, tool]], indent=1))
            os.replace(tmp, self.path)


# -- measuring the end ------------------------------------------------------------------


def pivot(tips: list[Any]) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """The end's place in the tip frame from the gripper's poses (4x4) while it
    touched one spot: it, the spot, how far the touches disagree (mm) and the
    end's 3x3 covariance."""
    poses = [np.asarray(T, np.float64) for T in tips]
    if len(poses) < PIVOT_MIN:
        raise AgentError(
            f"Touch the same spot from at least {PIVOT_MIN} directions "
            f"({len(poses)} so far)."
        )
    spread = max(
        repeat.apart(a, b)[1] for i, a in enumerate(poses) for b in poses[i + 1 :]
    )
    if spread < PIVOT_SPREAD_DEG:
        raise AgentError(
            f"The touches are all from within {spread:.0f} degrees. Turn the "
            f"gripper at least {PIVOT_SPREAD_DEG:.0f} degrees between two of them."
        )
    A = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in poses])
    b = -np.concatenate([T[:3, 3] for T in poses])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    off = (A @ x - b).reshape(-1, 3)
    free = max(3, 3 * len(poses) - 6)
    sigma2 = max(float((off**2).sum()) / free, (repeat.SAME_WAY_MM * 1e-3) ** 2 / 3)
    cov = sigma2 * np.linalg.pinv(A.T @ A)[:3, :3]
    worst = float(np.linalg.norm(off, axis=1).max()) * 1000.0
    if worst > 4.0:
        raise AgentError(
            f"One of the touches is {worst:.1f} mm off the others. The tool may "
            "have slipped. Start over and touch the same spot lightly."
        )
    if math.sqrt(float(np.trace(cov))) * 1000.0 > PIVOT_GOOD_MM:
        raise AgentError(
            "The touches don't fix the tool's end well enough. Touch once more from "
            "another side, with the gripper turned about another axis."
        )
    return x[:3], x[3:], worst, cov


def by_camera(look: Look, x: float, y: float, length: float | None) -> np.ndarray:
    """The end's place in the tip frame from its pixel (of the depth image) in
    the arm's own camera: by the depth there, or ``length`` (m) past the tip."""
    fx, fy, cx, cy = look.K
    ray = np.array([(x - cx) / fx, (y - cy) / fy, 1.0])
    T = np.linalg.inv(look.T_tip) @ look.T
    origin, way = T[:3, 3], T[:3, :3] @ ray
    if length is not None:
        if abs(way[2]) < 1e-3:
            raise AgentError("The camera looks across the tool there. Touch a spot.")
        at = origin + way * ((-length - origin[2]) / way[2])
    else:
        c, r = int(round(x)), int(round(y))
        z = look.depth[max(0, r - 2) : r + 3, max(0, c - 2) : c + 3]
        z = z[np.isfinite(z)]
        # The end is what is nearest there; behind it is the background.
        if not len(z):
            raise AgentError(
                "The camera has no depth on the tool's end (thin and shiny things "
                "have none). Give length_mm, how far it sticks out past the "
                "fingertips, or touch a fixed spot with it from three directions."
            )
        at = origin + way * float(np.percentile(z, 20))
    if not -REACH_MOST_M < at[2] < 0.02 or math.hypot(at[0], at[1]) > 0.15:
        raise AgentError(
            "That pixel isn't on something the gripper holds. Give the pixel of the "
            "tool's end."
        )
    return at


# -- has it slipped ----------------------------------------------------------------------


def _on_image(look: Look, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tip-frame ``points`` as pixels of ``look``'s image, and their depth."""
    T = np.linalg.inv(look.T) @ look.T_tip
    cam = np.asarray(points, np.float64).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    fx, fy, cx, cy = look.K
    z = np.maximum(cam[:, 2], 1e-3)
    px = np.column_stack([fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy])
    return (px + 0.5) * look.zoom - 0.5, cam[:, 2]


@dataclass
class Slip:
    S: np.ndarray
    """How the tool moved in the gripper (4x4, tip frame)."""
    mm: float
    """At its end, across the camera's line of sight."""
    deg: float
    sigma_mm: float
    """What that leaves unsure."""

    @property
    def none(self) -> bool:
        return self.mm < SLIP_MM and self.deg < SLIP_DEG


def slip(tool: HeldTool, was: Look, now: Look) -> Slip:
    """How ``tool`` moved in the gripper from ``was`` to ``now``, by where it is
    in the wrist camera's image. Raises when it moved too far to correct, or
    isn't seen."""
    import cv2  # noqa: PLC0415

    ends, depth = _on_image(was, np.array([tool.grip, tool.end]))
    if min(depth) < 0.03:
        raise AgentError("The wrist camera can't see that tool in the gripper.")
    f = float(was.K[0]) * was.zoom
    half = max(8.0, STRIP_M * f / float(depth[1]))
    h, w = was.gray.shape
    strip = np.zeros((h, w), np.uint8)
    a, b = ends
    # The outer part of the tool: the fingers hide the rest.
    a = a + (b - a) * 0.35
    cv2.line(strip, tuple(np.int32(a)), tuple(np.int32(b)), 255, int(2 * half))
    most = int(SLIP_MOST_MM / 1000.0 * f / float(depth[1])) + 4
    x0, y0 = np.maximum(np.minimum(a, b) - half, most + 1).astype(int)
    x1, y1 = np.minimum(np.maximum(a, b) + half, [w - most - 2, h - most - 2]).astype(
        int
    )
    if x1 - x0 < 12 or y1 - y0 < 12:
        raise AgentError(
            "The tool's end isn't in the wrist camera's image, so a slip can't be "
            "seen. Measure it again by touching before you use it."
        )
    # Only what is as near as the tool: what is behind it stays where it is.
    z = cv2.resize(
        was.depth.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
    )
    near = np.isfinite(z) & (np.abs(z - float(np.mean(depth))) < DEEP_M)
    near = cv2.dilate(near.astype(np.uint8), np.ones((5, 5), np.uint8))
    if int(((near > 0) & (strip > 0)).sum()) >= TOOL_PX:
        strip[near == 0] = 0
    blur = lambda g: cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)  # noqa: E731
    ref, cur = blur(was.gray), blur(now.gray)
    patch = ref[y0:y1, x0:x1]
    mask = strip[y0:y1, x0:x1]
    area = cur[y0 - most : y1 + most, x0 - most : x1 + most]
    score = cv2.matchTemplate(area, patch, cv2.TM_SQDIFF, mask=mask)
    _, _, best, _ = cv2.minMaxLoc(score)
    shift = np.array(best, np.float64) - most
    # To fractions of a pixel, with the tool's turn: from where it is now into
    # the kept look, whose strip says which pixels are the tool.
    sx, sy = (int(v) for v in shift)
    there = cur[y0 + sy : y1 + sy, x0 + sx : x1 + sx]
    back = np.eye(2, 3, dtype=np.float32)
    try:
        fit, back = cv2.findTransformECC(
            there, patch, back, cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6),
            mask, 1,
        )  # fmt: skip
    except cv2.error:
        fit = 0.0
    if fit < 0.6:
        raise AgentError(
            "The tool doesn't look as it did when it was measured. It slipped far, "
            "was changed or is hidden. Look at the wrist image, then measure the "
            "tool again."
        )
    warp = np.linalg.inv(np.vstack([np.asarray(back, np.float64), [0.0, 0.0, 1.0]]))
    angle = math.atan2(warp[1, 0], warp[0, 0])
    end = b - [x0, y0]
    moved = (warp @ np.r_[end, 1.0])[:2] + shift - end
    z = float(depth[1])
    R_tip = was.T_tip[:3, :3].T @ was.T[:3, :3]
    shift_m = R_tip @ np.array([moved[0] * z / f, moved[1] * z / f, 0.0])
    mm, deg = float(np.linalg.norm(shift_m)) * 1000.0, abs(math.degrees(angle))
    if mm > SLIP_MOST_MM or deg > SLIP_MOST_DEG:
        raise AgentError(
            f"The tool slipped by {mm:.1f} mm and {deg:.0f} degrees. Seat it again "
            "and measure it with measure_tool."
        )
    turn = exp_rotation(R_tip[:, 2] * angle)
    tip = np.asarray(tool.end)
    S = repeat.pose(tip + shift_m - turn @ tip, turn)
    sigma = math.hypot(0.1, UNSEEN_SHARE * mm)
    return Slip(S, mm, deg, sigma)


# -- hot and sharp -------------------------------------------------------------------------


def keep_out_check(
    kin: Any,
    tools: list[HeldTool],
    scene: Any,
    work: dict[str, np.ndarray],
    arm: str,
    trajectory: Any,
) -> str | None:
    """Why a planned move must not run: it brings the end of a hot or sharp tool
    one of the arms holds near the body, the other arm or something in ``scene``
    (torso-frame :class:`Obstacles` or None). ``work`` is where each arm's tool
    works now (torso frame). One that starts nearer may leave."""
    q = np.asarray(trajectory, np.float64).reshape(-1, 14)
    if not len(q):
        return None
    moved = np.r_[0.0, np.cumsum(np.abs(np.diff(q, axis=0)).max(axis=1))]
    marks = np.floor(moved / CHECK_RAD)
    picks = np.unique(np.r_[0, np.flatnonzero(np.diff(marks) > 0) + 1, len(q) - 1])
    for tool in tools:
        if not tool.hazard or tool.keep_out <= 0.0:
            continue
        own = repeat.span(tool.arm)
        other = "right" if tool.arm == "left" else "left"
        ends, gaps = [], []
        for row in q[picks]:
            T = repeat.pose(*kin.frames(row[own], tool.arm).tip)
            end = T[:3, :3] @ np.asarray(tool.end) + T[:3, 3]
            ends.append(end)
            a, b, radius, _ = kin.capsules(row[repeat.span(other)], other)
            gaps.append(float(capsule_gaps(end[None], a, b, radius)[0]))
        points = np.array(ends)
        what = f"the end of the {tool.hazard} {tool.name}"
        room = f"{tool.keep_out * 100:g} cm"
        near = np.array(gaps) < tool.keep_out
        if _comes_near(near):
            return f"That move brings {what} within {room} of the {other} arm."
        if arm not in (tool.arm, "both"):
            continue
        hits = kin.body_hits(Obstacles(points, radius=0.0), within=tool.keep_out)
        near = np.zeros(len(points), bool)
        near[hits] = True
        if _comes_near(near):
            return f"That move brings {what} within {room} of the robot's body."
        if scene is None or not len(scene):
            continue
        near = np.zeros(len(points), bool)
        # The cameras see the tool itself: what lies along it where the move
        # starts is its own picture in the scene.
        T = repeat.pose(*kin.frames(q[0, own], tool.arm).tip)
        a, b = (T[:3, :3] @ np.asarray(v) + T[:3, 3] for v in (tool.grip, tool.end))
        scene = scene.subset(
            capsule_gaps(scene.points, a[None], b[None], np.array([OWN_M])) > 0.0
        )
        for k, found in enumerate(
            scene.tree.query_ball_point(points, tool.keep_out + scene.radius)
        ):
            if found and tool.arm in work:
                there = scene.points[found]
                spots = np.asarray(work[tool.arm], np.float64).reshape(-1, 3)
                gap = np.linalg.norm(there[:, None] - spots[None], axis=2).min(1)
                near[k] = bool((gap > WORK_M).any())
            else:
                near[k] = bool(found)
        if _comes_near(near):
            where = _first_near(points, near, scene)
            return (
                f"That move brings {what} within {room} of something in the 3D scene "
                f"at {where}. "
                "Go another way, or ask the operator to clear it. To bring it to what "
                "it works at the first time, come closer with nudge."
            )
    return None


def _first_near(points: np.ndarray, near: np.ndarray, scene: Any) -> str:
    """Where in the torso frame a path first comes near something, in cm."""
    k = int(np.flatnonzero(near)[0])
    _, i = scene.tree.query(points[k])
    return ", ".join(f"{v * 100:.0f}" for v in scene.points[int(i)]) + " cm"


def _comes_near(near: np.ndarray) -> bool:
    """Whether a path comes near, other than by leaving where it starts."""
    if not near.any():
        return False
    clear = np.flatnonzero(~near)
    return not near[0] or (len(clear) > 0 and bool(near[clear[0] :].any()))


def now() -> float:
    return round(time.time(), 1)
