"""The calibration procedure on Axol: both recordings, made with the robot.

The session records like Collect data, with the same cameras, image mode,
encoder and recorder (MCAP, every camera, the head camera's IMU, the joints),
so the calibration sees exactly the images episodes get. Each recording:

0. **Before the first move.** The operator lays the board on the table and
   the head camera measures the table with the arms at rest. The arms then
   float in gravity comp and the operator lifts them above the table by
   hand: the arms never cross the table's height on their own, because the
   tool knows the table's height but not where its edges are.
1. **Head phase.** Both arms go to a raised pose. The operator moves the
   board slowly in front of the head camera, pausing at each spot; the tool
   counts distinct poses, tilted views and image coverage (in each eye) as
   they come and says when there are enough.
2. **Table phases.** The operator lays the board flat on the table. The tool
   finds it with the head camera, checks the board's size with the head
   camera's two eyes, generates wrist camera poses around it and
   moves each arm through them, pausing at each (the other arm stays raised).
   The tool finds the board in the wrist camera's image at each pose; when
   a recording's last placement leaves a wrist camera short of 12 image
   cells or 4 quadrants, it adds poses aimed at the cells still missing.

3. **Wall phase** (the wall step, ``RobotPlan.wall``). The operator tapes
   the board flat on a wall or the front of a shelf in front of the robot.
   The head camera finds it, or else a wrist camera turned to look ahead
   from the raised pose. Each arm then moves its wrist camera through poses
   that face the board, reaching forward, as in a table phase. The wall's
   plane joins the clearance for the rest of the run. A board lower than
   the table top means the table is out of the way: the operator says so,
   and the arms may go below the table's height in front of the board.

Recording A uses two board placements on the table, Recording B one, and
each one more on the wall with the wall step. At the end the arms float
again and the operator lowers them before they turn off. Then
:mod:`.procedure` fits A, locks it, checks B and writes the package.

Safety. Every move is a straight line in joint space, so the path checked is
the path played. Before it starts, every point of it is checked against the
table and the robot's body (:mod:`.clearance`): arm surfaces 10 cm over the
table, the tool point 6 cm, 10 cm from the head and its camera, 5 cm from the
rest of the body. Between views the arm goes up, across and down
(:func:`.poses.route`), and each arm's whole tour is planned before it
moves. While a move plays, a contact watchdog (joint torque above the
gravity model) stops it. A contact, a refused move, or any error stops the
run with the arms floating until the operator lowers them and presses
**Turn off arms**. A Stop from the control panel (SIGINT; the panel allows
15 s) floats the arms for a few seconds, then turns them off.

Each step the operator takes is asked for in the terminal (press Enter), or
with ``web_prompts`` as a ``[prompt]`` line the control panel shows with a
button (see :mod:`almond_axol.cli.web_prompt`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .board import Board, Detection
from .clearance import Clearance
from .optics import Lens
from .poses import (
    GRID,
    Coverage,
    board_corners,
    distinct,
    look_at,
    path_margin,
    route,
    tilted_views,
    upright_deg,
    upright_hint,
    wrist_poses,
)
from .recording import Phase, phases_json
from .stance import STANCE_KEY, read_lidar
from .stance import describe as describe_stance
from .stance import to_metadata as stance_metadata

_logger = logging.getLogger(__name__)
_SIDES = ("left", "right")
# Every calibration records the cameras' full image, whatever size episodes
# are saved at. Where a camera sits doesn't depend on it, and at SVGA the head
# camera can't read the board's 22 mm markers on the table: a simulated run at
# SVGA never linked the head camera or measured either arm.
RECORD_RESOLUTION = "HD1200"
# How far the board's size measured by the head camera's two eyes may be from
# its settings. A board of another size puts the board, and the table under
# it, at the wrong distance, so the arms would aim at the wrong place.
_SIZE_TOLERANCE = 0.03
# Up to this far off, the operator can keep the board's settings after
# checking the board with a ruler (a head camera that measures a few percent
# off). Further off, the run stops: the wrong board is picked.
_SIZE_KEEP_LIMIT = 0.10
# Corners both eyes must see for one size measurement, and the measurements
# the check takes (their median is used).
_SIZE_MIN_CORNERS = 12
_SIZE_SAMPLES = 3
_SIZE_TRIES = 10


# Where in the head camera's image the board still needs to go, as the
# operator holding it sees it: they stand in front of the robot, facing it, so
# the image's left (the robot's left) is their right, and the top of the image
# is higher. Keyed by ``(right half, bottom half)`` of the image.
_HEAD_PLACES = {
    (False, False): "higher on your right",
    (True, False): "higher on your left",
    (False, True): "lower on your right",
    (True, True): "lower on your left",
}
_HEAD_CELLS = 12
_HEAD_TILTS = 4
# How far the calibration's poses keep each joint from its end stops (rad).
# Wrist 2 and wrist 3 have stops that aren't laser-aligned, and the joint
# frame assumes the far stop is exactly 180 degrees from the one the joint was
# zeroed at, so a stop can sit several degrees inside the nominal limit. A
# 5 degree margin (the range of motion test's) drove one robot's wrist 3 into
# its stop mid-calibration (6.3 Nm, the contact watchdog tripped); 15 degrees
# matches the stop placement error the zeroing code allows for
# (``_STOP_SIDE_RANGE_SLACK_RAD``). The views don't need the wrists' extremes.
_STOP_MARGIN_RAD = math.radians(2.0)
_WRIST_STOP_MARGIN_RAD = math.radians(15.0)


def kept_from_stops(kin: Any) -> Any:
    """A copy of the arm kinematics whose joint limits (which every pose it
    solves stays within: views, waypoints, the raised pose) are the robot's
    own where those are tighter than the URDF's, less a margin from each end
    stop. Kinematics without limits come back as they are."""
    import copy

    from ..constants import ARM_JOINTS, Joint
    from ..robot.axol import arm_limits

    if not isinstance(getattr(kin, "limits", None), dict):
        return kin
    wrists = (Joint.WRIST_2, Joint.WRIST_3)
    out = copy.copy(kin)
    out.limits = {}
    for side, limits in kin.limits.items():
        narrowed = np.array(limits, dtype=float)
        for i, joint in enumerate(ARM_JOINTS[: len(narrowed)]):
            lo, hi = arm_limits(joint, is_left=side == "left")
            margin = _WRIST_STOP_MARGIN_RAD if joint in wrists else _STOP_MARGIN_RAD
            narrowed[i, 0] = max(narrowed[i, 0], lo) + margin
            narrowed[i, 1] = min(narrowed[i, 1], hi) - margin
        out.limits[side] = narrowed
    return out


# How many times a table phase asks for the board to be moved when an arm
# reaches too few views around it, before it goes on with what it has.
_BOARD_MOVES = 2


def _enough_views(count: int) -> int:
    """The fewest views an arm must reach around a board, of ``count`` asked
    for, before the operator is asked to move it."""
    return max(1, count // 2)


def _move_board_text(short: dict[str, int], count: int) -> str:
    """What the operator reads when an arm reaches too few views."""
    (first, n), *rest = sorted(short.items())
    reach = f"The {first} arm can reach only {n}"
    reach += "".join(f" and the {side} arm only {m}" for side, m in rest)
    return (
        f"{reach} of the {count} views around the board here. Move the board to "
        "the middle of the table, straight in front of the robot, where both "
        "arms reach it. Then press Continue."
    )


def _move_wall_text(short: dict[str, int], count: int) -> str:
    """What the operator reads when an arm reaches too few views in front of
    the board on the wall."""
    (first, n), *rest = sorted(short.items())
    reach = f"The {first} arm can reach only {n}"
    reach += "".join(f" and the {side} arm only {m}" for side, m in rest)
    return (
        f"{reach} of the {count} views in front of the board here. Tape the "
        "board closer to the robot, straight in front of it, where both arms "
        "reach it. Then press Continue."
    )


# A board on a wall stands within this many degrees of upright.
WALL_UPRIGHT_DEG = 20.0
# Nearest (m, ahead of root's z axis) the board on the wall may be: the arms
# need room in front of it.
WALL_NEAREST_M = 0.45
# A board on the wall whose lowest corner is less than this (m) above the
# table top asks for it higher or for the table out of the way: reaching
# forward that low, the elbows come down near the table.
WALL_ABOVE_TABLE_M = 0.15
# With the table out of the way, the arms keep this far (m) above the board's
# lowest corner in front of the wall.
WALL_BELOW_M = 0.10
# The board found again within this (m) of where it was has not moved.
_SAME_PLACE_M = 0.05
# Where a wrist camera looks for the board on the wall when the head camera
# can't see it: from where the raised pose holds it, turned to look ahead and
# down by these angles (degrees), the first the arm reaches clear.
_LOOK_DOWN_DEG = (15.0, 30.0, 0.0)


def _plural(n: int, word: str) -> str:
    return f"{n} more {word}{'' if n == 1 else 's'}"


def head_enough(spots: int, wanted: int, tilted: int, covs: list[Coverage]) -> bool:
    """Whether the head camera has the views it needs, in each eye."""
    return (
        spots >= wanted
        and tilted >= _HEAD_TILTS
        and all(len(c.cells) >= _HEAD_CELLS and c.quadrants == 4 for c in covs)
    )


def head_targets(covs: list[Coverage]) -> list[tuple[bool, bool]]:
    """The (at most two) quarters of the head camera's image the board still
    needs to go to, most missing first, as ``(right half, bottom half)``.
    Only eyes short of cells or quarters count."""
    half = GRID // 2
    missing: dict[tuple[bool, bool], int] = {}
    for cov in covs:
        if len(cov.cells) >= _HEAD_CELLS and cov.quadrants == 4:
            continue
        for cu in range(GRID):
            for cv in range(GRID):
                if (cu, cv) not in cov.cells:
                    key = (cu >= half, cv >= half)
                    missing[key] = missing.get(key, 0) + 1
    return sorted(missing, key=lambda k: -missing[k])[:2]


def head_progress(spots: int, wanted: int, tilted: int, covs: list[Coverage]) -> str:
    """The head camera's progress and what it still needs, as the operator
    holding the board would do it."""
    needs: list[str] = []
    if spots < wanted:
        needs.append(f"Hold the board still at {_plural(wanted - spots, 'spot')}.")
    if tilted < _HEAD_TILTS:
        needs.append(
            f"Tilt it toward the camera from {_plural(_HEAD_TILTS - tilted, 'side')}."
        )
    worst = head_targets(covs)
    if len(worst) == 2 and worst[0][0] == worst[1][0]:
        # Both quarters on one side: "higher and lower on your left".
        side = _HEAD_PLACES[worst[0]].split(" on ", 1)[1]
        needs.append(f"Hold it higher and lower on {side}.")
    elif worst:
        needs.append(f"Hold it {' and '.join(_HEAD_PLACES[k] for k in worst)}.")
    # More spots than wanted still count toward coverage and tilts, but the
    # count stops at what is wanted ("21 of 14" reads as a mistake).
    return " ".join([f"Head camera: {min(spots, wanted)} of {wanted} spots.", *needs])


def board_outline(pixels: np.ndarray, width: int, height: int) -> list[list[float]]:
    """The outline of the board corners seen in an image, as a few points
    in image fractions (0 to 1, x right, y down)."""
    import cv2

    if len(pixels) < 3:
        return []
    hull = cv2.convexHull(np.asarray(pixels, dtype=np.float32).reshape(-1, 1, 2))
    simple = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True)
    scale = np.array([width, height], dtype=np.float64)
    points = np.clip(simple.reshape(-1, 2) / scale, 0.0, 1.0)
    return [[round(float(u), 3), round(float(v), 3)] for u, v in points]


def head_guide(
    spots: int,
    wanted: int,
    tilted: int,
    covs: list[Coverage],
    board: list[list[float]] | None,
) -> dict[str, Any]:
    """What the control panel draws for the head camera step: the image
    grid with how many eyes saw each cell (rows top to bottom, columns left
    to right in the image), the quarters still needed, where the board is
    now (``board``, image fractions; ``None``: not seen), and the counts."""
    width, height = covs[0].width, covs[0].height
    cells = [
        [sum((cu, cv) in cov.cells for cov in covs) for cu in range(GRID)]
        for cv in range(GRID)
    ]
    return {
        "kind": "head",
        "aspect": round(width / height, 4),
        "grid": GRID,
        "eyes": len(covs),
        "cells": cells,
        "targets": [[int(r), int(b)] for r, b in head_targets(covs)],
        "board": board,
        "spots": [min(spots, wanted), wanted],
        "tilts": [min(tilted, _HEAD_TILTS), _HEAD_TILTS],
    }


class StopRun(RuntimeError):
    """The run stops. ``prompt`` is what the operator reads while the arms
    float; the message is the run's last line."""

    def __init__(self, message: str, prompt: str) -> None:
        super().__init__(message)
        self.prompt = prompt


def _jelly_wheels() -> Any:
    """This robot's Jelly wheels config, or ``None`` (see :mod:`jelly_hold`)."""
    from ..robot.jelly_hold import wheels_config

    return wheels_config()


@contextlib.asynccontextmanager
async def _parked_jelly(say: Callable[[str], None]):
    """Hold Jelly's wheels in place for the run, when this robot is on Jelly.

    With no Jelly driver the base can roll while the arms swing, which moves
    the board relative to the cameras between views.
    """
    from ..robot.jelly_hold import WheelsNotStarted, held_wheels

    try:
        async with held_wheels(say, _jelly_wheels()):
            yield
    except WheelsNotStarted as exc:
        raise StopRun(
            f"Jelly's wheels didn't start ({exc}). Nothing was saved.",
            "Jelly's wheels didn't start, so Jelly could roll during calibration. "
            "Check that Jelly is on, then run Calibrate cameras again.",
        ) from exc


class BoardSizeError(StopRun):
    """The board on the table doesn't match the board's settings."""


class ArmContact(StopRun):
    """A move pushed against something: the contact watchdog tripped."""


class UnsafeMove(StopRun):
    """A planned move would bring an arm too close to the table."""


class RecordingFailed(StopRun):
    """The recorder stopped saving camera video during a recording."""

    def __init__(self, label: str, error: str) -> None:
        super().__init__(
            f"Recording {label} failed: {error}",
            "The recording stopped: the robot couldn't save the camera video "
            "fast enough. The arms float now. Lower them to the rest pose by "
            "hand, then press Turn off arms. Then start the run again.",
        )


def _joint_label(joint: str) -> str:
    """``"left ELBOW"`` as ``"left arm (elbow)"``."""
    side, _, name = joint.partition(" ")
    return f"{side} arm ({name.lower().replace('_', ' ')})"


def measured_scale(
    left: Lens,
    right: Lens,
    stereo: np.ndarray,
    board: Board,
    seen_left: Detection,
    seen_right: Detection,
) -> float | None:
    """The board's real size over its size in ``board``, from the corners
    both eyes of a stereo camera see (``None``: too few seen by both).

    ``stereo`` is the right eye's optical frame in the left eye's (the
    factory calibration). Each corner is placed where its two rays pass
    closest; the spread of those points over the spread of the same corners
    on ``board`` is the scale.
    """
    common, il, ir = np.intersect1d(seen_left.ids, seen_right.ids, return_indices=True)
    if len(common) < _SIZE_MIN_CORNERS:
        return None
    a = left.rays(seen_left.pixels[il])
    b = right.rays(seen_right.pixels[ir]) @ stereo[:3, :3].T
    origin = stereo[:3, 3]
    ab = np.sum(a * b, axis=1)
    ao, bo = a @ origin, b @ origin
    denom = 1.0 - ab**2
    if np.any(denom < 1e-12):
        return None
    s = (ao - ab * bo) / denom
    t = (ab * ao - bo) / denom
    points = 0.5 * (s[:, None] * a + origin + t[:, None] * b)
    model = board.points[common]

    def spread(p: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1))))

    size = spread(model)
    return spread(points) / size if size > 0 else None


_GRIP_OPEN = 1.0


@dataclass
class RobotPlan:
    """How much each recording captures, and how the arms move."""

    head_a: int = 24
    head_b: int = 14
    wrist_a: int = 11  # per arm per placement (two placements)
    wrist_b: int = 16  # per arm (one placement)
    # Most poses added per arm when a recording's wrist coverage is short.
    top_up: int = 6
    speed: float = 0.4  # rad/s, the fastest joint
    # How long an arm holds each view (s), so it settles before the frame
    # that counts (see recording._PICK_BEFORE_END_S).
    hold_s: float = 1.0
    rate_hz: float = 250.0
    # Table top in root; None: measured with the head camera before the
    # first move.
    table_z: float | None = None
    # A joint torque above the gravity model past ``contact_threshold`` for
    # ``contact_s`` stops a move. Tighter than teleop's return to rest (6 for
    # 0.15 s): on Axol on Ox Cart the calibration's moves peaked at 4.0, and
    # an arm that brushed the head camera passed 6 on one joint after
    # another without staying there. The arms float with teleop's
    # ``float_kd`` damping (VRTeleopConfig.reset_gravity_comp_kd), refreshed
    # at ``float_hz`` (its frequency).
    contact_threshold: float = 5.0
    contact_s: float = 0.05
    float_kd: float = 0.25
    float_hz: float = 120.0
    # After a Stop, how long the arms float before they turn off. The panel
    # allows 15 s for the whole stop.
    stop_float_s: float = 8.0
    # Longest the head phase waits for enough views (s); the checks then say
    # what is missing.
    head_timeout_s: float = 300.0
    # The wall step: after the table, each recording adds one placement of
    # the board taped on a wall in front of the robot, with this many wrist
    # poses per arm.
    wall: bool = False
    wall_a: int = 12
    wall_b: int = 10


def smooth_path(
    start: np.ndarray, goal: np.ndarray, speed: float, rate_hz: float
) -> list[np.ndarray]:
    """Joint targets at ``rate_hz`` along the straight line from ``start`` to
    ``goal``, timed minimum-jerk so the fastest joint peaks at ``speed``
    (rad/s); at least 0.8 s."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(goal, dtype=np.float64)
    span = float(np.max(np.abs(b - a))) if a.size else 0.0
    # A minimum-jerk move's peak speed is 1.875 times its average.
    duration = max(0.8, 1.875 * span / speed)
    steps = max(2, int(np.ceil(duration * rate_hz)) + 1)
    tau = np.linspace(0.0, 1.0, steps)
    s = tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)
    return [np.asarray(a + si * (b - a), dtype=np.float32) for si in s]


class _Arms:
    """Moves the arms through joint targets, watched for contact."""

    def __init__(self, robot: Any, solver: Any, plan: RobotPlan) -> None:
        self.robot = robot
        self.solver = solver
        self.plan = plan
        self.q_last: np.ndarray | None = None

    def current(self) -> np.ndarray:
        q = np.zeros(self.solver.num_joints, dtype=np.float32)
        for side, idx in (
            ("left", self.solver.left_indices),
            ("right", self.solver.right_indices),
        ):
            arm = getattr(self.robot, side)
            if arm is not None:
                q[idx] = np.asarray(arm.positions, dtype=np.float32)[:7]
        return q

    def side_q(self, q: np.ndarray, side: str) -> np.ndarray:
        idx = self.solver.left_indices if side == "left" else self.solver.right_indices
        return np.asarray(q[idx], dtype=np.float64)

    async def _send(self, q: np.ndarray) -> None:
        left = np.append(q[self.solver.left_indices], _GRIP_OPEN).astype(np.float32)
        right = np.append(q[self.solver.right_indices], _GRIP_OPEN).astype(np.float32)
        await self.robot.motion_control(
            left=left if self.robot.left is not None else None,
            right=right if self.robot.right is not None else None,
        )

    def plan_to(self, targets: dict[str, np.ndarray]) -> list[np.ndarray]:
        """The trajectory that takes the named arms to their 7 joint targets
        (the others stay where they are): straight in joint space, so it is
        the path the clearance checks saw, with a smooth (minimum-jerk)
        start and stop and its fastest joint at ``plan.speed`` at most."""
        start = self.q_last if self.q_last is not None else self.current()
        goal = np.array(start, dtype=np.float64)
        for side, q in targets.items():
            idx = (
                self.solver.left_indices
                if side == "left"
                else self.solver.right_indices
            )
            goal[idx] = np.asarray(q, dtype=np.float64)
        return smooth_path(start, goal, self.plan.speed, self.plan.rate_hz)

    def _contact_detail(self, joint: str, residuals: Any, goal: np.ndarray) -> str:
        """Where the tripped joint was when it tripped: its measured angle,
        the target sent, the move's goal (degrees) and the signed residual.
        A joint pressed against an end stop reads short of a target near its
        limit; ``""`` when they can't be read."""
        from ..constants import ARM_JOINTS

        side, _, name = joint.partition(" ")
        try:
            i = [j.name for j in ARM_JOINTS].index(name)
            idx = (
                self.solver.left_indices
                if side == "left"
                else self.solver.right_indices
            )
            measured = float(np.asarray(getattr(self.robot, side).positions)[i])
            sent = float(np.asarray(self.q_last)[idx][i])
            final = float(np.asarray(goal)[idx][i])
            signed = float(np.asarray(residuals[_SIDES.index(side)])[i])
        except Exception:  # noqa: BLE001 - diagnostics only, never mask the stop
            return ""
        return (
            f": at {math.degrees(measured):+.1f} deg, target "
            f"{math.degrees(sent):+.1f} deg (move to "
            f"{math.degrees(final):+.1f} deg), residual {signed:+.1f}"
        )

    async def play(self, trajectory: list[np.ndarray], hold: float | None) -> None:
        """Send ``trajectory``, then hold its end for ``hold`` s, stopping at
        the first sustained contact.

        Raises:
            ArmContact: The contact watchdog tripped. The arms hold the last
                target sent; the caller lets them float.
        """
        from ..robot.control import ContactWatchdog

        watchdog = ContactWatchdog(self.plan.contact_threshold, self.plan.contact_s)
        dt = 1.0 / self.plan.rate_hz
        hold_steps = round(
            (self.plan.hold_s if hold is None else hold) * self.plan.rate_hz
        )
        peak, peak_joint = 0.0, ""
        for q in [*trajectory, *([trajectory[-1]] * hold_steps)]:
            began = time.monotonic()
            self.q_last = np.asarray(q, dtype=np.float32)
            await self._send(self.q_last)
            residuals = self.robot.torque_residuals()
            for side, r in zip(_SIDES, residuals, strict=True):
                if r is not None and len(r):
                    k = int(np.argmax(np.abs(r)))
                    if abs(float(r[k])) > peak:
                        peak, peak_joint = abs(float(r[k])), f"{side} {k}"
            tripped = watchdog.update(residuals)
            if tripped is not None:
                joint, value = tripped
                label = _joint_label(joint)
                _logger.warning(
                    "contact: %s torque residual %.1f (stops above %.1f)%s",
                    joint,
                    value,
                    self.plan.contact_threshold,
                    self._contact_detail(joint, residuals, trajectory[-1]),
                )
                raise ArmContact(
                    f"Stopped: the {label} hit something. Nothing was saved. "
                    "Clear the space around the arms, then run Calibrate "
                    "cameras again.",
                    prompt=f"The {label} pushed against something, so the arms "
                    "stopped.",
                )
            spent = time.monotonic() - began
            if spent < dt:
                await asyncio.sleep(dt - spent)
        _logger.info(
            "move done: peak torque residual %.1f on %s (stops above %.1f for %.2f s)",
            peak,
            peak_joint or "-",
            self.plan.contact_threshold,
            self.plan.contact_s,
        )

    async def hold_here(self) -> None:
        """Hold the arms where they are, after they floated."""
        self.robot.reset_command_state()
        self.q_last = self.current()
        await self._send(self.q_last)


class _Camera:
    """One camera: frames from the relay, its factory lens."""

    def __init__(self, reader: Any, lens: Lens, board: Board) -> None:
        self.reader = reader
        self.lens = lens
        self.board = board
        self.last_pixels = np.zeros((0, 2))

    def _detect(self, max_age_ms: int) -> Any:
        import cv2

        try:
            frame = self.reader.read_latest(max_age_ms=max_age_ms)
        except Exception:  # noqa: BLE001 - no frame yet
            return None
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        detection = self.board.detect(gray)
        return detection if self.board.usable(detection) else None

    def board_pose(self) -> np.ndarray | None:
        """The board in the camera, from the newest frame (``None``: not seen)."""
        detection = self._detect(1000)
        if detection is None:
            return None
        self.last_pixels = detection.pixels
        return self.lens.board_pose(self.board.points[detection.ids], detection.pixels)

    def detection(self) -> Detection | None:
        """The board corners in a fresh frame (``None``: not seen)."""
        return self._detect(400)

    def board_pixels(self) -> np.ndarray:
        """The board corners in a fresh frame (none: not seen)."""
        detection = self.detection()
        return np.zeros((0, 2)) if detection is None else detection.pixels


# A waiting control panel step is printed again this often. Other output
# (the camera relay's warnings) can land after it, and the panel only shows
# the button while the step is the last line of the log.
_PROMPT_REPEAT_S = 5.0


async def _read_line(prompt: str = "") -> str:
    """One line from stdin (``""`` at end of input), read on a daemon thread.

    Not ``asyncio.to_thread``: a Stop (SIGINT) cancels the session while it
    waits here, and the default executor would then hold the exit until the
    read returns.
    """
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[str] = loop.create_future()

    def deliver(value: str | BaseException) -> None:
        if answer.done():
            return
        if isinstance(value, BaseException):
            answer.set_exception(value)
        else:
            answer.set_result(value)

    def read() -> None:
        try:
            if prompt:
                print(prompt, end="", flush=True)
            value: str | BaseException = sys.stdin.readline()
        except Exception as exc:  # noqa: BLE001 - handed to the waiting task
            value = exc
        loop.call_soon_threadsafe(deliver, value)

    threading.Thread(target=read, name="calibration-prompt", daemon=True).start()
    return await answer


async def _ask(prompt: str) -> str:
    """Wait for Enter in the terminal."""
    return await _read_line(prompt)


async def _ask_web(text: str, button: str) -> str:
    """Wait for the control panel's button, printing the step again while
    the operator works (a panel that opens the run later still finds it), and
    the answered marker once the answer is read."""
    from ..cli.web_prompt import PROMPT_DONE

    line = f"[prompt] {text} [button: {button}]"
    print(line, flush=True)
    answer = asyncio.ensure_future(_read_line())
    try:
        while True:
            done, _ = await asyncio.wait({answer}, timeout=_PROMPT_REPEAT_S)
            if done:
                print(PROMPT_DONE, flush=True)
                return answer.result()
            print(line, flush=True)
    finally:
        answer.cancel()


class RobotSession:
    """Records the two calibration recordings on the robot."""

    # The wall step's state, set by :meth:`_wall_phase`: the board on the
    # wall the arms keep clear of, the height they keep above in place of the
    # table while it is away, and whether the next table phase asks for the
    # table back.
    walls: list[np.ndarray] = []  # replaced, never changed in place
    floor_z: float | None = None
    _table_away: bool = False
    _clearance_key: tuple[float, tuple[int, ...]] | None = None

    def __init__(
        self,
        *,
        robot: Any,
        solver: Any,
        kin: Any,
        tree: Any,
        board: Board,
        relay: Any,
        recorder: Any,
        head: _Camera,
        wrist_lens: dict[str, Lens],
        plan: RobotPlan,
        work: Path,
        say: Callable[[str], None] = print,
        wrist: dict[str, Any] | None = None,
        head_right: _Camera | None = None,
        head_stereo: np.ndarray | None = None,
        web_prompts: bool = False,
    ) -> None:
        self.web_prompts = web_prompts
        self.wrist_lens = wrist_lens
        # The head camera's right eye (``board_pixels()``), when it's
        # recorded: the head views then fill both eyes' images.
        self.head_right = head_right
        # The right eye in the left eye (factory calibration): with the right
        # eye, it measures the board's size on the table.
        self.head_stereo = head_stereo
        self._size_unchecked_said = False
        # The board size check's result, saved with each recording: the
        # square size measured, the one set, and whether the operator kept the
        # setting although it didn't match.
        self.board_size: dict[str, Any] | None = None
        # A Stop's countdown ran (the arms floated before turning off).
        self._stop_floated = False
        # The panel's Stop arrived (SIGINT): whatever fails after it, the run
        # floats the arms for the countdown instead of waiting for a button.
        self.stopping = False
        # The recording in progress ("A", "B"), for the recorder checks.
        self._recording: str | None = None
        self._clearance: Clearance | None = None
        self._clearance_key: tuple[float, tuple[int, ...]] | None = None
        # The wrist cameras (``board_pixels()``); without them the coverage
        # isn't followed and nothing is added.
        self.wrist = wrist or {}
        self.wrist_cov: dict[str, Coverage] = {}
        self.robot = robot
        # Every pose the session solves keeps clear of the joints' end stops.
        self.kin = kept_from_stops(kin)
        self.tree = tree
        self.board = board
        self.relay = relay
        self.recorder = recorder
        self.head = head
        self.plan = plan
        self.work = work
        self.say = say
        self.arms = _Arms(robot, solver, plan)
        self.head_in_root = tree.fk("root", "head_camera_left_optical", {})
        self.camera_in_gripper = {
            side: tree.fk(f"{side}_gripper", f"{side}_wrist_camera_optical", {})
            for side in _SIDES
        }
        self.raised: dict[str, np.ndarray] = {}
        self.table_z = plan.table_z
        # Boards found on a wall (in root): their planes stay in the
        # clearance for the rest of the run.
        self.walls: list[np.ndarray] = []
        # While the board on the wall is lower than the table top (the table
        # moved out of the way): how low the arms may go. None: the table.
        self.floor_z: float | None = None
        # The operator moved the table away for the wall phase: the next
        # table phase asks for it back.
        self._table_away = False
        self.rng = np.random.default_rng(int(time.time()))

    async def ask(self, text: str, button: str = "Continue") -> None:
        """Ask the operator to do ``text`` and wait until they are done.

        ``text`` stands on its own: the control panel shows it on its own
        with the ``button``.
        """
        if self.web_prompts:
            await _ask_web(text, button)
        else:
            await _ask(f"{text} Press Enter to {button.lower()}. ")

    def _sides(self) -> list[str]:
        return [side for side in _SIDES if getattr(self.robot, side) is not None]

    @property
    def clearance(self) -> Clearance | None:
        """The table, body and wall gaps the arms keep (``None`` until the
        table is measured)."""
        if self.table_z is None:
            return None
        below = self.table_z if self.floor_z is None else self.floor_z
        key = (below, tuple(id(w) for w in self.walls))
        if self._clearance is None or self._clearance_key != key:
            self._clearance = Clearance(self.kin, below, walls=self.walls)
            self._clearance_key = key
        return self._clearance

    def _q(self, side: str, q: np.ndarray) -> dict[str, float]:
        return dict(zip(self.kin.joints[side], np.asarray(q, float), strict=True))

    def _clear(self, side: str, q: np.ndarray) -> bool:
        """Whether one arm at ``q`` keeps its gaps to the table and the body."""
        clearance = self.clearance
        assert clearance is not None
        return clearance.margin(side, self._q(side, q)) >= 0.0

    async def move(
        self, targets: dict[str, np.ndarray], hold: float | None = None
    ) -> None:
        """Move the named arms straight (in joint space) to their joint
        targets, then hold still.

        Every point of the path is checked against the table and the body
        before it starts, and the contact watchdog watches it as it plays.

        Raises:
            UnsafeMove: The table isn't measured yet, or the path comes too
                close to the table or the body. Nothing moved.
            ArmContact: The move pushed against something.
        """
        if self.table_z is None:
            raise UnsafeMove(
                "Stopped before the arms moved: the table wasn't measured.",
                prompt="The table wasn't measured, so the arms didn't move.",
            )
        trajectory = self.arms.plan_to(targets)
        start, end = trajectory[0], trajectory[-1]
        for side in targets:
            margin = path_margin(
                side,
                self.arms.side_q(start, side),
                self.arms.side_q(end, side),
                self.clearance,
            )
            if margin < 0.0:
                raise UnsafeMove(
                    f"Stopped before a move of the {side} arm that came too close "
                    "to the table or the robot's body. Nothing was saved.",
                    prompt=f"The next move would bring the {side} arm too close to "
                    "the table or the robot's body, so the arms stopped.",
                )
        await self.arms.play(trajectory, hold)

    def _commanded(self, side: str) -> np.ndarray:
        q = self.arms.q_last if self.arms.q_last is not None else self.arms.current()
        return self.arms.side_q(q, side)

    def _route(
        self, side: str, q_from: np.ndarray, q_to: np.ndarray
    ) -> list[np.ndarray] | None:
        return route(
            side, q_from, q_to, clearance=self.clearance, via=self.raised[side]
        )

    async def _follow(
        self, side: str, steps: list[np.ndarray], hold: float | None = None
    ) -> None:
        for i, step in enumerate(steps):
            # Hold still only at the end, where views are taken.
            await self.move({side: step}, hold=hold if i == len(steps) - 1 else 0.0)

    async def _go_raised(self, side: str, hold: float | None = None) -> None:
        steps = await asyncio.to_thread(
            self._route, side, self._commanded(side), self.raised[side]
        )
        if steps is None:
            raise UnsafeMove(
                f"Stopped: the {side} arm had no way back to the raised pose clear "
                "of the table and the robot's body. Nothing was saved.",
                prompt=f"The {side} arm has no way back to the raised pose clear "
                "of the table and the robot's body, so the arms stopped.",
            )
        await self._follow(side, steps, hold)

    async def _gravity(self, done: asyncio.Event) -> None:
        """Gravity comp until ``done``: the arms float and move freely by
        hand."""
        dt = 1.0 / self.plan.float_hz
        due = time.perf_counter()
        while not done.is_set():
            await self.robot.gravity_compensate(kd=self.plan.float_kd)
            due += dt
            await asyncio.sleep(max(0.0, due - time.perf_counter()))

    async def _countdown(self) -> None:
        self._stop_floated = True
        seconds = self.plan.stop_float_s
        self.say(
            f"Stopped. The arms float for {seconds:.0f} seconds, then turn off. "
            "Lower them to the rest pose by hand now."
        )
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            await asyncio.sleep(min(2.0, left))
            if (left := end - time.monotonic()) > 0.5:
                self.say(f"Turning off the arms in {left:.0f} s.")

    async def float_arms(self, text: str, button: str, then_hold: bool = True) -> None:
        """Let the arms float until the operator presses ``button``, then
        hold them where they were left (``then_hold``).

        A Stop meanwhile floats them for ``plan.stop_float_s`` more, then
        ends the run.
        """
        done = asyncio.Event()
        floating = asyncio.create_task(self._gravity(done))
        asking = asyncio.create_task(self.ask(text, button=button))
        try:
            finished, _ = await asyncio.wait(
                {floating, asking}, return_when=asyncio.FIRST_COMPLETED
            )
            if floating in finished:
                floating.result()  # gravity comp failed: raise its error
            asking.result()
        except asyncio.CancelledError:
            await self._countdown()
            raise
        finally:
            asking.cancel()
            done.set()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await floating
        if then_hold:
            await self.arms.hold_here()

    async def float_after_stop(self) -> None:
        """A Stop while nothing was asked: float the arms, then end."""
        if self._stop_floated:
            return
        done = asyncio.Event()
        floating = asyncio.create_task(self._gravity(done))
        try:
            await self._countdown()
        finally:
            done.set()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await floating

    async def float_until_off(self, prompt: str) -> None:
        """After the run stopped: the arms float until the operator lowers
        them and turns them off."""
        await self.float_arms(
            f"{prompt} The arms float now. Lower them to the rest pose by hand, "
            "then press Turn off arms.",
            button="Turn off arms",
            then_hold=False,
        )

    async def run(self) -> None:
        """Both recordings, from arms at rest to arms lowered by hand."""
        await self._find_table()
        await self._lift_by_hand()
        wall = self.plan.wall
        await self.record(
            "A",
            self.plan.head_a,
            self.plan.wrist_a,
            2,
            wall=self.plan.wall_a if wall else 0,
        )
        await self.record(
            "B",
            self.plan.head_b,
            self.plan.wrist_b,
            1,
            wall=self.plan.wall_b if wall else 0,
        )
        await self.float_arms(
            "Both recordings are done. The arms float now. Lower them to the rest "
            "pose by hand, then press Turn off arms.",
            button="Turn off arms",
            then_hold=False,
        )

    async def _find_table(self) -> None:
        """Measure the table with the head camera while the arms are at rest."""
        await self.ask(
            "Lay the board flat on the table in front of the robot, about 40 cm "
            "out, with nothing else near it. Leave the arms where they are: the "
            "head camera measures the table first."
        )
        # The cameras' recording stream stays closed between recordings (see
        # run_robot_session), and the head camera reads the board from it.
        self.relay.set_raw_enabled(True)
        try:
            board = await self._locate()
        finally:
            self.relay.set_raw_enabled(False)
        self.say(
            f"Found the table and the board {board[0, 3]:.2f} m in front of the robot."
        )

    async def _lift_by_hand(self) -> None:
        """The operator lifts the arms above the table: they never cross its
        height on their own. Then they go to the raised pose."""
        text = (
            "The arms float now. Lift both arms by hand until each gripper is at "
            "least 20 cm above the table, clear of the board and away from the "
            "robot's head. They stay where you leave them. Then press Continue."
        )
        while True:
            await self.float_arms(text, button="Continue")
            q = self.arms.current()
            low = [
                side
                for side in self._sides()
                if not self._clear(side, self.arms.side_q(q, side))
            ]
            if not low:
                break
            arms = " and ".join(f"{side} arm" for side in low)
            verb, them = ("is", "it") if len(low) == 1 else ("are", "them")
            text = (
                f"The {arms} {verb} still too close to the table or the robot's "
                f"head. Lift {them} higher, away from the head, then press "
                "Continue."
            )
        q = self.arms.current()
        for side in self._sides():
            self.raised[side] = self._raise(side, self.arms.side_q(q, side))

    def _raise(self, side: str, q_now: np.ndarray) -> np.ndarray:
        """The arm raised and drawn back, out of the head camera's way."""
        names = self.kin.joints[side]
        seed = dict(zip(names, q_now, strict=True))
        target = self.kin.tcp(side, seed)
        target[:3, 3] = (0.28, 0.34 if side == "left" else -0.34, 0.72)
        q, err = self.kin.solve(side, target, seed, iterations=150)
        return np.array([q[n] for n in names]) if err < 2e-3 else q_now

    def _show_guide(self, guide: dict[str, Any] | None) -> None:
        """Send the control panel the board guide (``None`` clears it). Only
        with ``web_prompts``: a terminal run shows the progress lines."""
        if self.web_prompts:
            print(f"@@live {json.dumps({'guide': guide})}", flush=True)

    async def _head_phase(self, wanted: int, phases: list[Phase]) -> None:
        eyes = [self.head] if self.head_right is None else [self.head, self.head_right]
        poses: list[np.ndarray] = []
        covs = [Coverage(e.lens.width, e.lens.height) for e in eyes]
        self._show_guide(head_guide(0, wanted, 0, covs, None))
        await self.ask(
            "Stand in front of the robot and hold the board in front of the head "
            "camera, 40 to 80 cm away. Move it slowly to every part of the "
            "camera's view, near and far, and tilt it toward the camera from each "
            "side. Pause about a second at each spot.",
            button="Start",
        )
        start = time.time_ns()
        deadline = time.monotonic() + self.plan.head_timeout_s
        last_report = 0.0
        last_guide = 0.0
        held: np.ndarray | None = None
        still_since = 0.0
        try:
            while True:
                self._check_recording()
                pose = await asyncio.to_thread(self.head.board_pose)
                now = time.monotonic()
                board = None
                added = False
                if pose is not None:
                    lens = self.head.lens
                    board = board_outline(
                        self.head.last_pixels, lens.width, lens.height
                    )
                    camera_in_board = np.linalg.inv(pose)
                    moved = (
                        held is None
                        or float(np.linalg.norm(held[:3, 3] - pose[:3, 3])) > 0.004
                    )
                    if moved:
                        held, still_since = pose, now
                    elif now - still_since > 0.4:
                        if len(distinct([*poses, camera_in_board])) > len(poses):
                            poses.append(camera_in_board)
                            added = True
                            covs[0].add(self.head.last_pixels)
                            if self.head_right is not None:
                                covs[1].add(
                                    await asyncio.to_thread(
                                        self.head_right.board_pixels
                                    )
                                )
                tilted = tilted_views(poses)
                if head_enough(len(poses), wanted, tilted, covs):
                    self.say("Enough head camera views.")
                    break
                if added or now - last_guide > 0.25:
                    last_guide = now
                    self._show_guide(
                        head_guide(len(poses), wanted, tilted, covs, board)
                    )
                if now - last_report > 2.0:
                    last_report = now
                    self.say(head_progress(len(poses), wanted, tilted, covs))
                if now > deadline:
                    self.say(
                        "Time is up for the head camera views. The run carries on "
                        "with what it has, and the checks say if it isn't enough."
                    )
                    break
                await asyncio.sleep(0.1)
        finally:
            self._show_guide(None)
        phases.append(Phase("head", start, time.time_ns()))

    async def _check_size(self) -> bool:
        """Measure the board with the head camera's two eyes and stop the
        run when it doesn't match the board's settings.

        Returns ``False`` when the two eyes don't both see enough of the
        board, and ``True`` when its size matches (or can't be measured: the
        head camera records one eye). A size a little off asks the operator
        to check the board, who can keep its settings; that holds for the
        rest of the run.

        Raises:
            BoardSizeError: The board is another size.
        """
        if self.board_size is not None and self.board_size["kept"]:
            return True
        if self.head_right is None or self.head_stereo is None:
            if not self._size_unchecked_said:
                self._size_unchecked_said = True
                self.say(
                    "The head camera records one eye, so the board's size isn't "
                    "checked. Make sure the board's settings match the board."
                )
            return True
        scales: list[float] = []
        for _ in range(_SIZE_TRIES):
            left = await asyncio.to_thread(self.head.detection)
            right = await asyncio.to_thread(self.head_right.detection)
            if left is not None and right is not None:
                scale = measured_scale(
                    self.head.lens,
                    self.head_right.lens,
                    self.head_stereo,
                    self.board,
                    left,
                    right,
                )
                if scale is not None:
                    scales.append(scale)
            if len(scales) >= _SIZE_SAMPLES:
                break
            await asyncio.sleep(0.05)
        if len(scales) < _SIZE_SAMPLES:
            return False
        scale = float(np.median(scales))
        _logger.info("board size check: %.4f of its settings", scale)
        c = self.board.config
        measured = scale * c.square_mm
        self.board_size = {
            "measured_square_mm": round(measured, 2),
            "square_mm": c.square_mm,
            "kept": False,
        }
        if abs(scale - 1.0) <= _SIZE_TOLERANCE:
            return True
        if abs(scale - 1.0) <= _SIZE_KEEP_LIMIT:
            span = c.squares_x * c.square_mm
            button = f"Keep {c.square_mm:g} mm"
            if self.web_prompts:
                keep = f"press {button}"
                other = "press Stop and pick the board's size in Board"
            else:
                keep = "press Enter"
                other = "press Ctrl+C and give the board's size"
            await self.ask(
                f"The head camera measures the board's squares at about "
                f"{measured:.1f} mm, but the board picked has {c.square_mm:g} mm "
                f"squares. Measure across all {c.squares_x} squares with a ruler. "
                f"If they span {span:g} mm, {keep}. If not, {other}.",
                button=button,
            )
            self.board_size["kept"] = True
            self.say(
                f"Kept {c.square_mm:g} mm squares. The result notes that the head "
                f"camera measured {measured:.1f} mm."
            )
            return True
        raise BoardSizeError(
            "Stopped: the board doesn't match its settings. Nothing was saved. "
            "Pick the board you're using in Board (on the command line, give its "
            "size), then run Calibrate cameras again.",
            prompt=f"The board's squares measure about {scale * c.square_mm:.0f} "
            f"mm, but the board picked has {c.square_mm:g} mm squares.",
        )

    async def _locate(self) -> np.ndarray:
        while True:
            for _ in range(20):
                pose = await asyncio.to_thread(self.head.board_pose)
                if pose is not None and await self._check_size():
                    board = self.head_in_root @ pose
                    if self.table_z is None:
                        self.table_z = float(board[2, 3])
                    return board
                await asyncio.sleep(0.1)
            await self.ask(
                "The head camera can't see the whole board. Move the board into "
                "view on the table."
            )

    async def _table_phase(
        self,
        number: int,
        count: int,
        phases: list[Phase],
        last: bool = True,
        first: bool = False,
    ) -> None:
        moved = (
            ""
            if first
            else " Put it in a different place, at another angle from before."
        )
        back = (
            "Put the table back where it was, at the same height. "
            if self._table_away
            else ""
        )
        self._table_away = False
        await self.ask(
            f"{back}Lay the board flat on the table in front of the robot, with "
            f"nothing else near it.{moved} The arms move around it next."
        )
        # Both arms' tours are planned before either moves: a board where an
        # arm reaches too few views is moved first, not found out at the end.
        for attempt in range(_BOARD_MOVES + 1):
            board = await self._locate()
            self.say(f"Found the board {board[0, 3]:.2f} m in front of the robot.")
            tours: dict[str, tuple[list[list[np.ndarray]], int]] = {}
            for side in self._sides():
                q_now = self.arms.side_q(self.arms.current(), side)
                self.say(f"Planning the {side} arm's views…")
                found = await self._plan_wrist(side, board, q_now, count=count)
                tours[side] = await asyncio.to_thread(
                    self._plan_tour, side, found, self._commanded(side)
                )
            short = {
                side: len(routes)
                for side, (routes, _) in tours.items()
                if len(routes) < _enough_views(count)
            }
            if not short:
                break
            if attempt == _BOARD_MOVES:
                for side, n in short.items():
                    self.say(
                        f"  The {side} arm reaches only {n} of {count} views here. "
                        f"The checks may fail for the {side} wrist camera."
                    )
                break
            await self.ask(_move_board_text(short, count))
        for side in self._sides():
            routes, skipped = tours[side]
            start = time.time_ns()
            current = await self._visit(
                side, [], self.raised[side], routes=routes, skipped=skipped
            )
            if last:
                current = await self._top_up(side, board, current)
            await self._go_raised(side, hold=0.2)
            phases.append(Phase("table", start, time.time_ns(), number, side))

    async def _wall_phase(
        self, number: int, count: int, phases: list[Phase], first: bool = True
    ) -> None:
        """The board taped on a wall in front of the robot: each arm moves its
        wrist camera through poses that face it, reaching forward."""
        again = "" if first else " Use a different spot from Recording A."
        await self.ask(
            "Tape the board flat on a wall or the front of a shelf, straight in "
            "front of the robot, 60 to 90 cm from it, at about the height the "
            "arms work at. Keep the space between the robot and the board clear."
            f"{again} The arms move in front of it next."
        )
        # As on the table: both arms' tours are planned before either moves.
        # The wall the board is on now is the one the arms keep clear of,
        # from here to the end of the run.
        for attempt in range(_BOARD_MOVES + 1):
            board = await self._locate_wall()
            self.walls = [board]
            self.say(f"Found the board {board[0, 3]:.2f} m in front of the robot.")
            tours: dict[str, tuple[list[list[np.ndarray]], int]] = {}
            for side in self._sides():
                q_now = self.arms.side_q(self.arms.current(), side)
                self.say(f"Planning the {side} arm's views in front of the board…")
                found = await self._plan_wrist(
                    side, board, q_now, count=count, x_hint=upright_hint(board)
                )
                tours[side] = await asyncio.to_thread(
                    self._plan_tour, side, found, self._commanded(side)
                )
            short = {
                side: len(routes)
                for side, (routes, _) in tours.items()
                if len(routes) < _enough_views(count)
            }
            if not short:
                break
            if attempt == _BOARD_MOVES:
                for side, n in short.items():
                    self.say(
                        f"  The {side} arm reaches only {n} of {count} views in "
                        "front of the board here."
                    )
                break
            await self.ask(_move_wall_text(short, count))
        try:
            for side in self._sides():
                routes, skipped = tours[side]
                start = time.time_ns()
                await self._visit(
                    side, [], self.raised[side], routes=routes, skipped=skipped
                )
                await self._go_raised(side, hold=0.2)
                phases.append(Phase("wall", start, time.time_ns(), number, side))
        finally:
            # Back above the table for whatever comes next.
            self.floor_z = None

    async def _locate_wall(self) -> np.ndarray:
        """The board on the wall in root, once it stands upright in front of
        the robot. A board low over the table (or below its top) asks for it
        higher or for the table out of the way. Found again where it was, it
        is taken that the table is away: the arms may then go below the
        table's height, down to :data:`WALL_BELOW_M` above the board's lowest
        corner."""
        low_at: np.ndarray | None = None
        while True:
            board = await self._find_wall()
            if board is None:
                await self.ask(
                    "The cameras can't see the whole board. Tape it flat on the "
                    "wall, straight in front of the robot, 60 to 90 cm from it."
                )
                continue
            problem = wall_problem(board, self.board.size_m)
            if problem is not None:
                await self.ask(problem)
                continue
            lowest = float(board_corners(board, self.board.size_m)[:, 2].min())
            assert self.table_z is not None
            self.floor_z = None
            if lowest >= self.table_z + WALL_ABOVE_TABLE_M:
                return board
            here = board[:3, 3].copy()
            if low_at is None or np.linalg.norm(here - low_at) > _SAME_PLACE_M:
                low_at = here
                await self.ask(
                    "The board is low, so the arms would come close to the table "
                    "in front of it. Tape the board higher, with its lower edge at "
                    "least 20 cm above the table top. Or move the table away from "
                    "the front of the robot, so nothing is between the arms and "
                    "the board."
                )
                continue
            self._table_away = True
            self.floor_z = lowest - WALL_BELOW_M
            return board

    async def _find_wall(self) -> np.ndarray | None:
        """The board in root, by the head camera, or else by a wrist camera
        turned to look ahead (``None``: neither sees it)."""
        for _ in range(20):
            pose = await asyncio.to_thread(self.head.board_pose)
            if pose is not None:
                return self.head_in_root @ pose
            await asyncio.sleep(0.1)
        self.say("The head camera can't see the board. Looking with a wrist camera…")
        for side in self._sides():
            camera = self.wrist.get(side)
            target = self._looking_ahead(side)
            if camera is None or target is None:
                continue
            steps = await asyncio.to_thread(
                self._route, side, self._commanded(side), target
            )
            if steps is None:
                continue
            await self._follow(side, steps, hold=0.5)
            pose = None
            for _ in range(20):
                pose = await asyncio.to_thread(camera.board_pose)
                if pose is not None:
                    break
                await asyncio.sleep(0.1)
            q = self.arms.side_q(self.arms.current(), side)
            await self._go_raised(side, hold=0.2)
            if pose is not None:
                optical = f"{side}_wrist_camera_optical"
                return self.tree.fk("root", optical, self._q(side, q)) @ pose
        return None

    def _looking_ahead(self, side: str) -> np.ndarray | None:
        """The arm's joints with its wrist camera where the raised pose holds
        it, turned to look straight ahead and a little down (``None``: no
        such pose is clear)."""
        names = self.kin.joints[side]
        raised = self.raised[side]
        seed = self._q(side, raised)
        optical = f"{side}_wrist_camera_optical"
        here = self.tree.fk("root", optical, seed)[:3, 3]
        gripper_in_camera = np.linalg.inv(self.camera_in_gripper[side])
        for down in _LOOK_DOWN_DEG:
            a = math.radians(down)
            ahead = here + np.array([math.cos(a), 0.0, -math.sin(a)])
            camera = look_at(here, ahead, np.array([0.0, -1.0, 0.0]))
            target = camera @ gripper_in_camera @ self.kin.tool
            q, err = self.kin.solve(side, target, seed, iterations=150)
            if err > 2e-3:
                continue
            values = np.array([q[n] for n in names])
            if self._clear(side, values):
                return values
        return None

    async def _plan_wrist(
        self, side: str, board: np.ndarray, q_now: np.ndarray, **kw: Any
    ) -> list[Any]:
        names = self.kin.joints[side]
        return await asyncio.to_thread(
            wrist_poses,
            self.kin,
            side,
            board_in_root=board,
            board_size=self.board.size_m,
            points=self.board.points,
            lens=self.wrist_lens[side],
            camera_in_gripper=self.camera_in_gripper[side],
            table_z=self.table_z,
            clearance=self.clearance,
            seed=dict(zip(names, q_now, strict=True)),
            rng=self.rng,
            limit_pad=0.0,
            **kw,
        )

    def _plan_tour(
        self, side: str, poses: list[Any], current: np.ndarray
    ) -> tuple[list[list[np.ndarray]], int]:
        """Each view's route from the one before, every leg clear of the
        table and the body; a view without one, or without a clear way back
        to the raised pose, is left out. Returns the routes and how many
        views were left out."""
        names = self.kin.joints[side]
        routes: list[list[np.ndarray]] = []
        skipped = 0
        for pose in poses:
            target = np.array([pose.joints[n] for n in names])
            steps = self._route(side, current, target)
            if steps is None or self._route(side, target, self.raised[side]) is None:
                skipped += 1
                continue
            routes.append(steps)
            current = target
        return routes, skipped

    async def _visit(
        self,
        side: str,
        poses: list[Any],
        current: np.ndarray,
        routes: list[list[np.ndarray]] | None = None,
        skipped: int = 0,
    ) -> np.ndarray:
        """Move one arm through wrist camera poses, holding still at each;
        returns where the arm ends. The whole tour is planned first, so the
        arm doesn't stop to plan between views. ``routes`` (with ``skipped``)
        is a tour already planned from where the arm is."""
        camera = self.wrist.get(side)
        if routes is None:
            routes, skipped = await asyncio.to_thread(
                self._plan_tour, side, poses, self._commanded(side)
            )
        if skipped:
            self.say(
                f"  {side} arm: {len(routes)} views. Left out {skipped} it couldn't "
                "reach without passing too close to the table or the robot's body."
            )
        for number, steps in enumerate(routes, start=1):
            self._check_recording()
            self.say(f"  {side} arm: view {number} of {len(routes)}")
            await self._follow(side, steps)
            current = steps[-1]
            if camera is not None and side in self.wrist_cov:
                pixels = await asyncio.to_thread(camera.board_pixels)
                self.wrist_cov[side].add(pixels)
        return current

    async def _top_up(
        self, side: str, board: np.ndarray, current: np.ndarray
    ) -> np.ndarray:
        """When this recording's wrist views miss image cells, add poses
        aimed at the cells still missing."""
        cov = self.wrist_cov.get(side)
        if cov is None or side not in self.wrist:
            return current
        if not cov.cells:
            self.say(
                f"  The {side} wrist camera didn't see the board. Check its "
                "lens and cable; the checks will say what is missing."
            )
            return current
        if len(cov.cells) < 12 or cov.quadrants < 4:
            self.say(
                f"  {side} wrist camera: {len(cov.cells)} of 12 image cells, "
                f"{cov.quadrants} of 4 quadrants. Planning views for the rest…"
            )
            found = await self._plan_wrist(
                side,
                board,
                current,
                count=0,
                extra=self.plan.top_up,
                min_cells=GRID * GRID,
                covered=set(cov.cells),
            )
            current = await self._visit(side, found, current)
        self.say(
            f"  {side} wrist camera: {len(cov.cells)} of 12 image cells, "
            f"{cov.quadrants} of 4 quadrants"
        )
        return current

    def _check_recording(self) -> None:
        """Stop the run as soon as the recorder fails, not when the
        recording ends.

        Raises:
            RecordingFailed: The recorder reported a capture error.
        """
        poll = getattr(self.recorder, "poll_capture_error", None)
        if self._recording is None or not callable(poll):
            return
        error = poll()
        if error:
            raise RecordingFailed(self._recording, error)

    async def record(
        self,
        label: str,
        head_count: int,
        wrist_count: int,
        placements: int,
        wall: int = 0,
    ) -> None:
        """One recording, saved by the recorder with its phases. The arms
        start above the table (see :meth:`_lift_by_hand`). ``wall``: wrist
        poses per arm in front of the board on the wall after the table
        (0: no wall phase)."""
        self.say(f"Recording {label}. Moving the arms to the raised pose.")
        for side in self._sides():
            await self._go_raised(side)
        phases: list[Phase] = []
        self.wrist_cov = {
            side: Coverage(lens.width, lens.height)
            for side, lens in self.wrist_lens.items()
        }
        self.recorder.start_episode(f"Camera calibration, recording {label}")
        self._recording = label
        self.relay.set_raw_enabled(True)
        try:
            await self._head_phase(head_count, phases)
            for number in range(1, placements + 1):
                await self._table_phase(
                    number,
                    wrist_count,
                    phases,
                    last=number == placements,
                    first=label == "A" and number == 1,
                )
            if wall:
                await self._wall_phase(placements + 1, wall, phases, first=label == "A")
        except BaseException:
            # Already stopping (a Stop, an error, a contact): the recorder and
            # relay may be gone too, and their errors mustn't hide why.
            for close in (
                self.recorder.stop_capture,
                lambda: self.relay.set_raw_enabled(False),
            ):
                try:
                    close()
                except Exception:  # noqa: BLE001 - the first error is raised
                    _logger.debug("closing the recording after a stop", exc_info=True)
            raise
        finally:
            self._recording = None
        frames, error = self.recorder.stop_capture()
        self.relay.set_raw_enabled(False)
        if error:
            raise RecordingFailed(label, error)
        info = {"calibration_phases": phases_json(phases)}
        if self.board_size is not None:
            info["board_size_check"] = json.dumps(self.board_size)
        # How the robot stands, for the fit's level (stance.py). The arms hold
        # still here.
        stance = await asyncio.to_thread(read_lidar, self.tree)
        if stance is not None:
            info[STANCE_KEY] = stance_metadata(stance)
            _logger.info(
                "recording %s: the robot leans %s", label, describe_stance(stance)
            )
        self.recorder.save_episode(info)
        self.say(f"Recording {label} saved ({frames} frames per camera).")


async def run_safely(session: RobotSession) -> None:
    """Run the session; however it ends early, the arms float first.

    A Stop (cancellation) floats them for ``plan.stop_float_s``, then lets
    the run end. Any error, a contact or a refused move floats them until the
    operator lowers them and presses **Turn off arms**; then the error is
    raised.
    """
    try:
        await session.run()
    except asyncio.CancelledError:
        # Stop from the panel (SIGINT) while nothing was asked.
        await session.float_after_stop()
        raise
    except Exception as exc:
        if session.stopping:
            # The Stop came first; this error came from the stop (a camera or
            # recorder process it ended). No button can answer now.
            _logger.info("calibration stopping: %s", exc)
            await session.float_after_stop()
            raise
        prompt = (
            exc.prompt
            if isinstance(exc, StopRun)
            else f"The run stopped on an error: {exc}."
        )
        _logger.error("calibration stopped: %s", exc)
        try:
            await session.float_until_off(prompt)
        except Exception:  # noqa: BLE001 - the original error is raised
            _logger.exception("the arms could not float after the stop")
        raise


def wall_problem(board: np.ndarray, size: tuple[float, float]) -> str | None:
    """What the operator reads when the board found for the wall phase isn't
    on a wall in front of the robot (``None``: it is)."""
    if upright_deg(board) > WALL_UPRIGHT_DEG:
        return (
            "The board isn't upright. Tape it flat on a wall or the front of a "
            "shelf, facing the robot."
        )
    centre = board_corners(board, size).mean(axis=0)
    if float(np.hypot(centre[0], centre[1])) < WALL_NEAREST_M:
        return (
            "The board is too close to the robot for the arms to move in front "
            "of it. Tape it 60 to 90 cm in front of the robot."
        )
    return None


def _lens(intrinsics: Any) -> Lens:
    return Lens.from_intrinsics(intrinsics)


def collect_config(store: Any | None = None) -> Any:
    """Collect data's config as the control panel starts it: its settings,
    then the saved cameras (serials, eyes), recorded at
    :data:`RECORD_RESOLUTION`.

    The cameras record only: nothing streams to a headset.
    """
    from ..cli.collect_data import CollectDataConfig
    from ..cli.config import parse
    from ..serve.commands import build_argv
    from ..serve.runner import fold_camera_args
    from ..settings import load_store

    store = store or load_store()
    args = store.merged_args(
        "collect-data",
        {
            "repo_id": "calibration/session",
            "task": "camera calibration",
            "format": "mcap",
            # Every frame a keyframe, whatever the recording settings say:
            # each view and the frames either side are decoded on their own.
            "mcap_keyframe_interval": 1,
        },
    )
    cameras = store.cameras()
    if cameras:
        cameras = {**cameras, "record_resolution": RECORD_RESOLUTION}
    args = fold_camera_args(args, cameras, streams_video=False)
    config = parse(CollectDataConfig, build_argv("collect-data", args))
    # A stereo wrist camera (ZED X Nano) is calibrated by its left eye, under
    # the plain slot name, also where episodes record both of its eyes: the
    # run finds each wrist's images as ``left_arm`` / ``right_arm``.
    for side in _SIDES:
        wrist = config.robot_config.cameras.get(f"{side}_arm")
        if wrist is not None and getattr(wrist, "stereo", False):
            wrist.eyes = "left"
    return config


def _pin_to_control_core() -> Callable[[], None]:
    """Pin this process to the control core(s) for the recordings, with
    OpenCV's threads to match; returns how to undo it (the solve after the
    recordings uses every core)."""
    import os

    import cv2

    from ..utils import affinity

    try:
        original = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return lambda: None
    threads = cv2.getNumThreads()
    if not affinity.pin_realtime():
        return lambda: None
    with contextlib.suppress(OSError):
        cv2.setNumThreads(max(1, len(os.sched_getaffinity(0))))

    def restore() -> None:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, original)
        cv2.setNumThreads(threads)

    return restore


async def run_robot_session(
    cfg: Any,
    board: Board,
    *,
    plan: RobotPlan | None = None,
    say: Callable[[str], None] = print,
) -> Any:
    """Record A and B on this robot and run the procedure on them.

    ``cfg`` is the calibration command's config (arms, kinematics, output
    paths, limits).
    """
    from ..cli.collect_data import (
        _start_mcap_recorder,
        _start_video_relay,
    )
    from ..constants import camera_urdf_path
    from ..kinematics.solver import KinematicsSolver
    from ..recording.mcap.scene import CameraSource
    from ..recording.mcap.urdf_tree import UrdfTree
    from ..robot import Axol
    from ..settings import resolve_gripper, resolve_jelly_design, resolve_robot_model
    from ..synthetic.motion import ArmKinematics
    from ..zed import stereo_serials
    from ..zed.calibration import SETTINGS_DIR

    plan = plan or RobotPlan(wall=bool(getattr(cfg, "wall", False)))
    # Production mode: Collect data's own cameras, resolution, rate and codec.
    collect = collect_config()
    collect.mcap_topics = ""
    collect.mcap_frames = ""
    collect.operator = "calibration"
    collect.episode_metadata = "calibration_recording=true"
    collect.robot_config.apply_detected_stereo(stereo_serials())
    codec = collect.mcap_video_codec
    say(f"Image mode: {collect.dataset_resolution} at {collect.fps} fps, {codec}.")
    relay = _start_video_relay(
        collect,
        collect.dataset_resolution,
        raw_transport="gstshm+pyshm",
        policy_fps=5,
        dataset_codec=codec,
        record_imu=True,
    )
    if relay is None:
        raise RuntimeError(
            "The cameras didn't start. Check the camera settings, then run "
            "`axol gst.install` if the GStreamer pipeline is missing."
        )
    # As in Collect data: the raw dataset branch stays closed until a
    # recording starts. A branch left streaming never goes quiet, so the
    # recorder can't flush it when the recording starts.
    relay.set_raw_enabled(False)
    expected = set(collect.robot_config.observation_cameras().keys())
    model = resolve_robot_model()
    gripper = resolve_gripper(cfg.axol.gripper)
    urdf = camera_urdf_path(
        model,
        gripper=gripper,
        jelly=resolve_jelly_design(cfg.kinematics.jelly_design),
        wrist_camera=cfg.axol.wrist_camera,
    )
    tree = UrdfTree.load(urdf)
    kin = ArmKinematics(tree)
    sources = {
        src: CameraSource.from_meta(src, m)
        for src, m in relay.raw_meta.items()
        if src in expected
    }
    from ..recording.mcap.scene import Scene

    scene = Scene.build(
        urdf,
        has_gripper=True,
        jelly_wheels=False,
        jelly_lift=False,
        cameras=sources,
        calibration_dir=SETTINGS_DIR,
        gripper=gripper,
    )
    head_src = next(
        (
            s
            for s, c in scene.cameras.items()
            if c.camera == "overhead" and c.eye in (None, "left")
        ),
        None,
    )
    wrist_src = {side: f"{side}_arm" for side in _SIDES}
    missing = [
        s
        for s in (head_src, *wrist_src.values())
        if s is None or s not in scene.cameras or scene.cameras[s].intrinsics is None
    ]
    if missing:
        relay.shutdown()
        raise RuntimeError(
            "Calibration needs the head camera and both wrist cameras, each with its "
            f"factory calibration file. Missing: {', '.join(str(m) for m in missing)}."
        )
    robot = Axol(
        config=cfg.axol, left_channel=cfg.left_channel, right_channel=cfg.right_channel
    )
    work = (
        Path(cfg.packages).expanduser() / "recordings" / time.strftime("%Y%m%dT%H%M%S")
    )
    work.mkdir(parents=True, exist_ok=True)
    recorder = _start_mcap_recorder(
        collect,
        SimpleNamespace(axol=robot),
        SimpleNamespace(jelly=None),
        relay,
        expected,
        work,
        250,
        # The relay runs the policy ring beside the dataset branch, which
        # leaves the background cores almost no time for the recorder.
        share_ik_core=True,
    )
    solver = KinematicsSolver(cfg.kinematics)
    head = _Camera(
        relay.raw_cameras[head_src], _lens(scene.cameras[head_src].intrinsics), board
    )
    right_src = next(
        (
            s
            for s, c in scene.cameras.items()
            if c.camera == "overhead" and c.eye == "right" and c.intrinsics is not None
        ),
        None,
    )
    head_right = (
        _Camera(
            relay.raw_cameras[right_src],
            _lens(scene.cameras[right_src].intrinsics),
            board,
        )
        if right_src in relay.raw_cameras
        else None
    )
    wrist_lens = {
        side: _lens(scene.cameras[src].intrinsics) for side, src in wrist_src.items()
    }
    wrist = {
        side: _Camera(relay.raw_cameras[src], wrist_lens[side], board)
        for side, src in wrist_src.items()
        if src in relay.raw_cameras
    }
    import signal

    # Like Collect data, this process (arm moves, board detection, planning)
    # stays on the control core, off the cores the recorder and the cameras
    # need. The relay, the recorder and the motor core set their own.
    restore_cores = _pin_to_control_core()
    try:
        async with _parked_jelly(say), robot:
            robot.reset_command_state()
            session = RobotSession(
                robot=robot,
                solver=solver,
                kin=kin,
                tree=tree,
                board=board,
                relay=relay,
                recorder=recorder,
                head=head,
                wrist_lens=wrist_lens,
                plan=plan,
                work=work,
                say=say,
                wrist=wrist,
                head_right=head_right,
                head_stereo=scene.stereo,
                web_prompts=bool(getattr(cfg, "web_prompts", False)),
            )
            # The panel's Stop is a SIGINT. asyncio's handler cancels the run;
            # note it first, so an error raised on the way out (the camera
            # and recorder processes get it too) still counts as a Stop.
            previous = signal.getsignal(signal.SIGINT)

            def on_stop(signum: int, frame: Any) -> None:
                session.stopping = True
                if callable(previous):
                    previous(signum, frame)

            signal.signal(signal.SIGINT, on_stop)
            try:
                await run_safely(session)
            finally:
                signal.signal(signal.SIGINT, previous)
    finally:
        recorder.close()
        relay.shutdown()
        restore_cores()
    say(f"Both recordings are saved in {work}.")
    return solve_recordings(cfg, board, work, say=say, tree=tree, collect=collect)


def solve_recordings(
    cfg: Any,
    board: Board,
    folder: Path,
    *,
    say: Callable[[str], None] = print,
    tree: Any = None,
    collect: Any = None,
) -> Any:
    """Run the procedure (fit A, check B, save the file on PASS) on the two
    recordings a session saved in ``folder``, without the robot.

    ``folder`` is where a run recorded (``episode_*.mcap``) or an evidence
    package (``recording_A.mcap`` and ``recording_B.mcap``, which stay in it).
    """
    from ..constants import camera_urdf_path, urdf_arm_joint_names
    from ..recording.mcap.urdf_tree import UrdfTree
    from ..robot.identity import hub_serial
    from ..settings import resolve_gripper, resolve_jelly_design, resolve_robot_model
    from .procedure import run

    folder = Path(folder).expanduser()
    paths = sorted(folder.glob("episode_*.mcap"))
    stored = [folder / "recording_A.mcap", folder / "recording_B.mcap"]
    keep = len(paths) < 2 and all(p.is_file() for p in stored)
    if keep:
        paths = stored
    if len(paths) < 2:
        raise StopRun(
            f"Expected two recordings in {folder}, found {len(paths)}.",
            "The run didn't save both recordings. Run Calibrate cameras again.",
        )
    if tree is None:
        model = resolve_robot_model()
        gripper = resolve_gripper(cfg.axol.gripper)
        tree = UrdfTree.load(
            camera_urdf_path(
                model,
                gripper=gripper,
                jelly=resolve_jelly_design(cfg.kinematics.jelly_design),
                wrist_camera=cfg.axol.wrist_camera,
            )
        )
    collect = collect or collect_config()
    codec = collect.mcap_video_codec
    arm_joints = {side: urdf_arm_joint_names(is_left=side == "left") for side in _SIDES}
    stance = None
    if getattr(cfg, "stance_from_lidar", False):
        stance = read_lidar(tree)
        if stance is None:
            say(
                "The lidar gave no steady reading of how the robot stands. "
                "Checking the recordings with the robot taken as standing straight."
            )
    return run(
        paths[-2],
        paths[-1],
        board=board,
        tree=tree,
        arm_joints=arm_joints,
        robot_serial=hub_serial() or "",
        packages=Path(cfg.packages).expanduser(),
        calibration_path=Path(cfg.output).expanduser(),
        limits=cfg.checks,
        valid_days=cfg.valid_days,
        identity={
            "image_mode_setting": f"{collect.dataset_resolution} {collect.fps} fps {codec}"
        },
        progress=say,
        keep_recordings=keep,
        stance=stance,
    )
