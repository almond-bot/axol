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
   Before the operator confirms a placement, the control panel shows the
   board in the head camera's view with a checklist (flat on the table,
   moved from the last place, near the first place). Each arm's tour is
   planned with spare views, so views left out for want of a clear route
   don't leave it short. The tool finds the board in the wrist camera's
   image at each pose and counts what the checks count (distinct poses,
   tilted views, image cells). In a recording's last placement each arm
   adds views aimed at what its camera still lacks, until it has the
   checks' limits plus a margin. When an arm reaches too few views wherever
   the board lies, the table is at a bad height for it: the operator is
   offered to stop and change the height. A camera still under the limits is
   guided by hand: the arms float, the operator points the camera at the
   board, the motors hold the arms there while the operator lets go, and the
   view is taken. The control panel shows what the camera still needs, until
   it has the views. So a recording never ends short.

3. **Wall phase** (the wall step, ``RobotPlan.wall``). The operator tapes
   the board flat on a wall or the front of a shelf in front of the robot.
   The head camera finds it, or else a wrist camera turned to look ahead
   from the raised pose. Each arm then moves its wrist camera through poses
   that face the board, reaching forward, as in a table phase. The wall's
   plane joins the clearance for the rest of the run. A board lower than
   the table top means the table is out of the way: the operator says so,
   and the arms may go below the table's height in front of the board.

4. **Gripper step** (``RobotPlan.held``, before the wall phase). Each arm in
   turn holds its gripper out in front of the head camera, the operator
   clamps the board in it, and the arm moves the board through poses the head
   camera sees (:mod:`.held`). The board counts as part of the arm: the arm
   keeps it clear of the table, the robot and the other arm. The arm ends
   where it began, so a board that slipped in the jaws shows and is clamped
   again. An arm that can't do the step is left out, and the calibration then
   goes on without it.

Recording A uses two board placements on the table, Recording B one, and
each one more on the wall with the wall step. At the end the arms float
again and the operator lowers them before they turn off. Then
:mod:`.procedure` fits A, locks it, checks B and writes the package. A run
that stops after Recording A is saved can be continued: it records only B
(:mod:`.resume`).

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
from typing import TYPE_CHECKING, Any

import numpy as np

from .board import Board, Detection
from .checks import ProcedureLimits
from .clearance import Clearance
from .held import MIN_VIEWS, HeldClearance, handover, held_poses, moved
from .optics import Lens
from .poses import (
    GRID,
    TILT_DEG,
    Coverage,
    board_corners,
    differs,
    distinct,
    image_tilt,
    look_at,
    path_margin,
    route,
    tilted_indices,
    tilted_views,
    upright_deg,
    upright_hint,
    wrist_poses,
)
from .recording import Phase, phases_json
from .stance import STANCE_KEY, read_lidar
from .stance import describe as describe_stance
from .stance import to_metadata as stance_metadata

if TYPE_CHECKING:
    from .saved import SavedCalibration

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
# A spot counts once the board stays within this distance (m) of where it
# stopped for this long (s), and differs from every spot kept (poses.distinct).
_HEAD_STILL_M = 0.004
_HEAD_HOLD_S = 0.4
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
# A board in a gripper that ends more than this (m) from where it began, with
# the arm back at the same place, slipped in the jaws.
_HELD_SLIP_M = 0.006
# The board found again within this (m) of where it was has not moved.
_SAME_PLACE_M = 0.05
# Where a wrist camera looks for the board on the wall when the head camera
# can't see it: from where the raised pose holds it, turned to look ahead and
# down by these angles (degrees), the first the arm reaches clear.
_LOOK_DOWN_DEG = (15.0, 30.0, 0.0)


# Where the table's height (m, in root) suits both arms' views best. Planned
# in simulation, both arms reach every view with the table from about 0.1 to
# 0.58; higher, the raised poses come too close to it and no view is left,
# and lower, the arms can't reach a board further out.
_GOOD_TABLE_Z = 0.3


def _height_text(
    short: dict[str, int], count: int, table_z: float | None, web: bool, saved: str
) -> str:
    """What the operator reads, with the arms floating, when an arm reaches
    too few views wherever the board lies. ``saved``: how to continue the
    run later (empty: nothing is saved yet)."""
    (first, n), *rest = sorted(short.items())
    reach = f"The {first} arm still reaches only {n}"
    reach += "".join(f" and the {side} arm only {m}" for side, m in rest)
    if table_z is None or table_z >= _GOOD_TABLE_Z:
        why = "The table is probably too high for the arms"
        change = "raise Axol with the lift or the Ox Cart, or lower the table"
    else:
        why = "The table is probably too low for the arms"
        change = "lower Axol with the lift or the Ox Cart, or raise the table"
    stop, go_on = ("Stop", "Go on") if web else ("Ctrl+C", "Enter")
    again = f" {saved}" if saved else ""
    return (
        f"{reach} of the {count} views around the board. {why}. The arms float "
        "now. To change the height, lower both arms to the rest pose by hand and "
        f"press {stop}. Then {change}, and run Calibrate cameras again.{again} To "
        "go on at this height, leave the arms and the board where they are and "
        f"press {go_on}. You may then have to guide a wrist camera by hand."
    )


def _plural(n: int, word: str) -> str:
    return f"{n} more {word}{'' if n == 1 else 's'}"


def _eye_covered(cov: Coverage, cells: int = _HEAD_CELLS) -> bool:
    return len(cov.cells) >= cells and cov.quadrants == 4


def head_needs(spots: int, wanted: int, tilted: int, covs: list[Coverage]) -> list[str]:
    """What the head camera step still needs, in the order the panel lists
    it: ``spots``, ``tilts`` (tilted sides) and ``areas`` (image cells and
    quarters, in each eye)."""
    needs = []
    if spots < wanted:
        needs.append("spots")
    if tilted < _HEAD_TILTS:
        needs.append("tilts")
    if not all(_eye_covered(c) for c in covs):
        needs.append("areas")
    return needs


def head_enough(spots: int, wanted: int, tilted: int, covs: list[Coverage]) -> bool:
    """Whether the head camera has the views it needs, in each eye."""
    return not head_needs(spots, wanted, tilted, covs)


def head_targets(
    covs: list[Coverage], cells: int = _HEAD_CELLS
) -> list[tuple[bool, bool]]:
    """The (at most two) quarters of a camera's image the board still needs
    to go to, most missing first, as ``(right half, bottom half)``. Only
    eyes short of ``cells`` cells or of quarters count."""
    half = GRID // 2
    missing: dict[tuple[bool, bool], int] = {}
    for cov in covs:
        if _eye_covered(cov, cells):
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
            f"Tilt it {TILT_DEG:.0f} degrees toward the camera from "
            f"{_plural(_HEAD_TILTS - tilted, 'side')}."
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
    *,
    poses: list[np.ndarray] | None = None,
    current: np.ndarray | None = None,
    hold: str | None = None,
    hold_progress: float = 0.0,
) -> dict[str, Any]:
    """What the control panel draws for the head camera step.

    The image grid with how many eyes saw each cell (rows top to bottom,
    columns left to right in the image), the quarters still needed, where
    the board is now (``board``, image fractions; ``None``: not seen), and
    the counts. Then what explains each requirement:

    * ``hold``: the spot being held, ``state`` one of ``none`` (board not
      seen), ``moving``, ``holding`` (``progress`` 0 to 1 toward a spot),
      ``captured`` (this spot was just kept) or ``same`` (too close to a spot
      already kept), from ``hold`` and ``hold_progress``.
    * ``tilt``: the board's tilt now (``angle`` degrees, ``direction`` in the
      image as :func:`.poses.image_tilt` gives it, ``new``: it would add a
      tilted side), from ``current`` (camera in board; ``None``: not seen).
      ``tilt_min`` is the tilt a side needs, and ``tilt_done`` the image
      directions of the tilted sides kept, from ``poses``.
    * ``areas``: the image cells the eye with the fewest has, of those needed.
    * ``needs``: the requirements still missing (see :func:`head_needs`).

    The step has no time limit: it waits for every requirement, and the
    operator can press Stop.
    """
    width, height = covs[0].width, covs[0].height
    cells = [
        [sum((cu, cv) in cov.cells for cov in covs) for cu in range(GRID)]
        for cv in range(GRID)
    ]
    kept = poses or []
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
        "areas": [min(min(len(c.cells) for c in covs), _HEAD_CELLS), _HEAD_CELLS],
        "needs": head_needs(spots, wanted, tilted, covs),
        "hold": {
            "state": hold or ("none" if board is None else "moving"),
            "progress": round(min(max(hold_progress, 0.0), 1.0), 2),
        },
        **_tilt_fields(kept, current, tilted),
    }


def _tilt_fields(
    kept: list[np.ndarray], current: np.ndarray | None, tilted: int
) -> dict[str, Any]:
    """A guide's tilt dial: the tilt now (``current``, camera in board),
    the tilt a side needs, and the tilted sides of ``kept``."""
    now_tilt = None
    if current is not None:
        angle, direction = image_tilt(current)
        now_tilt = {
            "angle": round(angle, 1),
            "direction": round(direction, 1),
            "new": angle >= TILT_DEG and tilted_views([*kept, current]) > tilted,
        }
    return {
        "tilt": now_tilt,
        "tilt_min": TILT_DEG,
        "tilt_done": [round(image_tilt(kept[i])[1], 1) for i in tilted_indices(kept)],
    }


# A board placement on the table. The next placement in a recording moves
# the board at least this far or turns it at least this much, so the head
# camera and the wrist cameras see it from new places ...
_PLACE_MOVED_M = 0.05
_PLACE_TURNED_DEG = 15.0
# ... and stays this close to the run's first placement, which both arms
# reached: a board pushed far from it leaves an arm short of views.
_PLACE_NEAR_M = 0.15
_PLACE_NEAR_DEG = 45.0
# The board lies flat: tilted at most this much, and within this height of
# the table top measured at the start.
_FLAT_DEG = 10.0
_ON_TABLE_M = 0.03


def board_centre(board_in_root: np.ndarray, size_m: tuple[float, float]) -> np.ndarray:
    """The board's centre in ``root``."""
    w, h = size_m
    return (board_in_root @ np.array([w / 2, h / 2, 0.0, 1.0]))[:3]


def board_yaw(board_in_root: np.ndarray) -> float:
    """Which way the board's x axis points across the table (deg, about
    ``root`` z)."""
    x = board_in_root[:3, 0]
    return math.degrees(math.atan2(float(x[1]), float(x[0])))


def _turn_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class PlaceCheck:
    """One thing a board placement needs: ``label`` for the panel's
    checklist, ``fix`` for the operator when it fails."""

    label: str
    ok: bool
    fix: str


def placement_checks(
    board: np.ndarray | None,
    *,
    size_m: tuple[float, float],
    table_z: float | None,
    previous: np.ndarray | None = None,
    first: np.ndarray | None = None,
) -> list[PlaceCheck]:
    """What a board placement on the table needs, checked: seen by the head
    camera, flat on the table, moved from the recording's ``previous``
    placement, and near the run's ``first`` placement."""
    checks = [
        PlaceCheck(
            "Board seen",
            board is not None,
            "The head camera can't see the whole board. Move the board into "
            "view on the table.",
        )
    ]
    if board is None:
        return checks
    tilt_deg = math.degrees(
        math.acos(min(1.0, max(-1.0, float(-board[2, 2]))))  # board +z is down
    )
    flat = tilt_deg <= _FLAT_DEG and (
        table_z is None or abs(float(board[2, 3]) - table_z) <= _ON_TABLE_M
    )
    checks.append(
        PlaceCheck(
            "Flat on the table",
            flat,
            "Lay the board flat on the table, printed side up.",
        )
    )
    centre = board_centre(board, size_m)
    if previous is not None:
        moved = float(np.linalg.norm(centre - board_centre(previous, size_m)))
        turned = _turn_deg(board_yaw(board), board_yaw(previous))
        checks.append(
            PlaceCheck(
                "Moved from the last place",
                moved >= _PLACE_MOVED_M or turned >= _PLACE_TURNED_DEG,
                f"Move the board at least {_PLACE_MOVED_M * 100:.0f} cm, or turn "
                f"it at least {_PLACE_TURNED_DEG:.0f} degrees, from where it "
                "was last.",
            )
        )
    if first is not None:
        away = float(np.linalg.norm(centre - board_centre(first, size_m)))
        turned = _turn_deg(board_yaw(board), board_yaw(first))
        checks.append(
            PlaceCheck(
                "Near the first place",
                away <= _PLACE_NEAR_M and turned <= _PLACE_NEAR_DEG,
                f"Keep the board within {_PLACE_NEAR_M * 100:.0f} cm of its first "
                f"place, turned less than {_PLACE_NEAR_DEG:.0f} degrees from it, "
                "so both arms reach it.",
            )
        )
    return checks


def _image_fractions(
    lens: Lens, camera_in_root: np.ndarray, points: np.ndarray
) -> list[list[float]] | None:
    """Points in ``root`` as image fractions of the camera, or ``None`` when
    any of them falls outside the image."""
    in_camera = (
        np.linalg.inv(camera_in_root) @ np.c_[points, np.ones(len(points))].T
    ).T
    pixels = lens.project(in_camera[:, :3])
    scale = np.array([lens.width, lens.height], dtype=np.float64)
    out = pixels / scale
    if not np.all(np.isfinite(out)) or np.any(np.abs(out - 0.5) > 1.0):
        return None
    return [[round(float(u), 3), round(float(v), 3)] for u, v in out]


def table_guide(
    lens: Lens,
    head_in_root: np.ndarray,
    *,
    size_m: tuple[float, float],
    board: list[list[float]] | None,
    checks: list[PlaceCheck],
    previous: list[np.ndarray],
    first: np.ndarray | None,
) -> dict[str, Any]:
    """What the control panel draws while the operator places the board on
    the table: the head camera's image with the board now (``board``, image
    fractions), the recording's earlier placements (``previous``), the area
    near the run's first placement (``zone``), and the checklist."""
    w, h = size_m
    corners = np.array([[0, 0, 0, 1], [w, 0, 0, 1], [w, h, 0, 1], [0, h, 0, 1.0]]).T
    earlier = []
    for place in previous:
        outline = _image_fractions(lens, head_in_root, (place @ corners).T[:, :3])
        if outline is not None:
            earlier.append(outline)
    zone = None
    if first is not None:
        centre = board_centre(first, size_m)
        angles = np.linspace(0.0, 2 * math.pi, 24, endpoint=False)
        ring = np.c_[
            centre[0] + _PLACE_NEAR_M * np.cos(angles),
            centre[1] + _PLACE_NEAR_M * np.sin(angles),
            np.full(len(angles), centre[2]),
        ]
        zone = _image_fractions(lens, head_in_root, ring)
    return {
        "kind": "table",
        "aspect": round(lens.width / lens.height, 4),
        "board": board,
        "previous": earlier,
        "zone": zone,
        "checks": [{"label": c.label, "ok": c.ok} for c in checks],
        "ready": all(c.ok for c in checks),
    }


@dataclass(frozen=True)
class ViewTargets:
    """What one wrist camera needs from one recording: distinct poses,
    tilted views and image cells (all four quadrants too)."""

    views: int
    tilted: int
    cells: int


def wrist_short(
    seen: list[np.ndarray], cov: Coverage, want: ViewTargets
) -> dict[str, tuple[int, int]]:
    """What a wrist camera still lacks, as ``{need: (has, wants)}``."""
    out: dict[str, tuple[int, int]] = {}
    views = len(distinct(seen))
    if views < want.views:
        out["views"] = (views, want.views)
    tilted = tilted_views(seen)
    if tilted < want.tilted:
        out["tilted"] = (tilted, want.tilted)
    if want.cells and (len(cov.cells) < want.cells or cov.quadrants < 4):
        out["cells"] = (len(cov.cells), want.cells)
    return out


def short_text(short: dict[str, tuple[int, int]]) -> str:
    """``wrist_short``'s result for the operator: "9 of 12 different views,
    10 of 12 image cells"."""
    names = {
        "views": "different views",
        "tilted": "tilted views",
        "cells": "image cells",
    }
    return ", ".join(
        f"{has} of {wants} {names[k]}" for k, (has, wants) in short.items()
    )


# A wrist camera guided by hand. Once the camera stays within _HAND_STILL_M
# (m) of the board pose it stopped at, and the arm's joints within
# _HAND_STILL_RAD (rad), for _HAND_HOLD_S (s), the motors hold the arms there
# and the operator lets go. A hand on a floating arm bends it, so the joints
# no longer say where the camera is: a view is taken only from an arm its
# motors hold, as in the tours.
_HAND_STILL_M = 0.004
_HAND_STILL_RAD = 0.005
_HAND_HOLD_S = 0.8
# The view counts once the held arm has settled for _HAND_SETTLE_S (s): the
# camera within _HAND_SETTLED_M (m) and the joints within _HAND_STILL_RAD. A
# hand that lets go, or pushes, moves them, and the time starts again. One
# that stays on the arm without moving doesn't show, not in the motors' torque
# either (they hold the arm where it already balanced), which is why the panel
# says when the arm is locked and the operator can let go.
_HAND_SETTLE_S = 1.5
_HAND_SETTLED_M = 0.002
# An arm that hasn't settled after this long (s) floats again, so an operator
# who wants to move on isn't stuck with a stiff arm.
_HAND_GIVE_UP_S = 6.0
# The recording keeps the end of the settled time, this long (s), as the
# view's own phase. Shorter than two of the reader's still spans
# (recording._STILL_S), so it reads one view from it at most.
_HAND_VIEW_S = 0.45
# What wrist_short calls each need, as the guide names them (head_needs).
_GUIDE_NEEDS = {"views": "spots", "tilted": "tilts", "cells": "areas"}


def wrist_guide(
    side: str,
    seen: list[np.ndarray],
    cov: Coverage,
    want: ViewTargets,
    board: list[list[float]] | None,
    *,
    current: np.ndarray | None = None,
    hold: str | None = None,
    hold_progress: float = 0.0,
) -> dict[str, Any]:
    """What the control panel draws while the operator guides a wrist camera
    by hand: :func:`head_guide`'s fields for one camera, with ``kind``
    ``"wrist"`` and the arm's ``side``. ``spots`` counts its distinct views,
    and ``seen`` holds every view kept (camera in board)."""
    kept = [seen[i] for i in distinct(seen)]
    tilted = tilted_views(seen)
    short = wrist_short(seen, cov, want)
    return {
        "kind": "wrist",
        "side": side,
        "aspect": round(cov.width / cov.height, 4),
        "grid": GRID,
        "eyes": 1,
        "cells": [
            [int((cu, cv) in cov.cells) for cu in range(GRID)] for cv in range(GRID)
        ],
        "targets": [[int(r), int(b)] for r, b in head_targets([cov], cells=want.cells)],
        "board": board,
        "spots": [min(len(kept), want.views), want.views],
        "tilts": [min(tilted, want.tilted), want.tilted],
        "areas": [min(len(cov.cells), want.cells), want.cells],
        "needs": [_GUIDE_NEEDS[k] for k in short],
        "hold": {
            "state": hold or ("none" if board is None else "moving"),
            "progress": round(min(max(hold_progress, 0.0), 1.0), 2),
        },
        **_tilt_fields(kept, current, tilted),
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


# How often the motorized head's readings go to the recorder (s).
_HEAD_PERIOD_S = 0.02


class BoardSizeError(StopRun):
    """The board on the table doesn't match the board's settings."""


class ArmContact(StopRun):
    """A move pushed against something: the contact watchdog tripped."""


class UnsafeMove(StopRun):
    """A planned move would bring an arm too close to the table."""


class CannotResume(StopRun):
    """The last run can't be continued: nothing to continue, or the robot
    changed since its Recording A."""


def continue_text(web: bool, hours: float, both: bool = False) -> str:
    """What the operator reads when a run stops with Recording A saved
    (``both``: and Recording B)."""
    how = (
        "turn on Continue the last run"
        if web
        else "run `axol calibration.cameras` with `--resume true`"
    )
    if both:
        return (
            f"Both recordings are saved. Within {hours:g} hours, {how} to check "
            "them without recording again."
        )
    return (
        f"Recording A is saved. Within {hours:g} hours, {how} to record only "
        "Recording B."
    )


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
    # Extra views planned per placement, as a fraction of the views wanted:
    # a view with no clear route from the one before is left out, and the
    # spares take its place.
    spare: float = 0.5
    # A recording keeps adding wrist views until each wrist camera has the
    # checks' distinct poses, tilted views and image cells plus these
    # margins (a view the recording's reader later finds still swaying
    # doesn't count), in up to ``fill_rounds`` rounds per placement.
    views_margin: int = 2
    tilted_margin: int = 1
    cells_margin: int = 2
    fill_rounds: int = 3
    # When a wrist camera is still under the checks' limits after that, the
    # operator guides it by hand (the arms float) until it has them.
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
    # The wall step: after the table, each recording adds one placement of
    # the board taped on a wall in front of the robot, with this many wrist
    # poses per arm.
    wall: bool = False
    wall_a: int = 12
    wall_b: int = 10
    # The gripper step: this many views of the board in each gripper, each
    # held longer than a wrist view (the board swings after a move).
    held: bool = False
    held_views: int = 12
    held_hold_s: float = 1.5
    # How long a gripper takes to close on the board (s).
    grip_s: float = 2.0
    # The most the board may add to a joint's torque (Nm). The contact
    # watchdog leaves what it adds out.
    held_load: float = 3.0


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


class _HandGuided:
    """The arms while the operator guides one: they float, or their motors
    hold them where they are (:attr:`hold`)."""

    def __init__(self, robot: Any, arms: _Arms, plan: RobotPlan) -> None:
        self.robot = robot
        self.arms = arms
        self.plan = plan
        self.hold = False

    async def run(self, done: asyncio.Event) -> None:
        """Float or hold the arms until ``done``."""
        dt = 1.0 / self.plan.float_hz
        due = time.perf_counter()
        held = False
        while not done.is_set():
            # Read once: it can change while a command is on its way, and the
            # first hold must take the arms' place, not the last move's target.
            hold = self.hold
            if not hold:
                await self.robot.gravity_compensate(kd=self.plan.float_kd)
            elif not held:
                await self.arms.hold_here()
            else:
                await self.arms.hold_still()
            held = hold
            due += dt
            await asyncio.sleep(max(0.0, due - time.perf_counter()))


class _Arms:
    """Moves the arms through joint targets, watched for contact."""

    def __init__(self, robot: Any, solver: Any, plan: RobotPlan) -> None:
        self.robot = robot
        self.solver = solver
        self.plan = plan
        self.q_last: np.ndarray | None = None
        # Each gripper's opening (1 open, 0 closed), and what a board in it
        # adds to the arm's joint torques.
        self.grip = {side: _GRIP_OPEN for side in _SIDES}
        self.load: dict[str, np.ndarray] = {}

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
        left = np.append(q[self.solver.left_indices], self.grip["left"])
        right = np.append(q[self.solver.right_indices], self.grip["right"])
        left, right = left.astype(np.float32), right.astype(np.float32)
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
            residuals = self.residuals()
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

    def residuals(self) -> tuple[Any, Any]:
        """Each arm's joint torques above the gravity model, less what a board
        in its gripper adds."""
        left, right = self.robot.torque_residuals()
        return tuple(  # type: ignore[return-value]
            r if r is None or side not in self.load else r - self.load[side]
            for side, r in zip(_SIDES, (left, right), strict=True)
        )

    async def rest_residual(self, side: str, seconds: float = 0.5) -> np.ndarray:
        """One arm's joint torques above the gravity model while it holds
        still (the median over ``seconds``)."""
        rows = []
        for _ in range(max(1, round(seconds * self.plan.rate_hz))):
            await self._send(self._held_target())
            r = self.robot.torque_residuals()[_SIDES.index(side)]
            rows.append(np.asarray(r, dtype=np.float64))
            await asyncio.sleep(1.0 / self.plan.rate_hz)
        return np.median(rows, axis=0)

    async def move_gripper(self, side: str, opening: float) -> None:
        """Open or close one gripper over ``plan.grip_s`` while both arms
        hold still."""
        begin = self.grip[side]
        steps = max(1, round(self.plan.grip_s * self.plan.rate_hz))
        for i in range(1, steps + 1):
            self.grip[side] = begin + (opening - begin) * i / steps
            await self._send(self._held_target())
            await asyncio.sleep(1.0 / self.plan.rate_hz)

    def _held_target(self) -> np.ndarray:
        if self.q_last is None:
            self.q_last = self.current()
        return self.q_last

    async def hold_here(self) -> None:
        """Hold the arms where they are, after they floated."""
        self.robot.reset_command_state()
        self.q_last = self.current()
        await self._send(self.q_last)

    async def hold_still(self) -> None:
        """Send the last target again."""
        if self.q_last is None:
            await self.hold_here()
        else:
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

    def view(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The board corners in a fresh frame and the camera's pose in the
        board (``None``: not seen)."""
        detection = self.detection()
        if detection is None:
            return None
        pose = self.lens.board_pose(self.board.points[detection.ids], detection.pixels)
        if pose is None:
            return None
        return detection.pixels, np.linalg.inv(pose)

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
    # The gripper step's: the clearance with the board in a gripper, the arm
    # whose gripper holds it, and whether every arm so far could do the step.
    _held: HeldClearance | None = None
    holding: str | None = None
    held_ok: bool = True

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
        limits: ProcedureLimits | None = None,
        saved: set[str] | None = None,
        on_saved: Callable[[str], None] | None = None,
        motor_head: Any = None,
    ) -> None:
        self.web_prompts = web_prompts
        # The running motorized head, held still for the run (None: fixed).
        self.motor_head = motor_head
        # The checks the recordings must pass: each wrist camera's views are
        # counted as they come, against these.
        self.limits = limits or ProcedureLimits()
        # The recordings already saved ("A" when this run continues one that
        # stopped): the run records only the others.
        self.saved: set[str] = set(saved or ())
        # Called (on a worker thread) with each recording's label once it is
        # saved.
        self.on_saved = on_saved
        # How long a run can continue from a saved Recording A (hours), for
        # the stop prompt.
        self.resume_within_h = 24.0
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
        # Each wrist camera's pose in the board at every view it saw the
        # board (this recording), and what the recording wants of it.
        self.wrist_seen: dict[str, list[np.ndarray]] = {}
        self.wrist_want = ViewTargets(0, 0, 0)
        self.wrist_floor = ViewTargets(0, 0, 0)
        # Every board placement on the table: the run's first, and this
        # recording's (board in root).
        self.first_place: np.ndarray | None = None
        self.places: list[np.ndarray] = []
        # The operator chose to go on with this recording at a height where
        # an arm reaches too few views.
        self.height_kept = False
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

    @property
    def head_in_root(self) -> np.ndarray:
        """The head camera in root by the robot model, where the head looks."""
        joints = {} if self.motor_head is None else self.motor_head.joints()
        return self.tree.fk("root", "head_camera_left_optical", joints)

    def _check_motor_head(self) -> None:
        """Stop the run when the motorized head let go: its camera moved.

        Raises:
            StopRun: The head stopped.
        """
        if self.motor_head is None or self.motor_head.running:
            return
        why = self.motor_head.fault or "It gave no reason."
        raise StopRun(
            f"The head stopped: {why} This recording wasn't saved.",
            f"The head stopped: {why}",
        )

    def _sides(self) -> list[str]:
        return [side for side in _SIDES if getattr(self.robot, side) is not None]

    @property
    def clearance(self) -> Clearance | None:
        """The table, body and wall gaps the arms keep, and those of a board
        in a gripper (``None`` until the table is measured)."""
        if self._held is not None:
            return self._held  # type: ignore[return-value]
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
        hand. A gripper that holds the board keeps its grip."""
        dt = 1.0 / self.plan.float_hz
        due = time.perf_counter()
        while not done.is_set():
            grip = tuple(0.0 if side == self.holding else None for side in _SIDES)
            await self.robot.gravity_compensate(
                kd=self.plan.float_kd, gripper_targets=grip
            )
            due += dt
            await asyncio.sleep(max(0.0, due - time.perf_counter()))

    async def _countdown(self) -> None:
        self._stop_floated = True
        seconds = self.plan.stop_float_s
        self.say(
            f"Stopped. The arms float for {seconds:.0f} seconds, then turn off. "
            "Lower them to the rest pose by hand now."
            + (
                f" The {self.holding} gripper still holds the board."
                if self.holding is not None
                else ""
            )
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
        """Both recordings, from arms at rest to arms lowered by hand. A
        recording already saved (see ``saved``) isn't recorded again; the
        table is measured and the arms lifted either way."""
        await self._find_table()
        await self._lift_by_hand()
        wall = self.plan.wall
        if "A" not in self.saved:
            await self.record(
                "A",
                self.plan.head_a,
                self.plan.wrist_a,
                2,
                wall=self.plan.wall_a if wall else 0,
            )
        if "B" not in self.saved:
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
        await self._lift_clear(
            "The arms float now. Lift both arms by hand until each gripper is at "
            "least 20 cm above the table, clear of the board and away from the "
            "robot's head. They stay where you leave them. Then press Continue."
        )

    async def _lift_clear(self, text: str, button: str = "Continue") -> None:
        """Float the arms until the operator has lifted each clear of the
        table and the head (asking again until they are), then set each
        arm's raised pose from where it was left."""
        while True:
            await self.float_arms(text, button=button)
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
            button = "Continue"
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
        last_report = 0.0
        last_guide = 0.0
        last_hold = "none"
        held: np.ndarray | None = None
        still_since = 0.0
        # Whether a spot was kept since the board last stopped.
        kept_here = False
        try:
            while True:
                self._check_recording()
                pose = await asyncio.to_thread(self.head.board_pose)
                now = time.monotonic()
                board = None
                camera_in_board = None
                added = False
                hold, progress = "none", 0.0
                if pose is not None:
                    lens = self.head.lens
                    board = board_outline(
                        self.head.last_pixels, lens.width, lens.height
                    )
                    camera_in_board = np.linalg.inv(pose)
                    moved = (
                        held is None
                        or float(np.linalg.norm(held[:3, 3] - pose[:3, 3]))
                        > _HEAD_STILL_M
                    )
                    if moved:
                        held, still_since, kept_here = pose, now, False
                        hold = "moving"
                    elif now - still_since <= _HEAD_HOLD_S:
                        hold = "holding"
                        progress = (now - still_since) / _HEAD_HOLD_S
                    elif len(distinct([*poses, camera_in_board])) > len(poses):
                        poses.append(camera_in_board)
                        added = kept_here = True
                        hold, progress = "captured", 1.0
                        covs[0].add(self.head.last_pixels)
                        if self.head_right is not None:
                            covs[1].add(
                                await asyncio.to_thread(self.head_right.board_pixels)
                            )
                    else:
                        hold = "captured" if kept_here else "same"
                        progress = 1.0
                tilted = tilted_views(poses)
                if head_enough(len(poses), wanted, tilted, covs):
                    self.say("Enough head camera views.")
                    break
                # A new hold state goes out at once; while held, often enough
                # for the panel's hold ring to fill.
                if (
                    added
                    or hold != last_hold
                    or hold == "holding"
                    or now - last_guide > 0.25
                ):
                    last_guide, last_hold = now, hold
                    self._show_guide(
                        head_guide(
                            len(poses),
                            wanted,
                            tilted,
                            covs,
                            board,
                            poses=poses,
                            current=camera_in_board,
                            hold=hold,
                            hold_progress=progress,
                        )
                    )
                if now - last_report > 2.0:
                    last_report = now
                    self.say(head_progress(len(poses), wanted, tilted, covs))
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

    def _spare(self, count: int) -> int:
        """Views planned beyond ``count``, for views left out of the tour."""
        return math.ceil(count * self.plan.spare) if count > 0 else 0

    async def _table_phase(
        self,
        number: int,
        count: int,
        phases: list[Phase],
        last: bool = True,
        first: bool = False,
        text: str | None = None,
        sides: list[str] | None = None,
    ) -> None:
        """One board placement: the operator lays the board down, each arm
        (of ``sides``) moves its wrist camera around it. In a recording's
        ``last`` placement each arm then adds views until its wrist camera
        has what the recording wants (:meth:`_fill`)."""
        if text is None:
            moved = (
                ""
                if first
                else " Put it in a different place, at another angle from before."
            )
            text = (
                "Lay the board flat on the table in front of the robot, with "
                f"nothing else near it.{moved} The arms move around it next."
            )
        if self._table_away:
            text = "Put the table back where it was, at the same height. " + text
            self._table_away = False
        sides = sides or self._sides()
        previous = self.places[-1] if self.places else None
        # Both arms' tours are planned before either moves: a board where an
        # arm reaches too few views is moved first, not found out at the end.
        for attempt in range(_BOARD_MOVES + 1):
            board = await self._place_board(text, previous)
            self.say(f"Found the board {board[0, 3]:.2f} m in front of the robot.")
            tours = await self._plan_tours(sides, board, count)
            short = self._short_tours(tours, count)
            if not short:
                break
            if attempt == _BOARD_MOVES:
                if not self.height_kept:
                    await self._offer_height(short, count)
                    # The arms floated: plan again from where they are now.
                    tours = await self._plan_tours(sides, board, count)
                    short = self._short_tours(tours, count)
                for side, n in short.items():
                    self.say(
                        f"  The {side} arm reaches only {n} of {count} views here. "
                        "It adds views around the board to make up for it."
                    )
                break
            text = _move_board_text(short, count)
        if self.first_place is None:
            self.first_place = board
        self.places.append(board)
        for side in sides:
            routes, skipped = tours[side]
            start = time.time_ns()
            current = await self._visit(
                side, [], self.raised[side], routes=routes, skipped=skipped
            )
            if last:
                current = await self._fill(side, board, current)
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

    async def _held_phase(self, phases: list[Phase]) -> None:
        """The board in each gripper in turn (the gripper step). An arm that
        can't do it is said and left out, here and in Recording B."""
        for side in self._sides():
            for number in (1, 2):
                done = await self._held_arm(side, number, phases)
                if done is not False:
                    break
            if not done and self._recording == "B":
                # Recording A has the step: without it, B's own fit isn't the
                # same measurement, and the two can't be compared.
                raise StopRun(
                    f"Stopped: the {side} arm couldn't do the gripper step in "
                    "Recording B, and Recording A has it.",
                    prompt=f"The {side} arm couldn't do the gripper step in "
                    "Recording B.",
                )
            if not done:
                self.held_ok = False
                self.say(
                    f"Left out the gripper step for the {side} arm. The calibration "
                    "goes on without the gripper step."
                )
                return

    async def _held_arm(
        self, side: str, number: int, phases: list[Phase]
    ) -> bool | None:
        """One arm's gripper step, the ``number``-th time the board is clamped
        in it. Returns whether it gave enough views: ``False`` to clamp the
        board again, ``None`` when the arm has no room for it."""
        other = next((s for s in self._sides() if s != side), None)
        at_other = None if other is None else self._q(other, self._commanded(other))
        self.say(f"Planning where the {side} arm takes the board…")
        offer = await asyncio.to_thread(
            handover,
            self.kin,
            side,
            seed=self.raised[side],
            board=self.board,
            lens=self.head.lens,
            head_in_root=self.head_in_root,
            clearance=self.clearance,
            other=at_other,
        )
        way = (
            None
            if offer is None
            else await asyncio.to_thread(
                self._route, side, self._commanded(side), offer
            )
        )
        if offer is None or way is None:
            self.say(
                f"The {side} arm has no room to hold the board in front of the head "
                "camera here."
            )
            return None
        await self._follow(side, way, hold=0.5)
        without = await self.arms.rest_residual(side)
        await self.ask(
            f"Put the middle of a short side of the board between the {side} "
            "gripper's jaws, about 3 cm deep, with the printed side toward the "
            "robot's head. Hold the board by its far end and keep your fingers "
            "away from the jaws. Then press Close gripper.",
            button="Close gripper",
        )
        self.holding = side
        await self.arms.move_gripper(side, 0.0)
        await self.ask(
            "Let go of the board. If it can move in the jaws, tape it to the "
            "gripper. Then step back, out of the arm's reach, and press Continue. "
            "The arm moves the board in front of the head camera next."
        )
        result = await self._show_board(side, number, offer, at_other, without, phases)
        await self.ask(
            f"Hold the board, then press Open gripper. {result[1]}".strip(),
            button="Open gripper",
        )
        await self.arms.move_gripper(side, _GRIP_OPEN)
        self.arms.load.pop(side, None)
        self.holding = None
        await self.ask(
            f"Take the board away from the {side} gripper and step back, out of "
            "the arm's reach. Then press Continue."
        )
        await self._go_raised(side, hold=0.2)
        return result[0]

    async def _show_board(
        self,
        side: str,
        number: int,
        offer: np.ndarray,
        other: dict[str, float] | None,
        without: np.ndarray,
        phases: list[Phase],
    ) -> tuple[bool | None, str]:
        """Move the board clamped in ``side``'s gripper through its views and
        back. Returns what :meth:`_held_arm` does, and why when it isn't
        ``True``."""
        load = await self.arms.rest_residual(side) - without
        if float(np.abs(load).max()) > self.plan.held_load:
            return False, "The arm feels too much load. The board must hang free."
        self.arms.load[side] = load
        seen = await self._head_sees()
        if seen is None:
            return False, (
                "The head camera can't see the board. Clamp it with the printed "
                "side toward the robot's head."
            )
        names = self.kin.joints[side]
        q = dict(zip(names, self.arms.side_q(self.arms.current(), side), strict=True))
        in_grip = (
            np.linalg.inv(self.tree.fk("root", f"{side}_gripper", q))
            @ self.head_in_root
            @ seen
        )
        clearance = HeldClearance(self.clearance, side, self.board, in_grip, other)
        self.say(f"Planning the {side} arm's views of the board…")
        found = await asyncio.to_thread(
            held_poses,
            self.kin,
            side,
            start=offer,
            in_grip=in_grip,
            board=self.board,
            lens=self.head.lens,
            head_in_root=self.head_in_root,
            clearance=clearance,
            count=self.plan.held_views,
            rng=self.rng,
        )
        if len(found) < MIN_VIEWS + 1:
            return None, "The arm has too little room to move the board here."
        raised = self.raised[side]
        self._held, self.raised[side] = clearance, offer
        try:
            start = time.time_ns()
            # Where the board was clamped is the first view, and the last.
            await self.move({side: offer}, hold=self.plan.held_hold_s)
            views = 1
            for i, target in enumerate(found, start=1):
                self._check_recording()
                steps = await asyncio.to_thread(
                    self._route, side, self._commanded(side), target
                )
                if steps is None:
                    continue
                self.say(f"  {side} arm: view {i} of {len(found)}")
                await self._follow(side, steps, hold=self.plan.held_hold_s)
                if await asyncio.to_thread(self.head.view) is not None:
                    views += 1
            await self._go_raised(side, hold=self.plan.held_hold_s)
            end = time.time_ns()
            again = await self._head_sees()
        finally:
            self._held, self.raised[side] = None, raised
        w, h = self.board.size_m
        middle = np.array([w / 2, h / 2, 0.0])
        if again is None or moved(seen, again, middle) > _HELD_SLIP_M:
            return False, (
                "The board moved in the jaws. Clamp it again and tape it to the "
                "gripper."
            )
        if views < MIN_VIEWS + 1:
            return False, "The head camera saw the board in too few views."
        phases.append(Phase(f"held_{side}", start, end, number, side))
        self.say(f"  {side} arm: {views} views of the board in the gripper")
        return True, ""

    async def _head_sees(self) -> np.ndarray | None:
        """The board in the head camera while it holds still: the middle one
        of a few sightings (``None``: not seen)."""
        poses = []
        for _ in range(20):
            pose = await asyncio.to_thread(self.head.board_pose)
            if pose is not None:
                poses.append(pose)
                if len(poses) == 5:
                    break
            await asyncio.sleep(0.1)
        if len(poses) < 3:
            return None
        at = np.array([p[:3, 3] for p in poses])
        return poses[int(np.argmin(np.linalg.norm(at - np.median(at, axis=0), axis=1)))]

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

    async def _plan_tours(
        self, sides: list[str], board: np.ndarray, count: int
    ) -> dict[str, tuple[list[list[np.ndarray]], int]]:
        """Each arm's routes through ``count`` views around ``board``, and
        how many of them it is short."""
        tours: dict[str, tuple[list[list[np.ndarray]], int]] = {}
        for side in sides:
            q_now = self.arms.side_q(self.arms.current(), side)
            self.say(f"Planning the {side} arm's views…")
            spare = self._spare(count)
            found = await self._plan_wrist(
                side,
                board,
                q_now,
                count=count + spare,
                seen=list(self.wrist_seen.get(side, [])),
            )
            routes, _skipped = await asyncio.to_thread(
                self._plan_tour, side, found, self._commanded(side)
            )
            # The spares stand in for views left out; the rest are dropped.
            routes = routes[: max(count, len(found) - spare)]
            tours[side] = (routes, max(0, count - len(routes)))
        return tours

    @staticmethod
    def _short_tours(
        tours: dict[str, tuple[list[list[np.ndarray]], int]], count: int
    ) -> dict[str, int]:
        """The arms that reach too few views, with how many each reaches."""
        return {
            side: len(routes)
            for side, (routes, _) in tours.items()
            if len(routes) < _enough_views(count)
        }

    async def _offer_height(self, short: dict[str, int], count: int) -> None:
        """An arm reaches too few views wherever the board lies: float the
        arms and offer to stop and change the height, before the operator has
        to guide that arm by hand. Returns, with the arms raised again, when
        they go on at this height; the recording doesn't ask again."""
        saved = (
            continue_text(self.web_prompts, self.resume_within_h)
            if "A" in self.saved
            else ""
        )
        await self._lift_clear(
            _height_text(short, count, self.table_z, self.web_prompts, saved),
            button="Go on",
        )
        self.height_kept = True
        for side in self._sides():
            await self._go_raised(side, hold=0.2)

    async def _place_board(self, text: str, previous: np.ndarray | None) -> np.ndarray:
        """Ask for the board on the table until its placement passes
        :func:`placement_checks`. Meanwhile the control panel shows the head
        camera's view of the board with the checklist. Returns the board in
        ``root``."""
        while True:
            stop = asyncio.Event()
            follow = (
                asyncio.create_task(self._follow_placement(stop, previous))
                if self.web_prompts
                else None
            )
            try:
                await self.ask(text)
            finally:
                stop.set()
                if follow is not None:
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await follow
                    self._show_guide(None)
            board = await self._locate()
            failed = [
                check
                for check in placement_checks(
                    board,
                    size_m=self.board.size_m,
                    table_z=self.table_z,
                    previous=previous,
                    first=self.first_place,
                )
                if not check.ok
            ]
            if not failed:
                return board
            text = " ".join(check.fix for check in failed)

    async def _follow_placement(
        self, stop: asyncio.Event, previous: np.ndarray | None
    ) -> None:
        """Send the table guide (:func:`table_guide`) until ``stop``."""
        lens = self.head.lens
        earlier = list(self.places)
        while not stop.is_set():
            pose = await asyncio.to_thread(self.head.board_pose)
            board = None if pose is None else self.head_in_root @ pose
            outline = (
                None
                if pose is None
                else board_outline(self.head.last_pixels, lens.width, lens.height)
            )
            checks = placement_checks(
                board,
                size_m=self.board.size_m,
                table_z=self.table_z,
                previous=previous,
                first=self.first_place,
            )
            self._show_guide(
                table_guide(
                    lens,
                    self.head_in_root,
                    size_m=self.board.size_m,
                    board=outline,
                    checks=checks,
                    previous=earlier,
                    first=self.first_place,
                )
            )
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), 0.3)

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
                seen = await asyncio.to_thread(camera.view)
                if seen is not None:
                    pixels, camera_in_board = seen
                    self.wrist_cov[side].add(pixels)
                    self.wrist_seen.setdefault(side, []).append(camera_in_board)
        return current

    async def _fill(
        self, side: str, board: np.ndarray, current: np.ndarray
    ) -> np.ndarray:
        """Add views until this wrist camera has what the recording wants
        (``wrist_want``), aimed at what it still lacks, in up to
        ``plan.fill_rounds`` rounds. Stops early when a round adds nothing:
        the arm reaches no more views around this placement."""
        cov = self.wrist_cov.get(side)
        if cov is None or side not in self.wrist:
            return current
        seen = self.wrist_seen.setdefault(side, [])
        for _ in range(self.plan.fill_rounds):
            short = wrist_short(seen, cov, self.wrist_want)
            if not short:
                break
            if not seen:
                self.say(
                    f"  The {side} wrist camera didn't see the board. Check its "
                    "lens and cable."
                )
                break
            self.say(
                f"  {side} wrist camera: {short_text(short)}. Planning more views…"
            )
            views = short.get("views")
            more = 0 if views is None else views[1] - views[0]
            tilted = short.get("tilted")
            cells = "cells" in short
            found = await self._plan_wrist(
                side,
                board,
                current,
                count=more + self._spare(more),
                extra=self.plan.top_up if cells else 0,
                min_cells=GRID * GRID if cells else 0,
                covered=set(cov.cells) if cells else (),
                seen=list(seen),
                tilted=0 if tilted is None else tilted[1] - tilted[0] + 1,
            )
            if not found:
                break
            routes, _skipped = await asyncio.to_thread(
                self._plan_tour, side, found, self._commanded(side)
            )
            # Spares unused stay out, as in the placement's tour.
            routes = routes[: max(more, len(found) - self._spare(more))]
            current = await self._visit(side, [], current, routes=routes)
            if wrist_short(seen, cov, self.wrist_want) == short:
                break
        short = wrist_short(seen, cov, self.wrist_want)
        self.say(
            f"  {side} wrist camera: "
            + (f"{short_text(short)} here" if short else "has the views it needs")
        )
        return current

    def _below_floor(self) -> dict[str, dict[str, tuple[int, int]]]:
        """The wrist cameras still under the checks' limits, with what each
        lacks."""
        out = {}
        for side in self._sides():
            cov = self.wrist_cov.get(side)
            if cov is None or side not in self.wrist:
                continue
            short = wrist_short(self.wrist_seen.get(side, []), cov, self.wrist_floor)
            if short:
                out[side] = short
        return out

    async def _guide_short(self, number: int, phases: list[Phase]) -> None:
        """Before a recording ends: each wrist camera still under the checks'
        limits is guided by hand around the board where it lies (placement
        ``number``), so the run doesn't find out at the end."""
        for side in self._below_floor():
            await self._guide_by_hand(side, number, phases)

    async def _guide_by_hand(self, side: str, number: int, phases: list[Phase]) -> None:
        """The arms float, and the operator moves this arm's wrist camera
        around the board. Where they stop at a view that differs from the
        views kept, the motors hold the arms, the operator lets go, and the
        view counts once the arm has settled (:data:`_HAND_SETTLE_S`); then
        the arms float again. Each view that counts is a phase of the
        recording, so the reader uses those and nothing in between. The
        control panel shows :func:`wrist_guide`. Ends when the
        camera has what the recording wants: there is no time limit, and
        the operator can press Stop. Then the operator lifts the arms clear
        and they go back to their raised poses."""
        camera = self.wrist[side]
        cov = self.wrist_cov[side]
        seen = self.wrist_seen.setdefault(side, [])
        want = self.wrist_want
        self.say(
            f"  {side} wrist camera: {short_text(wrist_short(seen, cov, want))}. "
            "Guide it by hand."
        )
        self._show_guide(wrist_guide(side, seen, cov, want, None))
        await self.ask(
            f"The {side} arm can't reach enough views of the board on its own, so "
            "you guide it by hand. Leave the board where it is. Press Start and the "
            f"arms float. Point the {side} wrist camera at the whole board from a "
            "new angle and hold the arm still until it locks, about a second. Then "
            "you can let go, and the view counts about two seconds later.",
            button="Start",
        )
        done = asyncio.Event()
        guided = _HandGuided(self.robot, self.arms, self.plan)
        moving = asyncio.create_task(guided.run(done))
        try:
            await self._collect_by_hand(
                side, number, camera, cov, seen, guided, moving, phases
            )
        except asyncio.CancelledError:
            guided.hold = False
            await self._countdown()
            raise
        finally:
            self._show_guide(None)
            done.set()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await moving
        await self._lift_clear(
            f"Lift the {side} arm by hand until its gripper is at least 20 cm above "
            "the table, clear of the board and away from the robot's head. Then "
            "press Continue."
        )
        for arm in self._sides():
            await self._go_raised(arm, hold=0.2)

    async def _collect_by_hand(
        self,
        side: str,
        number: int,
        camera: _Camera,
        cov: Coverage,
        seen: list[np.ndarray],
        guided: _HandGuided,
        moving: asyncio.Task[None],
        phases: list[Phase],
    ) -> None:
        """Take a view wherever the operator holds this wrist camera still,
        with the arms held by their motors (see :meth:`_guide_by_hand`),
        until the camera has ``wrist_want``. Each adds a phase."""
        want = self.wrist_want
        # The pose the camera (in the board) and the joints stopped at, since
        # when, and whether its view was kept.
        held: np.ndarray | None = None
        held_q: np.ndarray | None = None
        still_since = 0.0
        kept_here = False
        held_since = 0.0  # when the motors took over
        last_guide = last_report = 0.0
        last_hold = "none"
        while True:
            self._check_recording()
            if moving.done():
                moving.result()  # gravity comp failed: raise its error
                return
            view = await asyncio.to_thread(camera.view)
            q = self.arms.side_q(self.arms.current(), side)
            now = time.monotonic()
            board = None
            current = None
            added = False
            hold, progress = "none", 0.0
            if view is not None:
                pixels, current = view
                lens = self.wrist_lens[side]
                board = board_outline(pixels, lens.width, lens.height)
                within = _HAND_SETTLED_M if guided.hold else _HAND_STILL_M
                moved = (
                    held is None
                    or held_q is None
                    or float(np.linalg.norm(held[:3, 3] - current[:3, 3])) > within
                    or float(np.max(np.abs(held_q - q))) > _HAND_STILL_RAD
                )
                new = differs(current, [seen[i] for i in distinct(seen)])
                if guided.hold:
                    hold = "holding"
                    if moved:
                        held, held_q, still_since = current, q, now
                    elif now - still_since > _HAND_SETTLE_S:
                        if new:
                            end = time.time_ns()
                            start = end - int(_HAND_VIEW_S * 1e9)
                            phases.append(Phase("table", start, end, number, side))
                            seen.append(current)
                            cov.add(pixels)
                            added = kept_here = True
                        hold, progress = "captured" if new else "same", 1.0
                        guided.hold = False
                    else:
                        progress = (now - still_since) / _HAND_SETTLE_S
                elif moved:
                    held, held_q, still_since, kept_here = current, q, now, False
                    hold = "moving"
                elif kept_here or not new:
                    hold, progress = "captured" if kept_here else "same", 1.0
                elif now - still_since <= _HAND_HOLD_S:
                    hold = "moving"
                else:
                    guided.hold = True
                    held_since = still_since = now
                    hold = "holding"
            elif guided.hold:
                held = None  # the board was lost: settle again
            if guided.hold and now - held_since > _HAND_GIVE_UP_S:
                _logger.info(
                    "%s arm didn't settle in %.0f s: it floats again",
                    side,
                    _HAND_GIVE_UP_S,
                )
                guided.hold, held = False, None
            if not wrist_short(seen, cov, want):
                self.say(f"  {side} wrist camera: has the views it needs")
                return
            if (
                added
                or hold != last_hold
                or hold == "holding"
                or now - last_guide > 0.25
            ):
                last_guide, last_hold = now, hold
                self._show_guide(
                    wrist_guide(
                        side,
                        seen,
                        cov,
                        want,
                        board,
                        current=current,
                        hold=hold,
                        hold_progress=progress,
                    )
                )
            if now - last_report > 2.0:
                last_report = now
                self.say(
                    f"  {side} wrist camera: {short_text(wrist_short(seen, cov, want))}"
                )
            await asyncio.sleep(0.1)

    def _check_recording(self) -> None:
        """Stop the run as soon as the recorder fails, not when the
        recording ends.

        Raises:
            RecordingFailed: The recorder reported a capture error.
            StopRun: The motorized head stopped.
        """
        self._check_motor_head()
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
        self.wrist_seen = {side: [] for side in self.wrist_lens}
        self.places = []
        self.height_kept = False
        limits, p = self.limits, self.plan
        views = limits.distinct_a if label == "A" else limits.distinct_b
        self.wrist_floor = ViewTargets(views, limits.tilted, limits.coverage_cells)
        self.wrist_want = ViewTargets(
            views + p.views_margin,
            limits.tilted + p.tilted_margin,
            min(GRID * GRID, limits.coverage_cells + p.cells_margin),
        )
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
            await self._guide_short(placements, phases)
            if self.plan.held and self.held_ok:
                await self._held_phase(phases)
            if wall:
                await self._wall_phase(placements + 1, wall, phases, first=label == "A")
            self._check_motor_head()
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
        self.saved.add(label)
        if self.on_saved is not None:
            await asyncio.to_thread(self.on_saved, label)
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
        if session.holding is not None:
            prompt += (
                f" The {session.holding} gripper still holds the board. Support it "
                "while you lower the arm."
            )
        if "A" in session.saved:
            prompt += " " + continue_text(
                session.web_prompts, session.resume_within_h, "B" in session.saved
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


async def _publish_head(recorder: Any, head: Any) -> None:
    """Send the motorized head's readings to the recorder until cancelled, as
    Collect data's control loop does (``/head/joint_states`` and ``/tf``)."""
    from ..recording.mcap.rings import pack_tick

    offset = time.perf_counter() - time.monotonic()
    while True:
        recorder.publish(
            pack_tick(None, head=head, perf_minus_monotonic=offset),
            {},
            time.perf_counter(),
        )
        await asyncio.sleep(_HEAD_PERIOD_S)


async def run_robot_session(
    cfg: Any,
    board: Board,
    *,
    plan: RobotPlan | None = None,
    say: Callable[[str], None] = print,
) -> Any:
    """Record A and B on this robot and run the procedure on them.

    See :func:`_run_robot_session`. A motorized head is held still, looking at
    the table, until both recordings are made.
    """
    with contextlib.ExitStack() as holding:
        return await _run_robot_session(cfg, board, holding, plan=plan, say=say)


async def _run_robot_session(
    cfg: Any,
    board: Board,
    holding: contextlib.ExitStack,
    *,
    plan: RobotPlan | None = None,
    say: Callable[[str], None] = print,
) -> Any:
    """Record A and B on this robot and run the procedure on them.

    ``cfg`` is the calibration command's config (arms, kinematics, output
    paths, limits). With ``cfg.resume``, the last run that stopped is
    continued (see :mod:`.resume`): only Recording B is recorded, or, with
    both saved, they are only checked. ``holding`` releases the motorized head
    this starts.
    """
    from ..cli.collect_data import (
        _start_mcap_recorder,
        _start_video_relay,
    )
    from ..constants import camera_urdf_path, is_parcel_gripper
    from ..kinematics.solver import KinematicsSolver
    from ..recording.mcap.scene import CameraSource
    from ..recording.mcap.urdf_tree import UrdfTree
    from ..robot import Axol
    from ..robot.head import HeadError
    from ..robot.head_presence import attached
    from ..robot.identity import hub_serial
    from ..settings import resolve_gripper, resolve_jelly_design, resolve_robot_model
    from ..synthetic.motion import ArmKinematics
    from ..zed import stereo_serials
    from ..zed.calibration import SETTINGS_DIR
    from . import resume
    from .head import looking_down

    plan = plan or RobotPlan(
        wall=bool(getattr(cfg, "wall", False)),
        held=bool(getattr(cfg, "gripper", False)),
    )
    # Production mode: Collect data's own cameras, resolution, rate and codec.
    collect = collect_config()
    collect.mcap_topics = ""
    collect.mcap_frames = ""
    collect.operator = "calibration"
    collect.episode_metadata = "calibration_recording=true"
    root = resume.recordings_root(cfg.packages)
    web = bool(getattr(cfg, "web_prompts", False))
    hours = float(getattr(cfg, "resume_within_h", resume.RESUME_WITHIN_H))
    ident = resume.identity(collect, board, hub_serial() or "")
    work: Path | None = None
    if getattr(cfg, "resume", False):
        work = resume_folder(root, ident, hours, web)
        if "B" in resume.saved(work):
            say("Both recordings of the last run are saved. Checking them.")
            return solve_recordings(cfg, board, work, say=say, collect=collect)
        resume.drop_partials(work)
        # Recording B is made the way Recording A was.
        held = bool((resume.load(work) or {}).get("gripper", False))
        if held != plan.held:
            plan.held = held
            say(f"The gripper step is {'on' if held else 'off'}, as in Recording A.")
        say(
            f"Continuing the last run. {resume.describe(work)} This run records "
            "only Recording B."
        )
    elif resume.resumable(root, hours) is not None:
        say(
            "Starting over. The last run's recordings are deleted when this run "
            "saves its Recording A."
        )
    if plan.held and (
        not cfg.axol.has_gripper or is_parcel_gripper(resolve_gripper(cfg.axol.gripper))
    ):
        raise RuntimeError(
            "The gripper step needs the parallel gripper on both arms. Turn off "
            "Gripper step, then run the calibration again."
        )
    if plan.held and attached():
        raise StopRun(
            "The gripper step doesn't work with the motorized head. It needs the "
            "head camera's exact place in the robot model. Turn off Gripper step, "
            "then run the calibration again.",
            "The gripper step doesn't work with the motorized head.",
        )
    try:
        motor_head = holding.enter_context(looking_down())
    except HeadError as exc:
        raise StopRun(str(exc), str(exc)) from exc
    if motor_head is not None:
        say("The head looks down at the table and stays there for the whole run.")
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
    if work is None:
        work = root / time.strftime("%Y%m%dT%H%M%S")
        work.mkdir(parents=True, exist_ok=True)
        resume.start(
            work,
            {**ident, "gripper": plan.held},
            software_version=_software_version(),
        )
    session_folder = work

    def on_saved(label: str) -> None:
        if label == "A" and plan.held and not session.held_ok:
            # Recording B is made the way A was: without the gripper step.
            resume.update(session_folder, gripper=False)
        note_saved(root, session_folder, label)

    try:
        recorder = _start_mcap_recorder(
            collect,
            SimpleNamespace(axol=robot),
            SimpleNamespace(jelly=None, head=motor_head),
            relay,
            expected,
            work,
            250,
            # The relay runs the policy ring beside the dataset branch, which
            # leaves the background cores almost no time for the recorder.
            share_ik_core=True,
        )
    except BaseException:
        relay.shutdown()
        resume.discard_if_unsaved(work)
        raise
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
    publishing: asyncio.Task[None] | None = None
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
                web_prompts=web,
                limits=getattr(cfg, "checks", None),
                saved=set(resume.saved(work)),
                on_saved=on_saved,
                motor_head=motor_head,
            )
            if motor_head is not None:
                publishing = asyncio.create_task(_publish_head(recorder, motor_head))
            session.resume_within_h = hours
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
        if publishing is not None:
            publishing.cancel()
        try:
            recorder.close()
            relay.shutdown()
            restore_cores()
            # The arms are off. The check that follows doesn't need the head.
            holding.close()
        finally:
            # A run that saved nothing leaves nothing behind.
            resume.discard_if_unsaved(work)
    say(f"Both recordings are saved in {work}.")
    return solve_recordings(cfg, board, work, say=say, tree=tree, collect=collect)


def _software_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("almond-axol")
    except PackageNotFoundError:
        return ""


def note_saved(root: Path, folder: Path, label: str) -> None:
    """Note in the run's session file that recording ``label`` is saved.
    Once Recording A is, every other run folder under ``root`` is deleted:
    only the newest run can be continued."""
    from . import resume

    # The recorder numbers episodes on from the files there: the newest is
    # the one just saved.
    files = sorted(folder.glob("episode_*.mcap"))
    if files:
        resume.mark_saved(folder, label, files[-1].name)
    if label == "A":
        resume.prune(root, keep=folder)


def resume_folder(root: Path, ident: dict[str, Any], hours: float, web: bool) -> Path:
    """The last run's folder, to continue it on this robot as it is now.

    Raises:
        CannotResume: There is no run to continue, or the robot, its
            cameras, the image mode, the arms' zeroing or the board changed
            since its Recording A, or that recording is too old.
    """
    from . import resume

    start_over = (
        "turn off Continue the last run" if web else "run it without `--resume`"
    )
    folder = resume.newest(root)
    if folder is None:
        raise CannotResume(
            "There is no stopped run to continue: no saved Recording A was "
            f"found in {root}. Start over: {start_over}.",
            "There is no stopped run to continue.",
        )
    reasons = resume.problems(resume.load(folder) or {}, ident, max_age_h=hours)
    if reasons:
        raise CannotResume(
            "Can't continue the last run. "
            + " ".join(reasons)
            + f" Start over: {start_over}.",
            "The last run can't be continued.",
        )
    return folder


def solve_recordings(
    cfg: Any,
    board: Board,
    folder: Path,
    *,
    say: Callable[[str], None] = print,
    tree: Any = None,
    collect: Any = None,
    source: SavedCalibration | None = None,
) -> Any:
    """Run the procedure (fit A, check B, save the file on PASS) on the two
    recordings a session saved in ``folder``, without the robot.

    ``folder`` is where a run recorded (``episode_*.mcap``) or an evidence
    package (``recording_A.mcap`` and ``recording_B.mcap``, which stay in it).
    A run's folder whose recordings went into the package is deleted.

    ``source`` is the finished calibration ``folder`` belongs to, when it is
    calculated again: the result keeps its robot, date and expiry, and one
    that fails doesn't replace a passing calibration.
    """
    from ..constants import camera_urdf_path, urdf_arm_joint_names
    from ..recording.mcap.urdf_tree import UrdfTree
    from ..robot.identity import hub_serial
    from ..settings import resolve_gripper, resolve_jelly_design, resolve_robot_model
    from . import resume
    from .procedure import WrongHeadError, run

    folder = Path(folder).expanduser()
    # A run's session file says which file is which recording.
    named = resume.saved(folder)
    paths = (
        [named["A"], named["B"]]
        if "A" in named and "B" in named
        else sorted(folder.glob("episode_*.mcap"))
    )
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
    if source is None:
        collect = collect or collect_config()
        codec = collect.mcap_video_codec
        details: dict[str, Any] = {
            "robot_serial": hub_serial() or "",
            "valid_days": cfg.valid_days,
            "identity": {
                "image_mode_setting": f"{collect.dataset_resolution} {collect.fps} fps {codec}"
            },
        }
    else:
        details = {
            "robot_serial": source.robot_serial or hub_serial() or "",
            "measured": (source.calibrated_at, source.due_at),
            "keep_passing": True,
            "identity": {
                "image_mode_setting": source.image_mode_setting,
                "recalculated_from": source.calibration_id,
                "recalculated_with": _software_version(),
            },
        }
    arm_joints = {side: urdf_arm_joint_names(is_left=side == "left") for side in _SIDES}
    stance = None
    if getattr(cfg, "stance_from_lidar", False):
        stance = read_lidar(tree)
        if stance is None:
            say(
                "The lidar gave no steady reading of how the robot stands. "
                "Checking the recordings with the robot taken as standing straight."
            )
    try:
        result = run(
            paths[-2],
            paths[-1],
            board=board,
            tree=tree,
            arm_joints=arm_joints,
            packages=Path(cfg.packages).expanduser(),
            calibration_path=Path(cfg.output).expanduser(),
            limits=cfg.checks,
            progress=say,
            keep_recordings=keep,
            stance=stance,
            **details,
        )
    except WrongHeadError as exc:
        raise StopRun(str(exc), str(exc)) from exc
    if not keep and resume.load(folder) is not None:
        # The recordings are in the evidence package now.
        resume.discard(folder)
    return result
