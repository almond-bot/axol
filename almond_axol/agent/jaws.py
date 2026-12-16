"""How far a gripper's jaws can open where it is.

Opening sweeps both fingers outward. Nothing plans that motion: the planner
keeps an arm's path clear, and a jaw that opens next to a box pushes it
away. :func:`room` gives the widest opening whose sweep stays clear of the
points around the gripper (the 3D scene's, and the walls of the containers
the agent surveyed).

Only the parallel gripper's two sliding fingers are known here. The parcel
gripper's plate swings: it isn't checked.
"""

from __future__ import annotations

import numpy as np

# The parallel gripper's fingers in its tip frame (+Z back toward the wrist,
# closing along X), measured from the URDF meshes (tests/test_agent_gentle.py
# checks them): from and to along Z, how far the finger's back is out from
# its inner face, and half its width along Y (m).
FINGERS = (
    (-0.006, 0.030, 0.010, 0.020),
    (0.030, 0.060, 0.021, 0.020),
    (0.060, 0.091, 0.024, 0.035),
)
# The fingers' backs stay this far from a point of the scene (m), and from a
# surveyed container's wall.
SCENE_CLEAR_M = 0.005
WALL_CLEAR_M = 0.010
# A wall counts when it ends this far below the fingertips or higher (m):
# the arm can be a few centimetres lower than its model says.
WALL_BELOW_M = 0.03
# The scene's points count from this far above the fingertips (m), so the
# table under them doesn't.
SCENE_ABOVE_M = 0.010

# A finger that overlaps a wall by less than this (m) only grazes it.
GRAZE_M = 0.004

# Letting go: the jaws open this much wider than they gripped (m), and at
# least the second, or the object may not fall.
RELEASE_M = 0.02
RELEASE_MIN_M = 0.008
# Picking: the jaws open at least this much wider than the object (m).
PICK_MIN_M = 0.008


def room(
    position: np.ndarray,
    rotation: np.ndarray,
    stroke: float,
    now: float,
    want: float,
    points: np.ndarray | None,
    *,
    clear: float,
    below: float,
) -> float:
    """The widest gap (m) up to ``want`` the jaws can open to from ``now``.

    ``position`` and ``rotation`` are the tip frame, ``stroke`` the full
    gap. A point nearer than ``clear`` to where a finger would pass stops it
    there. ``below``: how far under the fingertips points still count (m;
    negative: only from that far above them). What lies between the jaws or
    in the fingers now isn't in their way out. Never less than ``now``."""
    want = min(float(want), float(stroke))
    if points is None or not len(points) or want <= now:
        return max(want, now) if want > now else float(now)
    local = (np.asarray(points, np.float64) - np.asarray(position)) @ np.asarray(
        rotation
    )
    x, y, z = np.abs(local[:, 0]), np.abs(local[:, 1]), local[:, 2]
    widest = want / 2.0
    for k, (z0, z1, back, half) in enumerate(FINGERS):
        low = z0 - below if k == 0 else z0
        near = (z >= low) & (z <= z1) & (y <= half + clear) & (x > now / 2.0 + back)
        if near.any():
            widest = min(widest, float(x[near].min()) - back - clear)
    return max(float(now), 2.0 * widest)


def blocked(
    position: np.ndarray,
    rotation: np.ndarray,
    gap: float,
    points: np.ndarray | None,
    *,
    below: float,
) -> bool:
    """Whether a point is clearly inside a finger with the jaws ``gap`` (m)
    apart: :data:`GRAZE_M` or more from its edges, as a wall's place and the
    arm's are only known that well."""
    if points is None or not len(points):
        return False
    local = (np.asarray(points, np.float64) - np.asarray(position)) @ np.asarray(
        rotation
    )
    x, y, z = np.abs(local[:, 0]), np.abs(local[:, 1]), local[:, 2]
    for k, (z0, z1, back, half) in enumerate(FINGERS):
        low = z0 - below if k == 0 else z0 + GRAZE_M
        if np.any(
            (z >= low)
            & (z <= z1)
            & (y <= half - GRAZE_M)
            & (x >= gap / 2.0)
            & (x <= gap / 2.0 + back - GRAZE_M)
        ):
            return True
    return False
