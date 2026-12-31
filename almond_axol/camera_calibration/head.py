"""The motorized head in the camera calibration.

The fixed head's camera is bolted to ``root``. The motorized head's turns with
the pan and tilt motors, so its mount is the last link they move
(:data:`MOUNT`), and every head camera view carries the angles the motors read
(``Frame.joints``). A tilt motor whose zero is a little off turns the camera
about the same axis as a different mount would, so the fitted mount takes it
in and holds at every tilt. A pan zero that is off is taken in only at the
tilt of the calibration.

A run holds the head still, looking down at the table (:data:`LOOK_DOWN_DEG`):
looking straight ahead, its camera can't see the board there.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from ..kinematics.calibrated import (
    HEAD_JOINTS,
    MAX_HEAD_CAMERA_DEG,
    MAX_HEAD_CAMERA_MM,
)

# The link the motorized head's camera is fixed to.
MOUNT = "head_tilt"
# Where a run holds the head (degrees, up is positive). A board 35 to 70 cm
# out on the table is then well inside the image, whatever the table's
# height, and the tilt stays inside its soft limit (-55).
LOOK_DOWN_DEG = -50.0
# How far (mm, degrees) the camera may be from the model's place: that place
# is an estimate, so it gets more room than the fixed head's.
CAD_LIMITS = (MAX_HEAD_CAMERA_MM, MAX_HEAD_CAMERA_DEG)

# The head has settled when it is this near its target and moved less than
# _STILL_RAD over _STILL_S.
_NEAR_RAD = math.radians(3.0)
_STILL_RAD = math.radians(0.1)
_STILL_S = 0.5
_SETTLE_TIMEOUT_S = 10.0


def motorized(tree: Any) -> bool:
    """Whether the robot model ``tree`` has the motorized head."""
    joints = getattr(tree, "joints", None) or {}
    return all(name in joints for name in HEAD_JOINTS)


def head_mount(tree: Any) -> str:
    """The link the head camera is fixed to."""
    return MOUNT if motorized(tree) else "root"


def mount_pose(tree: Any, joints: Mapping[str, float]) -> np.ndarray:
    """The head camera's mount in ``root`` with the head at ``joints``."""
    if not motorized(tree):
        return np.eye(4)
    return tree.fk("root", MOUNT, {n: joints.get(n, 0.0) for n in HEAD_JOINTS})


def has_angles(joints: Mapping[str, float]) -> bool:
    """Whether a view's readings say where the motorized head was."""
    return all(name in joints for name in HEAD_JOINTS)


def _settle(head: Any) -> None:
    """Wait until ``head`` is still at its target.

    Raises:
        HeadError: It stopped, or didn't get there.
    """
    from ..robot.head import HeadError

    deadline = time.monotonic() + _SETTLE_TIMEOUT_S
    since, at = time.monotonic(), head.position
    while time.monotonic() < deadline:
        time.sleep(0.05)
        if not head.running:
            raise HeadError(f"The head stopped: {head.fault or 'no reason given'}")
        now, target = head.position, head.target
        if max(abs(a - b) for a, b in zip(now, at, strict=True)) > _STILL_RAD:
            since, at = time.monotonic(), now
        near = max(abs(a - b) for a, b in zip(now, target, strict=True)) < _NEAR_RAD
        if near and time.monotonic() - since >= _STILL_S:
            return
    raise HeadError(
        "The head didn't reach its position. Check that nothing blocks it, then "
        "try again."
    )


@contextlib.contextmanager
def looking_down() -> Iterator[Any]:
    """Hold the motorized head still, looking at the table. Yields the running
    :class:`~almond_axol.robot.head.Head`, or ``None`` on a robot without one.

    Raises:
        HeadError: The head can't be held there.
    """
    from ..robot.head import HeadConfig, HeadError, hold_straight_ahead, release
    from ..robot.head_presence import attached

    if not attached():
        yield None
        return
    head = hold_straight_ahead(HeadConfig())
    if head is None:
        raise HeadError(
            "The head can't be held still, so its camera can't be calibrated. "
            "Check the message above, then try again."
        )
    try:
        head.set_target(
            0.0,
            math.radians(LOOK_DOWN_DEG),
            speed=math.radians(head.config.return_speed),
        )
        _settle(head)
        yield head
    finally:
        release(head)
