"""How the robot stands: where up is in its ``root`` frame.

The fit levels the arms on the cameras' IMUs (see ``solve.py``), and it
needs to know where up is in ``root`` for that. A robot on a floor that
slopes, or whose base sits a little uneven, leans: up is then off ``root``'s
``z``, and a fit that takes the robot for straight turns both arms on the
shoulder bar by the lean.

On a robot with a lidar (Axol on Jelly v2), the lidar's IMU measures the lean:
the lidar is bolted to the base, which carries the torso without any joint
that tilts. Each recording reads it once while the robot stands still, and
saves it with the recording (:data:`STANCE_KEY` in the episode metadata).
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

# The recording's episode metadata key: up in root, as a JSON list.
STANCE_KEY = "stance_up"
# The lidar's link in the URDF.
LIDAR_LINK = "lidar"
# How long the lidar's IMU is averaged (seconds).
READ_S = 2.0
# How long a lidar woken from idle may take to send its first IMU sample.
WAKE_S = 8.0
# Fewer samples than this, or a reading this far from gravity (m/s²) or this
# unsteady (standard deviation, m/s²), and no stance is taken: the IMU isn't
# streaming, or the robot is moving.
MIN_SAMPLES = 100
GRAVITY = 9.81
MAX_GRAVITY_OFF = 0.6
MAX_UNSTEADY = 0.2
# A lean over this (degrees) is not a lean but a lidar mounted unlike the
# drawing: the stance isn't used.
MAX_LEAN_DEG = 5.0


def up_from_accel(accel: np.ndarray, root_lidar: np.ndarray) -> np.ndarray | None:
    """Up in root (unit) from the lidar IMU's accelerometer samples (``(n,
    3)``, m/s², lidar frame) and the lidar's rotation in root (3x3). None
    when the samples can't give it (see :data:`MIN_SAMPLES`)."""
    accel = np.asarray(accel, np.float64).reshape(-1, 3)
    if len(accel) < MIN_SAMPLES:
        return None
    mean = accel.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if abs(norm - GRAVITY) > MAX_GRAVITY_OFF:
        return None
    if float(accel.std(axis=0).max()) > MAX_UNSTEADY:
        return None
    up = np.asarray(root_lidar, np.float64)[:3, :3] @ (mean / norm)
    if lean_deg(up) > MAX_LEAN_DEG:
        return None
    return up


def lean_deg(up: np.ndarray) -> float:
    """How far (degrees) ``up`` (in root) is from root's ``z``."""
    up = np.asarray(up, np.float64)
    return math.degrees(math.acos(float(np.clip(up[2] / np.linalg.norm(up), -1, 1))))


def describe(up: np.ndarray) -> str:
    """``"0.6 degrees back and 0.4 degrees to the right"``: which way the
    robot leans (root: +x forward, +y left). A part under 0.05 degrees is
    left out."""
    up = np.asarray(up, np.float64) / np.linalg.norm(up)
    # Leaning forward tips root's z forward, so up in root points back.
    forward = math.degrees(math.atan2(-up[0], up[2]))
    left = math.degrees(math.atan2(-up[1], up[2]))
    parts = []
    if round(abs(forward), 1) > 0:
        parts.append(
            f"{abs(forward):.1f} degrees {'forward' if forward > 0 else 'back'}"
        )
    if round(abs(left), 1) > 0:
        parts.append(
            f"{abs(left):.1f} degrees to the {'left' if left > 0 else 'right'}"
        )
    return " and ".join(parts) or "less than 0.1 degrees"


def root_lidar(tree: Any) -> np.ndarray:
    """The lidar's pose in root (4x4). The lidar hangs off the base, beside
    the lift that carries root; the lift only slides, so the rotation holds
    at any height."""
    top = tree.root
    return np.linalg.inv(tree.fk(top, "root", {})) @ tree.fk(top, LIDAR_LINK, {})


def read_lidar(
    tree: Any, seconds: float = READ_S, wake_s: float = WAKE_S
) -> np.ndarray | None:
    """Up in root from the lidar's IMU, read for ``seconds``. None on a robot
    without a lidar, or when the lidar doesn't answer or the robot moves.

    When another program holds the lidar (the server does), its copy only
    flows while the lidar streams, and nothing may have asked it to: the
    lidar is told to stream, and its first IMU sample is awaited for up to
    ``wake_s`` (it spins up from idle)."""
    if not tree.has_link(LIDAR_LINK):
        return None
    try:
        from ..lidar import livox
        from ..lidar.config import LidarConfig
        from ..lidar.stream import LidarStream

        config = LidarConfig.load()
        if not config.lidar_ip or not config.host_ip:
            return None
        with LidarStream(config) as stream:
            opened = time.monotonic()
            if stream.shared:
                with livox.LivoxClient(config.lidar_ip, config.host_ip) as client:
                    client.configure_streams(
                        config.host_ip,
                        point_port=config.point_port,
                        imu_port=config.imu_port,
                    )
                    faults = client.status().faults
                if faults:
                    _logger.warning(
                        "the lidar reports faults %s",
                        ", ".join(f"0x{code:08x}" for code in faults),
                    )
            while (
                not stream.imu_between(opened, time.monotonic())
                and time.monotonic() - opened < wake_s
            ):
                time.sleep(0.1)
            start = time.monotonic()
            time.sleep(seconds)
            samples = stream.imu_between(start, time.monotonic())
    except Exception:  # noqa: BLE001 - no lidar: the fit takes the robot as straight
        _logger.warning("could not read the lidar's IMU", exc_info=True)
        return None
    accel = np.array([s.accel for s in samples], np.float64)
    up = up_from_accel(accel, root_lidar(tree))
    if up is None:
        _logger.warning(
            "the lidar's IMU gave no steady reading (%d samples); taking the "
            "robot as standing straight",
            len(samples),
        )
    return up


def from_metadata(metadata: Mapping[str, Mapping[str, str]]) -> np.ndarray | None:
    """The stance saved with a recording (``Recording.metadata``), or None."""
    text = metadata.get("episode", {}).get(STANCE_KEY)
    if not text:
        return None
    try:
        up = np.asarray(json.loads(text), np.float64)
    except (TypeError, ValueError):
        return None
    if up.shape != (3,) or not np.all(np.isfinite(up)) or np.linalg.norm(up) < 0.5:
        return None
    return up / np.linalg.norm(up)


def to_metadata(up: np.ndarray) -> str:
    """The metadata value for :data:`STANCE_KEY`."""
    return json.dumps([round(float(v), 6) for v in np.asarray(up, np.float64)])
