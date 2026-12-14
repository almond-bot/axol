"""IMU samples from a ZED camera, received by the MCAP recorder.

The ZED GStreamer plugin, built with Axol's IMU patch
(``almond_axol/cli/gst/patches/zed-gstreamer-imu-socket.patch``), sends
every IMU sample of a stereo camera to a Unix datagram socket named by its
``imu-socket`` property. This module binds that socket in the recorder
process and keeps the samples until the capture loop writes them.

Each datagram is one packed, little-endian sample (:data:`PACKET`): the magic
``AXIM``, a format version, the SDK's acquisition time in Unix nanoseconds,
acceleration (m/s², gravity included), angular velocity (deg/s) and the IMU
temperature (°C, NaN when unknown). The camera never waits for this reader:
a sample sent while nothing is bound, or while the queue is full, is lost.

Once a second the plugin also sends the IMU's pose in the camera's left
optical frame (:data:`POSE_PACKET`, magic ``AXIP``): the camera's factory
camera-to-IMU transform, translation in metres and a quaternion ``x, y, z,
w``. The samples are given in that IMU frame. Plugins built before the pose
packet send samples only; the recorder then labels them with the left optical
frame.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

_logger = logging.getLogger(__name__)

PACKET = struct.Struct("<4sIQ3f3ff")
MAGIC = b"AXIM"
VERSION = 1
POSE_PACKET = struct.Struct("<4sI3f4f")
POSE_MAGIC = b"AXIP"
# A camera-to-IMU offset larger than this (m) is not a real one.
_MAX_IMU_OFFSET_M = 0.2
# Samples older than this when they arrive are stale (the SDK can hand out an
# old sample right after the camera opens).
_STALE_S = 2.0
# Kept between polls: 20 s at the IMU's 200 Hz.
_MAX_SAMPLES = 4000
_RECV_BUFFER = 1 << 18
# How often the wall-to-perf_counter offset is re-read. Reading it for every
# packet would add its sampling jitter (about a microsecond) to the spacing
# of consecutive samples; holding it this long still follows clock steps.
_OFFSET_REFRESH_S = 1.0


@dataclass(frozen=True)
class ImuSample:
    """One IMU sample, its time moved onto ``perf_counter``."""

    perf: float
    acceleration: tuple[float, float, float]  # m/s^2, gravity included
    angular_velocity: tuple[float, float, float]  # rad/s
    temperature: float


def parse_packet(data: bytes, wall_minus_perf: float) -> ImuSample | None:
    """One datagram as a sample, or ``None`` when it isn't one."""
    if len(data) != PACKET.size:
        return None
    magic, version, ts_ns, ax, ay, az, gx, gy, gz, temp = PACKET.unpack(data)
    if magic != MAGIC or version != VERSION or ts_ns == 0:
        return None
    values = (ax, ay, az, gx, gy, gz)
    if not all(math.isfinite(v) for v in values):
        return None
    return ImuSample(
        perf=ts_ns / 1e9 - wall_minus_perf,
        acceleration=(ax, ay, az),
        angular_velocity=tuple(math.radians(v) for v in (gx, gy, gz)),  # type: ignore[arg-type]
        temperature=temp,
    )


def parse_pose_packet(data: bytes) -> np.ndarray | None:
    """The IMU's pose in the camera's left optical frame (4x4), or ``None``."""
    if len(data) != POSE_PACKET.size:
        return None
    magic, version, tx, ty, tz, qx, qy, qz, qw = POSE_PACKET.unpack(data)
    if magic != POSE_MAGIC or version != VERSION:
        return None
    values = (tx, ty, tz, qx, qy, qz, qw)
    if not all(math.isfinite(v) for v in values):
        return None
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if abs(norm - 1.0) > 1e-3 or math.sqrt(tx * tx + ty * ty + tz * tz) > (
        _MAX_IMU_OFFSET_M
    ):
        return None
    from ...camera_calibration.file import quaternion_matrix

    out = np.eye(4)
    out[:3, :3] = quaternion_matrix((qx / norm, qy / norm, qz / norm, qw / norm))
    out[:3, 3] = (tx, ty, tz)
    return out


class ImuReceiver:
    """Binds ``path`` and collects samples on a thread of its own."""

    def __init__(self, path: str) -> None:
        self.path = path
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)  # a socket left by an earlier session
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _RECV_BUFFER)
            self._sock.bind(path)
            self._sock.settimeout(0.2)
        except BaseException:
            self._sock.close()
            raise
        self._samples: deque[ImuSample] = deque(maxlen=_MAX_SAMPLES)
        self.received = 0
        self.rejected = 0
        # The IMU's pose in the camera's left optical frame, once the plugin
        # has sent it.
        self.pose: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mcap-imu", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        wall_minus_perf = 0.0
        offset_read_at = -math.inf
        while not self._stop.is_set():
            try:
                data = self._sock.recv(PACKET.size + 64)
            except TimeoutError:
                continue
            except OSError:
                if not self._stop.is_set():
                    _logger.exception("IMU socket %s failed", self.path)
                return
            if data[:4] == POSE_MAGIC:
                pose = parse_pose_packet(data)
                if pose is None:
                    self.rejected += 1
                else:
                    self.pose = pose
                continue
            now = time.perf_counter()
            if now - offset_read_at >= _OFFSET_REFRESH_S:
                wall_minus_perf = time.time() - time.perf_counter()
                offset_read_at = now
            sample = parse_packet(data, wall_minus_perf)
            if sample is None or time.perf_counter() - sample.perf > _STALE_S:
                self.rejected += 1
                continue
            self.received += 1
            self._samples.append(sample)

    def drain(self) -> list[ImuSample]:
        """Every sample received since the last call, oldest first."""
        out = []
        while True:
            try:
                out.append(self._samples.popleft())
            except IndexError:
                return out

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=1.0)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)
