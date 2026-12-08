"""The robot SDK the agent drives: one interface for sim and the real robot.

Frames:

- **torso**: the IK frame (URDF ``root`` link): +x forward, +y left, +z up.
  Gripper-tip poses, ``move_tip`` targets and :meth:`Robot.pixel_to_point`
  answers are in this frame, in metres.
- **base**: on the floor under the robot (URDF ``floor`` link on Axol on
  Jelly, else the mount's base link). Lidar points are in this frame.
- **world**: the map or sim world. The base pose ``(x, y, yaw)`` is in it.

Quaternions are ``[x, y, z, w]``. Gripper openings are fractions: 0 is
closed, 1 is fully open.

The agent's own code (``run_python`` and saved skills) gets a :class:`Robot`
as ``robot``. Every call checks the session's stop flag, so Stop on the
Agent page ends a running script at its next robot call.
"""

from __future__ import annotations

import abc
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

Arm = Literal["left", "right"]
ARMS: tuple[Arm, Arm] = ("left", "right")


class RobotError(RuntimeError):
    """A command the robot can't carry out (unreachable, not connected...)."""


class Stopped(RobotError):
    """The operator stopped the agent."""

    def __init__(self, message: str = "Stopped by the operator.") -> None:
        super().__init__(message)


@dataclass
class Pose:
    position: np.ndarray
    """``(3,)`` metres."""
    quaternion: np.ndarray
    """``(4,)`` ``[x, y, z, w]``."""

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> Pose:
        T = np.asarray(T, float)
        return cls(T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_quat())

    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(self.quaternion).as_matrix()
        T[:3, 3] = self.position
        return T

    def rpy(self) -> list[float]:
        """Roll, pitch, yaw (rad), extrinsic xyz."""
        return [float(v) for v in Rotation.from_quat(self.quaternion).as_euler("xyz")]

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": [round(float(v), 4) for v in self.position],
            "quaternion": [round(float(v), 4) for v in self.quaternion],
            "rpy": [round(v, 4) for v in self.rpy()],
        }


@dataclass
class MoveResult:
    status: Literal["done", "stopped", "unreachable", "failed"]
    position_error: float = 0.0
    orientation_error: float = 0.0
    duration: float = 0.0
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "done"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "positionErrorM": round(self.position_error, 4),
            "orientationErrorDeg": round(math.degrees(self.orientation_error), 2),
            "durationS": round(self.duration, 2),
        }
        if self.message:
            out["message"] = self.message
        return out


@dataclass
class CameraFrame:
    """One capture: color, optional depth, intrinsics and where the camera was."""

    camera: str
    rgb: np.ndarray
    """``(h, w, 3)`` uint8."""
    K: tuple[float, float, float, float]
    """``(fx, fy, cx, cy)`` pixels."""
    depth: np.ndarray | None = None
    """``(h, w)`` float32 metres along the optical axis; 0 or NaN is no data."""
    T_torso_cam: np.ndarray | None = None
    """4x4 optical frame (+z forward, +x right, +y down) in the torso frame."""
    T_world_cam: np.ndarray | None = None
    stamp: float = field(default_factory=time.time)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.rgb.shape[:2]
        return w, h

    def jpeg(self, quality: int = 80, max_side: int = 1024) -> bytes:
        """The color image as JPEG, scaled down so its long side fits ``max_side``."""
        import cv2

        img = self.rgb
        h, w = img.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (round(w * scale), round(h * scale)))
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not ok:
            raise RobotError("Could not encode the camera image.")
        return buf.tobytes()

    def depth_jpeg(self, max_range: float = 3.0, max_side: int = 1024) -> bytes | None:
        """The depth image as a false-color JPEG (near is warm), or None."""
        if self.depth is None:
            return None
        import cv2

        d = np.nan_to_num(np.asarray(self.depth, np.float32), nan=0.0)
        valid = d > 0
        norm = np.clip(1.0 - d / max_range, 0.0, 1.0)
        img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        img[~valid] = 0
        frame = CameraFrame(self.camera, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), self.K)
        return frame.jpeg(max_side=max_side)

    def depth_at(self, u: float, v: float, window: int = 5) -> float | None:
        """Median valid depth (m) in a small window around pixel ``(u, v)``."""
        if self.depth is None:
            return None
        h, w = self.depth.shape
        iu, iv = int(round(u)), int(round(v))
        if not (0 <= iu < w and 0 <= iv < h):
            raise RobotError(f"Pixel ({u:.0f}, {v:.0f}) is outside the {w}x{h} image.")
        r = max(0, window // 2)
        patch = self.depth[max(0, iv - r) : iv + r + 1, max(0, iu - r) : iu + r + 1]
        patch = patch[np.isfinite(patch) & (patch > 0)]
        return float(np.median(patch)) if patch.size else None

    def point_in_camera(self, u: float, v: float) -> np.ndarray:
        z = self.depth_at(u, v)
        if z is None:
            raise RobotError(
                f"No depth at pixel ({u:.0f}, {v:.0f}) on the {self.camera} camera. "
                "Pick a pixel on a textured surface, or move closer."
            )
        fx, fy, cx, cy = self.K
        return np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])

    def point_in_torso(self, u: float, v: float) -> np.ndarray:
        if self.T_torso_cam is None:
            raise RobotError(
                f"The {self.camera} camera's pose on the robot is unknown."
            )
        p = self.point_in_camera(u, v)
        return self.T_torso_cam[:3, :3] @ p + self.T_torso_cam[:3, 3]

    def project(self, p_torso: np.ndarray) -> tuple[float, float] | None:
        """Pixel of a torso-frame point, or None when it is behind the camera."""
        if self.T_torso_cam is None:
            return None
        T = np.linalg.inv(self.T_torso_cam)
        p = T[:3, :3] @ np.asarray(p_torso, float) + T[:3, 3]
        if p[2] <= 1e-6:
            return None
        fx, fy, cx, cy = self.K
        return float(fx * p[0] / p[2] + cx), float(fy * p[1] / p[2] + cy)


@dataclass
class LidarScan:
    points: np.ndarray
    """``(n, 3)`` metres in the base frame."""
    stamp: float = field(default_factory=time.time)

    def summary(self, rings: int = 16) -> dict[str, Any]:
        """Nearest obstacle per heading sector, for a model to read."""
        pts = np.asarray(self.points, float)
        if not len(pts):
            return {"points": 0}
        body = pts[(pts[:, 2] > 0.05) & (pts[:, 2] < 1.8)]
        out: dict[str, Any] = {"points": int(len(pts))}
        if not len(body):
            return out
        ang = np.degrees(np.arctan2(body[:, 1], body[:, 0]))
        rng = np.hypot(body[:, 0], body[:, 1])
        sectors = []
        width = 360.0 / rings
        for k in range(rings):
            lo = -180.0 + k * width
            sel = (ang >= lo) & (ang < lo + width)
            sectors.append(
                {
                    "headingDeg": round(lo + width / 2, 1),
                    "nearestM": round(float(rng[sel].min()), 2) if sel.any() else None,
                }
            )
        out["nearestBySector"] = sectors
        out["nearestM"] = round(float(rng.min()), 2)
        return out


class Robot(abc.ABC):
    """Arms, grippers, base and sensors, in sim or on the real robot."""

    mode: Literal["sim", "robot"]

    def __init__(self) -> None:
        self.cancel = threading.Event()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:  # noqa: B027 - optional hook
        """Bring the robot up (build the IK model, start loops)."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Stop loops and release resources."""

    def enable(
        self,
        *,
        cancel: threading.Event | None = None,
        notify: Any = None,
    ) -> dict[str, Any]:
        """Turn the robot on (the real robot; the sim is always on)."""
        return {"on": True}

    def disable(self) -> dict[str, Any]:
        """Turn the robot off, arms parked first (the real robot)."""
        return {"on": True}

    def check(self) -> None:
        """Raise :class:`Stopped` when the operator stopped the agent."""
        if self.cancel.is_set():
            raise Stopped()

    def sleep(self, seconds: float) -> None:
        if self.cancel.wait(max(0.0, float(seconds))):
            raise Stopped()

    # -- description and state ---------------------------------------------

    @abc.abstractmethod
    def info(self) -> dict[str, Any]:
        """Model, gripper, what is connected, cameras and their names."""

    @abc.abstractmethod
    def state(self) -> dict[str, Any]:
        """Joints, grippers, tip poses, base pose, lift, whether anything moves."""

    # -- arms --------------------------------------------------------------

    @abc.abstractmethod
    def tip_pose(self, arm: Arm) -> Pose:
        """The gripper tip's pose in the torso frame."""

    @abc.abstractmethod
    def joints(self, arm: Arm) -> np.ndarray:
        """The arm's 7 joint angles (rad)."""

    @abc.abstractmethod
    def move_tip(
        self,
        arm: Arm,
        position: Any,
        quaternion: Any | None = None,
        *,
        wait: bool = True,
    ) -> MoveResult:
        """Plan and run a collision-aware move of the gripper tip to a pose.

        ``quaternion`` None keeps the current orientation. The move goes to
        the closest reachable pose; the result says how close it got.
        """

    @abc.abstractmethod
    def check_reach(
        self, arm: Arm, position: Any, quaternion: Any | None = None
    ) -> dict[str, Any]:
        """Whether the tip can reach a pose, without moving: ``reachable``,
        the closest pose (``reached``), and the position and orientation errors."""

    @abc.abstractmethod
    def move_joints(self, arm: Arm, joints: Any, *, wait: bool = True) -> MoveResult:
        """Move one arm to 7 joint angles (rad) along a collision-aware path.
        Angles outside the joint limits raise :class:`RobotError`. When the
        angles would put the arm into the body or the other arm, it stops
        short and the result is ``unreachable``."""

    @abc.abstractmethod
    def rest(self, *, wait: bool = True) -> MoveResult:
        """Move both arms to the rest pose."""

    @abc.abstractmethod
    def set_gripper(self, arm: Arm, opening: float, *, wait: bool = True) -> None:
        """Open (1) or close (0) a gripper, or anything in between."""

    @abc.abstractmethod
    def gripper(self, arm: Arm) -> float:
        """The gripper's opening (0 closed, 1 open)."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop every motion where it is (arms and base)."""

    # -- base --------------------------------------------------------------

    def has_base(self) -> bool:
        return False

    def base_pose(self) -> tuple[float, float, float] | None:
        """``(x, y, yaw)`` in the world, or None without a base."""
        return None

    def drive(self, vx: float, vy: float, wz: float, seconds: float) -> dict[str, Any]:
        """Drive the base at a body velocity (m/s, m/s, rad/s) for a while."""
        raise RobotError("This robot has no wheeled base.")

    def go_to(
        self, x: float, y: float, yaw: float | None = None, *, tolerance: float = 0.05
    ) -> dict[str, Any]:
        """Drive the base to a world pose (m, m, rad); ``yaw`` None keeps the heading."""
        raise RobotError("This robot has no wheeled base.")

    def set_lift(self, raised: float) -> dict[str, Any]:
        """Move Jelly's lift to a fraction of its travel (1 = fully raised)."""
        raise RobotError("This robot has no lift.")

    # -- sensors -----------------------------------------------------------

    @abc.abstractmethod
    def cameras(self) -> list[str]:
        """Camera names: ``overhead`` (head), ``left_arm``, ``right_arm``."""

    @abc.abstractmethod
    def capture(self, camera: str) -> CameraFrame:
        """A fresh frame from one camera."""

    def lidar(self) -> LidarScan:
        raise RobotError("This robot has no lidar.")

    def scene_obstacles(self, refresh: bool = True) -> list[Any]:
        """The obstacles planned arm moves keep clear of, as
        :class:`~.obstacles.SceneBox` es in the torso frame. ``refresh``
        looks again where the robot sees them with a camera."""
        raise RobotError("This robot can't see obstacles.")

    # -- helpers built on the above ------------------------------------------

    def pixel_to_point(self, camera: str, u: float, v: float) -> np.ndarray:
        """The torso-frame point under pixel ``(u, v)`` of a fresh frame."""
        return self.capture(camera).point_in_torso(u, v)

    def move_tip_relative(
        self,
        arm: Arm,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        *,
        wait: bool = True,
    ) -> MoveResult:
        """Move the tip by an offset (torso frame, metres), keeping its orientation."""
        pose = self.tip_pose(arm)
        target = pose.position + np.array([dx, dy, dz])
        return self.move_tip(arm, target, pose.quaternion, wait=wait)


def top_down_quaternion(yaw: float = 0.0, tilt: float = 0.0) -> np.ndarray:
    """A gripper orientation pointing straight down, turned ``yaw`` about z.

    The gripper approaches along its tip frame's -z, so a top-down grasp has
    the tip frame's z up. ``yaw`` 0 is the rest pose's orientation (fingers
    closing along the torso's x); ``pi / 2`` closes them along y. ``tilt``
    (rad) leans the fingers forward, away from the robot: a 20 to 30 degree
    tilt reaches high table tops that a straight-down grasp can't.
    """
    q = Rotation.from_euler("z", math.pi / 2 + yaw)
    if tilt:
        q = Rotation.from_euler("y", -tilt) * q
    return q.as_quat()


def as_vector(value: Any, n: int, what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != n or not np.all(np.isfinite(arr)):
        raise RobotError(f"{what} needs {n} finite numbers.")
    return arr
