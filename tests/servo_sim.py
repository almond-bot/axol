"""Shared sim fixtures for the servo tests: the Teleop table world seen by
the head camera, and a gripper that moves exactly as commanded."""

from __future__ import annotations

import functools

import numpy as np

from almond_axol.nav.geometry import planar_matrix
from almond_axol.nav.sim import TELEOP_START, teleop_world
from almond_axol.scene.urdf_chain import UrdfChain
from almond_axol.servo.geometry import frame_from_axes, rodrigues
from almond_axol.servo.sim import SimCamera

# The items on the Teleop table, by box index in teleop_world().
RED, GREEN, BLUE, YELLOW = 5, 6, 7, 8
HEAD_LINK = "head_camera_left_optical"


@functools.cache
def _torso_frames() -> tuple[np.ndarray, np.ndarray]:
    """``(T_floor_torso, T_torso_cam)`` of Axol on Jelly v2 with the parcel
    gripper, lift lowered."""
    from almond_axol.constants import urdf_path

    chain = UrdfChain.load(
        urdf_path("mobile", gripper="parcel_v2", jelly="v2", wrist_camera="zed_x_nano")
    )
    return chain.relative("root", "floor", {}), chain.relative(HEAD_LINK, "root", {})


def sim_camera(clock, *, fps: float = 15.0) -> SimCamera:
    """The head camera on the sim robot at TELEOP_START, facing the table."""
    T_floor_torso, T_torso_cam = _torso_frames()
    T_world_torso = planar_matrix(*TELEOP_START) @ T_floor_torso
    return SimCamera(
        teleop_world(),
        T_world_torso,
        T_torso_cam,
        dims=(640, 400),
        fps=fps,
        clock=clock,
    )


DOWN = frame_from_axes(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
"""The gripper pointing down (its +Z, back toward the wrist, up)."""


class PointArm:
    """A gripper that moves at exactly the commanded velocity."""

    def __init__(self, position, rotation=DOWN, *, moves: bool = True) -> None:
        self.p = np.asarray(position, np.float64).copy()
        self.R = np.asarray(rotation, np.float64).copy()
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.moves = moves
        self.halted = False
        self.released = False
        self.commands = 0

    def tip(self):
        return self.p.copy(), self.R.copy()

    def drive(self, linear, angular) -> None:
        self.v = np.asarray(linear, np.float64)
        self.w = np.asarray(angular, np.float64)
        self.commands += 1

    def release(self) -> None:
        self.released = True
        self.v[:] = 0.0
        self.w[:] = 0.0

    def halt(self) -> None:
        self.halted = True
        self.v[:] = 0.0
        self.w[:] = 0.0

    def step(self, dt: float) -> None:
        if not self.moves:
            return
        self.p = self.p + self.v * dt
        angle = float(np.linalg.norm(self.w)) * dt
        if angle > 0:
            self.R = rodrigues(self.w / np.linalg.norm(self.w), angle) @ self.R


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t
