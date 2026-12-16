"""A simulated touch: the torque the arms would feel pushing on something.

The real robot senses contact as torque: each joint's measured torque less
what gravity explains
(:meth:`~almond_axol.teleop.core.VRTeleopCore.push_torques`). The simulator
has no forces, so :class:`SimTouch` makes them up from solid boxes (the
simulated room's table and the items on it): a finger point inside a box
pushes back on every joint of its arm, in proportion to how deep it is
(:data:`STIFFNESS_NM_PER_M`). With ``levers`` each joint gets its share of an
upward push, as on the robot, so a touch can be felt at the fingertips
(:mod:`almond_axol.agent.feel`). What acts on contact (the robot agent's
guarded moves, :mod:`almond_axol.agent.guard`) then works in sim as on the
robot.

The sim backends read it through ``contact_torques()``
(:class:`~almond_axol.jog.backends.SimBackend`,
:class:`~almond_axol.teleop.page.TeleopArbiter` in sim).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Pose = tuple[np.ndarray, np.ndarray]

# Torque per metre a finger point is inside a solid (Nm/m): 3 mm reads as
# 6 Nm, the default contact threshold (VRTeleopConfig.reset_torque_threshold).
STIFFNESS_NM_PER_M = 2000.0
# The parallel gripper's fingers: their lowest part this far past the tip
# frame (m), the jaws this far apart fully open (m), and the length of
# finger checked back from the lowest part (m).
PARALLEL_DROP_M = 0.005
PARALLEL_STROKE_M = 0.095
FINGER_LENGTH_M = 0.05
_ARM_JOINTS = 7


@dataclass(frozen=True)
class Solid:
    """A box: its centre and axes (columns of ``rotation``) in the torso
    frame, and its half sizes along them (m)."""

    centre: np.ndarray
    rotation: np.ndarray
    half: np.ndarray

    def depth(self, points: np.ndarray) -> float:
        """How deep the deepest of ``points`` is inside (m, 0 when none is)."""
        local = np.abs((points - self.centre) @ self.rotation)
        inside = self.half[None, :] - local
        deepest = inside.min(1)
        return float(max(0.0, deepest.max(initial=0.0)))


def parallel_jaws(_side: str, opening: float) -> tuple[float, float]:
    """The parallel gripper's two jaws across the tip frame's X (m)."""
    half = max(0.0, min(1.0, float(opening))) * PARALLEL_STROKE_M / 2.0
    return half, -half


class SimTouch:
    """Made-up torque residuals from fingers pushing into solids.

    Args:
        tips:   The ``(left, right)`` gripper-tip poses for a ``(14,)``
                joint vector (``JogPlanner.tips``), or None before the
                planner starts.
        solids: The solids now, in the torso frame (they move when the
                base or the lift does).
        jaws:   Where each jaw is across the tip frame's X (m) for an arm
                and an opening (0 closed, 1 open).
        drop_m: How far past the tip frame the fingers end (m).
        levers: What an upward push of 1 N at a gripper's tip costs each
                joint of its arm (Nm, ``(7,)``), for a ``(14,)`` joint vector
                and an arm. The joint it loads most then reads
                :data:`STIFFNESS_NM_PER_M`, the others in proportion. None:
                every joint reads that.
    """

    def __init__(
        self,
        tips: Callable[[np.ndarray], tuple[Pose, Pose] | None],
        solids: Callable[[], list[Solid]],
        *,
        jaws: Callable[[str, float], tuple[float, float]] = parallel_jaws,
        drop_m: float = PARALLEL_DROP_M,
        levers: Callable[[np.ndarray, str], np.ndarray] | None = None,
    ) -> None:
        self._tips = tips
        self._solids = solids
        self._jaws = jaws
        self._drop = float(drop_m)
        self._levers = levers

    def finger_points(self, side: str, tip: Pose, opening: float) -> np.ndarray:
        """Points along both jaws (torso frame), from their ends back."""
        position = np.asarray(tip[0], np.float64)
        rotation = np.asarray(tip[1], np.float64)
        x, z = rotation[:, 0], rotation[:, 2]
        end = position - z * self._drop
        out = [end]
        for jaw in self._jaws(side, opening):
            for back in (0.0, FINGER_LENGTH_M / 2.0, FINGER_LENGTH_M):
                out.append(end + x * jaw + z * back)
        return np.asarray(out)

    def __call__(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Each arm's residuals (Nm per arm joint) for the ``(8,)`` arm
        commands ``left`` and ``right`` (seven joints, then the gripper)."""
        q = np.concatenate(
            [np.asarray(left[:_ARM_JOINTS]), np.asarray(right[:_ARM_JOINTS])]
        )
        tips = self._tips(q)
        if tips is None:
            return None, None
        solids = self._solids()
        out: list[np.ndarray] = []
        for side, tip, command in (
            ("left", tips[0], left),
            ("right", tips[1], right),
        ):
            points = self.finger_points(side, tip, float(command[_ARM_JOINTS]))
            depth = max((s.depth(points) for s in solids), default=0.0)
            share = np.ones(_ARM_JOINTS)
            if self._levers is not None and depth > 0.0:
                lever = np.asarray(self._levers(q, side), np.float64)
                share = -lever / max(float(np.abs(lever).max()), 1e-6)
            out.append(share * STIFFNESS_NM_PER_M * depth)
        return out[0], out[1]
