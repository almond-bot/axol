"""What a gripper's fingers are round, and how they come out from round it.

Jaws that open leave the thing they held between the fingers. The scene can't
show it: the hand hides it, and after a pull it isn't where the scene last saw
it. So the controller keeps where the jaws let go (:class:`LetGo`) until the
fingers are out, and a move that would swing the arm away first backs them out
(:func:`back_out`).

On a robot, a gripper had pulled a box 5 cm by its front wall and opened. The
scene still held the wall where it had been, so the way to rest went sideways
through the wall between the fingers.

Open jaws that went round something and never closed are the same: the gripper
that bumped the box had been put round its wall and sent to rest. A tool that
puts them there says so (``JogController.note_around``), and what the scene saw
there before the arm came shows it too (:func:`straddled`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..kinematics.arm_ik import Obstacles

# Jaws that stopped wider open than HELD, and BLOCKED wider than they were
# sent, hold something (shares of the stroke, 95 mm on the parallel gripper).
# Jaws that close on nothing mostly stop 1 to 4 mm apart: agent/hold.py.
HELD = 0.045
BLOCKED = 0.02
# How far the fingers come back along themselves to be out (m), and the share
# of it a way out must reach.
OUT_M = 0.08
_OUT_SHARE = 0.9
# This far away (m), whatever was held is no longer between the fingers.
GONE_M = 0.20
# The way out, one solve per step (m). The fingers may not press on what is
# between them: they stay within this of where they were across it (m), and
# turn no more than this toward it (rad).
_STEP_M = 0.01
_ACROSS_M = 0.003
_TILT_RAD = np.radians(3.0)
# What is held between two flat fingers leaves the hand free to roll about the
# axis the jaws open along (rad) and to slide sideways (m). An arm at a joint
# limit gets out that way. The least of both first.
_ROLLS = tuple(np.radians([0, 10, -10, 20, -20, 30, -30]))
_SIDES = (0.0, 0.02, -0.02)
# The thing left there, as a sheet between the fingers: from this far behind
# the fingertips to this far ahead of them, and this far to each side (m).
_SHEET_BACK_M = 0.02
_SHEET_AHEAD_M = 0.10
_SHEET_SIDE_M = 0.07
_SHEET_STEP_M = 0.015
# A checked way out holds from this near its start (rad): a step of it.
_WAY_NEAR_RAD = 0.2
# Something is between open jaws when the scene has this many points there that
# it saw with the robot away: this far off each finger, this near the fingers'
# middle, and this far from the fingertips up the fingers (m).
_STRADDLED_LEAST = 2
_OFF_FINGER_M = 0.004
_BESIDE_M = 0.02
_UP_FINGERS_M = (0.012, 0.060)


@dataclass(frozen=True)
class LetGo:
    """Where a gripper let go: its tip pose then (torso frame)."""

    position: np.ndarray
    rotation: np.ndarray
    way: tuple[np.ndarray, ...] = ()
    """The joints (both arms') of a way out that the tool that went in checked
    against the hand's own shape, from here: between two boards, the hand's
    capsules find none."""

    def way_from(self, q: np.ndarray, own: list[int]) -> list[np.ndarray] | None:
        """:attr:`way` for the arm with the joints ``own``, or None when it is
        no longer near the start of it."""
        if not self.way:
            return None
        q = np.asarray(q, np.float64)
        if float(np.abs(self.way[0][own] - q[own]).max()) > _WAY_NEAR_RAD:
            return None
        out = []
        for row in self.way:
            out.append(q.copy())
            out[-1][own] = row[own]
        return out

    @property
    def jaws(self) -> np.ndarray:
        """The axis the jaws open along."""
        return self.rotation[:, 0]

    @property
    def back(self) -> np.ndarray:
        """The way back along the fingers."""
        return self.rotation[:, 2]

    def out(self, position: np.ndarray) -> float:
        """How far a tip at ``position`` has come back (m)."""
        return float((np.asarray(position, np.float64) - self.position) @ self.back)

    def clear(self, position: np.ndarray) -> bool:
        """Whether the fingers of a tip at ``position`` are out."""
        away = float(np.linalg.norm(np.asarray(position, np.float64) - self.position))
        return self.out(position) >= _OUT_SHARE * OUT_M or away >= GONE_M

    def sheet(self) -> np.ndarray:
        """Points of the thing left there."""
        along = np.arange(-_SHEET_AHEAD_M, _SHEET_BACK_M + 1e-9, _SHEET_STEP_M)
        side = np.arange(-_SHEET_SIDE_M, _SHEET_SIDE_M + 1e-9, _SHEET_STEP_M)
        a, s = (g.reshape(-1, 1) for g in np.meshgrid(along, side))
        return self.position + a * self.back + s * self.rotation[:, 1]


def held(measured: float | None, sent: float) -> bool:
    """Whether jaws ``measured`` open and ``sent`` to an opening hold
    something. Without a reading: no."""
    return measured is not None and measured > HELD and measured - sent > BLOCKED


def straddled(
    position: np.ndarray, rotation: np.ndarray, gap: float, scene: Obstacles | None
) -> bool:
    """Whether ``scene`` has something for certain between jaws ``gap`` (m)
    apart at the tip pose given. Points that may be the gripper's own outline
    (not ``solid``) don't count."""
    solid = None if scene is None else getattr(scene, "solid", None)
    if solid is None or gap <= 2.0 * _OFF_FINGER_M:
        return False
    local = (scene.points[solid] - np.asarray(position)) @ np.asarray(rotation)
    between = (
        (np.abs(local[:, 0]) <= gap / 2.0 - _OFF_FINGER_M)
        & (np.abs(local[:, 1]) <= _BESIDE_M)
        & (local[:, 2] >= _UP_FINGERS_M[0])
        & (local[:, 2] <= _UP_FINGERS_M[1])
    )
    return int(between.sum()) >= _STRADDLED_LEAST


def with_sheets(obstacles: Obstacles, left: list[LetGo]) -> Obstacles:
    """``obstacles`` and what the grippers let go of, which stays an obstacle
    however close the arm starts to it."""
    if not left:
        return obstacles
    extra = np.concatenate([one.sheet() for one in left])
    known = obstacles.solid
    if known is None:
        known = np.zeros(len(obstacles.points), dtype=bool)
    hand = obstacles.hand
    if hand is not None:
        hand = with_sheets(hand, left)
    return Obstacles(
        np.concatenate([obstacles.points, extra]),
        radius=obstacles.radius,
        margin=obstacles.margin,
        hand=hand,
        target_m=obstacles.target_m,
        solid=np.concatenate([known, np.ones(len(extra), dtype=bool)]),
    )


def back_out(
    kin: Any, q: np.ndarray, arm: str, left: LetGo, scene: Obstacles | None = None
) -> list[np.ndarray] | None:
    """The joint configurations that bring ``arm``'s fingers out from round
    ``left``, from ``q`` (left out), clear of ``scene`` (as
    :meth:`~.planner.JogPlanner.obstacles_for` prepares it). None without a
    way that doesn't press on it. Place the lift and the fingers first."""
    q = np.asarray(q, np.float64)
    position, rotation = kin.tip(q, arm)
    need = OUT_M - left.out(position)
    if need <= 0.0:
        return []
    ways = sorted(
        ((roll, side) for roll in _ROLLS for side in _SIDES),
        key=lambda way: abs(way[0]) + 5.0 * abs(way[1]),
    )
    steps = max(1, round(need / _STEP_M))
    across = float((position - left.position) @ left.jaws)
    for roll, side in ways:
        at, out = q, []
        for k in range(1, steps + 1):
            share = k / steps
            turn = Rotation.from_rotvec(left.jaws * roll * share).as_matrix()
            goal = position + (left.back * need + left.rotation[:, 1] * side) * share
            step = np.asarray(
                kin.solve(at, arm, (goal, turn @ rotation), obstacles=scene).q,
                np.float64,
            )
            tip, turned = kin.tip(step, arm)
            pressed = abs(float((tip - left.position) @ left.jaws) - across)
            tilt = np.linalg.norm(np.cross(turned[:, 0], rotation[:, 0]))
            if (
                pressed > _ACROSS_M
                or tilt > np.sin(_TILT_RAD)
                or not kin.keeps_clear(at, step, scene)
            ):
                break
            out.append(step)
            at = step
        if len(out) == steps and left.clear(kin.tip(at, arm)[0]):
            return out
    return None
