"""The gripper step: the board held in each gripper in turn while the head
camera watches the arm move it.

The table and wall views see the board through the wrist cameras, so they
can't tell an arm that sits turned on the shoulder bar from a head camera that
sits turned the other way. A board in the gripper can: the head camera sees
the arm itself. These views hold the head camera at its place in the robot
model and measure each arm against it (:func:`.procedure.fit`, ``held``).

This module is the geometry: where an arm offers its gripper to the operator
(:func:`handover`), the poses it then moves the board through
(:func:`held_poses`), what the board and the arm holding it keep clear of
(:class:`HeldClearance`), and how well a calibration puts the board where the
head camera sees it (:func:`agreement`). :mod:`.robot` runs the step.

The operator clamps the board by a short side. The jaws close along the
gripper frame's x axis and the gripper points along its -z, so the board
stands ahead of the gripper with its face along x. Which way round it is and
how deep it sits are measured by the head camera once it is clamped.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .poses import _detectable, _solid, path_margin

# The recording phases, and the link that holds the board in each.
HELD = {"held_left": "left_gripper", "held_right": "right_gripper"}
# The fewest views per arm a recording needs before they are used.
MIN_VIEWS = 6
# How deep (m) the board's edge is expected between the jaws.
GRIP_DEPTH_M = 0.03
# Gaps (m) the board keeps: to the table, the head and its camera, the rest
# of the body, a wall, either arm (its own from the elbow to the wrist).
BOARD_TABLE_M = 0.05
BOARD_HEAD_M = 0.12
BOARD_BODY_M = 0.06
BOARD_ARM_M = 0.03
BOARD_OTHER_ARM_M = 0.08
# The link past which the arm holding the board is next to it by design.
_AT_THE_BOARD = "w1"
# The farthest (rad) a joint goes from the pose the board was clamped at.
_MAX_SWING_RAD = math.radians(60.0)
# The corners a planned view must show, as a share of the board's.
_SEEN = 0.6


def expected_grip(board: Any, tool: np.ndarray, flipped: bool) -> np.ndarray:
    """The board in the gripper frame, clamped by the middle of a short side
    with its printed face along the gripper's +x (-x when ``flipped``)."""
    w, h = board.size_m
    face = -1.0 if flipped else 1.0
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([-face, 0.0, 0.0])
    out = np.eye(4)
    out[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    # The printed squares end half a square inside the board's edge.
    ahead = 0.5 * board.square_m - GRIP_DEPTH_M + w / 2
    centre = tool[:3, 3] + ahead * x
    out[:3, 3] = centre - out[:3, :3] @ np.array([w / 2, h / 2, 0.0])
    return out


def _outline(board: Any, step: float = 0.05) -> np.ndarray:
    """Points over the whole board (its border too), in the board frame."""
    w, h = board.size_m
    m = board.square_m
    xs = np.linspace(-m, w + m, max(2, math.ceil((w + 2 * m) / step) + 1))
    ys = np.linspace(-m, h + m, max(2, math.ceil((h + 2 * m) / step) + 1))
    return np.array([[x, y, 0.0] for x in xs for y in ys])


def _below(tree: Any, link: str, other: str) -> bool:
    """Whether ``other`` is ``link`` or hangs from it."""
    try:
        tree.path(link, other)
    except KeyError:
        return False
    return True


class HeldClearance:
    """The arms' clearance with a board in one gripper: ``inner``'s gaps, and
    the board's own to the table, the body, the walls and both arms.

    ``in_grip`` is the board in the gripper's link, ``other`` the other arm's
    joints (it stays still while this one moves).
    """

    def __init__(
        self,
        inner: Any,
        side: str,
        board: Any,
        in_grip: np.ndarray,
        other: Mapping[str, float] | None,
    ) -> None:
        self.inner = inner
        self.kin = inner.kin
        self.side = side
        self.grip_in_tool = np.linalg.inv(self.kin.tool)
        self.points = _outline(board) @ in_grip[:3, :3].T + in_grip[:3, 3]
        self.spread = float(np.hypot(0.05, 0.05)) / 2.0
        self.head = np.array([m >= 0.1 for _, _, m in inner.body], dtype=bool)
        kin, parts = self.kin, inner.parts[side]
        self.own = np.array(
            [not _below(kin.tree, f"{side}_{_AT_THE_BOARD}", s.link) for s in parts],
            dtype=bool,
        )
        self.other = "right" if side == "left" else "left"
        self.other_at = (
            None if other is None else inner._centers(self.other, other)  # noqa: SLF001
        )

    def board_margin(self, q: Mapping[str, float]) -> float:
        """The board's smallest gap less what it needs (m)."""
        inner = self.inner
        gripper = self.kin.tcp(self.side, q) @ self.grip_in_tool
        pts = self.points @ gripper[:3, :3].T + gripper[:3, 3]
        worst = float(pts[:, 2].min()) - inner.table_z - BOARD_TABLE_M
        for point, normal in inner.walls:
            worst = min(worst, float(((pts - point) @ normal).min()) - BOARD_TABLE_M)
        if len(inner.body):
            local = np.einsum(
                "bji,pbj->pbi",
                inner._box_rot,  # noqa: SLF001
                pts[:, None, :] - inner._box_pos[None],  # noqa: SLF001
            )
            out = np.maximum(np.abs(local) - inner._box_half[None], 0.0)  # noqa: SLF001
            gaps = np.linalg.norm(out, axis=2).min(axis=0) - inner._box_round  # noqa: SLF001
            need = np.where(self.head, BOARD_HEAD_M, BOARD_BODY_M)
            worst = min(worst, float((gaps - need).min()))
        for centres, radii, need in (
            (
                inner._centers(self.side, q)[self.own],  # noqa: SLF001
                inner._radius[self.side][self.own],  # noqa: SLF001
                BOARD_ARM_M,
            ),
            (self.other_at, inner._radius[self.other], BOARD_OTHER_ARM_M),  # noqa: SLF001
        ):
            if centres is None or not len(centres):
                continue
            away = np.linalg.norm(pts[:, None, :] - centres[None], axis=2) - radii
            # The points are a few centimetres apart: a part can be nearer
            # the board between them.
            worst = min(worst, float(away.min()) - self.spread - need)
        return worst

    def margin(self, side: str, q: Mapping[str, float]) -> float:
        if side != self.side:
            return self.inner.margin(side, q)
        return min(self.inner.margin(side, q), self.board_margin(q))


def _seen(lens: Any, board_in_camera: np.ndarray, board: Any) -> bool:
    """Whether the detector should find most of the board in this view."""
    found = _solid(
        _detectable(lens, np.linalg.inv(board_in_camera), board.points, board.square_m),
        lens.width,
        lens.height,
    )
    return len(found) >= _SEEN * len(board.points)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def handover(
    kin: Any,
    side: str,
    *,
    seed: np.ndarray,
    board: Any,
    lens: Any,
    head_in_root: np.ndarray,
    clearance: Any,
    other: Mapping[str, float] | None,
) -> np.ndarray | None:
    """The arm's joints where the operator clamps the board: the gripper
    points ahead in front of the head camera, with the jaws set so the board
    faces it. ``None`` when no such pose is clear.

    Of the poses that are clear, with the board and without it, the one with
    the most room.
    """
    names = kin.joints[side]
    start = dict(zip(names, np.asarray(seed, float), strict=True))
    out = 1.0 if side == "left" else -1.0
    camera = head_in_root[:3, 3]
    w, _h = board.size_m
    reach = w / 2 + 0.5 * board.square_m - GRIP_DEPTH_M
    grips = {f: expected_grip(board, kin.tool, f) for f in (False, True)}
    checks = {
        f: HeldClearance(clearance, side, board, g, other) for f, g in grips.items()
    }
    best: tuple[float, np.ndarray] | None = None
    for x in (0.28, 0.34, 0.40):
        for y in (0.14, 0.20, 0.26):
            for z in (0.18, 0.24, 0.30):
                for yaw in (0.0, 25.0, -25.0):
                    tip = np.array([x, out * y, clearance.table_z + z])
                    a = math.radians(yaw)
                    ahead = np.array([math.cos(a), -out * math.sin(a), 0.0])
                    face = _unit(camera - (tip + reach * ahead))
                    ahead = _unit(ahead - (ahead @ face) * face)
                    for flipped in (False, True):
                        gx = -face if flipped else face
                        gz = -ahead
                        target = np.eye(4)
                        target[:3, :3] = np.column_stack([gx, np.cross(gz, gx), gz])
                        target[:3, 3] = tip
                        q, err = kin.solve(side, target, start, iterations=80)
                        got = kin.tcp(side, q)
                        if err > 2e-3 or _turn(got, target) > 0.02:
                            continue
                        room = checks[flipped].margin(side, q)
                        if room < 0.0:
                            continue
                        in_camera = (
                            np.linalg.inv(head_in_root)
                            @ got
                            @ np.linalg.inv(kin.tool)
                            @ grips[flipped]
                        )
                        if not _seen(lens, in_camera, board):
                            continue
                        values = np.array([q[n] for n in names])
                        # Room past 8 cm is no better: then the shortest way.
                        far = float(np.abs(values - np.asarray(seed, float)).max())
                        score = min(room, 0.08) - 0.02 * far
                        if best is None or score > best[0]:
                            best = (score, values)
    return None if best is None else best[1]


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """The angle (rad) between two poses."""
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return math.acos(min(1.0, max(-1.0, float(c))))


def held_poses(
    kin: Any,
    side: str,
    *,
    start: np.ndarray,
    in_grip: np.ndarray,
    board: Any,
    lens: Any,
    head_in_root: np.ndarray,
    clearance: HeldClearance,
    count: int,
    rng: np.random.Generator,
    tries: int = 1500,
) -> list[np.ndarray]:
    """Joint targets that show the head camera the board held at ``in_grip``
    from all over its view, near and far, turned each way.

    Each is clear with a clear straight way from ``start`` (:func:`handover`'s
    pose). They are chosen to be as far apart in the joints as they can be:
    every joint then moves, which is what tells the joints' offsets from the
    arm's turn on the shoulder bar.
    """
    from scipy.spatial.transform import Rotation

    names = kin.joints[side]
    q0 = np.asarray(start, float)
    seed = dict(zip(names, q0, strict=True))
    to_camera = np.linalg.inv(head_in_root)
    grip_in_tool = np.linalg.inv(kin.tool)
    first = to_camera @ kin.tcp(side, seed) @ grip_in_tool @ in_grip
    w, h = board.size_m
    middle = np.array([w / 2, h / 2, 0.0])
    from_grip = np.linalg.inv(in_grip)
    found: list[np.ndarray] = []
    for _ in range(tries):
        if len(found) >= 3 * count:
            break
        pose = np.eye(4)
        turn = Rotation.from_rotvec(np.radians(rng.uniform(-32.0, 32.0, 3)))
        pose[:3, :3] = turn.as_matrix() @ first[:3, :3]
        u = rng.uniform(0.15, 0.85) * lens.width
        v = rng.uniform(0.2, 0.85) * lens.height
        ray = lens.rays(np.array([[u, v]]))[0]
        centre = _unit(ray) * rng.uniform(0.35, 0.75)
        pose[:3, 3] = centre - pose[:3, :3] @ middle
        if not _seen(lens, pose, board):
            continue
        target = head_in_root @ pose @ from_grip @ kin.tool
        q, err = kin.solve(side, target, seed, iterations=60)
        if err > 2e-3 or _turn(kin.tcp(side, q), target) > 0.02:
            continue
        values = np.array([q[n] for n in names])
        if np.abs(values - q0).max() > _MAX_SWING_RAD:
            continue
        if path_margin(side, q0, values, clearance) >= 0.0:
            found.append(values)
    chosen: list[np.ndarray] = [q0]
    while found and len(chosen) < count + 1:
        gaps = [min(float(np.linalg.norm(q - c)) for c in chosen) for q in found]
        i = int(np.argmax(gaps))
        if gaps[i] < math.radians(4.0):
            break
        chosen.append(found.pop(i))
    return chosen[1:]


def moved(first: np.ndarray, again: np.ndarray, middle: np.ndarray) -> float:
    """How far (m) the board's middle and its outer edge moved between two
    sightings with the arm at the same joints: more than the camera's noise
    means it slipped in the jaws."""
    a = first[:3, :3] @ middle + first[:3, 3]
    b = again[:3, :3] @ middle + again[:3, 3]
    return float(np.linalg.norm(a - b)) + _turn(first, again) * float(
        np.linalg.norm(middle)
    )


def held_views(recording: Any) -> list[Any]:
    """A recording's head camera views of the board in a gripper; none unless
    each arm has at least :data:`MIN_VIEWS`."""
    views = [f for f in recording.frames.get("head_left", []) if f.phase in HELD]
    for phase in HELD:
        if sum(f.phase == phase for f in views) < MIN_VIEWS:
            return []
    return views


def agreement(
    rig: Any, recording: Any, board: Any, views: Sequence[Any]
) -> dict[str, dict[str, float]]:
    """How well ``rig`` puts the board in each gripper where the head camera
    sees it, by arm: with one place in the gripper per clamping, how far the
    board's middle is off over the views (mm), and its angle (degrees)."""
    from .checks import _average, board_pose
    from .solve import fk_turned

    w, h = board.size_m
    middle = np.array([w / 2, h / 2, 0.0])
    out: dict[str, dict[str, float]] = {}
    for phase, link in HELD.items():
        groups: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for frame in views:
            if frame.phase != phase:
                continue
            seen = board_pose(recording.lenses[frame.camera], board, frame)
            if seen is None:
                continue
            q = {n: v + rig.offsets.get(n, 0.0) for n, v in frame.joints.items()}
            grip = fk_turned(rig.tree, "root", link, q, rig.arm_mounts, rig.joint_axes)
            groups.setdefault(frame.placement, []).append(
                (grip, rig.camera("head_left", frame.joints) @ seen)
            )
        off, turned = [], []
        for pairs in groups.values():
            place = _average([np.linalg.inv(g) @ b for g, b in pairs])
            for grip, seen in pairs:
                put = grip @ place
                off.append(
                    float(
                        np.linalg.norm(
                            put[:3, :3] @ middle
                            + put[:3, 3]
                            - seen[:3, :3] @ middle
                            - seen[:3, 3]
                        )
                    )
                )
                turned.append(_turn(put, seen))
        if off:
            out[phase.removeprefix("held_")] = {
                "views": len(off),
                "rms_mm": 1000.0 * float(np.sqrt(np.mean(np.square(off)))),
                "worst_mm": 1000.0 * max(off),
                "rms_deg": math.degrees(float(np.sqrt(np.mean(np.square(turned))))),
            }
    return out
