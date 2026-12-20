"""Calibration views: generated camera poses, and how varied a set of views is.

Wrist cameras. The board lies still on the table; each arm moves its wrist
camera through generated poses around it: near and far, straight down and
tilted from every side, turned about the lens, and aimed so the board lands
in every part of the image. Each pose is checked with the arm's inverse
kinematics (reachable, away from joint limits, every link above the table)
before it is used. The same poses look at a board taped on a wall: the
camera then faces the wall, with the arm reaching forward, and keeps the
image upright (:func:`upright_hint`) give or take the turn about the lens.

Head camera. The board moves in front of the head (by hand, or the sim's
stand-in for a hand) through poses that put it in every part of the image,
near and far, tilted.

The view measures follow the calibration procedure: a pose is **distinct**
when it differs from every kept pose by at least 50 mm or 5 degrees (the
camera's pose relative to the board); a view is **tilted** when the board is
turned 15 degrees or more from facing the camera; **coverage** counts the
cells of a 4 x 4 grid over the image that board corners fell in.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

# The procedure's thresholds.
DISTINCT_MM = 50.0
DISTINCT_DEG = 5.0
TILT_DEG = 15.0
TILT_APART_DEG = 10.0
GRID = 4
# Outer band of the image that counts as its edge (fraction of each side).
EDGE_FRACTION = 0.2


def _rotation_angle(r: np.ndarray) -> float:
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0))))


def look_at(
    position: np.ndarray, target: np.ndarray, x_hint: np.ndarray, roll_deg: float = 0.0
) -> np.ndarray:
    """An optical frame (+z toward ``target``) at ``position``; its +x is
    ``x_hint`` made square to +z, then turned ``roll_deg`` about +z."""
    z = np.asarray(target, float) - np.asarray(position, float)
    z /= np.linalg.norm(z)
    x = np.asarray(x_hint, float) - np.dot(x_hint, z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = math.radians(roll_deg)
    x, y = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2] = x, y, z
    out[:3, 3] = position
    return out


def upright_deg(board_in_root: np.ndarray) -> float:
    """How far (degrees) the board's face is from upright: about 0 for a
    board on a wall, 90 for one lying flat on the table."""
    face = np.asarray(board_in_root, float)[:3, 2]
    return math.degrees(math.asin(min(1.0, abs(float(face[2])))))


def upright_hint(board_in_root: np.ndarray) -> np.ndarray:
    """The image's +x (its right) for a camera that faces an upright board
    with its image upright: level, square to the board's face. For a board
    lying flat, the board's own +x."""
    into = np.asarray(board_in_root, float)[:3, 2]
    right = np.cross([0.0, 0.0, -1.0], into)
    norm = float(np.linalg.norm(right))
    if norm < 0.3:
        return np.asarray(board_in_root, float)[:3, 0].copy()
    return right / norm


def board_corners(board_in_root: np.ndarray, size: tuple[float, float]) -> np.ndarray:
    """The board's four outer corners in root (4 x 3)."""
    w, h = size
    local = np.array([[0, 0, 0, 1], [w, 0, 0, 1], [0, h, 0, 1], [w, h, 0, 1]], float)
    return (local @ np.asarray(board_in_root, float).T)[:, :3]


def tilt(camera_in_board: np.ndarray) -> tuple[float, float, float]:
    """``(distance m, tilt deg, tilt direction deg)`` of a camera seeing the
    board: how far the board turns from facing the camera, and which way."""
    p = camera_in_board[:3, 3]
    # The board faces the camera when the camera looks along the board's +z.
    view = camera_in_board[:3, 2]
    angle = math.degrees(math.acos(min(1.0, max(-1.0, float(view[2])))))
    direction = math.degrees(math.atan2(float(view[1]), float(view[0])))
    return float(np.linalg.norm(p)), angle, direction


def differs(pose: np.ndarray, kept: Iterable[np.ndarray]) -> bool:
    """Whether ``pose`` (camera in board) differs from every one of ``kept``
    by 50 mm or 5 degrees: the distinct-pose rule for one more pose."""
    for other in kept:
        mm = 1000.0 * float(np.linalg.norm(pose[:3, 3] - other[:3, 3]))
        if mm < DISTINCT_MM and (
            _rotation_angle(other[:3, :3].T @ pose[:3, :3]) < DISTINCT_DEG
        ):
            return False
    return True


def tilt_directions(poses: Iterable[np.ndarray]) -> list[float]:
    """The tilt directions (deg) that count toward :func:`tilted_views`, in
    the order they were kept."""
    poses = list(poses)
    return [tilt(poses[i])[2] for i in tilted_indices(poses)]


def distinct(poses: Sequence[np.ndarray]) -> list[int]:
    """Indices of ``poses`` (camera in board) kept by the distinct-pose rule,
    in order: each differs from every kept one by 50 mm or 5 degrees."""
    kept: list[int] = []
    for i, pose in enumerate(poses):
        ok = True
        for j in kept:
            other = poses[j]
            mm = 1000.0 * float(np.linalg.norm(pose[:3, 3] - other[:3, 3]))
            deg = _rotation_angle(other[:3, :3].T @ pose[:3, :3])
            if mm < DISTINCT_MM and deg < DISTINCT_DEG:
                ok = False
                break
        if ok:
            kept.append(i)
    return kept


def image_tilt(camera_in_board: np.ndarray) -> tuple[float, float]:
    """``(tilt deg, direction deg)`` of the board as the camera sees it: the
    tilt of :func:`tilt`, and the direction in the image (0 is the image's
    right, 90 its bottom) of the board's edge nearest the camera."""
    # The board's +z axis in the camera frame: (0, 0, 1) when it faces the
    # camera. It leans toward the side of the image where the board is nearer.
    normal = camera_in_board[2, :3]
    angle = math.degrees(math.acos(min(1.0, max(-1.0, float(normal[2])))))
    direction = math.degrees(math.atan2(float(normal[1]), float(normal[0])))
    return angle, direction


def tilted_indices(poses: Sequence[np.ndarray]) -> list[int]:
    """Indices of the views :func:`tilted_views` counts, in tilt direction
    order."""
    tilted = []
    for i, pose in enumerate(poses):
        _d, angle, direction = tilt(pose)
        if angle >= TILT_DEG:
            tilted.append((direction, i))
    kept: list[tuple[float, int]] = []
    for d, i in sorted(tilted):
        if all(abs((d - k + 180.0) % 360.0 - 180.0) >= TILT_APART_DEG for k, _ in kept):
            kept.append((d, i))
    return [i for _, i in kept]


def tilted_views(poses: Sequence[np.ndarray]) -> int:
    """How many views are tilted 15 degrees or more, with tilt directions
    at least 10 degrees apart (the most such views, chosen greedily)."""
    return len(tilted_indices(poses))


@dataclass
class Coverage:
    """Where in the image board corners were seen."""

    width: int
    height: int
    cells: set[tuple[int, int]] = field(default_factory=set)
    centre: bool = False
    edge: bool = False

    def add(self, pixels: np.ndarray) -> None:
        if len(pixels) == 0:
            return
        u = np.clip(pixels[:, 0] / self.width, 0.0, 0.999999)
        v = np.clip(pixels[:, 1] / self.height, 0.0, 0.999999)
        for cu, cv in zip((u * GRID).astype(int), (v * GRID).astype(int), strict=True):
            self.cells.add((int(cu), int(cv)))
        if np.any((np.abs(u - 0.5) < 0.1) & (np.abs(v - 0.5) < 0.1)):
            self.centre = True
        if np.any(
            (u < EDGE_FRACTION / 2)
            | (u > 1 - EDGE_FRACTION / 2)
            | (v < EDGE_FRACTION / 2)
            | (v > 1 - EDGE_FRACTION / 2)
        ):
            self.edge = True

    @property
    def quadrants(self) -> int:
        half = GRID // 2
        return len({(cu >= half, cv >= half) for cu, cv in self.cells})


def in_edge(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Which pixels are in the outer 20% of the image."""
    u = pixels[:, 0] / width
    v = pixels[:, 1] / height
    m = EDGE_FRACTION
    return (u < m) | (u > 1 - m) | (v < m) | (v > 1 - m)


# ---------------------------------------------------------------------------
# Generating poses


@dataclass
class WristPose:
    """One generated wrist camera pose and the arm's joints for it."""

    joints: dict[str, float]
    camera: np.ndarray  # camera in root (from CAD)
    camera_in_board: np.ndarray
    pixels: np.ndarray  # predicted board corners in the image


def _project(
    lens: object, camera_in_board: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Board corners in the image, for those in front and inside it."""
    board_in_camera = np.linalg.inv(camera_in_board)
    pts = points @ board_in_camera[:3, :3].T + board_in_camera[:3, 3]
    px = lens.project(pts)  # type: ignore[attr-defined]
    w, h = lens.width, lens.height  # type: ignore[attr-defined]
    keep = (
        (pts[:, 2] > 0.05)
        & (px[:, 0] >= 0)
        & (px[:, 0] < w)
        & (px[:, 1] >= 0)
        & (px[:, 1] < h)
    )
    return px[keep]


# A planned corner counts toward coverage only when the detector can find it:
# the four squares around it are inside the image by this margin (px) and
# at least this big (px per square side), and its image cell holds at least
# _CELL_CORNERS such corners in that view.
_EDGE_MARGIN_PX = 12.0
_MIN_SQUARE_PX = 14.0
_CELL_CORNERS = 3


def _detectable(
    lens: object, camera_in_board: np.ndarray, points: np.ndarray, square: float
) -> np.ndarray:
    """The board corners the detector should find in this view: in front,
    with the four squares around each fully inside the image and big enough
    to read. Corners at the edge of the visible board are left out, since
    their markers are cut off."""
    board_in_camera = np.linalg.inv(camera_in_board)
    rot, shift = board_in_camera[:3, :3], board_in_camera[:3, 3]
    w, h = lens.width, lens.height  # type: ignore[attr-defined]
    m = _EDGE_MARGIN_PX
    offsets = [(0.0, 0.0)] + [(dx, dy) for dx in (-1, 1) for dy in (-1, 1)]
    keep = np.ones(len(points), bool)
    projected = []
    for dx, dy in offsets:
        pts = (points + np.array([dx * square, dy * square, 0.0])) @ rot.T + shift
        px = lens.project(pts)  # type: ignore[attr-defined]
        keep &= (
            (pts[:, 2] > 0.05)
            & (px[:, 0] >= m)
            & (px[:, 0] < w - m)
            & (px[:, 1] >= m)
            & (px[:, 1] < h - m)
        )
        projected.append(px)
    centre = projected[0]
    # The smallest diagonal of the four squares, as a side length.
    diagonals = [np.linalg.norm(px - centre, axis=1) for px in projected[1:]]
    side = np.min(diagonals, axis=0) / math.sqrt(2.0)
    keep &= side >= _MIN_SQUARE_PX
    # Far off the axis a lens model can fold back into the image, which a
    # real image never shows: keep corners whose pixel maps back to them.
    front = np.nonzero(keep)[0]
    if len(front):
        pts = points[front] @ rot.T + shift
        back = lens.normalized(centre[front])  # type: ignore[attr-defined]
        folded = np.linalg.norm(back - pts[:, :2] / pts[:, 2:], axis=1) > 1e-3
        keep[front[folded]] = False
    return centre[keep]


def _solid(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """``pixels`` in the image cells that hold at least ``_CELL_CORNERS`` of
    them: a cell one stray corner touches doesn't count as covered."""
    if len(pixels) == 0:
        return pixels
    u = np.clip(pixels[:, 0] / width, 0.0, 0.999999)
    v = np.clip(pixels[:, 1] / height, 0.0, 0.999999)
    cell = (u * GRID).astype(int) * GRID + (v * GRID).astype(int)
    counts = np.bincount(cell, minlength=GRID * GRID)
    return pixels[counts[cell] >= _CELL_CORNERS]


# Farthest off the lens axis (deg) a wrist view aims the board.
_MAX_AIM_DEG = 75.0


def _ray(lens: object, pixel: tuple[float, float]) -> np.ndarray:
    """The unit direction a pixel sees, in the camera frame, at most
    ``_MAX_AIM_DEG`` off the axis."""
    ray = lens.rays(np.array([pixel], float))[0]  # type: ignore[attr-defined]
    theta = min(math.acos(min(1.0, ray[2])), math.radians(_MAX_AIM_DEG))
    phi = math.atan2(ray[1], ray[0])
    return np.array(
        [
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
            math.cos(theta),
        ]
    )


def _turned_to(
    lens: object, camera: np.ndarray, pixel: tuple[float, float]
) -> np.ndarray:
    """``camera`` turned about its own centre so the point it looked at
    (along +z) lands at ``pixel`` in the image (or toward it, at most
    ``_MAX_AIM_DEG`` off the axis)."""
    ray = _ray(lens, pixel)
    axis = np.cross([0.0, 0.0, 1.0], ray)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        return camera
    axis /= s
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    # Rodrigues: the rotation that takes +z onto the ray.
    r = np.eye(3) + s * k + (1.0 - ray[2]) * (k @ k)
    out = camera.copy()
    out[:3, :3] = camera[:3, :3] @ r.T
    return out


# Wrist camera views keep shoulder 2 within this angle (rad) of zero. Past it
# the arm reaches over the top of the shoulder near shoulder 1's and shoulder
# 2's end stops, where gravity loads the joints the other way: views there
# were the ones furthest off the model.
MAX_SHOULDER_2_RAD = math.radians(90.0)


def wrist_poses(
    kin: object,
    side: str,
    *,
    board_in_root: np.ndarray,
    board_size: tuple[float, float],
    points: np.ndarray,
    lens: object,
    camera_in_gripper: np.ndarray,
    table_z: float,
    seed: Mapping[str, float],
    count: int,
    rng: np.random.Generator,
    tries: int = 320,
    min_corners: int = 24,
    min_cells: int = 14,
    extra: int = 4,
    covered: Iterable[tuple[int, int]] = (),
    clearance: object | None = None,
    limit_pad: float = 0.08,
    max_shoulder_2: float = MAX_SHOULDER_2_RAD,
    x_hint: np.ndarray | None = None,
    seen: Sequence[np.ndarray] = (),
    tilted: int | None = None,
) -> list[WristPose]:
    """``count`` reachable, varied wrist camera poses around the board.

    ``kin`` is an :class:`~almond_axol.synthetic.motion.ArmKinematics`;
    ``table_z`` the table top in ``root`` (every arm link stays above it), or
    ``clearance`` (a :class:`~.clearance.Clearance`) the gaps every pose
    keeps.
    Two of every three tries turn the camera so the board lands in a chosen
    cell of the image: a wide wrist lens sees the board near its centre
    otherwise. When ``count`` poses cover fewer than ``min_cells`` cells
    (counting only corners the detector should find), up to ``extra`` more
    poses are added.

    ``covered``: image cells already seen. The tries aim at the other cells,
    and poses are chosen for the cells they add (``count=0``: only poses
    that add a cell, up to ``extra``).

    ``limit_pad``: how far (rad) every pose keeps from ``kin``'s joint
    limits; 0 when those limits already keep clear of the end stops (see
    :func:`~.robot.kept_from_stops`).

    ``max_shoulder_2``: the largest shoulder 2 angle (rad, either sign) a
    pose may use; see :data:`MAX_SHOULDER_2_RAD`.

    ``x_hint``: the image's +x (in root) before each pose's turn about the
    lens; the board's +x by default. For a board on a wall,
    :func:`upright_hint` keeps the image upright.
    ``seen``: camera-in-board poses the camera already has (this recording).
    Every pose chosen is distinct from them too, and tilt directions they
    already cover don't count again. ``tilted``: how many tilted views to
    choose first (``None``: up to six, unless ``covered`` is given).
    """
    covered = set(covered)
    width, height = board_size
    board_x = board_in_root[:3, 0] if x_hint is None else np.asarray(x_hint, float)
    square = float(np.min(np.linalg.norm(points[1:] - points[0], axis=1)))
    gripper_in_camera = np.linalg.inv(camera_in_gripper)
    tool = kin.tool  # type: ignore[attr-defined]
    names = kin.joints[side]  # type: ignore[attr-defined]
    lo, hi = kin.limits[side].T  # type: ignore[attr-defined]
    shoulder_2 = next((i for i, n in enumerate(names) if n.endswith("s2_0")), None)
    every = [(i, j) for j in range(GRID) for i in range(GRID)]
    cells = [c for c in every if c not in covered] or every
    candidates: list[WristPose] = []
    last = dict(seed)
    for k in range(tries):
        distance = rng.uniform(0.18, 0.42)
        angle = rng.choice([0.0, 0.0, 12.0, 20.0, 28.0, 36.0])
        azimuth = rng.uniform(0.0, 360.0)
        roll = rng.uniform(-45.0, 45.0)
        aim = (
            board_in_root
            @ np.array(
                [
                    width / 2 + rng.uniform(-0.5, 0.5) * width,
                    height / 2 + rng.uniform(-0.5, 0.5) * height,
                    0.0,
                    1.0,
                ]
            )
        )[:3]
        # Up from the board (its -z), turned by the tilt toward the azimuth.
        up = -board_in_root[:3, 2]
        a = math.radians(azimuth)
        side_dir = (
            math.cos(a) * board_in_root[:3, 0] + math.sin(a) * board_in_root[:3, 1]
        )
        t = math.radians(angle)
        direction = math.cos(t) * up + math.sin(t) * side_dir
        camera = look_at(aim + distance * direction, aim, board_x, roll)
        if k % 3:
            i, j = cells[(k - k // 3 - 1) % len(cells)]
            pixel = (
                (i + rng.uniform(0.15, 0.85)) / GRID * lens.width,  # type: ignore[attr-defined]
                (j + rng.uniform(0.15, 0.85)) / GRID * lens.height,  # type: ignore[attr-defined]
            )
            camera = _turned_to(lens, camera, pixel)
        gripper = camera @ gripper_in_camera
        q, err = kin.solve(side, gripper @ tool, last, iterations=60)  # type: ignore[attr-defined]
        if err > 1e-3:
            q, err = kin.solve(side, gripper @ tool, seed, iterations=80)  # type: ignore[attr-defined]
            if err > 1e-3:
                continue
        values = np.array([q[n] for n in names])
        if np.any(values - lo < limit_pad) or np.any(hi - values < limit_pad):
            continue
        if shoulder_2 is not None and abs(values[shoulder_2]) > max_shoulder_2:
            continue
        reached = kin.tcp(side, q) @ np.linalg.inv(tool) @ camera_in_gripper  # type: ignore[attr-defined]
        if _rotation_angle(reached[:3, :3].T @ camera[:3, :3]) > 0.5:
            continue
        if clearance is not None:
            if clearance.margin(side, q) < 0.0:  # type: ignore[attr-defined]
                continue
        elif not above_table(kin, side, q, table_z):
            continue
        camera_in_board = np.linalg.inv(board_in_root) @ camera
        pixels = _detectable(lens, camera_in_board, points, square)
        if len(pixels) < min_corners:
            continue
        last = q
        pixels = _solid(pixels, lens.width, lens.height)  # type: ignore[attr-defined]
        candidates.append(WristPose(q, camera, camera_in_board, pixels))
    return _select(
        candidates,
        count,
        lens,
        min_cells=min_cells,
        extra=extra,
        covered=covered,
        seen=seen,
        tilted=tilted,
    )


def above_table(
    kin: object,
    side: str,
    q: Mapping[str, float],
    table_z: float,
    links_m: float = 0.06,
    tool_m: float = 0.03,
) -> bool:
    """Whether the arm's wrist links and gripper are at least ``links_m``,
    and its tool point ``tool_m``, above a table top at ``table_z`` (root
    frame)."""
    tree = kin.tree  # type: ignore[attr-defined]
    base = kin.base  # type: ignore[attr-defined]
    for link in (f"{side}_w0", f"{side}_w1", f"{side}_w2", f"{side}_gripper"):
        if tree.has_link(link) and tree.fk(base, link, q)[2, 3] < table_z + links_m:
            return False
    tcp = kin.tcp(side, q)  # type: ignore[attr-defined]
    return bool(tcp[2, 3] > table_z + tool_m)


# How far an arm lifts its tool straight up before and after a move between
# views ("up, across, down"), so the gripper doesn't skim the table: the first
# that gives a clear route.
LIFTS_M = (0.12, 0.20)
# A straight move between views is taken only with this much (m) to spare
# beyond the clearance it needs; closer ones go up, across and down.
STRAIGHT_SPARE_M = 0.05
# Joint-space step (rad) at which a move is checked.
_PATH_STEP_RAD = 0.02


def path_margin(
    side: str, q_from: np.ndarray, q_to: np.ndarray, clearance: object
) -> float:
    """The smallest clearance margin (m) along the straight joint-space move
    from ``q_from`` to ``q_to``: negative means it comes too close.

    ``clearance`` has ``margin(side, q)`` and its ``kin``.
    """
    a, b = np.asarray(q_from, float), np.asarray(q_to, float)
    names = clearance.kin.joints[side]  # type: ignore[attr-defined]
    count = max(2, int(np.ceil(np.max(np.abs(b - a)) / _PATH_STEP_RAD)) + 1)
    worst = np.inf
    for s in np.linspace(0.0, 1.0, count):
        q = dict(zip(names, a + s * (b - a), strict=True))
        worst = min(worst, clearance.margin(side, q))  # type: ignore[attr-defined]
        if worst < 0:
            break
    return float(worst)


def lifted(kin: object, side: str, q: np.ndarray, height: float) -> np.ndarray | None:
    """The arm at ``q`` with its tool ``height`` higher, same orientation
    (``None``: out of reach)."""
    names = kin.joints[side]  # type: ignore[attr-defined]
    seed = dict(zip(names, np.asarray(q, float), strict=True))
    target = kin.tcp(side, seed)  # type: ignore[attr-defined]
    target[2, 3] += height
    solved, err = kin.solve(side, target, seed, iterations=100)  # type: ignore[attr-defined]
    return np.array([solved[n] for n in names]) if err < 2e-3 else None


def route(
    side: str,
    q_from: np.ndarray,
    q_to: np.ndarray,
    *,
    clearance: object,
    via: np.ndarray,
) -> list[np.ndarray] | None:
    """Joint targets from ``q_from`` to ``q_to`` whose every straight leg
    keeps the arm clear (``clearance``), or ``None`` when there are none.

    Tries, in order: straight, when it keeps ``STRAIGHT_SPARE_M`` to spare;
    up, across and down (the tool lifted each of ``LIFTS_M`` before leaving
    and before arriving); straight with less to spare; and through ``via``
    (a raised pose), with or without the lifts.
    """
    kin = clearance.kin  # type: ignore[attr-defined]
    q_from, q_to, via = (np.asarray(q, float) for q in (q_from, q_to, via))
    to_via = bool(np.allclose(q_to, via, atol=1e-6))

    def clear(steps: list[np.ndarray]) -> bool:
        starts = [q_from, *steps[:-1]]
        return all(
            path_margin(side, a, b, clearance) >= 0.0
            for a, b in zip(starts, steps, strict=True)
        )

    straight = path_margin(side, q_from, q_to, clearance)
    if straight >= STRAIGHT_SPARE_M:
        return [q_to]
    lifts = [
        (lifted(kin, side, q_from, h), None if to_via else lifted(kin, side, q_to, h))
        for h in LIFTS_M
    ]
    for up_from, up_to in lifts:
        if up_from is not None and (to_via or up_to is not None):
            steps = [up_from, q_to] if to_via else [up_from, up_to, q_to]
            if clear(steps):
                return steps
    if straight >= 0.0:
        return [q_to]
    candidates: list[list[np.ndarray]] = [] if to_via else [[via, q_to]]
    for up_from, up_to in lifts:
        if up_from is not None and not to_via:
            candidates.append([up_from, via, q_to])
        if up_to is not None:
            candidates.append([via, up_to, q_to])
            if up_from is not None:
                candidates.append([up_from, via, up_to, q_to])
    for steps in candidates:
        if clear(steps):
            return steps
    return None


def _select(
    candidates: list[WristPose],
    count: int,
    lens: object,
    *,
    min_cells: int = 0,
    extra: int = 0,
    covered: Iterable[tuple[int, int]] = (),
    seen: Sequence[np.ndarray] = (),
    tilted: int | None = None,
) -> list[WristPose]:
    """Tilted views from many sides first, then views that cover new parts
    of the image, then the most different of the rest; in a short path.
    Past ``count``, up to ``extra`` more views while fewer than
    ``min_cells`` cells are covered. With ``covered`` cells already seen,
    coverage comes first. Every view chosen is distinct from ``seen`` (camera
    in board) and from the others."""
    chosen: list[WristPose] = []
    cov = Coverage(lens.width, lens.height, set(covered))  # type: ignore[attr-defined]
    kept = [np.asarray(seen[i]) for i in distinct(list(seen))]

    def is_distinct(pose: WristPose) -> bool:
        return differs(pose.camera_in_board, kept)

    def choose(pose: WristPose) -> None:
        chosen.append(pose)
        kept.append(pose.camera_in_board)
        cov.add(pose.pixels)

    if tilted is None:
        tilted = min(6, count) if not cov.cells else 0
    candidates_tilted = sorted(
        (c for c in candidates if tilt(c.camera_in_board)[1] >= TILT_DEG + 3),
        key=lambda c: tilt(c.camera_in_board)[2],
    )
    # Directions already seen count, so new tilted views come from other sides.
    directions = tilt_directions(seen)
    added = 0
    for c in candidates_tilted if tilted > 0 else []:
        d = tilt(c.camera_in_board)[2]
        if all(abs((d - k + 180.0) % 360.0 - 180.0) >= 40.0 for k in directions):
            if is_distinct(c):
                choose(c)
                directions.append(d)
                added += 1
        if added >= tilted:
            break
    rest = [c for c in candidates if c not in chosen]

    def wanted() -> bool:
        if len(chosen) < count:
            return True
        return len(chosen) < count + extra and (
            len(cov.cells) < min_cells or cov.quadrants < 4
        )

    while wanted() and rest:

        def gain(c: WristPose) -> tuple[int, float]:
            probe = Coverage(cov.width, cov.height, set(cov.cells))
            probe.add(c.pixels)
            spread = min(
                (
                    float(np.linalg.norm(c.camera_in_board[:3, 3] - o[:3, 3]))
                    for o in kept
                ),
                default=1.0,
            )
            return len(probe.cells) - len(cov.cells), spread

        rest.sort(key=gain, reverse=True)
        pick = next((c for c in rest if is_distinct(c)), None)
        if pick is None or (len(chosen) >= count and gain(pick)[0] == 0):
            break
        choose(pick)
        rest.remove(pick)
    return _short_path(chosen)


def _short_path(poses: list[WristPose]) -> list[WristPose]:
    if not poses:
        return poses
    names = sorted(poses[0].joints)
    left = list(poses)
    out = [left.pop(0)]
    while left:
        here = np.array([out[-1].joints[n] for n in names])
        i = min(
            range(len(left)),
            key=lambda k: float(
                np.abs(np.array([left[k].joints[n] for n in names]) - here).max()
            ),
        )
        out.append(left.pop(i))
    return out


def head_board_poses(
    lens: object,
    head_in_root: np.ndarray,
    *,
    board_size: tuple[float, float],
    points: np.ndarray,
    count: int,
    rng: np.random.Generator,
    min_z: float,
    min_x: float = 0.12,
    eyes: Sequence[tuple[object, np.ndarray]] = (),
    extra: int = 0,
    min_cells: int = 12,
) -> list[np.ndarray]:
    """Board poses (in root) in front of the head camera that put the board
    in every part of the image, near and far, some tilted.

    ``eyes`` lists the camera's other eyes, each as its lens and its pose in
    this camera. While any eye has the board's readable corners in fewer
    than ``min_cells`` image cells or 4 quadrants, up to ``extra`` more poses
    are added, aimed at the cells still missing."""
    from .optics import Lens

    assert isinstance(lens, Lens)
    width, height = board_size
    out: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    cells = [(i, j) for j in range(GRID) for i in range(GRID)]
    square = float(np.min(np.linalg.norm(points[1:] - points[0], axis=1)))
    views = [(lens, np.eye(4)), *eyes]
    covs = [Coverage(cam.width, cam.height) for cam, _ in views]  # type: ignore[attr-defined]

    def short(cov: Coverage) -> bool:
        return len(cov.cells) < min_cells or cov.quadrants < 4

    tries = 0
    while tries < (count + extra) * 80:
        topping_up = len(out) >= count
        if topping_up and (
            len(out) >= count + extra or not any(short(c) for c in covs)
        ):
            break
        tries += 1
        if topping_up:
            # The cells an eye is still missing. The eyes' images are nearly
            # the same, so a cell of one is aimed at in this eye's image.
            missing = sorted(
                {c for cov in covs if short(cov) for c in cells if c not in cov.cells}
            )
            i, j = missing[tries % len(missing)]
        else:
            # Every cell in turn: a cell the board cannot reach costs one try.
            i, j = cells[tries % len(cells)]
        u = (i + rng.uniform(0.2, 0.8)) / GRID * lens.width
        v = (j + rng.uniform(0.2, 0.8)) / GRID * lens.height
        if topping_up:
            # Part-way toward the image's centre: a cell next to the table
            # is reached by the board's edge, not its centre.
            pull = rng.uniform(0.0, 0.6)
            u += pull * (lens.width / 2 - u)
            v += pull * (lens.height / 2 - v)
        ray = np.append(lens.normalized(np.array([[u, v]]))[0], 1.0)
        ray /= np.linalg.norm(ray)
        distance = rng.uniform(0.3, 0.8)
        centre_cam = ray * distance
        angle = rng.choice([0.0, 10.0, 20.0, 30.0])
        azimuth = rng.uniform(0.0, 360.0)
        roll = rng.uniform(-35.0, 35.0)
        # The board's +z points away from the camera (into the board).
        a, t = math.radians(azimuth), math.radians(angle)
        normal = math.cos(t) * ray + math.sin(t) * (
            math.cos(a) * np.cross(ray, [0.0, 1.0, 0.0])
            + math.sin(a) * np.cross(ray, [1.0, 0.0, 0.0])
        )
        normal /= np.linalg.norm(normal)
        frame = look_at(np.zeros(3), normal, np.array([1.0, 0.0, 0.0]), roll)
        board_in_camera = frame.copy()
        board_in_camera[:3, 3] = centre_cam - frame[:3, :3] @ np.array(
            [width / 2, height / 2, 0.0]
        )
        board = head_in_root @ board_in_camera
        corners = (
            board
            @ np.array(
                [
                    [0, 0, 0, 1],
                    [width, 0, 0, 1],
                    [0, height, 0, 1],
                    [width, height, 0, 1],
                ],
                float,
            ).T
        )
        if corners[2].min() < min_z or corners[0].min() < min_x:
            continue
        camera_in_board = np.linalg.inv(board_in_camera)
        pixels = _project(lens, camera_in_board, points)
        if len(pixels) < 24:
            continue
        if len(distinct([*seen, camera_in_board])) <= len(seen):
            continue
        found = [
            _solid(
                _detectable(cam, camera_in_board @ eye, points, square),
                cam.width,  # type: ignore[attr-defined]
                cam.height,  # type: ignore[attr-defined]
            )
            for cam, eye in views
        ]
        if topping_up and not any(
            short(c) and _new_cells(c, px) for c, px in zip(covs, found, strict=True)
        ):
            continue
        for c, px in zip(covs, found, strict=True):
            c.add(px)
        seen.append(camera_in_board)
        out.append(board)
    return out


def _new_cells(cov: Coverage, pixels: np.ndarray) -> bool:
    """Whether ``pixels`` reach a cell ``cov`` doesn't have."""
    more = Coverage(cov.width, cov.height, set(cov.cells))
    more.add(pixels)
    return len(more.cells) > len(cov.cells)


def views_summary(
    camera_in_board: Iterable[np.ndarray],
    pixels: Iterable[np.ndarray],
    width: int,
    height: int,
) -> dict[str, float]:
    """The procedure's counts for one camera's views."""
    poses = list(camera_in_board)
    cov = Coverage(width, height)
    for p in pixels:
        cov.add(p)
    distances = [tilt(p)[0] for p in poses]
    return {
        "views": len(poses),
        "distinct_poses": len(distinct(poses)),
        "tilted_views": tilted_views(poses),
        "coverage_cells": len(cov.cells),
        "quadrants": cov.quadrants,
        "centre": cov.centre,
        "edge": cov.edge,
        "nearest_m": min(distances) if distances else float("nan"),
        "farthest_m": max(distances) if distances else float("nan"),
    }
