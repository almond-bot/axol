"""An open box's front wall, measured by the head camera's depth.

A gripper that goes round a 4 mm wall has a few millimetres of room, less than
the 3D scene's 2 cm cells or a point picked in an image give. So the wall is
measured from the whole front face (:func:`measure`):

- **The face**: a plane ``x = k0 y + k1 z + c`` fitted to its depth points, the
  gate closing from 20 to 5 mm.
- **The rim**: every pixel's ray is cast onto that plane. A pixel is the box
  where its depth lies on the plane. Going up a column, the rim is where the
  share of box pixels falls below half; the median over the columns counts. The
  depth right at an edge is a mix of near and far, so picking edge points reads
  several millimetres off.
- **Its sides**: the same along the face, in a band just below the rim. A shelf
  or a lower box in the same plane doesn't reach that band.
- **What is round it**: the board it stands on, and what is over it, from the
  same depth.

The camera is placed by the robot's own kinematics (:func:`camera_pose`), not by
the 3D scene's poses: those carry a height correction made for the floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .measure import _model_path
from .robot import AgentError

if TYPE_CHECKING:
    from .handling import Thing
    from .robot import RobotTools

# How many new head camera frames are combined, how long they may take (s) and
# the share of them a pixel needs depth in.
FRAMES = 5
WAIT_S = 6.0
FRAME_SHARE = 0.5
# Where the face is looked for round where it was said to be (m): forward and
# back, its top up and down, and to its sides.
NEAR_X_M = 0.06
NEAR_Z_M = 0.03
NEAR_Y_M = 0.05
# The plane's fit: the gates (m) and the fewest points it takes.
GATES_M = (0.020, 0.010, 0.006, 0.005)
FACE_LEAST = 80
# A pixel is the box when its depth point is this near the plane (m).
ON_FACE_M = 0.008
# The rim is read in columns this wide (m) over this much of the face, in steps
# this high; at least this many columns must show it, agreeing this well (m).
COLUMN_M = 0.006
COLUMNS_M = 0.12
BIN_M = 0.0025
COLUMNS_LEAST = 5
RIM_SPREAD_M = 0.004
# How thick a box's wall is taken to be (m): cardboard. From above, its top edge
# is seen too, near enough to the face to count as it, so the rim reads higher by
# what of the thickness shows over the front edge.
WALL_M = 0.004
# The band under the rim its sides are read in (m).
BAND_M = (0.020, 0.005)
# A side that goes on this much further than the box is wide runs on into
# something else in the same plane (m).
RUNS_ON_M = 0.03
# A face turned or leaning more than this isn't taken by its wall.
TURN_MOST_DEG = 20.0
LEAN_MOST_DEG = 15.0
# The board in front of it: this far in front of the face (m).
BOARD_M = (-0.016, -0.004)
BOARD_FAR_M = 0.20
# What is over it: this much over the rim at least and at most, and this far in
# front of and behind the face (m); half the hand's width.
OVER_Z_M = (0.02, 0.45)
OVER_A_M = (-0.12, 0.10)
HAND_HALF_M = 0.08
AROUND_LEAST = 12

NOT_SEEN = (
    "The head camera doesn't show the box's front there. Bring the arms to rest so "
    "they don't cover it, look with the overhead camera, then give front_x_cm, y_cm "
    "and top_cm again."
)


@dataclass
class Front:
    """A box's front wall as measured (m, torso frame)."""

    k0: float
    k1: float
    c: float
    """The outer face: ``x = k0 y + k1 z + c``."""
    rim: float
    """The height of its top edge."""
    y: float
    """Its middle."""
    width: float
    bottom: float
    """The height of what it stands on."""
    board: float | None = None
    """Where the board under it ends toward the robot, measured from the face
    (negative: in front of it). None: no board seen in front of it."""
    over: float | None = None
    """How far over the rim the next thing is. None: nothing seen."""
    over_from: float = 0.0
    """Where that begins, measured from the face (negative: in front)."""
    notes: list[str] = field(default_factory=list)

    @property
    def turn(self) -> float:
        """How the face is turned about the upright (rad): 0 faces the robot."""
        return -math.atan(self.k0)

    @property
    def inward(self) -> np.ndarray:
        """The level way into the box, square to its face."""
        return np.array([math.cos(self.turn), math.sin(self.turn), 0.0])

    @property
    def tall(self) -> float:
        return self.rim - self.bottom

    def x_at(self, y: float, z: float) -> float:
        return self.k0 * y + self.k1 * z + self.c

    @property
    def middle(self) -> np.ndarray:
        """The middle of the rim's outer edge."""
        return np.array([self.x_at(self.y, self.rim), self.y, self.rim])


# -- the camera ------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _poser(path: str) -> Any:
    from ..scene.posing import RobotPoser  # noqa: PLC0415

    return RobotPoser.from_urdf(Path(path))


def camera_pose(session: Any) -> np.ndarray:
    """The head camera in the torso frame (4x4, optical), by the kinematics of
    the model the arms are planned with."""
    from ..scene.posing import SLOT_LINKS, TORSO_LINK  # noqa: PLC0415
    from ..scene.types import HEAD_SLOT  # noqa: PLC0415

    path = _model_path(session)
    if path is None:
        raise AgentError("The arms are still starting. Try again in a moment.")
    poser = _poser(path)
    link = SLOT_LINKS[HEAD_SLOT]
    if not poser.has_link(link):
        raise AgentError(
            "This robot's model has no head camera, so the box can't be measured."
        )
    head = session.state().get("head") or {}
    turned = (float(head.get("pan") or 0.0), float(head.get("tilt") or 0.0))
    q = poser.q(None, None, None, turned)
    return np.asarray(poser.chain.relative(link, TORSO_LINK, q), np.float64)


def depth_now(tools: RobotTools) -> tuple[np.ndarray, tuple[float, ...]]:
    """The head camera's depth from now on (metres, NaN: none), several frames
    combined, and its intrinsics."""
    from ..scene import clouds  # noqa: PLC0415
    from ..scene.types import HEAD_SLOT  # noqa: PLC0415

    latest = getattr(tools._scene, "latest_cloud", None)  # noqa: SLF001
    msg = None if latest is None else latest(HEAD_SLOT)
    if msg is None:
        raise AgentError(
            "The head camera sends no depth, so the box can't be measured. Ask the "
            "operator to show the 3D scene with the head camera on."
        )
    last = clouds.cloud_info(msg).seq
    kept: list[Any] = []
    skip = True  # the first may have been under way while something moved
    end = tools._clock() + WAIT_S  # noqa: SLF001
    while len(kept) < FRAMES and tools._clock() < end:  # noqa: SLF001
        tools._check()  # noqa: SLF001
        tools._sleep(0.03)  # noqa: SLF001
        msg = latest(HEAD_SLOT)
        if msg is None or clouds.cloud_info(msg).seq == last:
            continue
        frame = clouds.decode_cloud(msg)
        last = frame.seq
        if skip:
            skip = False
            continue
        kept.append(frame)
    if len(kept) < 2:
        raise AgentError(
            "The head camera's depth stopped coming. Ask the operator to check the "
            "head camera, then try again."
        )
    return combine([f.depth for f in kept]), tuple(float(k) for k in kept[-1].K)


def combine(frames: list[np.ndarray]) -> np.ndarray:
    """The median of ``frames`` pixel by pixel, NaN where too few have depth."""
    stack = np.array(frames, np.float64)
    stack[~(stack > 0.0)] = np.nan
    good = np.isfinite(stack).sum(0) >= max(1.0, FRAME_SHARE * len(frames))
    out = np.full(stack.shape[1:], np.nan)
    out[good] = np.nanmedian(stack[:, good], axis=0)
    return out


# -- the face --------------------------------------------------------------------------


def _fit(points: np.ndarray, x0: float) -> np.ndarray | None:
    """``(k0, k1, c)`` of the upright plane most of ``points`` near ``x0`` lie
    on, or None."""
    p = points[np.abs(points[:, 0] - x0) <= NEAR_X_M]
    if len(p) < FACE_LEAST:
        return None
    # The 1 cm slab with the most points, as the board in front, what is in the
    # box and its back wall may be near too.
    x = np.sort(p[:, 0])
    count = np.searchsorted(x, x + 0.01) - np.arange(len(x))
    at = int(np.argmax(count))
    coef = np.array([0.0, 0.0, float(np.median(x[at : at + count[at]]))])
    mid = np.median(p[:, 1:], axis=0)
    A = np.c_[p[:, 1:] - mid, np.ones(len(p))]
    for gate in GATES_M:
        for _ in range(2):
            on = np.abs(p[:, 0] - A @ coef) <= gate
            if int(on.sum()) < FACE_LEAST:
                return None
            coef = np.linalg.lstsq(A[on], p[on, 0], rcond=None)[0]
    return np.array([coef[0], coef[1], coef[2] - coef[:2] @ mid])


def _falls(share: np.ndarray, at: np.ndarray) -> float | None:
    """Where ``share`` (NaN: nothing there) falls below half along ``at`` after
    being above it, between the two steps. None when it never does."""
    known = np.isfinite(share)
    share, at = share[known], at[known]
    high = np.flatnonzero(share >= 0.5)
    if not len(high):
        return None
    for i in range(int(high[0]) + 1, len(share)):
        # Two steps in a row: one alone is a print or a hole.
        if share[i] < 0.5 and (i + 1 >= len(share) or share[i + 1] < 0.5):
            a, b = share[i - 1], share[i]
            return float(at[i - 1] + (at[i] - at[i - 1]) * (a - 0.5) / max(a - b, 1e-9))
    return None


def _shares(v: np.ndarray, box: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The share of ``box`` pixels in each bin of ``v`` between ``edges``."""
    n, _ = np.histogram(v, edges)
    on, _ = np.histogram(v[box], edges)
    return np.where(n > 0, on / np.maximum(n, 1), np.nan)


def find(depth: np.ndarray, K: Any, T: np.ndarray, thing: Thing) -> Front:
    """The front wall of the box near ``thing`` in one depth image (metres,
    NaN: none) taken from ``T`` (the camera in the torso frame)."""
    fx, fy, cx, cy = (float(k) for k in K)
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0.05))
    z = depth[v, u].astype(np.float64)
    rays = np.c_[(u - cx) / fx, (v - cy) / fy, np.ones(len(z))] @ T[:3, :3].T
    eye = T[:3, 3]
    p = eye + rays * z[:, None]
    half = thing.across / 2.0
    inside = max(0.02, min(half - 0.01, COLUMNS_M / 2.0))

    def fit(y: float, low: float, high: float) -> np.ndarray:
        near = (np.abs(p[:, 1] - y) <= inside) & (p[:, 2] >= low) & (p[:, 2] <= high)
        got = _fit(p[near], thing.front)
        if got is None:
            raise AgentError(NOT_SEEN)
        return got

    def on_plane(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Where each pixel's ray meets the plane, and whether its depth is there.
        normal = np.array([1.0, -coef[0], -coef[1]])
        size = float(np.linalg.norm(normal))
        with np.errstate(all="ignore"):
            far = (coef[2] - eye @ normal) / (rays @ normal)
        hit = eye + rays * far[:, None]
        ahead = np.isfinite(far) & (far > 0.05)
        box = np.abs(p @ normal - coef[2]) / size <= ON_FACE_M
        return hit[ahead, 1], hit[ahead, 2], box[ahead]

    def rim_at(y: float, low: float, high: float, hits: Any) -> tuple[float, float]:
        ys, zs, box = hits
        edges = np.arange(low, high + BIN_M, BIN_M)
        mids = (edges[:-1] + edges[1:]) / 2.0
        tops = []
        for left in np.arange(y - inside, y + inside - COLUMN_M / 2, COLUMN_M):
            col = (ys >= left) & (ys < left + COLUMN_M)
            top = _falls(_shares(zs[col], box[col], edges), mids)
            if top is not None:
                tops.append(top)
        if len(tops) < COLUMNS_LEAST:
            raise AgentError(NOT_SEEN)
        top = float(np.median(tops))
        to_rim = math.hypot(coef[0] * y + coef[1] * top + coef[2] - eye[0], y - eye[1])
        rim = top - WALL_M * max(0.0, (eye[2] - top) / max(to_rim, 0.1))
        return rim, 1.4826 * float(np.median(np.abs(np.array(tops) - top)))

    # Twice: the second time round where the first found it.
    y, rim = thing.y, thing.top
    low, high = thing.bottom + 0.008, thing.top - 0.004
    spread, notes, width = 0.0, [], thing.across
    least = max(0.012, 0.3 * thing.tall)
    for _ in range(3):
        coef = fit(y, min(low, high - least), high)
        hits = on_plane(coef)
        rim, spread = rim_at(y, rim - max(least, NEAR_Z_M), rim + NEAR_Z_M, hits)
        y, width, notes = _sides(hits, thing, y, rim)
        low, high = rim - min(thing.tall - 0.008, 0.05), rim - 0.004
    if spread > RIM_SPREAD_M:
        raise AgentError(
            f"The top edge of the box's front isn't level: it varies by about "
            f"{spread * 1000:.0f} mm. Look whether something covers it or whether "
            "it is bent, and use hook_edge instead."
        )
    out = Front(*(float(k) for k in coef), rim, y, width, rim - thing.tall)
    out.notes += notes
    if abs(math.degrees(out.turn)) > TURN_MOST_DEG:
        raise AgentError(
            f"The box is turned {abs(math.degrees(out.turn)):.0f} degrees. Turn the "
            f"base to face it within {TURN_MOST_DEG:.0f} degrees, then try again."
        )
    if abs(math.degrees(math.atan(out.k1))) > LEAN_MOST_DEG:
        raise AgentError(
            "The front of the box leans too much to go round it. Use hook_edge instead."
        )
    _around(out, p)
    if out.board is None:
        out.notes.append(
            "What the box stands on wasn't seen in front of it, so height_cm was used."
        )
    return out


def _sides(
    hits: tuple[np.ndarray, np.ndarray, np.ndarray], thing: Thing, y: float, rim: float
) -> tuple[float, float, list[str]]:
    """The middle and the width of the face, from the band under its rim, and
    what to say about them."""
    ys, zs, box = hits
    band = (zs >= rim - BAND_M[0]) & (zs <= rim - BAND_M[1])
    ys, box = ys[band], box[band]
    half = thing.across / 2.0
    ends: list[float | None] = []
    for sign in (1.0, -1.0):
        edges = np.arange(0.0, half + RUNS_ON_M + NEAR_Y_M + BIN_M, BIN_M)
        off = (ys - y) * sign
        end = _falls(_shares(off, box, edges), (edges[:-1] + edges[1:]) / 2.0)
        ends.append(None if end is None else y + sign * end)
    left, right = ends
    if left is not None and right is not None:
        wide = left - right
        if wide <= thing.across + RUNS_ON_M:
            return (left + right) / 2.0, wide, []
        # One side runs on into a neighbour in the same plane: the side nearer
        # where it was said to be is its own.
        if abs(left - thing.y - half) <= abs(thing.y - half - right):
            right = None
        else:
            left = None
    note = "A side of the box runs on into what stands beside it"
    if left is not None:
        return left - half, thing.across, [f"{note}, so width_cm was used."]
    if right is not None:
        return right + half, thing.across, [f"{note}, so width_cm was used."]
    return thing.y, thing.across, [
        "Neither side of the box was seen, so y_cm and width_cm were used."
    ]  # fmt: skip


def _around(front: Front, p: np.ndarray) -> None:
    """The board ``front``'s box stands on and what is over it, from the depth
    points ``p``."""
    at = front.middle
    a = (p - at) @ front.inward
    side = np.abs((p - at) @ np.cross([0.0, 0.0, 1.0], front.inward))
    # The board, just in front of the face.
    strip = (
        (a >= BOARD_M[0]) & (a <= BOARD_M[1]) & (side <= front.width / 2)
        & (np.abs(p[:, 2] - front.bottom) <= 0.02)
    )  # fmt: skip
    if int(strip.sum()) >= AROUND_LEAST:
        front.bottom = float(np.median(p[strip, 2]))
        level = (
            (np.abs(p[:, 2] - front.bottom) <= 0.005) & (side <= front.width / 2)
            & (a >= -BOARD_FAR_M) & (a <= 0.0)
        )  # fmt: skip
        front.board = float(np.percentile(a[level], 2))
    over = (
        (p[:, 2] >= front.rim + OVER_Z_M[0]) & (p[:, 2] <= front.rim + OVER_Z_M[1])
        & (a >= OVER_A_M[0]) & (a <= OVER_A_M[1]) & (side <= HAND_HALF_M)
    )  # fmt: skip
    if int(over.sum()) >= AROUND_LEAST:
        front.over = float(np.percentile(p[over, 2], 2)) - front.rim
        front.over_from = float(np.percentile(a[over], 2))


def measure(tools: RobotTools, thing: Thing) -> Front:
    """The front wall of the box near ``thing`` as the head camera sees it
    now. The arms must not cover it."""
    session = tools._session()  # noqa: SLF001
    T = camera_pose(session)
    depth, K = depth_now(tools)
    return find(depth, K, T, thing)
