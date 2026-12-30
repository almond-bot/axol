"""How far apart the robot's sensors put the same surfaces.

Each depth sensor places what it sees in the scene frame through the robot's
model: the lidar through its mount on the base, the head camera through the
lift and the torso, each wrist camera through its arm's joints. When the model
is right, the sensors put a wall, a shelf or a box in the same place. This
module measures where they don't.

:func:`register` aligns one sensor's points (the source) onto another's (the
target) with point-to-plane ICP: rigid, robust (Huber), with correspondences
gated from :data:`GATES_M` down, and only on the target's flat patches, where a
plane is well defined. It reports the rigid correction for the source sensor as
a move of that sensor (``shift``, about its own optical centre) and a turn, the
residual before and after, and which directions the overlap pins down
(:func:`weak_directions`): a single wall can't say where along the wall the
sensor sits, and a flat floor can't say anything but height and tilt. A
correction along a weak direction is not a measurement.

:func:`depth_scale` tries the other explanation for a wrist camera that
disagrees: its depth is scaled (each point slides along its ray), not its pose.
If a scale fits as well as the rigid move, the camera's depth is the suspect.

Nothing here talks to hardware. :mod:`almond_axol.diagnostics.sensor_align`
captures the live clouds and lidar scans from a running server and calls
:func:`compare`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .clouds import CloudFrame

# Correspondence gates (m), one ICP stage each: wide first, so a sensor a few
# centimetres off still finds its partner surfaces, then tight.
GATES_M = (0.06, 0.04, 0.025, 0.015)
ITERATIONS_PER_GATE = 8
# Huber threshold (m) on the point-to-plane residual.
HUBER_M = 0.01
# A target point's neighbourhood is flat when its smallest covariance
# eigenvalue is below this share of the sum.
FLAT = 0.02
NORMAL_NEIGHBOURS = 16
# Fewest matched points for a fit worth reporting.
MIN_POINTS = 300
# A turn is compared with a move as the move it makes this far (m) from the
# centre: 1 degree at 0.5 m is 8.7 mm.
LEVER_M = 0.5
# A direction is weak when the overlap holds it this many times less firmly
# than the firmest one.
WEAK_RATIO = 0.05
# A turn costs as much as moving every matched point this far (m) per radian:
# the fit turns only when that clearly matches better. Real errors are
# centimetres and a degree or two; an unpenalised turn slides along a wall.
TURN_PRIOR_M = 0.1
# Most points kept per cloud (a random, seeded sample).
MAX_SOURCE_POINTS = 40_000
MAX_TARGET_POINTS = 400_000

_AXES = ("x", "y", "z")


def frame_points(frame: CloudFrame, max_range_m: float = 3.0) -> np.ndarray:
    """A live cloud frame's depth as points (N, 3) in the scene frame."""
    fx, fy, cx, cy = frame.K
    depth = frame.depth
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = (depth > 0.05) & (depth < max_range_m) & np.isfinite(depth)
    z = depth[ok].astype(np.float64)
    x = (u[ok] - cx) / fx * z
    y = (v[ok] - cy) / fy * z
    cam = np.stack([x, y, z], axis=1)
    T = frame.T_scene_cam
    return cam @ T[:3, :3].T + T[:3, 3]


def sample(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """At most ``n`` of ``points``, drawn without replacement."""
    if len(points) <= n:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), n, replace=False)]


@dataclass
class Surface:
    """A target cloud with a KD-tree, normals and which points are flat."""

    points: np.ndarray
    normals: np.ndarray
    flat: np.ndarray
    tree: Any

    @classmethod
    def of(cls, points: np.ndarray, k: int = NORMAL_NEIGHBOURS) -> Surface:
        from scipy.spatial import cKDTree

        points = np.asarray(points, np.float64)
        tree = cKDTree(points)
        k = max(3, min(k, len(points)))
        _d, idx = tree.query(points, k=k)
        nb = points[idx]
        c = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", c, c)
        evals, evecs = np.linalg.eigh(cov)
        share = evals[:, 0] / np.maximum(evals.sum(axis=1), 1e-12)
        return cls(points, evecs[:, :, 0], share < FLAT, tree)


@dataclass
class Fit:
    """One sensor registered onto another."""

    source: str
    target: str
    points: int
    """Matched source points at the tightest gate."""
    before_mm: float
    """Median absolute point-to-plane distance before the fit, over the points
    within the widest gate."""
    after_mm: float
    apart_mm: np.ndarray
    """Where the source sensor puts the surfaces it sees, minus where the
    target puts them, in the middle of the overlap (scene frame, mm). Well
    defined even when the sensor's own move isn't. Only the directions the
    overlap pins down: a direction it doesn't is 0 here."""
    at_m: np.ndarray
    """That middle (scene frame, m)."""
    shift_mm: np.ndarray
    """How far the source sensor's optical centre moves (scene frame, mm).
    Less certain than ``apart_mm``: a turn and a sideways move trade."""
    shift_camera_mm: np.ndarray | None
    """The same move in the source camera's own frame (right, down, forward),
    when the source is a camera."""
    turn_deg: np.ndarray
    """The turn (rotation vector, scene axes, degrees)."""
    weak: list[str] = field(default_factory=list)
    """Directions the overlap doesn't pin down, in words."""
    matched_before: int = 0
    """Source points within the widest gate before the fit."""
    scale: float | None = None
    scale_mm: float | None = None
    T: np.ndarray = field(default_factory=lambda: np.eye(4))
    """The correction, applied to the source's scene-frame points."""

    @property
    def distance_mm(self) -> float:
        return float(np.linalg.norm(self.shift_mm))

    @property
    def angle_deg(self) -> float:
        return float(np.linalg.norm(self.turn_deg))

    def as_dict(self) -> dict[str, Any]:
        def r(a: np.ndarray | None, nd: int = 1) -> list[float] | None:
            return None if a is None else [round(float(v), nd) for v in a]

        return {
            "source": self.source,
            "target": self.target,
            "points": self.points,
            "matched_before": self.matched_before,
            "before_mm": round(self.before_mm, 1),
            "after_mm": round(self.after_mm, 1),
            "apart_mm": r(self.apart_mm),
            "at_m": r(self.at_m, 3),
            "shift_mm": r(self.shift_mm),
            "distance_mm": round(self.distance_mm, 1),
            "shift_camera_mm": r(self.shift_camera_mm),
            "turn_deg": r(self.turn_deg, 2),
            "angle_deg": round(self.angle_deg, 2),
            "weak": self.weak,
            "depth_scale": None if self.scale is None else round(self.scale, 4),
            "depth_scale_mm": None
            if self.scale_mm is None
            else round(self.scale_mm, 1),
            "T": [[round(float(v), 6) for v in row] for row in self.T],
        }


def _exp(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(w).as_matrix()


def _log(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


def _residuals(
    points: np.ndarray, surface: Surface, gate: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point-to-plane residuals of the points that match a flat target point
    within ``gate``: (residuals, which points, their target indices)."""
    d, idx = surface.tree.query(points, distance_upper_bound=gate)
    hit = np.isfinite(d)
    idx = np.where(hit, idx, 0)
    hit &= surface.flat[idx]
    r = np.einsum("ni,ni->n", points - surface.points[idx], surface.normals[idx])
    return r[hit], hit, idx[hit]


def _jacobian(
    points: np.ndarray, normals: np.ndarray, center: np.ndarray
) -> np.ndarray:
    """d(residual)/d(turn about ``center``, move): (N, 6)."""
    return np.hstack([np.cross(points - center, normals), normals])


def weak_directions(H: np.ndarray, lever_m: float = LEVER_M) -> list[str]:
    """The directions a fit's normal matrix ``H`` (turn, move) holds weakly,
    each named by its largest part ("move along x", "turn about z")."""
    scale = np.diag([1 / lever_m] * 3 + [1.0] * 3)
    Hs = scale @ H @ scale
    evals, evecs = np.linalg.eigh(Hs)
    top = float(evals[-1])
    if top <= 0:
        return ["every direction"]
    out = []
    for value, vec in zip(evals, evecs.T, strict=True):
        if value >= WEAK_RATIO * top:
            continue
        k = int(np.argmax(np.abs(vec)))
        name = f"turn about {_AXES[k]}" if k < 3 else f"move along {_AXES[k - 3]}"
        if name not in out:
            out.append(name)
    return out


def _pinned_step(
    H: np.ndarray, g: np.ndarray, lever_m: float = LEVER_M, turns: bool = True
) -> np.ndarray:
    """The Gauss-Newton step ``-H^-1 g``, taken only along the directions the
    overlap pins down (:data:`WEAK_RATIO`): a weak direction stays where it
    is instead of sliding along a wall or the floor."""
    if not turns:
        out = np.zeros(6)
        out[3:] = _pinned_step3(H[3:, 3:], g[3:])
        return out
    scale = np.diag([1 / lever_m] * 3 + [1.0] * 3)
    Hs = scale @ H @ scale
    evals, evecs = np.linalg.eigh(Hs)
    top = float(evals[-1])
    if top <= 0:
        return np.zeros(6)
    keep = evals >= WEAK_RATIO * top
    gs = scale @ g
    ys = evecs[:, keep] @ ((evecs[:, keep].T @ gs) / evals[keep])
    return -(scale @ ys)


def _pinned_step3(H: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The move-only step, along the pinned directions."""
    evals, evecs = np.linalg.eigh(H)
    top = float(evals[-1])
    if top <= 0:
        return np.zeros(3)
    keep = evals >= WEAK_RATIO * top
    return -(evecs[:, keep] @ ((evecs[:, keep].T @ g) / evals[keep]))


def _pinned_part(v: np.ndarray, H: np.ndarray) -> np.ndarray:
    """``v`` with the parts along the directions ``H`` (a move's normal
    matrix) holds weakly taken out: those parts are not measured."""
    evals, evecs = np.linalg.eigh(H)
    top = float(evals[-1]) if len(evals) else 0.0
    if top <= 0:
        return np.zeros(3)
    keep = evecs[:, evals >= WEAK_RATIO * top]
    return keep @ (keep.T @ v)


def register(
    source: np.ndarray,
    target: Surface,
    center: np.ndarray,
    *,
    gates: tuple[float, ...] = GATES_M,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align ``source`` (N, 3) onto ``target``: the correction ``T`` (4x4,
    applied to the source points) and the fit's numbers.

    The fit turns about the middle of the matched points (``"pivot"``), not
    about ``center`` (the sensor): seen through a narrow view, a small turn
    of the camera and a small sideways move look alike, but how far the
    surfaces in view are off is well defined, and that is the move at the
    pivot."""
    r0, hit0, _ = _residuals(source, target, gates[0])
    center = (
        np.asarray(source, np.float64)[hit0].mean(axis=0)
        if hit0.any()
        else np.asarray(center, np.float64)
    )
    T = np.eye(4)
    P = np.asarray(source, np.float64).copy()
    H = np.zeros((6, 6))
    # Moves alone first, then moves and (penalised) turns.
    stages = [(gate, False) for gate in gates] + [(gates[-1], True)] * 2
    for gate, turns in stages:
        for _ in range(ITERATIONS_PER_GATE):
            r, hit, idx = _residuals(P, target, gate)
            if hit.sum() < MIN_POINTS:
                break
            J = _jacobian(P[hit], target.normals[idx], center)
            a = np.abs(r)
            w = np.where(a <= HUBER_M, 1.0, HUBER_M / np.maximum(a, 1e-12))
            Jw = J * w[:, None]
            H = Jw.T @ J
            g = Jw.T @ r
            if turns:
                # The turn prior, as residuals TURN_PRIOR_M * turn on each
                # matched point, about the turn so far.
                n = float(w.sum())
                k = n * TURN_PRIOR_M**2
                H = H.copy()
                H[:3, :3] += k * np.eye(3)
                g = g.copy()
                g[:3] += k * _log(T[:3, :3])
            x = _pinned_step(H, g, turns=turns)
            dR = _exp(x[:3])
            dT = np.eye(4)
            dT[:3, :3] = dR
            dT[:3, 3] = x[3:] + center - dR @ center
            T = dT @ T
            P = P @ dR.T + dT[:3, 3]
            if np.linalg.norm(x[:3]) * LEVER_M + np.linalg.norm(x[3:]) < 1e-5:
                break
    r1, hit1, _ = _residuals(P, target, gates[-1])
    return T, {
        "before_mm": float(np.median(np.abs(r0)) * 1000) if len(r0) else math.nan,
        "matched_before": int(hit0.sum()),
        "after_mm": float(np.median(np.abs(r1)) * 1000) if len(r1) else math.nan,
        "points": int(hit1.sum()),
        "H": H,
        "pivot": center,
    }


def depth_scale(
    source: np.ndarray,
    target: Surface,
    center: np.ndarray,
    *,
    lo: float = 0.9,
    hi: float = 1.1,
    steps: int = 81,
    gate: float = 0.03,
) -> tuple[float, float]:
    """The depth scale that best puts ``source`` on ``target``, each point
    sliding along its ray from ``center``: (scale, median |residual| mm)."""
    center = np.asarray(center, np.float64)
    best = (1.0, math.inf)
    for s in np.linspace(lo, hi, steps):
        r, hit, _ = _residuals(center + s * (source - center), target, gate)
        if hit.sum() < MIN_POINTS:
            continue
        m = float(np.median(np.abs(r)) * 1000)
        if m < best[1]:
            best = (float(s), m)
    return best


def fit(
    source_name: str,
    source: np.ndarray,
    target_name: str,
    target: Surface,
    center: np.ndarray,
    camera_rotation: np.ndarray | None = None,
    *,
    invert: bool = False,
    scale: bool = False,
) -> Fit | None:
    """Register ``source`` onto ``target`` and describe the correction.

    ``invert``: the correction belongs to the target's sensor, not the
    source's (the source is the sparser cloud, the lidar): report the inverse
    move, about ``center`` (the target sensor's centre).
    ``camera_rotation``: the corrected camera's rotation in the scene frame,
    to give the move in its own frame too.
    """
    T, info = register(source, target, center)
    if info["points"] < MIN_POINTS:
        return None
    C = T if not invert else np.linalg.inv(T)
    center = np.asarray(center, np.float64)
    shift = C[:3, :3] @ center + C[:3, 3] - center
    pivot = info["pivot"]
    # T moves the source's points onto the target's: the source puts them
    # -move away. Inverted, the target's sensor is the one reported, and it
    # puts them +move away from the source.
    move = T[:3, :3] @ pivot + T[:3, 3] - pivot
    apart = _pinned_part(move if invert else -move, info["H"][3:, 3:])
    out = Fit(
        source=source_name if not invert else target_name,
        target=target_name if not invert else source_name,
        points=info["points"],
        matched_before=info["matched_before"],
        before_mm=info["before_mm"],
        after_mm=info["after_mm"],
        apart_mm=apart * 1000.0,
        at_m=pivot,
        shift_mm=shift * 1000.0,
        shift_camera_mm=None
        if camera_rotation is None
        else np.asarray(camera_rotation).T @ shift * 1000.0,
        turn_deg=np.degrees(_log(C[:3, :3])),
        weak=weak_directions(info["H"]),
        T=C,
    )
    if scale:
        out.scale, out.scale_mm = depth_scale(source, target, center)
    return out


@dataclass
class Capture:
    """What :func:`compare` needs: each camera's newest frames, and lidar
    points already in the scene frame (or None)."""

    clouds: dict[str, list[CloudFrame]]
    lidar: np.ndarray | None = None
    lidar_note: str | None = None


HEAD = "overhead"
WRISTS = ("left_arm", "right_arm")
NAMES = {
    HEAD: "head camera",
    "left_arm": "left wrist camera",
    "right_arm": "right wrist camera",
    "lidar": "lidar",
}


def compare(
    capture: Capture,
    *,
    head_range_m: float = 3.0,
    wrist_range_m: float = 1.2,
    lidar_range_m: float = 4.0,
) -> dict[str, Fit | str]:
    """Each pair's fit, by pair name, or why there is none.

    - ``"head camera to lidar"``: the head camera's correction against the
      lidar (the lidar's points registered onto the head camera's cloud,
      inverted).
    - ``"<wrist> to head camera"``: each wrist camera's correction against
      the head camera, with the depth scale tried too.
    """
    out: dict[str, Fit | str] = {}
    heads = capture.clouds.get(HEAD) or []
    if not heads:
        return {"head camera": "no head camera frames"}
    head = heads[-1]
    head_pts = sample(
        np.concatenate([frame_points(f, head_range_m) for f in heads[-2:]]),
        MAX_TARGET_POINTS,
    )
    if len(head_pts) < MIN_POINTS:
        return {"head camera": "the head camera sees too little"}
    surface = Surface.of(head_pts)
    head_c = head.T_scene_cam[:3, 3]

    key = "head camera to lidar"
    if capture.lidar is None or len(capture.lidar) == 0:
        out[key] = capture.lidar_note or "no lidar points"
    else:
        lidar = np.asarray(capture.lidar, np.float64)
        near = np.linalg.norm(lidar - head_c, axis=1) < lidar_range_m
        f = fit(
            "lidar",
            sample(lidar[near], MAX_SOURCE_POINTS, 2),
            NAMES[HEAD],
            surface,
            head_c,
            head.T_scene_cam[:3, :3],
            invert=True,
        )
        out[key] = (
            f if f is not None else "the lidar and the head camera barely overlap"
        )

    for slot in WRISTS:
        key = f"{NAMES[slot]} to head camera"
        frames = capture.clouds.get(slot) or []
        if not frames:
            out[key] = "no frames"
            continue
        frame = frames[-1]
        pts = sample(frame_points(frame, wrist_range_m), MAX_SOURCE_POINTS, 1)
        if len(pts) < MIN_POINTS:
            out[key] = "the camera sees too little"
            continue
        f = fit(
            NAMES[slot],
            pts,
            NAMES[HEAD],
            surface,
            frame.T_scene_cam[:3, 3],
            frame.T_scene_cam[:3, :3],
            scale=True,
        )
        out[key] = (
            f if f is not None else "the camera and the head camera barely overlap"
        )
    return out


def report_lines(results: dict[str, Fit | str]) -> list[str]:
    """The comparison as lines for the operator."""
    lines: list[str] = []
    for key, f in results.items():
        if isinstance(f, str):
            lines.append(f"{key}: not measured ({f}).")
            continue
        x, y, z = f.apart_mm
        ax, ay, az = f.at_m * 100
        lines.append(
            f"{key}: the {f.source} puts what it sees {np.linalg.norm(f.apart_mm):.0f} mm "
            f"(x {x:+.0f}, y {y:+.0f}, z {z:+.0f}) from where the {f.target} puts it, "
            f"around ({ax:.0f}, {ay:.0f}, {az:.0f}) cm."
        )
        lines.append(
            f"  Surfaces {f.before_mm:.1f} mm apart before, {f.after_mm:.1f} mm "
            f"after the fit ({f.points} points); the fit also turns it "
            f"{f.angle_deg:.2f} degrees."
        )
        if f.after_mm >= 0.8 * f.before_mm:
            lines.append("  The fit is hardly better than no change: treat it as none.")
        sx, sy, sz = f.shift_mm
        lines.append(
            f"  As a move of the {f.source} itself: {f.distance_mm:.0f} mm "
            f"(x {sx:+.0f}, y {sy:+.0f}, z {sz:+.0f})."
        )
        if f.weak:
            lines.append("  Not pinned down by this view: " + ", ".join(f.weak) + ".")
        if f.scale is not None and f.scale_mm is not None:
            lines.append(
                f"  Depth scaled by {f.scale:.3f} instead: {f.scale_mm:.1f} mm apart."
            )
    return lines
