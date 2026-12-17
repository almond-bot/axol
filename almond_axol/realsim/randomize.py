"""What a twin is varied over for training, and drawing variants of it.

A :class:`Spec` is kept next to the twin (``randomize.json``). It holds the
ranges a policy trained in the twin should not depend on:

- **objects**: where the free ones are (``pose_m``, ``yaw_deg``), their
  mass and friction (each object's own ``mass_range`` and
  ``friction_range``), their colour (``colour``);
- **light**: how bright the scene's lights are (``light``);
- **depth**: the ZED's noise, grown with the square of the range
  (``depth_noise``: the spread at 1 m), cells lost at depth edges
  (``edge_dropout``) and holes (``holes``);
- **cameras**: how far each camera's pose is off (``camera_m``,
  ``camera_deg``);
- **control**: the delay between a command and the arm (``latency_s``) and
  the joints' gains, between the factory defaults and the tuned ones
  (``gains``) and scaled within ``gain_scale``.

:func:`sample_twin` draws a varied copy of a twin (what the simlab scene
``twin`` builds with ``--set variant=N``); :func:`randomize_model` varies a
compiled MuJoCo model in place, faster, for many episodes on one model;
:func:`noisy_depth`, :func:`jitter_pose`, :func:`latency` and :func:`gains`
vary what a policy sees and how its commands land.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .model import Twin

JOINTS = (
    "shoulder_1",
    "shoulder_2",
    "shoulder_3",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)


def default_gains() -> dict[str, list[float]]:
    """Each joint's factory ``[kp, kd]`` (``ArmConfig``'s defaults)."""
    from ..robot.config import ArmConfig  # noqa: PLC0415

    arm = ArmConfig()
    return {j: [float(getattr(arm, j).kp), float(getattr(arm, j).kd)] for j in JOINTS}


def tuned_gains(
    values: dict[str, Any] | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Each arm's joint gains as this robot's settings have them (the
    defaults where a setting is missing): from ``values`` (the shared
    settings' values) or the settings file."""
    if values is None:
        try:
            from ..serve.settings import SettingsStore  # noqa: PLC0415

            values = SettingsStore().snapshot().get("values") or {}
        except Exception:  # noqa: BLE001 - no settings: the defaults
            values = {}
    base = default_gains()
    out: dict[str, dict[str, list[float]]] = {}
    for arm in ("left", "right"):
        out[arm] = {}
        for j, (kp, kd) in base.items():
            out[arm][j] = [
                float(values.get(f"axol.{arm}.{j}.kp", kp)),
                float(values.get(f"axol.{arm}.{j}.kd", kd)),
            ]
    return out


@dataclass
class Spec:
    """The ranges (module docs)."""

    pose_m: float = 0.01
    yaw_deg: float = 3.0
    colour: float = 0.08
    light: list[float] = field(default_factory=lambda: [0.6, 1.4])
    depth_noise: float = 0.004
    edge_dropout: float = 0.3
    holes: float = 0.01
    camera_m: float = 0.003
    camera_deg: float = 0.5
    latency_s: list[float] = field(default_factory=lambda: [0.0, 0.04])
    gain_scale: list[float] = field(default_factory=lambda: [0.85, 1.15])
    gains: dict[str, Any] = field(default_factory=dict)
    """``default`` (per joint ``[kp, kd]``) and ``tuned`` (per arm, per joint)."""

    def save(self, folder: Path) -> Path:
        path = folder / "randomize.json"
        path.write_text(json.dumps(asdict(self), indent=1))
        return path

    @classmethod
    def load(cls, folder: Path) -> Spec:
        path = folder / "randomize.json"
        if not path.exists():
            return cls()
        known = {
            k: v
            for k, v in json.loads(path.read_text()).items()
            if k in cls.__dataclass_fields__
        }
        return cls(**known)

    @classmethod
    def for_robot(cls, values: dict[str, Any] | None = None) -> Spec:
        """The default ranges, with this robot's gains."""
        return cls(gains={"default": default_gains(), "tuned": tuned_gains(values)})


def _rng(seed: int | np.random.Generator) -> np.random.Generator:
    return (
        seed
        if isinstance(seed, np.random.Generator)
        else np.random.default_rng(int(seed))
    )


def sample_twin(twin: Twin, spec: Spec, seed: int | np.random.Generator) -> Twin:
    """A copy of ``twin`` with its free objects moved, turned, weighed,
    rubbed and coloured within ``spec`` (module docs)."""
    rng = _rng(seed)
    t = copy.deepcopy(twin)
    for o in t.objects:
        if not o.free:
            continue
        dx, dy = rng.uniform(-spec.pose_m, spec.pose_m, 2)
        o.centre[0] += float(dx)
        o.centre[1] += float(dy)
        if o.hull:
            o.hull = [[p[0] + float(dx), p[1] + float(dy), p[2]] for p in o.hull]
        o.yaw += math.radians(float(rng.uniform(-spec.yaw_deg, spec.yaw_deg)))
        lo, hi = o.mass_range
        o.mass = float(rng.uniform(lo, hi))
        mu = float(rng.uniform(*o.friction_range))
        o.friction_range = [mu, mu]
        o.colour = [
            float(min(1.0, max(0.0, c + rng.uniform(-spec.colour, spec.colour))))
            for c in o.colour
        ]
    return t


def randomize_model(
    model: Any, twin: Twin, spec: Spec, seed: int | np.random.Generator
) -> dict[str, Any]:
    """Vary a compiled MuJoCo model of ``twin`` in place: each free object's
    mass and friction, and the lights. What was drawn."""
    rng = _rng(seed)
    import mujoco  # noqa: PLC0415

    drawn: dict[str, Any] = {}
    for o in twin.objects:
        if not o.free:
            continue
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, o.name)
        if b < 0:
            continue
        old = float(model.body_mass[b])
        mass = float(rng.uniform(*o.mass_range))
        if old > 0:
            model.body_mass[b] = mass
            model.body_inertia[b] *= mass / old
        mu = float(rng.uniform(*o.friction_range))
        geoms = np.nonzero(model.geom_bodyid == b)[0]
        model.geom_friction[geoms, 0] = mu
        drawn[o.name] = {"mass": round(mass, 3), "friction": round(mu, 3)}
    scale = float(rng.uniform(*spec.light))
    model.light_diffuse[:] = np.clip(model.light_diffuse * scale, 0.0, 1.0)
    drawn["light"] = round(scale, 3)
    return drawn


def noisy_depth(
    depth: np.ndarray, spec: Spec, seed: int | np.random.Generator
) -> np.ndarray:
    """``depth`` (m, 0: none) as a ZED might give it (module docs)."""
    rng = _rng(seed)
    d = depth.astype(np.float32).copy()
    good = d > 0
    d[good] += (
        rng.standard_normal(int(good.sum())) * spec.depth_noise * d[good] ** 2
    ).astype(np.float32)
    # Depth edges: lose some of the cells there.
    jump = np.zeros_like(good)
    for axis in (0, 1):
        diff = np.abs(np.diff(d, axis=axis)) > 0.02 + 0.02 * np.maximum(
            d[1:, :] if axis == 0 else d[:, 1:], 0
        )
        if axis == 0:
            jump[1:, :] |= diff
        else:
            jump[:, 1:] |= diff
    d[jump & (rng.random(d.shape) < spec.edge_dropout)] = 0.0
    # Holes: a few small patches with nothing.
    h, w = d.shape
    for _ in range(int(spec.holes * h * w / 25)):
        r, c = int(rng.integers(h)), int(rng.integers(w))
        d[max(0, r - 2) : r + 3, max(0, c - 2) : c + 3] = 0.0
    return d


def jitter_pose(
    T: np.ndarray, spec: Spec, seed: int | np.random.Generator
) -> np.ndarray:
    """A camera pose off by up to ``camera_m`` and ``camera_deg``."""
    rng = _rng(seed)
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    angle = math.radians(float(rng.uniform(-spec.camera_deg, spec.camera_deg)))
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    R = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K
    out = np.asarray(T, np.float64).copy()
    out[:3, :3] = R @ out[:3, :3]
    out[:3, 3] += rng.uniform(-spec.camera_m, spec.camera_m, 3)
    return out


def latency(spec: Spec, seed: int | np.random.Generator) -> float:
    return float(_rng(seed).uniform(*spec.latency_s))


def gains(
    spec: Spec, seed: int | np.random.Generator, arm: str = "left"
) -> dict[str, list[float]]:
    """Each joint's ``[kp, kd]``: somewhere between the factory and the
    tuned gains, then scaled within ``gain_scale``."""
    rng = _rng(seed)
    base = spec.gains.get("default") or default_gains()
    tuned = (spec.gains.get("tuned") or {}).get(arm) or base
    out = {}
    for j in JOINTS:
        a = float(rng.uniform())
        kp0, kd0 = base[j]
        kp1, kd1 = tuned.get(j, base[j])
        s = float(rng.uniform(*spec.gain_scale))
        out[j] = [
            round((kp0 + a * (kp1 - kp0)) * s, 3),
            round((kd0 + a * (kd1 - kd0)) * s, 4),
        ]
    return out
