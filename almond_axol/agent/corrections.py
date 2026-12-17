"""What the cameras' distances are off by, per arm, learned and kept.

Two corrections, each for one arm and one camera setup
(``RobotTools.camera_setup``: the robot model and its calibration). They are
the camera's and the arm's own, by distance: what was touched, and where,
isn't in them.

- ``wrist``: the true distance from the fingertips to a surface less what the
  wrist camera's depth says (:mod:`.surface`). Each touch on one gives it, for
  every distance the depth was read from on that way to it. The camera
  rides on the gripper, so it is small: where the calibration puts the camera,
  and the stereo depth's own bias.
- ``head``: a surface's height in the arm's own model less where the overhead
  camera puts it. Every wrist view of a surface both see gives it, and every
  touch. It
  is about a centimetre, and another for each arm: the head camera's and the
  arm's errors together.

**The fit** is an offset, and for the wrist camera a scale (a stereo error
grows with the distance). Both start from what is known without a sample
(:data:`WRIST_OFFSET_M`, :data:`WRIST_SCALE`), so one sample moves the offset
part of the way and a scale only shows once heights that differ ask for it.
Samples that don't fit the others count for nothing (Tukey's weights): the
fingers touched a part, or slid. When most of them don't fit, the correction
isn't to be relied on (:attr:`Correction.agrees`).

The samples are distances, not places, so they hold after a restart, when the
3D scene starts over. They are in one file, read each time.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

_logger = logging.getLogger(__name__)

Kind = Literal["wrist", "head"]

# The distance the wrist offset is for (m): the middle of those a surface is
# read from on the way to it (10 to 3 cm). The scale is about it.
REFERENCE_M = 0.06
# One standard deviation of the wrist camera's correction before any touch
# (m, and per metre). On a robot (right arm) the depth put a desk 0.0 and
# 0.4 mm from where the fingers then touched it, from 93 and 102 mm. One arm
# on one day, so three to four times that is allowed for.
WRIST_OFFSET_M = 0.0015
WRIST_SCALE = 0.01
# ... and of the overhead camera's: 0.75 to 1.5 cm with a calibration, 2 to
# 4 cm before one.
HEAD_OFFSET_M = 0.015
# One standard deviation of one sample (m). A touch: the fingers bend about a
# millimetre before 2.8 N show, and where the push began is read back to
# within about half of that. The overhead camera's height: its depth and the
# arm's model differ this much from place to place on one desk.
TOUCH_M = 0.001
HEAD_M = 0.0025
# What a correction learned at another place may still be off by.
HEAD_PLACE_M = 0.002
# Samples further than this many deviations from the fit count for nothing.
TUKEY = 4.685
# Samples kept per arm, setup and kind.
KEPT = 24


@dataclass
class Sample:
    """What one way to a surface, or one look at it, showed."""

    arm: str
    kind: str
    setup: str
    seen: list[float]
    """Distances from it as the camera had them (m): for the wrist
    camera one for each place it was read from, for the overhead camera 0."""
    off: list[float]
    """How far off each was (m): the true one less the camera's."""
    by: str = "touch"
    """``touch``, or ``wrist`` for an overhead height checked against the
    wrist camera's."""
    time: float = 0.0


@dataclass(frozen=True)
class Correction:
    """A learned correction (see the module docs). Metres."""

    kind: str
    offset: float = 0.0
    scale: float = 0.0
    cov: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    samples: int = 0
    used: float = 0.0
    """The samples' weights together: about how many fit."""
    agrees: bool = True
    """Whether most samples fit it."""
    spread: float = 0.0
    """How far the samples that fit are from it (one deviation)."""

    def at(self, height: float) -> tuple[float, float]:
        """What to add to ``height`` (as the camera has it), and one
        standard deviation of that."""
        x = np.array([1.0, height - REFERENCE_M if self.kind == "wrist" else 0.0])
        add = self.offset + self.scale * float(x[1])
        var = float(x @ np.asarray(self.cov) @ x)
        if self.kind == "head":
            var += HEAD_PLACE_M**2
        return add, math.sqrt(max(0.0, var))

    def summary(self) -> dict[str, Any]:
        """For ``sensors``."""
        add, sigma = self.at(REFERENCE_M)
        out: dict[str, Any] = {
            "add_mm": round(add * 1000.0, 1),
            "within_mm": round(2.0 * sigma * 1000.0, 1),
            "samples": self.samples,
        }
        if self.kind == "wrist" and abs(self.scale) >= 0.002:
            out["scale_percent"] = round(self.scale * 100.0, 2)
        if not self.agrees:
            out["note"] = "The samples don't agree. Check the heights again."
        return out


def fit(kind: str, samples: Sequence[Sample]) -> Correction:
    """The correction ``samples`` (of one arm and setup) give."""
    wrist = kind == "wrist"
    noise = TOUCH_M if wrist else HEAD_M
    prior = np.array(
        [WRIST_OFFSET_M if wrist else HEAD_OFFSET_M, WRIST_SCALE if wrist else 1e-9]
    )
    rows, off, group = [], [], []
    for i, s in enumerate(samples):
        for seen, by in zip(s.seen, s.off, strict=False):
            rows.append([1.0, seen - REFERENCE_M if wrist else 0.0])
            off.append(by)
            group.append(i)
    P0 = np.diag(prior**2)
    if not rows:
        return Correction(kind=kind, cov=_cov(P0))
    X, e, g = np.asarray(rows, float), np.asarray(off, float), np.asarray(group)
    each = np.bincount(g, minlength=len(samples)).astype(float)
    # The readings of one way down share its touch: together they are one.
    share = 1.0 / each[g]
    per = np.array([e[g == i].mean() for i in range(len(samples)) if each[i]])
    # From nothing, one odd touch is seen as odd. Three or more say where
    # they are themselves.
    beta = np.array([float(np.median(per)) if len(per) >= 3 else 0.0, 0.0])
    P = P0
    w = np.ones(len(samples))
    scale = math.hypot(noise, prior[0]) if len(per) < 3 and wrist else noise
    for _ in range(20):
        r = e - X @ beta
        mean = np.array(
            [r[g == i].mean() if each[i] else 0.0 for i in range(len(samples))]
        )
        if len(per) >= 3:
            scale = max(noise, 1.4826 * float(np.median(np.abs(mean[each > 0]))))
        new_w = np.clip(1.0 - (mean / (TUKEY * scale)) ** 2, 0.0, 1.0) ** 2
        if not wrist and len(per) < 3:
            new_w = np.ones(len(samples))
        ww = new_w[g] * share / noise**2
        info = X.T @ (X * ww[:, None]) + np.linalg.inv(P0)
        P = np.linalg.inv(info)
        new = P @ (X.T @ (ww * e))
        done = np.abs(new - beta).max() < 1e-7 and np.abs(new_w - w).max() < 1e-4
        beta, w = new, new_w
        if done:
            break
    r = e - X @ beta
    total = float((w[g] * share).sum())
    var = float((w[g] * share * r**2).sum() / total) if total > 1e-6 else 0.0
    # Samples that scatter more than one touch should say less.
    P = P * max(1.0, var / noise**2)
    P = np.minimum(P, P0) if var <= noise**2 else P
    return Correction(
        kind=kind,
        offset=float(beta[0]),
        scale=float(beta[1]) if wrist else 0.0,
        cov=_cov(P),
        samples=len(samples),
        used=total,
        agrees=total >= 0.5 * len(per),
        spread=math.sqrt(var),
    )


def _cov(P: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (float(P[0, 0]), float(P[0, 1])),
        (float(P[1, 0]), float(P[1, 1])),
    )


@dataclass
class Corrections:
    """The kept samples, in ``path()``. Reading and writing never raise."""

    path: Callable[[], Path]
    doubted: set[str] = field(default_factory=set)
    """Arms whose last pick by the measured distance alone missed: the next one
    feels for the surface."""

    def _all(self) -> list[Sample]:
        try:
            data = json.loads(self.path().read_text())
            out = [Sample(**d) for d in data]
        except (OSError, ValueError, TypeError):
            return []
        return [
            s
            for s in out
            if len(s.seen) == len(s.off)
            and all(
                isinstance(v, (int, float)) and math.isfinite(v)
                for v in (*s.seen, *s.off)
            )
        ]

    def samples(self, arm: str, kind: str, setup: str) -> list[Sample]:
        return [
            s for s in self._all() if (s.arm, s.kind, s.setup) == (arm, kind, setup)
        ]

    def get(self, arm: str, kind: str, setup: str) -> Correction:
        return fit(kind, self.samples(arm, kind, setup))

    def add(self, *new: Sample) -> None:
        kept = self._all()
        for sample in new:
            sample.time = sample.time or time.time()
            kept.append(sample)
            key = (sample.arm, sample.kind, sample.setup)
            mine = [s for s in kept if (s.arm, s.kind, s.setup) == key]
            for old in mine[:-KEPT]:
                kept.remove(old)
        path = self.path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(s) for s in kept]))
            tmp.replace(path)
        except OSError:
            _logger.warning("agent: keeping a height sample failed", exc_info=True)

    def status(self, setup: str) -> dict[str, Any]:
        """Both arms' corrections, for ``sensors``."""
        return {
            arm: {
                "wrist_camera": self.get(arm, "wrist", setup).summary(),
                "overhead_camera": self.get(arm, "head", setup).summary(),
            }
            for arm in ("left", "right")
        }
