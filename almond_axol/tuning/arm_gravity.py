"""One arm's gravity model, fitted from the torques it holds in still poses.

``tune.factory`` fits each link's centre of mass from that joint's own
sweep, with the link's mass fixed. A sweep is a one-dimensional slice, so
some of a link's CoM stays unseen, and a load error spread over several
links (a heavier wrist camera, cables) can't be absorbed by the one link
being fitted: about half the per-joint fits are rejected by their 60 mm
cap. What is left over shows up at rest as a joint that stops short of its
command by ``torque error / kp``. On one robot that was 0.3 to 0.75° on an
elbow, about 6 mm at the fingertip.

This fits every link's mass and first moment (``m`` and ``m·c``) at once,
from the torque every joint holds in a set of still poses. Gravity torque
is linear in those 28 numbers, so the fit is one regularized least-squares
solve. Each pose is reached from both sides (every joint a little above,
then a little below) and the two holds are averaged, which cancels most of
the static friction, the same way the sweeps average their forward and
backward passes. Half their difference is the friction band each joint can
stick inside, reported as the accuracy limit friction leaves.

Each joint's constant torque offset (``fo``, a property of its motor and
gearbox) is solved for in the same step. The sweeps estimate it against a
gravity model that isn't corrected yet, so it soaks up gravity error: one
robot's shoulder_2 got +1.0 Nm that way, and a fit that took it as given
had to move a link's CoM 116 mm to compensate. Solved together, the offset
came out at -0.1 Nm and no CoM moved more than 30 mm, and the torque error
on poses left out of the fit fell from 0.53 to 0.35 Nm.

The prior keeps what the poses can't see at its current value. The fit is
kept whenever it predicts poses it wasn't fitted on better than the current
model (cross-validated by pose group); an unusually large change is
reported, not refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from ..constants import ARM_JOINTS, Joint
from ..robot.config import AxolConfig
from ..robot.gravity import GravityCompensator

#: Per-joint torque noise (Nm) of one two-sided hold average: feedback
#: quantization plus the friction the average leaves (held-out errors run
#: 0.2 to 0.35 Nm). Lower chases that friction with the CoMs.
TAU_NOISE_NM = 0.25
#: Prior scale on a joint's constant torque offset (Nm).
OFFSET_PRIOR_NM = 0.5
#: Prior scale on a link's mass: a fraction of its current mass, with a floor.
MASS_PRIOR_FRACTION = 0.15
MASS_PRIOR_MIN_KG = 0.03
#: Prior scale on a link's CoM (m), as a first moment ``m·c``.
COM_PRIOR_M = 0.020
#: Changes beyond these are pointed out to the operator (and still kept).
LARGE_MASS_CHANGE = 0.40
LARGE_COM_SHIFT_M = 0.060
LARGE_OFFSET_NM = 1.5

_STEP_KG = 0.01
_STEP_KGM = 0.001
_LINKS: tuple[Joint, ...] = tuple(ARM_JOINTS)


@dataclass(frozen=True)
class HeldPose:
    """One still pose and what the arm held there.

    ``q`` is the measured joint-frame pose (rad, :data:`ARM_JOINTS` order),
    ``tau`` the mean torque of the two holds, ``band`` half their
    difference (the friction each joint stuck with), and ``group`` which
    set of poses it came from (used to cross-validate).
    """

    q: np.ndarray
    tau: np.ndarray
    band: np.ndarray
    group: str = ""


@dataclass(frozen=True)
class LinkFit:
    joint: Joint
    mass: float
    com: tuple[float, float, float]
    mass_before: float
    com_before: tuple[float, float, float]

    @property
    def com_shift_m(self) -> float:
        return float(np.linalg.norm(np.subtract(self.com, self.com_before)))


@dataclass(frozen=True)
class ArmGravityFit:
    """The result of :func:`fit_arm_gravity`."""

    links: tuple[LinkFit, ...]
    rms_before: np.ndarray
    """Per-joint RMS of held torque minus the current model (Nm)."""
    rms_after: np.ndarray
    """... minus the fitted model, on the poses it was fitted on (Nm)."""
    cv_before: float
    """Cross-validated RMS over all joints, current model (Nm)."""
    cv_after: float
    """... fitted model, each pose group predicted by a fit without it."""
    offsets_before: np.ndarray
    """Per-joint constant torque offset ``fo`` in the current model (Nm)."""
    offsets: np.ndarray
    """... fitted (Nm); equal to ``offsets_before`` when not fitted."""
    accepted: bool
    reason: str
    notes: tuple[str, ...] = ()
    """Unusually large changes, for the operator to check."""

    def changed(self) -> list[LinkFit]:
        return [
            link
            for link in self.links
            if abs(link.mass - link.mass_before) > 1e-4 or link.com_shift_m > 1e-4
        ]


def _params(cfg: AxolConfig, is_left: bool) -> np.ndarray:
    arm = cfg.left if is_left else cfg.right
    out = []
    for j in _LINKS:
        jc = getattr(arm, j.value)
        m = float(jc.mass)
        out += [m, *(m * float(c) for c in jc.com)]
    return np.asarray(out, np.float64)


def _with_params(cfg: AxolConfig, is_left: bool, theta: np.ndarray) -> AxolConfig:
    arm = cfg.left if is_left else cfg.right
    changes = {}
    for k, j in enumerate(_LINKS):
        m, mx, my, mz = (float(v) for v in theta[4 * k : 4 * k + 4])
        if m <= 0:
            raise ValueError(f"{j.value}: mass {m:.3f} kg is not positive")
        changes[j.value] = replace(
            getattr(arm, j.value), mass=m, com=(mx / m, my / m, mz / m)
        )
    return replace(cfg, **{"left" if is_left else "right": replace(arm, **changes)})


def _torques(cfg: AxolConfig, is_left: bool, qs: np.ndarray) -> np.ndarray:
    gc = GravityCompensator(cfg)
    return np.array([gc.gravity_arm(np.asarray(q), is_left=is_left) for q in qs])


def regressor(
    cfg: AxolConfig, is_left: bool, qs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(Y, theta0)``: gravity torques at ``qs`` are ``Y @ theta`` exactly.

    ``Y`` is ``(n·7, 28)``, rows pose-major, and ``theta`` each link's
    ``(m, m·cx, m·cy, m·cz)`` in :data:`ARM_JOINTS` order. Built by finite
    differences of the full model, which are exact for a linear map.
    """
    qs = np.atleast_2d(np.asarray(qs, np.float64))
    theta0 = _params(cfg, is_left)
    base = _torques(cfg, is_left, qs).reshape(-1)
    cols = []
    for k in range(theta0.size):
        step = _STEP_KG if k % 4 == 0 else _STEP_KGM
        theta = theta0.copy()
        theta[k] += step
        moved = _torques(_with_params(cfg, is_left, theta), is_left, qs).reshape(-1)
        cols.append((moved - base) / step)
    return np.column_stack(cols), theta0


def _prior_sigma(theta0: np.ndarray, fixed_mass: frozenset[Joint]) -> np.ndarray:
    sigma = np.empty_like(theta0)
    for k in range(0, theta0.size, 4):
        m = theta0[k]
        if _LINKS[k // 4] in fixed_mass:
            sigma[k] = 1e-6 * max(m, MASS_PRIOR_MIN_KG)
        else:
            sigma[k] = max(MASS_PRIOR_FRACTION * m, MASS_PRIOR_MIN_KG)
        sigma[k + 1 : k + 4] = max(m, MASS_PRIOR_MIN_KG) * COM_PRIOR_M
    return sigma


def _solve(
    y: np.ndarray,
    t: np.ndarray,
    theta0: np.ndarray,
    fixed_mass: frozenset[Joint] = frozenset(),
    fit_offsets: bool = True,
) -> np.ndarray:
    """Ridge toward ``theta0``: noise ``TAU_NOISE_NM`` on every row. The
    last 7 entries are the joints' torque offsets."""
    offset_sigma = np.full(7, OFFSET_PRIOR_NM if fit_offsets else 1e-6)
    sigma = np.concatenate([_prior_sigma(theta0[:-7], fixed_mass), offset_sigma])
    a = np.vstack([y / TAU_NOISE_NM, np.diag(1.0 / sigma)])
    b = np.concatenate([t / TAU_NOISE_NM, theta0 / sigma])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _offsets(cfg: AxolConfig, is_left: bool) -> np.ndarray:
    arm = cfg.left if is_left else cfg.right
    return np.array([float(getattr(arm, j.value).friction.fo) for j in _LINKS])


def fit_arm_gravity(
    poses: Sequence[HeldPose],
    is_left: bool,
    cfg: AxolConfig | None = None,
    fixed_mass: frozenset[Joint] | set[Joint] = frozenset(),
    fit_offsets: bool = True,
) -> ArmGravityFit:
    """Fit one arm's link masses and CoMs to ``poses`` (see the module doc).

    The torque each joint holds is modelled as its gravity torque plus the
    joint's constant friction offset ``fo``, which the runtime adds the same
    way. Both are fitted, so save :attr:`ArmGravityFit.offsets` with the
    links; ``fit_offsets=False`` keeps the current ``fo``. Links in ``fixed_mass`` keep their mass (one
    the operator weighed and entered); only their CoM is fitted.
    """
    fixed_mass = frozenset(fixed_mass)
    if cfg is None:
        cfg = AxolConfig()
    if len(poses) < 4:
        raise ValueError("need at least 4 held poses")
    qs = np.array([p.q for p in poses], np.float64)
    tau = np.array([p.tau for p in poses], np.float64)
    target = tau.reshape(-1)
    n = len(poses)
    y, links0 = regressor(cfg, is_left, qs)
    y = np.hstack([y, np.tile(np.eye(7), (n, 1))])
    theta0 = np.concatenate([links0, _offsets(cfg, is_left)])
    theta = _solve(y, target, theta0, fixed_mass, fit_offsets)

    res_before = (target - y @ theta0).reshape(n, 7)
    res_after = (target - y @ theta).reshape(n, 7)

    # Cross-validate by group: each group predicted by a fit without it.
    groups = [p.group for p in poses]
    names = sorted(set(groups))
    if len(names) < 2:
        names = [str(i % 3) for i in range(n)]
        groups = names
        names = sorted(set(names))
    held_out = np.empty((n, 7))
    for name in names:
        out = np.array([g == name for g in groups])
        rows = np.repeat(~out, 7)
        theta_cv = _solve(y[rows], target[rows], theta0, fixed_mass, fit_offsets)
        held_out[out] = (target - y @ theta_cv).reshape(n, 7)[out]
    cv_before = float(np.sqrt(np.mean(res_before**2)))
    cv_after = float(np.sqrt(np.mean(held_out**2)))

    links = []
    for k, j in enumerate(_LINKS):
        m0, m = theta0[4 * k], theta[4 * k]
        links.append(
            LinkFit(
                joint=j,
                mass=float(m),
                com=tuple(float(v / m) for v in theta[4 * k + 1 : 4 * k + 4]),  # type: ignore[arg-type]
                mass_before=float(m0),
                com_before=tuple(float(v / m0) for v in theta0[4 * k + 1 : 4 * k + 4]),  # type: ignore[arg-type]
            )
        )

    reason = ""
    if any(link.mass <= 0 for link in links):
        reason = "a link's mass came out at zero or less"
    elif cv_after >= cv_before:
        reason = (
            f"the current values already predict the held poses as well "
            f"({cv_before:.3f} Nm RMS, against {cv_after:.3f} Nm for the fit)"
        )
    offsets = theta[-7:]
    notes = []
    for link in links:
        if abs(link.mass / link.mass_before - 1) > LARGE_MASS_CHANGE:
            notes.append(
                f"{link.joint.value} mass changed from {link.mass_before:.2f} to "
                f"{link.mass:.2f} kg"
            )
        if link.com_shift_m > LARGE_COM_SHIFT_M:
            notes.append(
                f"{link.joint.value} center of mass moved "
                f"{link.com_shift_m * 1000:.0f} mm"
            )
    for j, offset in zip(_LINKS, offsets):
        if fit_offsets and abs(offset) > LARGE_OFFSET_NM:
            notes.append(f"{j.value} needs a constant {offset:+.1f} Nm")
    return ArmGravityFit(
        links=tuple(links),
        rms_before=np.sqrt(np.mean(res_before**2, axis=0)),
        rms_after=np.sqrt(np.mean(res_after**2, axis=0)),
        cv_before=cv_before,
        cv_after=cv_after,
        offsets_before=theta0[-7:],
        offsets=offsets,
        accepted=not reason,
        reason=reason,
        notes=tuple(notes),
    )


def apply_fit(cfg: AxolConfig, is_left: bool, fit: ArmGravityFit) -> AxolConfig:
    """``cfg`` with the fitted masses, CoMs and torque offsets on that arm."""
    theta = []
    for link in fit.links:
        theta += [link.mass, *(link.mass * c for c in link.com)]
    cfg = _with_params(cfg, is_left, np.asarray(theta))
    side = "left" if is_left else "right"
    arm = getattr(cfg, side)
    changes = {}
    for j, offset in zip(_LINKS, fit.offsets):
        jc = getattr(arm, j.value)
        changes[j.value] = replace(jc, friction=replace(jc.friction, fo=float(offset)))
    return replace(cfg, **{side: replace(arm, **changes)})


@dataclass(frozen=True)
class PoseAccuracy:
    """How far the arm would stop from a held pose at the production gains."""

    q: np.ndarray
    gravity_deg: np.ndarray
    """Per joint: the model's torque error over the joint's kp (degrees)."""
    band_deg: np.ndarray
    """Per joint: the friction band over kp (degrees), either direction."""
    tip_gravity_mm: float
    tip_band_mm: float


def _tip_jacobian(gc: GravityCompensator, is_left: bool, q: np.ndarray) -> np.ndarray:
    """``(3, 7)`` translational Jacobian of the gripper mount at ``q``."""
    _pos, _rot, jac = gc.mount_jacobian(np.asarray(q, np.float64), is_left=is_left)
    return np.asarray(jac)[:3]


def accuracy(
    poses: Sequence[HeldPose],
    is_left: bool,
    cfg: AxolConfig,
    kp: np.ndarray,
) -> list[PoseAccuracy]:
    """Predict each pose's resting error under ``cfg``'s gravity model.

    An impedance joint stops ``(torque it needs - torque it is given) / kp``
    from its command, inside a band of ``friction / kp``. Both come from
    the held torques, so this needs no extra motion. ``kp`` is the
    production stiffness per joint (Nm/rad).
    """
    kp = np.asarray(kp, np.float64)
    out = []
    gc = GravityCompensator(cfg)
    model = [gc.gravity_arm(np.asarray(p.q), is_left=is_left) for p in poses]
    fo = _offsets(cfg, is_left)
    for p, g in zip(poses, model):
        err = (np.asarray(p.tau) - fo - g) / kp
        band = np.asarray(p.band) / kp
        jac = _tip_jacobian(gc, is_left, p.q)
        out.append(
            PoseAccuracy(
                q=np.asarray(p.q),
                gravity_deg=np.degrees(err),
                band_deg=np.degrees(band),
                tip_gravity_mm=float(np.linalg.norm(jac @ err) * 1000),
                tip_band_mm=float(np.sum(np.abs(jac) @ np.abs(band)) * 1000),
            )
        )
    return out


def fmt_deg(values: np.ndarray) -> str:
    return " ".join(f"{v:+.2f}" for v in values)


def summarize(fit: ArmGravityFit) -> list[str]:
    """Operator lines for a fit."""
    lines = [
        "  Held-pose torque error, per joint (Nm RMS, shoulder_1 ... wrist_3):",
        "    current model: " + " ".join(f"{v:.2f}" for v in fit.rms_before),
        "    fitted model:  " + " ".join(f"{v:.2f}" for v in fit.rms_after),
        f"    on poses left out of the fit: {fit.cv_before:.3f} -> "
        f"{fit.cv_after:.3f} Nm RMS",
    ]
    for link in fit.changed():
        shift = np.subtract(link.com, link.com_before) * 1000
        lines.append(
            f"    {link.joint.value:<10} mass {link.mass_before:.3f} -> "
            f"{link.mass:.3f} kg, CoM shift ({shift[0]:+.0f}, {shift[1]:+.0f}, "
            f"{shift[2]:+.0f}) mm"
        )
    if not np.allclose(fit.offsets, fit.offsets_before, atol=1e-4):
        for name, values in (("before", fit.offsets_before), ("after", fit.offsets)):
            lines.append(
                f"    motor torque offset {name + ':':<7} "
                + " ".join(f"{v:+.2f}" for v in values)
                + " Nm"
            )
    for note in fit.notes:
        lines.append(
            f"  ! Large change: {note}. If something touched the arm, run it again."
        )
    return lines


def degrees_list(values: Sequence[float]) -> list[float]:
    return [round(math.degrees(v), 3) for v in values]
