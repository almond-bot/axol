"""Touching a bare surface at a few spots, to set what the cameras are off by
for one arm (:mod:`.corrections`). Any firm surface in reach does: a desk, a
shelf, a tray.

The spots are spread over an area of the overhead image. Each must be bare:
flat in the overhead depth, with no kept item by it, and with nothing where
the fingers land in the wrist camera's depth (a screw is too small for the
overhead camera). Each touch is a pick's own way down to a thin part: the same
slow last centimetres, the same light push that ends them, the same guard.
The jaws never close on anything.

The result says how far off each camera was before and after. *After* is
honest: each spot is judged by what the others alone would have given.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from . import corrections
from .grasp import quat_axes

if TYPE_CHECKING:
    from .robot import RobotTools
    from .workspace import Workspace

_logger = logging.getLogger(__name__)

SPOTS = 3
SPOTS_MAX = 5
# Spots are at least this far apart (m), and this many more are tried when one
# can't be touched.
APART_M = 0.05
SPARE = 3
# A spot is bare when the overhead depth is this flat within this of it (m).
BARE_M = 0.04
FLAT_M = 0.008
MIN_POINTS = 25
# ... and no kept item is within this of it (m).
CLEAR_OF_M = 0.06
# How far apart the jaws are for it (m): as for a small part.
GAP_M = 0.03


def _spots(
    points: np.ndarray, taken: np.ndarray, count: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """At most ``count`` bare spots of ``points`` (torso frame), far apart,
    none near ``taken``."""
    low = float(np.percentile(points[:, 2], 2))
    bins = np.floor((points[:, 2] - low) / 0.005).astype(int)
    common = low + 0.005 * (np.bincount(bins.clip(0)).argmax() + 0.5)
    some = points[rng.choice(len(points), min(400, len(points)), replace=False)]
    bare: list[np.ndarray] = []
    middle = np.median(points[:, :2], axis=0)
    for p in some:
        near = points[np.linalg.norm(points[:, :2] - p[:2], axis=1) < BARE_M]
        if len(near) < MIN_POINTS:
            continue
        # Points all round it: not at the area's or the surface's edge.
        if np.linalg.norm(near[:, :2].mean(0) - p[:2]) > BARE_M / 4.0:
            continue
        a, b = np.percentile(near[:, 2], [5, 95])
        if b - a > FLAT_M or abs(float(np.median(near[:, 2])) - common) > 0.015:
            continue
        if len(taken) and np.linalg.norm(taken - p[:2], axis=1).min() < CLEAR_OF_M:
            continue
        bare.append(np.array([p[0], p[1], float(np.median(near[:, 2]))]))
    chosen: list[np.ndarray] = []
    while bare and len(chosen) < count:
        if chosen:
            at = np.array([c[:2] for c in chosen])
            far = [float(np.linalg.norm(at - b[:2], axis=1).min()) for b in bare]
            best = int(np.argmax(far))
            if far[best] < APART_M:
                break
        else:
            best = int(np.argmin([np.linalg.norm(b[:2] - middle) for b in bare]))
        chosen.append(bare.pop(best))
    return chosen


def _off(
    kind: str, samples: list[corrections.Sample], by: corrections.Correction
) -> float:
    """How far off (mm, the mean) ``samples`` are with ``by`` applied, from
    the distance nearest the surface."""
    left = [abs(s.off[-1] - by.at(s.seen[-1])[0]) for s in samples]
    return round(float(np.mean(left)) * 1000.0, 1)


def check_heights(
    tools: RobotTools,
    space: Workspace | None,
    arm: str,
    box: tuple[float, float, float, float],
    *,
    camera: str = "overhead",
    spots: int = SPOTS,
) -> dict[str, Any]:
    """Touch the bare surface at ``spots`` places inside ``box`` (pixels of the
    last image from ``camera``) with ``arm`` and keep what its cameras'
    heights were off by (see the module docs)."""
    from . import workspace as ws  # noqa: PLC0415
    from .flow import _region_points  # noqa: PLC0415
    from .robot import (  # noqa: PLC0415
        STANDOFF_M,
        STOPPED,
        AgentError,
        _cm,
        gripper_shape,
    )

    tools._check()  # noqa: SLF001
    if arm not in ("left", "right"):
        raise AgentError("Say which arm: left or right.")
    spots = min(SPOTS_MAX, max(1, int(spots)))
    session = tools._session()  # noqa: SLF001
    if not tools._can_feel(session):  # noqa: SLF001
        raise AgentError(
            "The arm can't feel a touch now. Ask the operator to set "
            "Return-to-rest contact stop (Nm) in Settings to more than 0."
        )
    if tools.gripped(arm) is not None and tools.holds(arm)[0] != "no":
        raise AgentError(f"The {arm} gripper holds something. Put it down first.")
    look = tools.last_look(camera)
    if camera != "overhead":
        raise AgentError("Give the area on the overhead camera's image.")
    if (
        tools._scene is not None
        and getattr(tools._scene, "epoch", look.epoch) != look.epoch
    ):  # noqa: SLF001
        raise AgentError("The 3D scene started over. Look again.")
    T = tools._torso_now()  # noqa: SLF001
    if T is None:
        raise AgentError(
            "The 3D scene isn't running. Ask the operator to show it in Teleop."
        )
    a = tools._prompt_pixels(look, min(box[0], box[2]), min(box[1], box[3]))  # noqa: SLF001
    b = tools._prompt_pixels(look, max(box[0], box[2]), max(box[1], box[3]))  # noqa: SLF001
    points = _region_points(look, T, [*a, *b])
    if len(points) < MIN_POINTS * 4:
        raise AgentError("The overhead camera has too little depth in that area.")
    kept = [] if space is None else space.items()
    taken = np.array(
        [ws.to_torso(T, i.scene)[:2] for i in kept if i.status == ws.ON_DESK]
    ).reshape(-1, 2)
    found = _spots(points, taken, spots + SPARE, np.random.default_rng(0))
    if not found:
        raise AgentError(
            "No bare, even spot shows in that area. Give a larger area, at "
            "least 10 cm across, with nothing on it."
        )
    setup = tools.camera_setup()
    was = {k: tools.correction(arm, k) for k in ("wrist", "head")}
    new: dict[str, list[corrections.Sample]] = {"wrist": [], "head": []}
    touched: list[dict[str, Any]] = []
    skipped: list[str] = []
    shape = gripper_shape(
        getattr(getattr(session, "controller", None), "gripper_joints", None)
    )
    opening = GAP_M / float(tools.max_width(session, arm) or shape.gap_m)
    # The lift may move for a spot: each is kept in the scene.
    scene = [ws.to_scene(T, spot) for spot in found]
    for fixed in scene:
        if len(touched) == spots:
            break
        tools._check()  # noqa: SLF001
        T0 = tools._torso_now()  # noqa: SLF001
        spot = ws.to_torso(T if T0 is None else T0, fixed)
        where = f"({_cm(spot[0])}, {_cm(spot[1])}) cm"
        try:
            _, quaternion = tools._tip(session, arm)  # noqa: SLF001
            across = np.asarray(quat_axes(quaternion)[0], np.float64)
            across[2] = 0.0
            n = float(np.linalg.norm(across))
            across = np.array([0.0, 1.0, 0.0]) if n < 0.1 else across / n
            half = across * 0.005
            chosen = tools.grasp_at(
                spot, spot - half, spot + half, arm=arm, surface=0.0
            )
            tools._check_support(chosen)  # noqa: SLF001
            chosen = tools._raised(chosen)  # noqa: SLF001
            tools.move_to(arm, *chosen.grasp.approach, grip=opening)
            to_scene = None if T0 is None else np.linalg.inv(T0)
            down = tools._touch_down(  # noqa: SLF001
                session, chosen, to_scene, np.zeros(3), check=True
            )
            position, quaternion = tools._tip(session, arm)  # noqa: SLF001
            up = [position[0], position[1], position[2] + STANDOFF_M]
            tools.move_to(arm, up, quaternion, reach=False)
        except AgentError as exc:
            if str(exc) == STOPPED:
                raise
            skipped.append(f"{where}: {exc}")
            continue
        if down.contact is None:
            skipped.append(f"{where}: the fingers felt nothing there")
            continue
        before = {k: len(tools.corrections.samples(arm, k, setup)) for k in new}
        tools.learn_touch(arm, down)
        row: dict[str, Any] = {"at_cm": [_cm(v) for v in down.contact]}
        for kind, name in (("wrist", "wrist_off_mm"), ("head", "overhead_off_mm")):
            mine = tools.corrections.samples(arm, kind, setup)
            if mine and (len(mine) > before[kind] or before[kind] == corrections.KEPT):
                new[kind].append(mine[-1])
                row[name] = round(mine[-1].off[-1] * 1000.0, 1)
        touched.append(row)
    if not touched:
        raise AgentError("No spot could be touched. " + " ".join(skipped))
    tools.corrections.doubted.discard(arm)
    out: dict[str, Any] = {"arm": arm, "spots": touched}
    for kind, name in (("wrist", "wrist_camera"), ("head", "overhead_camera")):
        mine = new[kind]
        if not mine:
            out[name] = None
            continue
        every = tools.corrections.samples(arm, kind, setup)
        others = [
            corrections.fit(kind, [s for s in every if s is not m])
            for m in every[-len(mine) :]
        ]
        now = tools.correction(arm, kind)
        after = [
            abs(m.off[-1] - by.at(m.seen[-1])[0])
            for m, by in zip(every[-len(mine) :], others, strict=True)
        ]
        out[name] = {
            "before_mm": _off(kind, mine, was[kind]),
            "after_mm": round(float(np.mean(after)) * 1000.0, 1),
            **now.summary(),
        }
    if skipped:
        out["skipped"] = skipped
    _logger.info("agent: the %s arm's heights are checked: %s", arm, out)
    return out
