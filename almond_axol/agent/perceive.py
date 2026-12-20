"""What the robot agent reads without moving: an object found by name, the
depth's own numbers, a point placed from two views, and the robot's raw
readings.

These are the functions behind :class:`~.robot.RobotTools`' ``find``,
``heights``, ``triangulate`` and ``sensors``. Each takes the tools and
returns what the agent reads (an image where there is one, and a short
dict); a problem raises :class:`~.robot.AgentError`.

**Finding.** :func:`find` asks the servo's tracker (SAM 3 on the robot, the
colour segmenter in the simulator) for one object in one fresh frame, by a
few words, a pixel or a box. The answer is where it is in that image (its
box, its middle and the two pixels where fingers would close across its
narrow side) and in the world (its size and its top, torso frame). A step
that names its object in words finds it again every run, which is what lets
a routine repeat (:mod:`.routine`). :func:`fingers_for` and
:func:`point_for` are that for ``pick`` and ``place``.

**Not only the depth map.** A camera's depth is missing on clear, shiny and
thin objects and can be centimetres off. :func:`heights` shows the numbers
themselves over a part of an image, so the agent sees where the depth is
missing or wrong. :func:`triangulate` places a point from two images
without any depth: the two pixels' rays meet at it, and how far they miss
each other says how far to trust it.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from .grasp import quat_axes
from .robot import (
    STOPPED,
    AgentError,
    Look,
    RobotTools,
    _cm,
    _unit,
    encode_jpeg,
    gripper_shape,
    mark_pair,
)

_logger = logging.getLogger(__name__)

# The most rows and columns of numbers heights returns.
HEIGHTS_MAX = 12
# Two rays closer to parallel than this (degrees) place a point badly.
TRIANGULATE_MIN_DEG = 4.0
# Rays that pass further apart than this (m) aren't on the same thing.
TRIANGULATE_MISS_M = 0.03
# A pick leaves this much of the stroke free on each side of the object (m).
FIT_MARGIN_M = 0.005

NO_FINDER = (
    "This robot can't find an object by name: it has no vision model. Look "
    "and give pixels instead."
)


def _box(rgb: np.ndarray, box: list[float]) -> np.ndarray:
    """A copy of ``rgb`` with ``box`` (``x1, y1, x2, y2``) outlined."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    a = (round(box[0]), round(box[1]))
    b = (round(box[2]), round(box[3]))
    cv2.rectangle(out, a, b, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.rectangle(out, a, b, (60, 220, 255), 2, cv2.LINE_AA)
    return out


def _prompt(
    tools: RobotTools,
    camera: str,
    text: str | None,
    point: tuple[float, float] | None,
    box: tuple[float, float, float, float] | None,
) -> tuple[Any, str]:
    """The tracker's prompt (pixels of the camera's own image) and what to
    call the object."""
    from ..servo.types import Prompt  # noqa: PLC0415

    given = sum(v is not None for v in (text, point, box))
    if given != 1:
        raise AgentError(
            "Say what to find one way: a few words (text), a pixel on it "
            "(x, y), or a box around it."
        )
    if text is not None:
        if not text.strip():
            raise AgentError("Say what to look for.")
        return Prompt(text=text.strip()), text.strip()
    look = tools.last_look(camera)
    if point is not None:
        x, y = (float(v) for v in point)
        return (
            Prompt(point=tools._prompt_pixels(look, x, y)),  # noqa: SLF001
            f"the object at ({x:g}, {y:g})",
        )
    assert box is not None
    x1, y1, x2, y2 = (float(v) for v in box)
    a = tools._prompt_pixels(look, min(x1, x2), min(y1, y2))  # noqa: SLF001
    b = tools._prompt_pixels(look, max(x1, x2), max(y1, y2))  # noqa: SLF001
    return Prompt(box=(a[0], a[1], b[0], b[1])), "the object in the box"


def _shown_box(look: Look, box: list[float]) -> list[float]:
    """A box in the camera image's pixels, in the shown image's."""
    iw, ih = look.image
    sw, sh = look.full
    out = []
    for i, v in enumerate(box):
        scale = sw / iw if i % 2 == 0 else sh / ih
        out.append((float(v) + 0.5) * scale - 0.5)
    a = look.from_full(out[0], out[1])
    b = look.from_full(out[2], out[3])
    return [a[0], a[1], b[0], b[1]]


def finder(tools: RobotTools) -> tuple[Any, bool]:
    """The servo that finds objects and whether it runs as in the simulator.
    Raises :class:`AgentError` when this robot can't find by name."""
    servo = tools._servo  # noqa: SLF001
    if servo is None:
        raise AgentError(NO_FINDER)
    sim = not tools._on_hardware()  # noqa: SLF001
    if servo.unavailable(sim=sim) is not None:
        raise AgentError(
            "Finding an object by name needs SAM 3, which isn't installed on "
            "this robot. Look and give pixels instead."
        )
    return servo, sim


def estimate(tools: RobotTools, packet: Any, prompt: Any, axis: Any = None) -> Any:
    """The tracker's estimate of ``prompt``'s object in one frame
    (``packet``): a :class:`~almond_axol.servo.types.TargetEstimate`, its
    points in the torso frame. Nothing moves."""
    servo, sim = finder(tools)
    try:
        return servo.find(
            packet,
            prompt,
            sim=sim,
            axis=axis,
            stopped=tools._stop.is_set,  # noqa: SLF001
        )
    except RuntimeError as exc:
        if "Stopped" in str(exc):
            raise AgentError(STOPPED) from None
        raise AgentError(str(exc)) from None


def find(
    tools: RobotTools,
    camera: str,
    *,
    text: str | None = None,
    point: tuple[float, float] | None = None,
    box: tuple[float, float, float, float] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Find one object in ``camera``'s newest image, by ``text`` (a few
    words), a ``point`` on it or a ``box`` around it (pixels of the last
    image from that camera). Returns the new image with the object marked
    (JPEG) and where it is; the image is kept, so the pixels returned work
    with every tool. Nothing moves."""
    from ..servo.sources import packet_of  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    finder(tools)
    prompt, name = _prompt(tools, camera, text, point, box)
    look, msg = tools._take_look(camera)  # noqa: SLF001
    packet = packet_of(msg, tools._torso_now())  # noqa: SLF001
    if packet is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    est = estimate(tools, packet, prompt)
    tools._keep_look(look)  # noqa: SLF001
    sw, sh = look.shown
    out: dict[str, Any] = {"camera": camera, "width": sw, "height": sh, "found": name}
    if not est.found:
        seen = (est.extra or {}).get("box")
        if seen is None:
            if est.note and est.note.startswith("error"):
                raise AgentError(f"The vision model failed on that image: {est.note}.")
            raise AgentError(
                f"I can't find {name} in the {camera} camera. Try other words, "
                "another camera, or look and give a pixel on it."
            )
        shown = _shown_box(look, seen)
        out.update(
            box=[round(v) for v in shown],
            centre=[round((shown[0] + shown[2]) / 2), round((shown[1] + shown[3]) / 2)],
            depth=None,
            note=(
                "The image shows it, but the camera has no depth on it, so its "
                "size and place aren't known. This happens on a clear, shiny "
                "or thin object. Place it with triangulate from a second "
                "camera, or bring a gripper over it and go down until it "
                "touches."
            ),
        )
        return encode_jpeg(_box(look.rgb, shown)), out
    top = est.array("top")
    axis = est.array("grasp_axis")
    assert top is not None and axis is not None
    width, length = float(est.width_m), float(est.length_m)
    rgb = look.rgb
    shown = None if est.box is None else _shown_box(look, est.box)
    if shown is not None:
        rgb = _box(rgb, shown)
        out["box"] = [round(v) for v in shown]
    centre = tools.project(look, top)
    a = tools.project(look, top - axis * (width / 2.0))
    b = tools.project(look, top + axis * (width / 2.0))
    if centre is not None:
        out["centre"] = [round(v) for v in centre]
    elif shown is not None:
        out["centre"] = [
            round((shown[0] + shown[2]) / 2),
            round((shown[1] + shown[3]) / 2),
        ]
    if a is not None and b is not None:
        out["fingers"] = [[round(v) for v in a], [round(v) for v in b]]
        rgb = mark_pair(rgb, *a, *b)
    out["sure"] = round(float(est.confidence), 2)
    out["width_cm"] = _cm(width)
    out["length_cm"] = _cm(length)
    out["top_cm"] = [_cm(v) for v in top]
    try:
        below = tools.support_below(top, np.array([0.0, 0.0, 1.0]), width)
    except Exception:  # noqa: BLE001 - the height is extra
        _logger.debug("agent: no surface under the found object", exc_info=True)
        below = None
    if below is not None:
        out["height_cm"] = _cm(below)
    side = "left" if float(top[1]) >= 0 else "right"
    out["arm"] = side
    session = tools._session_fn()  # noqa: SLF001
    stroke = None if session is None else tools.max_width(session, side)
    if stroke is not None:
        out["gripper_opens_cm"] = _cm(stroke)
        out["fits_gripper"] = bool(width + FIT_MARGIN_M <= stroke)
    if out.get("fits_gripper") is False:
        out["note"] = (
            f"Its narrow side is {_cm(width)} cm and the gripper opens "
            f"{_cm(stroke)} cm, so a pick across it won't fit. Pick a narrower "
            "part (a handle, an edge, a corner that sticks out) with your own "
            "two pixels, or push it."
        )
    elif "fingers" in out:
        out["note"] = (
            "Pixels are in this image. fingers are where the two fingers "
            "would close across its narrow side, through the middle of its "
            "top: check them on the image before you pick."
        )
    return encode_jpeg(rgb), out


def fingers_for(
    tools: RobotTools, camera: str, text: str
) -> tuple[bytes, tuple[float, float, float, float], dict[str, Any]]:
    """The two finger pixels for a pick of the object ``text`` names, found
    in ``camera``'s newest image: the marked image, ``(x1, y1, x2, y2)`` and
    what :func:`find` said."""
    jpeg, info = find(tools, camera, text=text)
    fingers = info.get("fingers")
    if not fingers:
        raise AgentError(
            info.get("note")
            or f"I found {text} but can't place fingers on it. Look and give "
            "two pixels."
        )
    if info.get("fits_gripper") is False:
        raise AgentError(info["note"])
    (x1, y1), (x2, y2) = fingers
    return jpeg, (float(x1), float(y1), float(x2), float(y2)), info


def point_for(
    tools: RobotTools, camera: str, text: str
) -> tuple[bytes, tuple[float, float], dict[str, Any]]:
    """The pixel in the middle of the object ``text`` names, found in
    ``camera``'s newest image: the marked image, ``(x, y)`` and what
    :func:`find` said."""
    jpeg, info = find(tools, camera, text=text)
    centre = info.get("centre")
    if not centre:
        raise AgentError(f"I found {text} but not its middle. Look and give a pixel.")
    if info.get("depth", 0) is None:
        raise AgentError(info["note"])
    return jpeg, (float(centre[0]), float(centre[1])), info


def _heat(t: float) -> tuple[int, int, int]:
    """Blue (low) through green to red (high), RGB, for ``t`` in 0..1."""
    t = min(1.0, max(0.0, t))
    return (
        round(255 * min(1.0, max(0.0, 2.0 * t - 0.6))),
        round(255 * (1.0 - abs(2.0 * t - 1.0))),
        round(255 * min(1.0, max(0.0, 1.4 - 2.0 * t))),
    )


def heights(
    tools: RobotTools,
    camera: str,
    box: tuple[float, float, float, float],
    *,
    rows: int = 8,
    cols: int = 8,
) -> tuple[bytes, dict[str, Any]]:
    """The depth's own numbers over ``box`` (``x1, y1, x2, y2``) of the last
    image from ``camera``: a grid of heights (cm, torso z up), row by row
    from the top of the box, None where the camera has no depth. The image
    comes back with each sample drawn, blue low to red high."""
    import cv2  # noqa: PLC0415

    look = tools.last_look(camera)
    sw, sh = look.shown
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(sw - 1.0, x2), min(sh - 1.0, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        raise AgentError(f"Give a box of pixels inside the {sw} x {sh} image.")
    rows = int(min(HEIGHTS_MAX, max(2, rows)))
    cols = int(min(HEIGHTS_MAX, max(2, cols)))
    T = tools._torso_now()  # noqa: SLF001
    if T is None:
        T = np.eye(4)
    xs = [x1 + (x2 - x1) * (c + 0.5) / cols for c in range(cols)]
    ys = [y1 + (y2 - y1) * (r + 0.5) / rows for r in range(rows)]
    grid: list[list[float | None]] = []
    points: list[list[np.ndarray | None]] = []
    for y in ys:
        line: list[float | None] = []
        placed: list[np.ndarray | None] = []
        for x in xs:
            origin, direction = tools.ray(look, x, y)
            p = tools._depth_point(look, origin, direction, x, y)  # noqa: SLF001
            if p is None:
                line.append(None)
                placed.append(None)
                continue
            q = T[:3, :3] @ p + T[:3, 3]
            line.append(_cm(q[2]))
            placed.append(q)
        grid.append(line)
        points.append(placed)
    seen = [v for line in grid for v in line if v is not None]
    out: dict[str, Any] = {
        "camera": camera,
        "box": [round(x1), round(y1), round(x2), round(y2)],
        "columns_x": [round(x) for x in xs],
        "rows_y": [round(y) for y in ys],
        "heights_cm": grid,
        "no_depth": sum(1 for line in grid for v in line if v is None),
    }
    rgb = _box(look.rgb, [x1, y1, x2, y2])
    if not seen:
        out["note"] = (
            "The camera has no depth anywhere in that box. Place points there "
            "with triangulate, or by touch."
        )
        return encode_jpeg(rgb), out
    low, high = min(seen), max(seen)
    out["lowest_cm"], out["highest_cm"] = low, high
    # The height most samples share: the surface the rest stands on.
    bins = np.round(np.asarray(seen) / 0.5).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    out["most_common_cm"] = round(float(values[int(np.argmax(counts))]) * 0.5, 1)
    corners = [points[0][0], points[0][-1], points[-1][0], points[-1][-1]]
    if all(c is not None for c in corners):
        out["corners_cm"] = [[_cm(v) for v in c] for c in corners]  # type: ignore[union-attr]
    span = max(high - low, 0.5)
    r = max(4, round(sw / 220))
    rgb = np.ascontiguousarray(rgb)
    for y, line in zip(ys, grid):
        for x, v in zip(xs, line):
            c = (round(x), round(y))
            if v is None:
                cv2.circle(rgb, c, r, (0, 0, 0), 1, cv2.LINE_AA)
                continue
            cv2.circle(rgb, c, r + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(rgb, c, r, _heat((v - low) / span), -1, cv2.LINE_AA)
    return encode_jpeg(rgb), out


def _closest(
    o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The points on two lines nearest each other and the angle between the
    lines (degrees), or None when they are parallel."""
    d1 = d1 / np.linalg.norm(d1)
    d2 = d2 / np.linalg.norm(d2)
    w = o1 - o2
    b = float(d1 @ d2)
    denom = 1.0 - b * b
    if denom < 1e-9:
        return None
    d, e = float(d1 @ w), float(d2 @ w)
    t1 = (b * e - d) / denom
    t2 = (e - b * d) / denom
    angle = math.degrees(math.acos(min(1.0, abs(b))))
    return o1 + d1 * t1, o2 + d2 * t2, angle


def triangulate(
    tools: RobotTools,
    camera_a: str,
    a: tuple[float, float],
    camera_b: str,
    b: tuple[float, float],
) -> dict[str, Any]:
    """Where the same thing, seen at pixel ``a`` of one image and pixel
    ``b`` of another, is (cm, torso frame), from the two pixels' rays alone:
    no depth. The images are the last from two cameras, or, for one camera
    named twice, its image before the last (``a``) and its last (``b``),
    taken from two places."""
    if camera_a == camera_b:
        look_b = tools.last_look(camera_b)
        look_a = tools._earlier.get(camera_a)  # noqa: SLF001
        if look_a is None:
            raise AgentError(
                f"To use the {camera_a} camera twice, look through it, move it "
                "a few centimetres, and look again."
            )
    else:
        look_a, look_b = tools.last_look(camera_a), tools.last_look(camera_b)
    epoch = getattr(tools._scene, "epoch", look_b.epoch)  # noqa: SLF001
    if look_a.epoch != epoch or look_b.epoch != epoch:
        raise AgentError("The 3D scene started over. Look again with both cameras.")
    o1, d1 = tools.ray(look_a, *a)
    o2, d2 = tools.ray(look_b, *b)
    met = _closest(o1, d1, o2, d2)
    if met is None or met[2] < TRIANGULATE_MIN_DEG:
        raise AgentError(
            "The two views look at that point from almost the same direction, "
            "so they can't place it. Use two cameras further apart, or move "
            "the wrist camera 5 cm or more to the side between the two looks."
        )
    p1, p2, angle = met
    if float((p1 - o1) @ d1) <= 0 or float((p2 - o2) @ d2) <= 0:
        raise AgentError(
            "Those two pixels' rays meet behind a camera: they aren't the same "
            "thing. Check the two pixels."
        )
    miss = float(np.linalg.norm(p1 - p2))
    T = tools._torso_now()  # noqa: SLF001
    if T is None:
        T = np.eye(4)
    point = T[:3, :3] @ ((p1 + p2) / 2.0) + T[:3, 3]
    out: dict[str, Any] = {
        "point_cm": [_cm(v) for v in point],
        "rays_miss_cm": _cm(miss),
        "angle_deg": round(angle, 1),
    }
    says = []
    for look, pixel, origin, direction in (
        (look_a, a, o1, d1),
        (look_b, b, o2, d2),
    ):
        p = tools._depth_point(look, origin, direction, *pixel)  # noqa: SLF001
        if p is None:
            says.append(None)
            continue
        q = T[:3, :3] @ p + T[:3, 3]
        says.append(
            {
                "point_cm": [_cm(v) for v in q],
                "off_cm": _cm(np.linalg.norm(q - point)),
            }
        )
    out["depth_says"] = says
    if miss > TRIANGULATE_MISS_M:
        out["note"] = (
            f"The two rays pass {_cm(miss)} cm apart: the pixels may not be on "
            "the same thing, or it moved between the two looks. Don't move to "
            "this point without checking."
        )
    else:
        out["note"] = (
            "Placed from the two views alone. depth_says is where each "
            "camera's own depth puts the same pixel and how far that is from "
            "this point (null: no depth there)."
        )
    return out


def sensors(tools: RobotTools) -> dict[str, Any]:
    """The robot's own readings now: each arm's joint angles, how hard each
    joint pushes, where its gripper is and points, how far its jaws are
    open, the lift and the base."""
    session = tools._session()  # noqa: SLF001
    st = session.state()
    out: dict[str, Any] = {}
    controller = getattr(session, "controller", None)
    refresh = getattr(controller, "refresh_tips", None)
    if refresh is not None:
        refresh()
        st = session.state()
    joints = st.get("arms") or {}
    tips = st.get("tips") or {}
    grip = st.get("grip") or [None, None]
    push = None
    read = getattr(session, "contact_torques", None)
    if read is not None:
        push = read()
    measured = (None, None)
    read = getattr(session, "measured_grip", None)
    if read is not None:
        measured = read()
    shape = gripper_shape(getattr(controller, "gripper_joints", None))
    kin = getattr(getattr(controller, "planner", None), "kinematics", None)
    limits = None
    if kin is not None and hasattr(kin, "lower") and hasattr(kin, "upper"):
        limits = np.degrees(np.stack([kin.lower, kin.upper], axis=1))
    arms: dict[str, Any] = {}
    for i, side in enumerate(("left", "right")):
        arm: dict[str, Any] = {}
        q = joints.get(side)
        if q is not None:
            arm["joints_deg"] = [round(math.degrees(float(v)), 1) for v in q]
        if limits is not None:
            part = limits[i * 7 : i * 7 + 7]
            arm["joint_limits_deg"] = [
                [round(float(a)), round(float(b))] for a, b in part
            ]
        tip = tips.get(side)
        if tip:
            xa, ya, za = quat_axes(tip["quaternion"])
            arm["gripper_cm"] = [_cm(v) for v in tip["position"]]
            arm["fingers_point"] = _unit(-za)
            arm["fingers_close_along"] = _unit(xa)
        if grip[i] is not None:
            arm["gripper_opening"] = round(float(grip[i]), 2)
        if measured[i] is not None:
            arm["jaws_cm"] = _cm(max(0.0, float(measured[i])) * shape.gap_m)
        if push is not None and push[i] is not None:
            arm["push_nm"] = [round(float(v), 2) for v in push[i]]
        arms[side] = arm
    out["arms"] = arms
    lift = st.get("lift")
    if lift and lift.get("raised") is not None:
        out["lift_percent"] = round(float(lift["raised"]) * 100.0, 1)
    base = st.get("base")
    if base:
        out["base"] = base
    try:
        out["height_corrections"] = tools.corrections.status(tools.camera_setup())
    except Exception:  # noqa: BLE001 - the readings count without them
        _logger.warning("agent: reading the height corrections failed", exc_info=True)
    out["note"] = (
        "Torso frame: x forward, y left, z up. fingers_point is the way the "
        "fingers point and fingers_close_along the line they close on. "
        "push_nm is each joint's torque beyond holding the arm up: near 0 "
        "in free air, larger when the arm presses on something. "
        "height_corrections: what is added to each camera's distance to a "
        "surface for that arm (add_mm), how close that is (within_mm), and "
        "from how many touches and looks. check_heights sets them."
    )
    return out
